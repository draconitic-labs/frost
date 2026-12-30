"""Measure one graphics card with the engine's own CUDA kernels.

    python3 bench/cards.py nvidia
    python3 bench/cards.py amd --arch gfx1011

An NVIDIA card needs its driver. An AMD card needs the HIP runtime and compiler
(rocm-hip on Fedora): the same .cu files are compiled for it here. The weights
fill --gib of the card's memory. --dump writes the first 1,024 results of each
format as raw bits, so two cards can be compared with cmp.
"""
import argparse, ctypes as C, json, math, os, random, statistics, struct, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
def kernel(name):
    return next(p for p in (HERE / name, HERE.parent / 'kernels' / name) if p.exists())
ap = argparse.ArgumentParser()
ap.add_argument('card', choices=['nvidia', 'amd'])
ap.add_argument('--gib', type=float, default=4)
ap.add_argument('--ordinal', type=int, default=0)
ap.add_argument('--arch', default='gfx1011', help='AMD compiler target')
ap.add_argument('--json')
ap.add_argument('--dump')
args = ap.parse_args()
HIP = args.card == 'amd'
P, ref = C.c_void_p, C.byref

def check(code, what):
    if code:
        raise RuntimeError(f'{what} returned {code}')

drv = C.CDLL('libamdhip64.so.7' if HIP else 'libcuda.so.1')
def call(fn, *a):
    check(getattr(drv, ('hip' if HIP else 'cu') + fn)(*a), fn)

dev = C.c_int(args.ordinal)
if HIP:
    call('SetDevice', args.ordinal)
else:
    call('Init', 0)
    ctx = P()
    call('DevicePrimaryCtxRetain', ref(ctx), dev)
    call('CtxSetCurrent', ctx)
name = C.create_string_buffer(256); call('DeviceGetName', name, 256, dev)
bus = C.create_string_buffer(64); call('DeviceGetPCIBusId', bus, 64, dev)
bus = bus.value.decode()

def build(source):
    """PTX for NVIDIA, compiled here for AMD from the same .cu file."""
    code = kernel(source).read_bytes()
    if source == 'projection.cu':
        grid = kernel('iq3s.in').read_bytes().split(b'\n[\n', 1)[1].split(b']', 1)[0]
        code = code.replace(b'/* IQ3S_GRID */', grid)
    if not HIP:
        ptx = kernel(source).with_suffix('.ptx')
        if ptx.exists():
            return ptx.read_bytes() + b'\0'
        lib, pre, opt = C.CDLL(os.environ.get('NVRTC', 'libnvrtc.so.13')), 'nvrtc', [b'--gpu-architecture=compute_80', b'--fmad=false']
    else:
        lib, pre = C.CDLL('libhiprtc.so.7'), 'hiprtc'
        code = kernel('hip.h').read_bytes() + code.replace(
            b'float v;\n    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(*(const u16 *)p));\n    return v;',
            b'return (float)*(const _Float16 *)p;')
        opt = [f'--gpu-architecture={args.arch}'.encode(), b'-ffp-contract=off', b'-O3']
    prog = P()
    f = lambda n: getattr(lib, pre + n)
    check(f('CreateProgram')(ref(prog), code, source.encode(), 0, None, None), 'CreateProgram')
    rc = f('CompileProgram')(prog, len(opt), (C.c_char_p * len(opt))(*opt))
    def out(kind):
        n = C.c_size_t(); check(f(f'Get{kind}Size')(prog, ref(n)), kind)
        b = C.create_string_buffer(n.value); check(f('Get' + kind)(prog, b), kind); return b
    if rc:
        sys.exit(out('ProgramLog').value.decode()[:4000])
    return out('Code' if HIP else 'PTX').raw

def module(source):
    m = P(); image = build(source); call('ModuleLoadData', ref(m), image); return m
def function(m, n):
    f = P(); call('ModuleGetFunction', ref(f), m, n.encode()); return f

def alloc(n):
    p = P(); call('Malloc' if HIP else 'MemAlloc_v2', ref(p), C.c_size_t(n)); return p
def free(p): call('Free' if HIP else 'MemFree_v2', p)
def up(dst, src, n):
    call('Memcpy', dst, src, C.c_size_t(n), 1) if HIP else call('MemcpyHtoD_v2', dst, src, C.c_size_t(n))
def down(dst, src, n):
    call('Memcpy', dst, src, C.c_size_t(n), 2) if HIP else call('MemcpyDtoH_v2', dst, src, C.c_size_t(n))
def dd(dst, src, n):
    call('Memcpy', dst, src, C.c_size_t(n), 3) if HIP else call('MemcpyDtoD_v2', dst, src, C.c_size_t(n))
def at(p, off): return P(p.value + off)
def sync(): call('DeviceSynchronize') if HIP else call('CtxSynchronize')
def launch(fn, grid, block, *a):
    slots = (P * len(a))(*[C.addressof(v) for v in a])
    call('ModuleLaunchKernel' if HIP else 'LaunchKernel', fn, *grid, *block, 0, None, slots, None)

# Board power and temperature, sampled while a test runs.
if HIP:
    hw = next(Path(f'/sys/bus/pci/devices/{bus}/hwmon').glob('hwmon*'))
    read = lambda f: int((hw / f).read_text())
    sample = lambda: (read('power1_average') / 1e6, read('temp2_input') / 1e3, read('freq1_input') / 1e6, read('freq2_input') / 1e6)
else:
    q = ['nvidia-smi', '-i', bus, '--query-gpu=power.draw,temperature.gpu,clocks.sm,clocks.mem', '--format=csv,noheader,nounits']
    sample = lambda: tuple(float(v) for v in subprocess.check_output(q, text=True).split(','))
class Watch:
    def __enter__(self):
        self.rows, self.stop = [], threading.Event()
        def loop():
            while not self.stop.wait(0.1):
                try: self.rows.append(sample())
                except Exception: pass
        self.t = threading.Thread(target=loop, daemon=True); self.t.start(); return self
    def __exit__(self, *_):
        self.stop.set(); self.t.join()
    def summary(self):
        r = self.rows[len(self.rows) // 3:]
        return dict(zip(['watts', 'celsius', 'core_mhz', 'memory_mhz'], [round(statistics.median(c), 1) for c in zip(*r)])) if r else {}

def timed(work, seconds=2.5, rounds=7):
    """Median of `rounds` batches after a warm-up, each long enough to time on the host clock."""
    work(); sync()
    t = time.perf_counter(); work(); sync(); one = max(time.perf_counter() - t, 1e-5)
    n = max(1, int(seconds / rounds / one))
    for _ in range(n): work()
    sync()
    got = []
    with Watch() as w:
        for _ in range(rounds):
            t = time.perf_counter()
            for _ in range(n): work()
            sync(); got.append((time.perf_counter() - t) / n)
    return statistics.median(got), min(got), max(got), w.summary()

I, F = C.c_int, C.c_float
result = {'card': name.value.decode(), 'bus': bus, 'tests': {}}
def note(key, rate, unit, times, extra=None):
    row = {'median': round(rate(times[0]), 2), 'best': round(rate(times[1]), 2), 'worst': round(rate(times[2]), 2), 'unit': unit, **times[3], **(extra or {})}
    result['tests'][key] = row
    print(f"{key:34s} {row['median']:9.2f} {unit:8s} [{row['worst']} to {row['best']}] {times[3]}", flush=True)
print(result['card'], bus)

mem, proj = module('memory.cu'), module('projection.cu')
size = int(args.gib * 2**30) // (1 << 20) * (1 << 20)

# Valid Q4_K rows: 2048 weights, eight 144-byte blocks. 1,024 different rows, repeated to fill.
WIDTH, UNIQUE = 2048, 1024
rng = random.Random(7)
def q4k_block():
    return struct.pack('<ee', rng.uniform(0.001, 0.004), rng.uniform(0.0005, 0.002)) + rng.randbytes(140)
def q8_block():
    return struct.pack('<e', rng.uniform(0.001, 0.004)) + rng.randbytes(32)
formats = {'Q4_K': (12, 1152, b''.join(q4k_block() for _ in range(UNIQUE * 8))),
           'Q8_0': (8, 2176, b''.join(q8_block() for _ in range(UNIQUE * 64)))}

big = alloc(size)
def fill(data):
    n = len(data); up(big, data, n); done = n
    while done < size:
        step = min(done, size - done); dd(at(big, done), big, step); done += step
    sync()

fill(formats['Q4_K'][2])
# 1. Sequential reads.
words, threads = (1 << 20) // 8, 256
blocks = size // (1 << 20)
sums = alloc(blocks * threads * 8)
fn = function(mem, 'read_sum')
note('memory read', lambda t: blocks * (1 << 20) / t / 1e9, 'GB/s', timed(lambda: launch(fn, (blocks, 1, 1), (threads, 1, 1), big, sums, I(words))))
free(sums)

# 2. Multiply-add rate.
out = alloc(4 * 256 * 8192)
fn, steps = function(mem, 'fma_chain'), 512
note('FP32 multiply-add', lambda t: 2 * 64 * steps * 256 * 8192 / t / 1e12, 'TFLOP/s', timed(lambda: launch(fn, (8192, 1, 1), (256, 1, 1), out, F(0.999), F(0.001), I(steps))))
free(out)

# 3. Host link, page-locked memory.
n = 256 << 20
host = P(); call('HostMalloc', ref(host), C.c_size_t(n), 0) if HIP else call('MemHostAlloc', ref(host), C.c_size_t(n), 0)
note('host to card', lambda t: n / t / 1e9, 'GB/s', timed(lambda: up(big, host, n), 1.5, 5))
note('card to host', lambda t: n / t / 1e9, 'GB/s', timed(lambda: down(host, big, n), 1.5, 5))

# 4. Quantized matrix products, the kernels the engine uses.
BATCH = 8
x = (F * (WIDTH * BATCH))(*[rng.gauss(0, 1) for _ in range(WIDTH * BATCH)])
xs = alloc(C.sizeof(x)); up(xs, x, C.sizeof(x))
answers = {}
for fmt, (kind, stride, data) in formats.items():
    fill(data)
    rows = size // stride // UNIQUE * UNIQUE
    y = alloc(rows * BATCH * 4)
    base = (big, xs, y, I(WIDTH), I(stride), I(rows))
    perblock = 8 # 256 threads, 32 per row
    grid = -(-rows // perblock)
    fn = function(proj, f'gguf{kind}')
    work = lambda: launch(fn, (grid, 1, 1), (256, 1, 1), *base)
    note(f'{fmt} matrix x 1 vector', lambda t: rows * stride / t / 1e9, 'GB/s', timed(work), {'weights_bytes': rows * stride})
    got = (F * UNIQUE)(); down(got, y, C.sizeof(got)); answers[fmt] = list(got)
    fn = function(proj, f'panel{kind}')
    work = lambda: launch(fn, (grid, 1, 1), (256, 1, 1), *base, I(BATCH))
    note(f'{fmt} matrix x 8 vectors', lambda t: BATCH * rows * stride / t / 1e9, 'GB/s eff', timed(work))
    got = (F * UNIQUE)(); down(got, y, C.sizeof(got)); assert list(got) == answers[fmt], 'panel and single row disagree'
    free(y)
if args.dump:
    Path(args.dump).write_text(json.dumps({k: [struct.pack('<f', v).hex() for v in a] for k, a in answers.items()}))
if args.json:
    Path(args.json).write_text(json.dumps(result, indent=1))
