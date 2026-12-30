"""Run cards.py several times and write the middle value and the range of every test.

    python3 bench/repeat.py nvidia --runs 12 --out results/tonight
    python3 bench/repeat.py nvidia --runs 12 --amd-every 4 --arch gfx1011 --out results/tonight

Each run goes through all the tests, so a slow spell touches every test and not
just one. While a run is on, the driver is asked once a second for clocks,
power, temperature and what other programs used of the card. With --amd-every N
an AMD card is measured after every Nth run and its result rows are compared.
"""
import argparse, json, os, platform, re, statistics, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('card', choices=['nvidia', 'amd'])
ap.add_argument('--runs', type=int, default=5)
ap.add_argument('--amd-every', type=int, default=0)
ap.add_argument('--arch', default='gfx1011')
ap.add_argument('--gib', default='4')
ap.add_argument('--out', type=Path, required=True)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

FIELDS = ['pstate', 'clocks.sm', 'clocks.mem', 'power.draw.instant', 'temperature.gpu', 'utilization.gpu',
          'clocks_event_reasons.active', 'pcie.link.gen.current', 'pcie.link.width.current', 'memory.used']
STATIC = ['name', 'driver_version', 'vbios_version', 'power.limit', 'clocks.max.sm', 'clocks.max.mem',
          'pcie.link.gen.max', 'pcie.link.width.max', 'memory.total']

def smi(fields):
    line = subprocess.check_output(['nvidia-smi', '--query-gpu=' + ','.join(fields), '--format=csv,noheader,nounits'], text=True)
    return dict(zip(fields, [v.strip() for v in line.splitlines()[0].split(',')]))

def pmon(count):
    """[(second, pid, busy percent, name)] for every program on the NVIDIA card."""
    text = subprocess.run(['nvidia-smi', 'pmon', '-s', 'u', '-c', str(count)], capture_output=True, text=True).stdout
    rows, second = [], -1
    first = None
    for line in text.splitlines():
        v = line.split()
        if line.startswith('#') or len(v) < 5:
            continue
        first = first or v[1]
        second += v[1] == first
        rows.append((second, int(v[1]) if v[1] != '-' else 0, int(v[3]) if v[3] != '-' else 0, v[-1] if len(v) < 10 else ' '.join(v[9:])))
    return rows

def spread(values):
    return {'middle': round(statistics.median(values), 2), 'lowest': round(min(values), 2), 'highest': round(max(values), 2)}

def quiet(seconds=8):
    """What the card does with this program not running."""
    rows, seen = pmon(seconds), {}
    for s, _, busy, _ in rows:
        seen[s] = seen.get(s, 0) + busy
    names = sorted({(n, p) for _, p, b, n in rows if b})
    return {'time': time.strftime('%H:%M:%S'), 'others_busy_percent': spread(list(seen.values()) or [0]), **smi(FIELDS)}, names

def run(card, tag):
    cmd = [sys.executable, str(HERE / 'cards.py'), card, '--gib', args.gib, '--json', str(args.out / f'{tag}.json'), '--dump', str(args.out / f'{tag}-answers.json')]
    if card == 'amd':
        cmd += ['--arch', args.arch]
    started = time.strftime('%H:%M:%S')
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    samples, others, names, stop = [], [], set(), threading.Event()
    def watch():
        while not stop.is_set():
            try:
                samples.append(smi(FIELDS))
                rows = [r for r in pmon(1) if r[1] != p.pid]
                others.append(sum(r[2] for r in rows)); names.update((r[3], r[1]) for r in rows if r[2])
            except Exception as e:
                print('sample missed:', e, file=sys.stderr)
            stop.wait(0.5)
    w = threading.Thread(target=watch); w.start()
    p.communicate(); stop.set(); w.join()
    if p.returncode:
        sys.exit(f'{tag} ended with {p.returncode}')
    path = args.out / f'{tag}.json'
    r = json.loads(path.read_text())
    r.update(started=started, ended=time.strftime('%H:%M:%S'), load_average=[round(v, 1) for v in os.getloadavg()])
    if card == 'nvidia':
        num = lambda k: [float(s[k]) for s in samples]
        r['during'] = {'others_busy_percent': spread(others), 'core_mhz': spread(num('clocks.sm')), 'memory_mhz': spread(num('clocks.mem')),
                       'watts': spread(num('power.draw.instant')), 'celsius': spread(num('temperature.gpu')),
                       'pstates': sorted({s['pstate'] for s in samples}), 'clock_limits': sorted({s['clocks_event_reasons.active'] for s in samples}),
                       'pcie': sorted({f"gen {s['pcie.link.gen.current']} x{s['pcie.link.width.current']}" for s in samples})}
    path.write_text(json.dumps(r, indent=1) + '\n')
    print(tag, started, {k: v['median'] for k, v in r['tests'].items()}, r.get('during', {}).get('others_busy_percent', ''), sorted(names), flush=True)
    return r

git = lambda *a: subprocess.run(['git', '-C', str(HERE), *a], capture_output=True, text=True).stdout.strip()
summary = {'command': 'python3 bench/repeat.py ' + ' '.join(a for a in sys.argv[1:]), 'commit': git('rev-parse', 'HEAD'),
           'changed_since_commit': bool(git('status', '--porcelain', '--', '.', '../kernels')), 'date': time.strftime('%Y-%m-%d'),
           'kernel': platform.release(), 'gib_of_weights': float(args.gib), 'card': smi(STATIC) if args.card == 'nvidia' else None}
if args.card == 'nvidia':
    summary['before'], names = quiet(); print('before', summary['before'], names, flush=True)
runs, amd = [], []
for i in range(1, args.runs + 1):
    runs.append(run(args.card, f'{args.card}-{i:02}'))
    if args.amd_every and i % args.amd_every == 0:
        amd.append(run('amd', f'amd-{len(amd) + 1:02}'))
if args.card == 'nvidia':
    summary['after'], names = quiet(); print('after', summary['after'], names, flush=True)

def table(rs):
    return {t: {**spread([r['tests'][t]['median'] for r in rs]), 'unit': rs[0]['tests'][t]['unit'],
                'best_single_batch': max(r['tests'][t]['best'] for r in rs)} for t in rs[0]['tests']}
summary['runs'], summary['tests'] = len(runs), table(runs)
if amd:
    summary['amd_card'], summary['amd_runs'], summary['amd_tests'] = amd[0]['card'], len(amd), table(amd)
answers = {f.name: f.read_bytes() for f in sorted(args.out.glob('*-answers.json'))}
rows = {k: len(v) for k, v in json.loads(next(iter(answers.values()))).items()}
summary['answers'] = {'files': len(answers), 'rows_each': rows, 'identical_to_the_last_bit': len(set(answers.values())) == 1}
(args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
for t, v in summary['tests'].items():
    print(f"{t:22s} {v['middle']:9.2f} {v['unit']:9s} {v['lowest']} to {v['highest']}")
print(summary['answers'])
