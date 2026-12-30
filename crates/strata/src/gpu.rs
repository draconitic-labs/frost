//! GPU decode through the CUDA driver API (loaded at run time with dlopen, so no CUDA toolkit is
//! needed to build or run). The compressed file prefix is copied to the device unchanged; a job
//! table, one entry per chunk, points into it; the kernel in gpu/decode.ptx (built from
//! gpu/decode_kernel.rs by scripts/build_ptx.sh) writes the decoded tensors into device memory.

use crate::format::{Codec, Strata};
use std::ffi::{c_char, c_int, c_void, CString};
use std::io;

const PTX: &str = include_str!("../gpu/decode.ptx");
pub const MAXL: usize = 12;
/// Shared memory per block of the kernel (must match gpu/decode_kernel.rs).
const SMEM_PER_BLOCK: u32 = 384;
/// Bytes the kernel's bit reader may read past the end of the data.
pub const PAD: usize = 16;

/// Register cap for the decode kernel. Measured on an RTX 5060 Ti (SmolLM-135M, seg 2048):
/// uncapped (174) 24.8 GB/s lossless, 128: 28.6, 96: 29.0, 64: 23.7; at 3 layers 128 is best.
pub const DEFAULT_MAXREG: u32 = 128;

/// Must match `Job` in gpu/decode_kernel.rs.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuJob {
    pub out_off: u64,
    pub lay_off: [u64; MAXL],
    pub lay_len: [u32; MAXL],
    pub n: u32,
    pub k: u32,
    pub nl: u32,
    pub block: u32,
    pub mbits: u32,
    pub width: u32,
    pub bounds: [u8; MAXL],
    pub raw: u32,
    pub seg: u32,
}

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

type R = c_int;
#[allow(non_snake_case)]
struct Api {
    cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(c_int) -> R,
    cuModuleUnload: unsafe extern "C" fn(*mut c_void) -> R,
    cuInit: unsafe extern "C" fn(u32) -> R,
    cuDeviceGet: unsafe extern "C" fn(*mut c_int, c_int) -> R,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> R,
    cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> R,
    cuCtxSetCurrent: unsafe extern "C" fn(*mut c_void) -> R,
    cuCtxSynchronize: unsafe extern "C" fn() -> R,
    cuModuleLoadDataEx: unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32, *mut c_int, *mut *mut c_void) -> R,
    cuModuleGetFunction: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> R,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut u64, usize) -> R,
    cuMemFree_v2: unsafe extern "C" fn(u64) -> R,
    cuMemAllocHost_v2: unsafe extern "C" fn(*mut *mut c_void, usize) -> R,
    cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> R,
    cuMemcpyHtoD_v2: unsafe extern "C" fn(u64, *const c_void, usize) -> R,
    cuMemcpyHtoDAsync_v2: unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> R,
    cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, u64, usize) -> R,
    cuLaunchKernel: unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> R,
    cuGetErrorString: unsafe extern "C" fn(R, *mut *const c_char) -> R,
    cuStreamCreate: unsafe extern "C" fn(*mut *mut c_void, u32) -> R,
    cuStreamSynchronize: unsafe extern "C" fn(*mut c_void) -> R,
    cuStreamDestroy_v2: unsafe extern "C" fn(*mut c_void) -> R,
    cuEventCreate: unsafe extern "C" fn(*mut *mut c_void, u32) -> R,
    cuEventDestroy_v2: unsafe extern "C" fn(*mut c_void) -> R,
    cuEventRecord: unsafe extern "C" fn(*mut c_void, *mut c_void) -> R,
    cuStreamWaitEvent: unsafe extern "C" fn(*mut c_void, *mut c_void, u32) -> R,
}

pub struct Gpu {
    api: Api,
    handle: *mut c_void,
    retained: Option<c_int>,
    module: *mut c_void,
    func: *mut c_void,
    pub name: String,
}

fn err(m: String) -> io::Error {
    io::Error::other(m)
}

impl Gpu {
    fn check(&self, r: R, what: &str) -> io::Result<()> {
        if r == 0 {
            return Ok(());
        }
        let mut s: *const c_char = std::ptr::null();
        unsafe { (self.api.cuGetErrorString)(r, &mut s) };
        let msg = if s.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(s) }.to_string_lossy().into_owned() };
        Err(err(format!("{what}: CUDA error {r} {msg}")))
    }

    /// Open device `ordinal` and load the decode kernel with at most `maxreg` registers per
    /// thread (0: `DEFAULT_MAXREG`). Fewer registers mean more resident warps, which matters
    /// more here than the few spills.
    pub fn open(ordinal: i32, maxreg: u32) -> io::Result<Gpu> {
        unsafe {
            let h = dlopen(c"libcuda.so.1".as_ptr(), 2);
            if h.is_null() {
                return Err(err("libcuda.so.1 not found".into()));
            }
            macro_rules! sym {
                ($n:ident) => {{
                    let p = dlsym(h, concat!(stringify!($n), "\0").as_ptr() as *const c_char);
                    if p.is_null() {
                        dlclose(h);
                        return Err(err(format!("missing {}", stringify!($n))));
                    }
                    std::mem::transmute::<*mut c_void, _>(p)
                }};
            }
            let api = Api {
                cuDevicePrimaryCtxRelease_v2: sym!(cuDevicePrimaryCtxRelease_v2),
                cuModuleUnload: sym!(cuModuleUnload),
                cuInit: sym!(cuInit),
                cuDeviceGet: sym!(cuDeviceGet),
                cuDeviceGetName: sym!(cuDeviceGetName),
                cuDevicePrimaryCtxRetain: sym!(cuDevicePrimaryCtxRetain),
                cuCtxSetCurrent: sym!(cuCtxSetCurrent),
                cuCtxSynchronize: sym!(cuCtxSynchronize),
                cuModuleLoadDataEx: sym!(cuModuleLoadDataEx),
                cuModuleGetFunction: sym!(cuModuleGetFunction),
                cuMemAlloc_v2: sym!(cuMemAlloc_v2),
                cuMemFree_v2: sym!(cuMemFree_v2),
                cuMemAllocHost_v2: sym!(cuMemAllocHost_v2),
                cuMemFreeHost: sym!(cuMemFreeHost),
                cuMemcpyHtoD_v2: sym!(cuMemcpyHtoD_v2),
                cuMemcpyHtoDAsync_v2: sym!(cuMemcpyHtoDAsync_v2),
                cuStreamCreate: sym!(cuStreamCreate),
                cuStreamSynchronize: sym!(cuStreamSynchronize),
                cuStreamDestroy_v2: sym!(cuStreamDestroy_v2),
                cuEventCreate: sym!(cuEventCreate),
                cuEventDestroy_v2: sym!(cuEventDestroy_v2),
                cuEventRecord: sym!(cuEventRecord),
                cuStreamWaitEvent: sym!(cuStreamWaitEvent),
                cuMemcpyDtoH_v2: sym!(cuMemcpyDtoH_v2),
                cuLaunchKernel: sym!(cuLaunchKernel),
                cuGetErrorString: sym!(cuGetErrorString),
            };
            let mut g = Gpu { api, handle:h, retained:None, module:std::ptr::null_mut(), func: std::ptr::null_mut(), name: String::new() };
            g.check((g.api.cuInit)(0), "cuInit")?;
            let mut dev = 0;
            g.check((g.api.cuDeviceGet)(&mut dev, ordinal), "cuDeviceGet")?;
            let mut name = [0 as c_char; 128];
            g.check((g.api.cuDeviceGetName)(name.as_mut_ptr(), 128, dev), "cuDeviceGetName")?;
            g.name = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut ctx = std::ptr::null_mut();
            g.check((g.api.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            g.retained=Some(dev);
            g.check((g.api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let ptx = CString::new(PTX).unwrap();
            let mut module = std::ptr::null_mut();
            let mut opt = [0 as c_int]; // CU_JIT_MAX_REGISTERS
            let maxreg = if maxreg == 0 { DEFAULT_MAXREG } else { maxreg };
            let mut val = [maxreg as usize as *mut c_void];
            g.check((g.api.cuModuleLoadDataEx)(&mut module, ptx.as_ptr() as *const c_void, 1, opt.as_mut_ptr(), val.as_mut_ptr()), "cuModuleLoadDataEx")?;
            g.module=module;
            let mut func = std::ptr::null_mut();
            g.check((g.api.cuModuleGetFunction)(&mut func, module, c"strata_decode".as_ptr()), "cuModuleGetFunction")?;
            g.func = func;
            Ok(g)
        }
    }

    pub fn alloc(&self, n: usize) -> io::Result<u64> {
        let mut p = 0u64;
        self.check(unsafe { (self.api.cuMemAlloc_v2)(&mut p, n.max(1)) }, "cuMemAlloc")?;
        Ok(p)
    }
    pub fn free(&self, p: u64) {
        unsafe { (self.api.cuMemFree_v2)(p) };
    }
    /// Page-locked host memory (DMA-able); freed with `free_host`.
    pub fn alloc_host(&self, n: usize) -> io::Result<&'static mut [u8]> {
        let mut p = std::ptr::null_mut();
        self.check(unsafe { (self.api.cuMemAllocHost_v2)(&mut p, n.max(1)) }, "cuMemAllocHost")?;
        Ok(unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) })
    }
    pub fn free_host(&self, b: &mut [u8]) {
        unsafe { (self.api.cuMemFreeHost)(b.as_mut_ptr() as *mut c_void) };
    }
    pub fn upload(&self, dst: u64, src: &[u8]) -> io::Result<()> {
        self.check(unsafe { (self.api.cuMemcpyHtoD_v2)(dst, src.as_ptr() as *const c_void, src.len()) }, "cuMemcpyHtoD")
    }
    /// Read `pinned.len()` bytes of `path` from `off` into `pinned` (page-locked, from
    /// `alloc_host`) with `threads` parallel readers, and copy them to device address `dst`
    /// while the rest is still being read: each piece is queued for upload as soon as it is in
    /// memory. Returns when everything is read; the copies may still be in flight (work queued
    /// after this on the default stream, such as `decode`, runs after them).
    pub fn read_to_device(&self, path: &std::path::Path, off: u64, pinned: &mut [u8], dst: u64, threads: usize) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        let f = std::fs::File::open(path)?;
        let npieces = pinned.len().div_ceil(PIECE);
        let threads = threads.clamp(1, npieces.max(1));
        let (tx, rx) = std::sync::mpsc::channel::<io::Result<(usize, usize, usize)>>();
        // piece i goes to reader i % threads; a reader reports (index, address, length) of each
        // piece it has filled and does not touch it again
        let mut lanes: Vec<Vec<(usize, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
        for (i, c) in pinned.chunks_mut(PIECE).enumerate() {
            lanes[i % threads].push((i, c));
        }
        std::thread::scope(|sc| -> io::Result<()> {
            for lane in lanes {
                let (tx, f) = (tx.clone(), &f);
                sc.spawn(move || {
                    for (i, c) in lane {
                        let r = f.read_exact_at(c, off + (i * PIECE) as u64).map(|_| (i, c.as_ptr() as usize, c.len()));
                        let stop = r.is_err();
                        tx.send(r).ok();
                        if stop {
                            return;
                        }
                    }
                });
            }
            drop(tx);
            for r in rx {
                let (i, ptr, len) = r?;
                self.check(
                    unsafe { (self.api.cuMemcpyHtoDAsync_v2)(dst + (i * PIECE) as u64, ptr as *const c_void, len, std::ptr::null_mut()) },
                    "cuMemcpyHtoDAsync",
                )?;
            }
            Ok(())
        })
    }
    pub fn download(&self, dst: &mut [u8], src: u64) -> io::Result<()> {
        self.check(unsafe { (self.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, src, dst.len()) }, "cuMemcpyDtoH")
    }
    pub fn sync(&self) -> io::Result<()> {
        self.check(unsafe { (self.api.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }

    /// Run the decode kernel: one block of `threads` per job (a thread per segment). `prof`: 0,
    /// or a device buffer of 4 zeroed u64 that receives SM cycles per phase (setup, symbols,
    /// planes, output) summed over threads.
    pub fn decode(&self, blob: u64, jobs: u64, njobs: u32, out: u64, threads: u32, prof: u64) -> io::Result<()> {
        self.launch(blob, jobs, njobs, out, threads, prof, std::ptr::null_mut())?;
        self.sync()
    }

    /// Queue the decode kernel on `stream` (see `decode`).
    #[allow(clippy::too_many_arguments)]
    fn launch(&self, blob: u64, jobs: u64, njobs: u32, out: u64, threads: u32, prof: u64, stream: *mut c_void) -> io::Result<()> {
        let (mut a, mut b, mut c, mut d, mut e) = (blob, jobs, njobs, out, prof);
        let mut params = [
            &mut a as *mut u64 as *mut c_void,
            &mut b as *mut u64 as *mut c_void,
            &mut c as *mut u32 as *mut c_void,
            &mut d as *mut u64 as *mut c_void,
            &mut e as *mut u64 as *mut c_void,
        ];
        self.check(
            unsafe { (self.api.cuLaunchKernel)(self.func, njobs, 1, 1, threads, 1, 1, SMEM_PER_BLOCK, stream, params.as_mut_ptr(), std::ptr::null_mut()) },
            "cuLaunchKernel",
        )
    }
    fn stream(&self) -> io::Result<*mut c_void> {
        let mut st = std::ptr::null_mut();
        self.check(unsafe { (self.api.cuStreamCreate)(&mut st, 1) }, "cuStreamCreate")?; // non-blocking
        Ok(st)
    }
}

/// Device-side layout of a decode: where each tensor lands in the output buffer.
pub struct Plan {
    pub jobs: Vec<GpuJob>,
    /// (byte offset in the output buffer, byte length) per entry of `Strata::entries`.
    pub outputs: Vec<(u64, u64)>,
    pub out_bytes: u64,
    /// Byte range of the file that must be on the device: [data_start, data_start + blob_len).
    pub blob_len: u64,
    /// Threads per block: the largest number of segments in a chunk, in whole warps.
    pub threads: u32,
}

/// Bytes of the data region needed to read `k` layers (None: all).
pub fn blob_len(s: &Strata, k: Option<usize>) -> u64 {
    s.layers.iter().take(k.unwrap_or(s.layers.len()))
        .map(|&(off, len)| off.saturating_add(len)).max().unwrap_or(0)
}

/// Build the job table for reading `k` layers (None: all) from the index in `s` and the chunk
/// tables in `blob` (the data region, from `data_start`, at least `blob_len` bytes).
pub fn plan(s: &Strata, blob: &[u8], k: Option<usize>) -> io::Result<Plan> {
    let kk = k.unwrap_or(s.layers.len()).min(s.layers.len()).max(1);
    let blob_len = blob_len(s, k);
    if (blob.len() as u64) < blob_len {
        return Err(err("gpu: blob shorter than the layers requested".into()));
    }
    let outputs = output_layout(s);
    let mut jobs = Vec::new();
    let mut threads = 32u32;
    for (e, o) in s.entries.iter().zip(&outputs) {
        entry_jobs(s, e, kk, o.0, &|at, n| &blob[at as usize..at as usize + n], &mut jobs, &mut threads)?;
    }
    let out_bytes = outputs.last().map_or(0, |o| (o.0 + o.1).div_ceil(256) * 256);
    Ok(Plan { jobs, outputs, out_bytes, blob_len, threads })
}

/// (offset, length) of each entry in the decoded device buffer: in file order, 256-aligned.
fn output_layout(s: &Strata) -> Vec<(u64, u64)> {
    let mut off = 0u64;
    s.entries
        .iter()
        .map(|e| {
            let o = (off, e.nbytes());
            off = (off + o.1).div_ceil(256) * 256;
            o
        })
        .collect()
}

/// Decode jobs of entry `e` (output at `out_off`), reading `kk` layers. `table(at, n)` gives `n`
/// bytes of the data region at offset `at` (the entry's per-layer chunk tables); `threads` is
/// raised to the block size the entry needs.
pub fn entry_jobs<'a>(s: &Strata, e: &crate::format::Entry, kk: usize, out_off: u64, table: &dyn Fn(u64, usize) -> &'a [u8], jobs: &mut Vec<GpuJob>, threads: &mut u32) -> io::Result<()> {
    if e.codec == Codec::Raw {
        let (so, sl) = e.segments[0];
        let mut j: GpuJob = unsafe { std::mem::zeroed() };
        j.out_off = out_off;
        j.lay_off[0] = s.layers[0].0 + so;
        j.lay_len[0] = sl as u32;
        j.raw = 1;
        jobs.push(j);
        return Ok(());
    }
    let fmt = crate::ebp::FloatFmt::of(e.dtype).ok_or_else(|| err("gpu: not a float tensor".into()))?;
    let plan = s.tensor_plan(e);
    let nl = plan.layers();
    if nl > MAXL {
        return Err(err("gpu: too many layers".into()));
    }
    let kk = kk.min(nl);
    let n = e.numel() as usize;
    let nchunks = n.div_ceil(plan.chunk);
    *threads = (*threads).max((plan.chunk.min(n).div_ceil(plan.seg) as u32).div_ceil(32) * 32);
    let wb = (fmt.width / 8) as u64;
    let mut pos: Vec<u64> = vec![nchunks as u64 * 4; kk];
    let tables: Vec<(u64, &[u8])> = (0..kk)
        .map(|l| {
            let base = s.layers[l].0 + e.segments[l].0; // offset within the data region
            (base, table(base, nchunks * 4))
        })
        .collect();
    for c in 0..nchunks {
        let mut j: GpuJob = unsafe { std::mem::zeroed() };
        for l in 0..kk {
            let len = u32::from_le_bytes(tables[l].1[c * 4..c * 4 + 4].try_into().unwrap());
            j.lay_off[l] = tables[l].0 + pos[l];
            j.lay_len[l] = len;
            pos[l] += len as u64;
        }
        let lo = c * plan.chunk;
        j.out_off = out_off + lo as u64 * wb;
        j.n = ((lo + plan.chunk).min(n) - lo) as u32;
        j.k = kk as u32;
        j.nl = nl as u32;
        j.block = plan.block as u32;
        j.seg = plan.seg as u32;
        j.mbits = fmt.mbits;
        j.width = fmt.width;
        for (b, &x) in j.bounds.iter_mut().zip(&plan.bounds) {
            *b = x as u8;
        }
        jobs.push(j);
    }
    Ok(())
}

pub fn jobs_bytes(jobs: &[GpuJob]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(jobs.as_ptr() as *const u8, std::mem::size_of_val(jobs)) }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            if !self.module.is_null() { (self.api.cuModuleUnload)(self.module); }
            if let Some(dev)=self.retained { (self.api.cuDevicePrimaryCtxRelease_v2)(dev); }
            dlclose(self.handle);
        }
    }
}

/// Compressed bytes per batch of tensors that `Loader` reads, then decodes as one launch.
pub const BATCH: usize = 16 << 20;
/// Largest single read and upload.
const PIECE: usize = 8 << 20;
/// Compute streams `Loader` rotates batches over. One chunk is one block decoding for about a
/// millisecond, so a batch alone cannot fill the device; concurrent kernels of several batches can.
const EXEC_STREAMS: usize = 8;

/// A strata file decoded into device memory.
pub struct Loaded {
    /// Device buffer holding every tensor (free with `Gpu::free`).
    pub out: u64,
    /// (byte offset in `out`, byte length) per entry of the file's index.
    pub outputs: Vec<(u64, u64)>,
    pub out_bytes: u64,
    /// Bytes read from the file's data region.
    pub read_bytes: u64,
}

/// Loads strata files onto the device with reading, upload and decode overlapped. The file is
/// layer-major, but it is read column-wise: tensors are cut into batches of about `batch`
/// compressed bytes, a batch's byte ranges in every needed layer section are read (by `threads`
/// parallel readers) and copied up, and the batch is decoded while later batches are still being
/// read and copied. Page-locked and device staging buffers are kept between loads.
pub struct Loader<'g> {
    g: &'g Gpu,
    pub threads: usize,
    pub batch: usize,
    pinned: Option<&'static mut [u8]>,
    pjobs: Option<&'static mut [u8]>,
    dblob: (u64, usize),
    djobs: (u64, usize),
    copy: *mut c_void,
    exec: Vec<*mut c_void>,
}

impl<'g> Loader<'g> {
    pub fn new(g: &'g Gpu, threads: usize) -> io::Result<Loader<'g>> {
        let mut loader = Loader { g, threads, batch: BATCH, pinned: None, pjobs: None,
            dblob: (0, 0), djobs: (0, 0), copy: g.stream()?, exec: Vec::with_capacity(EXEC_STREAMS) };
        for _ in 0..EXEC_STREAMS {
            loader.exec.push(g.stream()?);
        }
        Ok(loader)
    }

    fn grow_host(g: &Gpu, b: &mut Option<&'static mut [u8]>, n: usize) -> io::Result<usize> {
        if b.as_ref().is_none_or(|x| x.len() < n) {
            if let Some(x) = b.take() {
                g.free_host(x);
            }
            *b = Some(g.alloc_host(n)?);
        }
        Ok(b.as_mut().unwrap().as_mut_ptr() as usize)
    }
    fn grow_dev(g: &Gpu, b: &mut (u64, usize), n: usize) -> io::Result<u64> {
        if b.1 < n {
            let (old, _) = std::mem::take(b);
            if old != 0 {
                g.free(old);
            }
            *b = (g.alloc(n)?, n);
        }
        Ok(b.0)
    }

    /// Decode `k` layers (None: all) of the strata file at `path` into a new device buffer.
    pub fn load(&mut self, path: &std::path::Path, k: Option<usize>) -> io::Result<Loaded> {
        use std::os::unix::fs::FileExt;
        let g = self.g;
        let s = Strata::open_prefix(path, Some(0))?;
        let kk = k.unwrap_or(s.layers.len()).min(s.layers.len()).max(1);
        let blen = blob_len(&s, k) as usize;
        let outputs = output_layout(&s);
        let out_bytes = outputs.last().map_or(0, |o| (o.0 + o.1).div_ceil(256) * 256);
        let njobs = |e: &crate::format::Entry| if e.codec == Codec::Raw { 1 } else { (e.numel() as usize).div_ceil(s.tensor_plan(e).chunk) };

        // batches of consecutive entries (entries, first job) and the pieces to read: (batch,
        // offset in the data region, length). Each entry's segment in a layer section is a
        // separate byte range, so pieces never overlap.
        let mut batches: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        let mut pieces: Vec<(usize, u64, usize)> = Vec::new();
        let (mut e0, mut bytes, mut job) = (0, 0, 0);
        for (i, e) in s.entries.iter().enumerate() {
            bytes += e.segments.iter().take(kk).map(|x| x.1 as usize).sum::<usize>();
            if bytes >= self.batch || i + 1 == s.entries.len() {
                let b = batches.len();
                for l in 0..kk {
                    let mut run: Option<(u64, u64)> = None; // adjacent segments, merged
                    for e in &s.entries[e0..=i] {
                        // raw tensors and tensors with fewer layers have empty segments
                        let Some(&(so, sl)) = e.segments.get(l).filter(|x| x.1 > 0) else { continue };
                        let at = s.layers[l].0 + so;
                        run = match run {
                            Some((a, end)) if end == at => Some((a, at + sl)),
                            r => {
                                if let Some((a, end)) = r {
                                    split_pieces(&mut pieces, b, a, end);
                                }
                                Some((at, at + sl))
                            }
                        };
                    }
                    if let Some((a, end)) = run {
                        split_pieces(&mut pieces, b, a, end);
                    }
                }
                batches.push((e0..i + 1, job));
                job += s.entries[e0..=i].iter().map(njobs).sum::<usize>();
                (e0, bytes) = (i + 1, 0);
            }
        }
        let mut left = vec![0usize; batches.len()];
        for p in &pieces {
            left[p.0] += 1;
        }

        // Readers write directly into a shared pinned region. Reject overlapping ranges
        // before creating the disjoint mutable slices used by the copy workers.
        let mut ranges: Vec<_> = pieces.iter().map(|&(_, at, n)| (at, n as u64)).collect();
        ranges.sort_unstable();
        let mut end = 0;
        for (at, n) in ranges {
            if at < end {
                return Err(err("overlapping pipelined read ranges".into()));
            }
            end = at.checked_add(n).ok_or_else(|| err("read extent overflow".into()))?;
        }
        let read_bytes = pieces.iter().map(|p| p.2 as u64).sum();
        let jb = std::mem::size_of::<GpuJob>();
        let base = Self::grow_host(g, &mut self.pinned, blen + PAD)?;
        let pjobs = Self::grow_host(g, &mut self.pjobs, job * jb)?;
        let dblob = Self::grow_dev(g, &mut self.dblob, blen + PAD)?;
        let djobs = Self::grow_dev(g, &mut self.djobs, job * jb)?;
        let f = std::fs::File::open(path)?;
        let out = g.alloc(out_bytes as usize)?;
        let (copy, exec, threads) = (self.copy, &self.exec, self.threads.max(1));
        let mut events = Vec::with_capacity(batches.len());
        let (tx, rx) = std::sync::mpsc::channel::<io::Result<usize>>();
        let r = std::thread::scope(|sc| -> io::Result<()> {
            for t in 0..threads {
                let (tx, f, pieces) = (tx.clone(), &f, &pieces);
                sc.spawn(move || {
                    for i in (t..pieces.len()).step_by(threads) {
                        let (_, at, n) = pieces[i];
                        // SAFETY: pieces are disjoint ranges of the page-locked buffer, and each
                        // is written by one reader only, before it is reported
                        let buf = unsafe { std::slice::from_raw_parts_mut((base + at as usize) as *mut u8, n) };
                        let r = f.read_exact_at(buf, s.data_start + at).map(|_| i);
                        let stop = r.is_err();
                        tx.send(r).ok();
                        if stop {
                            return;
                        }
                    }
                });
            }
            drop(tx);
            for r in rx {
                let (b, at, n) = pieces[r?];
                g.check(unsafe { (g.api.cuMemcpyHtoDAsync_v2)(dblob + at, (base + at as usize) as *const c_void, n, copy) }, "cuMemcpyHtoDAsync")?;
                left[b] -= 1;
                if left[b] > 0 {
                    continue;
                }
                // the batch is in host memory and queued for upload: build its jobs, queue
                // them, then its decode behind an event on the copy stream
                let (ents, j0) = batches[b].clone();
                let mut jobs = Vec::new();
                let mut th = 32;
                // SAFETY: the tables read lie in this batch's pieces, all filled and no longer written
                let table = |at: u64, n: usize| unsafe { std::slice::from_raw_parts((base + at as usize) as *const u8, n) };
                for i in ents {
                    entry_jobs(&s, &s.entries[i], kk, outputs[i].0, &table, &mut jobs, &mut th)?;
                }
                let bytes = jobs_bytes(&jobs);
                // SAFETY: each batch owns its own range of the page-locked job buffer
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (pjobs + j0 * jb) as *mut u8, bytes.len()) };
                let dj = djobs + (j0 * jb) as u64;
                g.check(unsafe { (g.api.cuMemcpyHtoDAsync_v2)(dj, (pjobs + j0 * jb) as *const c_void, bytes.len(), copy) }, "cuMemcpyHtoDAsync")?;
                let mut ev = std::ptr::null_mut();
                g.check(unsafe { (g.api.cuEventCreate)(&mut ev, 2) }, "cuEventCreate")?; // no timing
                events.push(ev);
                g.check(unsafe { (g.api.cuEventRecord)(ev, copy) }, "cuEventRecord")?;
                let st = exec[b % exec.len()];
                g.check(unsafe { (g.api.cuStreamWaitEvent)(st, ev, 0) }, "cuStreamWaitEvent")?;
                g.launch(dblob, dj, jobs.len() as u32, out, th, 0, st)?;
            }
            Ok(())
        });
        // An interrupted read can leave DMA queued before its batch has an execution event.
        // Drain all streams before any pinned buffer or output allocation is reclaimed.
        let mut synced = Ok(());
        for &st in exec.iter().chain(std::iter::once(&copy)) {
            let status = g.check(unsafe { (g.api.cuStreamSynchronize)(st) }, "cuStreamSynchronize");
            synced = synced.and(status);
        }
        for ev in events {
            unsafe { (g.api.cuEventDestroy_v2)(ev) };
        }
        if let Err(e) = r.and(synced) {
            g.free(out);
            return Err(e);
        }
        Ok(Loaded { out, outputs, out_bytes, read_bytes })
    }
}

impl Drop for Loader<'_> {
    fn drop(&mut self) {
        let g = self.g;
        for b in [self.pinned.take(), self.pjobs.take()].into_iter().flatten() {
            g.free_host(b);
        }
        for d in [self.dblob.0, self.djobs.0] {
            if d != 0 {
                g.free(d);
            }
        }
        for &st in self.exec.iter().chain([&self.copy]) {
            unsafe { (g.api.cuStreamDestroy_v2)(st) };
        }
    }
}

/// Append [a, end) of batch `b` as pieces of at most `PIECE` bytes.
fn split_pieces(pieces: &mut Vec<(usize, u64, usize)>, b: usize, a: u64, end: u64) {
    let mut at = a;
    while at < end {
        let n = ((end - at) as usize).min(PIECE);
        pieces.push((b, at, n));
        at += n as u64;
    }
}
