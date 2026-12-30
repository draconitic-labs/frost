//! Thin Linux system interface: read-only memory maps, page-cache advice and timing.
//!
//! The crate has no dependencies, so the few libc calls it needs are declared here.

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

#[allow(non_camel_case_types)]
type c_int = i32;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> c_int;
    fn madvise(addr: *mut u8, len: usize, advice: c_int) -> c_int;
    fn posix_fadvise(fd: c_int, off: i64, len: i64, advice: c_int) -> c_int;
}

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;
const MAP_POPULATE: c_int = 0x8000;
const MAP_FAILED: *mut u8 = !0usize as *mut u8;

pub const MADV_SEQUENTIAL: c_int = 2;
pub const MADV_WILLNEED: c_int = 3;
pub const MADV_HUGEPAGE: c_int = 14;
const POSIX_FADV_DONTNEED: c_int = 4;

/// A read-only private mapping of a whole file.
pub struct Mmap {
    ptr: *mut u8,
    len: usize,
}

// The mapping is read-only, so sharing it between threads is sound.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> io::Result<Mmap> {
        Self::open_with(path, false)
    }

    /// Map `path`; with `populate` the kernel reads the whole file before returning.
    pub fn open_with(path: &Path, populate: bool) -> io::Result<Mmap> {
        let f = File::open(path)?;
        Self::map_file(&f, populate)
    }

    pub fn map_file(f: &File, populate: bool) -> io::Result<Mmap> {
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Mmap { ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(), len: 0 });
        }
        let flags = MAP_PRIVATE | if populate { MAP_POPULATE } else { 0 };
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, flags, f.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Mmap { ptr, len })
    }

    pub fn advise(&self, advice: c_int) {
        if self.len > 0 {
            unsafe { madvise(self.ptr, self.len, advice) };
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl std::ops::Deref for Mmap {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe { munmap(self.ptr, self.len) };
        }
    }
}

/// Ask the kernel to drop this file's clean pages from the page cache, so the next read
/// comes from the device. Needs no privileges. Dirty pages are written first by `sync_all`.
pub fn drop_file_cache(path: &Path) -> io::Result<()> {
    let f = File::open(path)?;
    let _ = f.sync_all();
    let r = unsafe { posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
    if r != 0 {
        return Err(io::Error::from_raw_os_error(r));
    }
    Ok(())
}

/// Fraction of the file's pages that are resident in the page cache (via `mincore`).
pub fn resident_fraction(path: &Path) -> io::Result<f64> {
    extern "C" {
        fn mincore(addr: *mut u8, len: usize, vec: *mut u8) -> c_int;
    }
    let m = Mmap::open(path)?;
    if m.len == 0 {
        return Ok(1.0);
    }
    let page = 4096usize;
    let pages = m.len.div_ceil(page);
    let mut v = vec![0u8; pages];
    let r = unsafe { mincore(m.ptr, m.len, v.as_mut_ptr()) };
    if r != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(v.iter().filter(|&&b| b & 1 != 0).count() as f64 / pages as f64)
}

/// Monotonic seconds.
pub fn now() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Number of worker threads to use for parallel encode/decode.
pub fn threads() -> usize {
    if let Ok(v) = std::env::var("STRATA_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.max(1);
        }
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Run `f(i)` for i in 0..n on up to `threads()` scoped threads, dynamically load-balanced.
pub fn par_for(n: usize, f: impl Fn(usize) + Sync) {
    let t = threads().min(n.max(1));
    if t <= 1 {
        (0..n).for_each(f);
        return;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..t {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                f(i);
            });
        }
    });
}
