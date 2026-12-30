//! Admission of immutable local weights. Cache full SHA-256 digests against an open file's revision.
use crate::engine::Result;
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{Read, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

fn revision(file: &File) -> Result<String> {
    let m = file.metadata()?;
    Ok(format!(
        "{}-{}-{}-{}-{}-{}-{}",
        m.dev(),
        m.ino(),
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec()
    ))
}
fn directory() -> PathBuf {
    if let Some(p) = env::var_os("DRACONITIC_CACHE") {
        return p.into();
    }
    let root = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))
        .unwrap_or_else(env::temp_dir);
    root.join("draconitic").join("identities")
}
pub(crate) fn identified_file(path: &Path) -> Result<(File, [u8; 32])> {
    let mut file = File::open(path)?;
    let stamp = revision(&file)?;
    let cache = directory();
    let name = cache.join(&stamp);
    let hash = if let Some(hash) = fs::read(&name).ok().and_then(|v| v.try_into().ok()) {
        hash
    } else {
        let mut h = Sha256::new();
        let mut buf = vec![0; 4 << 20];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        if revision(&file)? != stamp {
            return Err("weights changed during admission".into());
        }
        let hash: [u8; 32] = h.finalize().into();
        // A read-only deployment can still run. Publishing a receipt is a cache optimization.
        if fs::create_dir_all(&cache).is_ok()
            && let Ok(mut tmp) = tempfile::NamedTempFile::new_in(&cache)
            && tmp.write_all(&hash).is_ok()
        {
            let _ = tmp.persist(&name);
        }
        hash
    };
    Ok((file, hash))
}
pub(crate) fn weights(path: &Path) -> Result<(Mmap, [u8; 32])> {
    let (file, hash) = identified_file(path)?;
    // All borrowed tensors live inside the self_cell owning this immutable mapping.
    Ok((unsafe { Mmap::map(&file)? }, hash))
}

pub(crate) fn expert_read_ahead() -> bool {
    env::var_os("DRACONITIC_EXPERT_READAHEAD").as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// Queue an immutable file-backed slab before its first device copy.
pub(crate) fn read_ahead(bytes: &[u8]) -> bool {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let page = *PAGE.get_or_init(|| {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) }
            .try_into()
            .unwrap_or(0)
    });
    if page == 0 || bytes.is_empty() {
        return false;
    }
    let start = bytes.as_ptr() as usize;
    let offset = start % page;
    // Linux can cap a single WILLNEED at the backing device's read-ahead
    // window. A routed weight slab commonly spans several of those windows.
    // Page-align the start once and cover every page before copying the slab.
    let length = offset + bytes.len();
    let step = ((128 << 10) / page).max(1) * page;
    for at in (0..length).step_by(step) {
        // SAFETY: the first page contains bytes[0], and the last address
        // remains in this immutable slice. A rejected hint changes no data.
        let result = unsafe {
            libc::madvise(
                (start - offset + at) as *mut _,
                step.min(length - at),
                libc::MADV_WILLNEED,
            )
        };
        if result != 0 {
            return false;
        }
    }
    true
}
