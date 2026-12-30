use super::Result;
use crate::device::Device;
use cudarc::driver::CudaContext;
use serde::Serialize;
use std::{collections::BTreeMap, fs, process::Command};

#[derive(Debug, Serialize)]
pub struct Gpu {
    pub uuid: String,
    pub ordinal: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub display_active: Option<bool>,
    pub free_bytes: usize,
    pub total_bytes: usize,
    pub usable_bytes: usize,
}

pub(crate) fn name(id: [u8; 16]) -> String {
    let hex = u128::from_be_bytes(id);
    let text = format!("{hex:032x}");
    format!(
        "GPU-{}-{}-{}-{}-{}",
        &text[..8],
        &text[8..12],
        &text[12..16],
        &text[16..20],
        &text[20..]
    )
}

fn displays() -> BTreeMap<String, bool> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=uuid,display_active", "--format=csv,noheader"])
        .env("LC_ALL", "C")
        .output();
    let Some(out) = output.ok().filter(|r| r.status.success()) else {
        return BTreeMap::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let (uuid, flag) = line.split_once(',')?;
            let active = match flag.trim() {
                "Enabled" => true,
                "Disabled" => false,
                _ => return None,
            };
            Some((uuid.trim().to_owned(), active))
        })
        .collect()
}

/// Failure to determine the desktop owner must not consume its reserve.
pub(crate) fn display_reserve(uuid: [u8; 16]) -> bool {
    displays().get(&name(uuid)).copied().unwrap_or(true)
}

pub(crate) fn free_reserve(display: Option<bool>) -> usize {
    if display == Some(false) {
        256 << 20
    } else {
        512 << 20
    }
}

pub(crate) fn usable(free: usize, total: usize, display: Option<bool>) -> usize {
    // The current free reading already excludes the compositor's
    // allocations. Only hold back space for its growth and driver work.
    free.min(total).saturating_sub(free_reserve(display))
}

fn inspect(
    ordinal: usize,
    displays: &BTreeMap<String, bool>,
    pool: &crate::engine::LoadPool<'_>,
) -> Result<Gpu> {
    // Check the same driver images as the runtime. Allocate neither model
    // weights nor KV. Read memory with the device context already present.
    let device = Device::new(ordinal, 0)?;
    let ctx = device.context();
    let compute_capability = ctx.compute_capability()?;
    if compute_capability.0 < 8 {
        return Err("resident PTX requires sm_80 or newer".into());
    }
    let id = device.uuid()?;
    let uuid = name(id);
    let display_active = displays.get(&uuid).copied();
    let (free_bytes, total_bytes) = ctx.mem_get_info()?;
    Ok(Gpu {
        ordinal,
        uuid,
        name: ctx.name()?,
        compute_capability,
        display_active,
        free_bytes,
        total_bytes,
        usable_bytes: pool.device_budget(id, free_bytes, total_bytes, display_active),
    })
}

pub(super) fn probe(pool: &crate::engine::LoadPool<'_>) -> (Vec<Gpu>, Vec<String>) {
    let mut devices = Vec::new();
    let mut unavailable = Vec::new();
    if !Device::available() {
        return (devices, vec!["CUDA unavailable".into()]);
    }
    let displays = displays();
    let count = match CudaContext::device_count() {
        Ok(n) => n as usize,
        Err(e) => return (devices, vec![e.to_string()]),
    };
    for ordinal in 0..count {
        match inspect(ordinal, &displays, pool) {
            Ok(d) if devices.iter().any(|old| old.uuid == d.uuid) => {
                unavailable.push(format!("CUDA {ordinal} aliases {}", d.uuid));
            }
            Ok(d) => devices.push(d),
            Err(e) => unavailable.push(format!("CUDA {ordinal}: {e}")),
        }
    }
    devices.sort_by(|a, b| a.uuid.cmp(&b.uuid));
    (devices, unavailable)
}

pub(super) fn verify(ordinal: usize, expected: &str) -> Result<()> {
    let ctx = CudaContext::new(ordinal)?;
    if name(ctx.uuid()?.bytes.map(|v| v as u8)) != expected {
        return Err(format!("CUDA {ordinal} is no longer {expected}, recompute placement").into());
    }
    Ok(())
}

// A bounded desktop chat can stream immutable weights through a small,
// non-swapping cgroup. Verify the kernel limits before admitting this mode.
// Leave a separate allowance for driver allocations and mapped file pages.
fn scoped_chat_limit(group: &std::path::Path, available: usize) -> Result<usize> {
    let max = fs::read_to_string(group.join("memory.max"))?
        .trim()
        .parse::<usize>()?;
    if fs::read_to_string(group.join("memory.swap.max"))?.trim() != "0" {
        return Err("managed chat requires a no-swap memory scope".into());
    }
    // Host working sets and driver allocations share the cgroup. Leave the
    // desktop margin once, even if the owner chose a smaller scope.
    Ok(host_budget(available).min(max.saturating_sub(512 << 20)))
}

fn host_budget(available: usize) -> usize {
    // Preserve the desktop headroom previously used by the no-swap scope.
    // This is a reserve against live MemAvailable, shared by all families.
    available.saturating_sub(4 << 30)
}

pub fn host_limit() -> Result<usize> {
    let available = fs::read_to_string("/proc/meminfo")?
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|s| s.split_whitespace().next())
        .ok_or("missing MemAvailable")?
        .parse::<usize>()?
        .checked_mul(1024)
        .ok_or("host capacity overflow")?;
    if std::env::var_os("DRACONITIC_SCOPED_CHAT").as_deref() == Some(std::ffi::OsStr::new("1")) {
        let groups = fs::read_to_string("/proc/self/cgroup")?;
        let group = groups
            .lines()
            .find_map(|line| line.strip_prefix("0::/"))
            .ok_or("bounded chat requires a cgroup v2 memory scope")?;
        return scoped_chat_limit(
            &std::path::Path::new("/sys/fs/cgroup").join(group),
            available,
        );
    }
    Ok(host_budget(available))
}

#[test]
fn desktop_reserve_tracks_live_free_including_on_small_cards() {
    let gib = 1usize << 30;
    assert_eq!(
        usable(15 * gib, 16 * gib, Some(true)),
        15 * gib - (512 << 20)
    );
    assert_eq!(usable(3 * gib, 4 * gib, Some(true)), 3 * gib - (512 << 20));
    assert_eq!(usable(17 * gib, 16 * gib, None), 16 * gib - (512 << 20));
    assert_eq!(usable(12 * gib, 16 * gib, None), 12 * gib - (512 << 20));
    assert_eq!(usable(7 * gib, 8 * gib, Some(false)), 7 * gib - (256 << 20));
    assert_eq!(usable(1, 1, None), 0);
    assert_eq!(name([0xab; 16]), "GPU-abababab-abab-abab-abab-abababababab");
}

#[test]
fn bounded_chat_checks_the_kernel_limits_and_reserves_system_and_driver_memory() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let group = dir.path();
    assert!(scoped_chat_limit(group, 9 << 30).is_err());
    fs::write(group.join("memory.max"), "max")?;
    fs::write(group.join("memory.swap.max"), "0")?;
    assert!(scoped_chat_limit(group, 9 << 30).is_err());
    fs::write(group.join("memory.max"), (5usize << 30).to_string())?;
    assert_eq!(scoped_chat_limit(group, 9 << 30)?, 4608 << 20);
    fs::write(group.join("memory.max"), (24usize << 30).to_string())?;
    assert_eq!(scoped_chat_limit(group, 23 << 30)?, 19 << 30);
    fs::write(group.join("memory.max"), (2usize << 30).to_string())?;
    assert_eq!(scoped_chat_limit(group, 9 << 30)?, 1536 << 20);
    assert_eq!(scoped_chat_limit(group, 5 << 30)?, 1 << 30);
    assert_eq!(scoped_chat_limit(group, 3 << 30)?, 0);
    fs::write(group.join("memory.swap.max"), "1")?;
    assert!(scoped_chat_limit(group, 9 << 30).is_err());
    Ok(())
}
