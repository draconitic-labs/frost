//! Keep the original weight budget's placement decisions independent of the
//! space temporarily borrowed for request state. Legacy execution keeps
//! metadata-only entries. Native routing fixes its executor independently
//! of residency, so it can drop an evicted entry immediately.
use super::{DeviceStats, Key, error};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    io,
};

struct Entry<T> {
    data: Option<T>,
    last: u64,
    deadline: u64,
    reuse: u8,
    expensive: bool,
    expert: bool,
}

impl<T> Entry<T> {
    fn order(&self) -> (u64, u64) {
        // The common matrices are visited in the same order each pass.
        // When even they do not fit, the last used is due furthest ahead.
        let tie = if self.deadline == u64::MAX {
            !self.last
        } else {
            self.last
        };
        (self.deadline, tie)
    }
}

pub(super) struct Cache<T> {
    pub(super) pinned_experts: bool,
    entries: HashMap<Key, Entry<T>>,
    experts: BTreeSet<(u64, Key)>,
    resident: BTreeSet<((u64, u64), Key)>,
    age: u64,
    transfer_ns: u64,
    logical: usize,
    shared: usize,
    limit: usize,
}

impl<T> Cache<T> {
    pub(super) fn new() -> Self {
        Self {
            pinned_experts: false,
            entries: HashMap::new(),
            experts: BTreeSet::new(),
            resident: BTreeSet::new(),
            age: 0,
            transfer_ns: 0,
            logical: 0,
            shared: 0,
            limit: usize::MAX,
        }
    }

    pub(super) fn get(&self, key: Key) -> Option<&T> {
        self.entries.get(&key)?.data.as_ref()
    }

    pub(super) fn fits(&self, bytes: usize) -> bool {
        bytes <= self.limit
    }

    pub(super) fn limit(&self) -> usize {
        self.limit
    }

    // Host-visible cost of fetching a missing slab, including page faults
    // and any wait in the copy. Never synchronize just to collect timing.
    pub(super) fn note_transfer(&mut self, key: Key, cost: std::time::Duration) {
        if !self.pinned_experts {
            return;
        }
        let ns = cost.as_nanos().min(u64::MAX as u128) as u64;
        let avg = self.transfer_ns;
        self.entries.get_mut(&key).unwrap().expensive = avg > 0 && ns > avg.saturating_mul(2);
        self.transfer_ns = if avg == 0 {
            ns
        } else {
            avg - avg / 16 + ns / 16
        };
    }

    pub(super) fn touch(&mut self, key: Key, now: u64) {
        let e = self.entries.get_mut(&key).unwrap();
        if e.last != now {
            if e.expert && !self.pinned_experts {
                self.experts.remove(&(e.last, key));
                self.experts.insert((now, key));
            }
            self.resident.remove(&(e.order(), key));
            e.last = now;
            if self.pinned_experts && e.expert {
                // Keep the existing three-scan grace on the first reuse.
                // Reward repeated, expensive reloads only while the slab is
                // still hot. A full scan without reuse decays the bonus.
                e.reuse = if self.age >= e.deadline {
                    1
                } else {
                    (e.reuse + 1).min(3)
                };
                let grace = 2 + u64::from(e.reuse) + u64::from(e.expensive && e.reuse > 1);
                e.deadline = self.age.saturating_add(grace);
            }
            self.resident.insert((e.order(), key));
        }
    }

    pub(super) fn admit(&mut self, key: Key, data: T, expert: bool, stats: &mut DeviceStats) {
        if let Some(e) = self.entries.get_mut(&key) {
            debug_assert!(e.data.is_none() && e.expert == expert);
            e.data = Some(data);
            self.resident.insert((e.order(), key));
            self.touch(key, stats.launches);
        } else {
            let last = stats.launches;
            self.logical += key.1;
            if !expert {
                self.shared += key.1;
            } else if !self.pinned_experts {
                self.experts.insert((last, key));
            }
            // Static re-reference interval prediction. Give a new slab
            // one aging step, a reused slab three. Legacy is plain LRU.
            let deadline = match (self.pinned_experts, expert) {
                (false, _) => 0,
                (true, false) => u64::MAX,
                (true, true) => self.age.saturating_add(1),
            };
            let entry = Entry {
                data: Some(data),
                last,
                deadline,
                reuse: 0,
                expensive: false,
                expert,
            };
            self.resident.insert((entry.order(), key));
            self.entries.insert(key, entry);
        }
        if expert {
            stats.expert_weight_bytes += key.1;
            stats.expert_upload_bytes += key.1 as u64;
            stats.expert_uploads += 1;
        }
        stats.weight_bytes += key.1;
        stats.weight_upload_bytes += key.1 as u64;
        stats.peak_weight_bytes = stats.peak_weight_bytes.max(stats.weight_bytes);
    }

    fn unload(&mut self, key: Key, stats: &mut DeviceStats) {
        let e = self.entries.get_mut(&key).unwrap();
        if e.data.take().is_some() {
            self.resident.remove(&(e.order(), key));
            if e.expert {
                stats.expert_weight_bytes -= key.1;
                // Advance just enough for this unprotected victim to expire.
                self.age = self.age.max(e.deadline);
            }
            stats.weight_bytes -= key.1;
            stats.evictions += 1;
        }
    }

    fn forget(&mut self, key: Key) {
        let e = self.entries.remove(&key).unwrap();
        self.logical -= key.1;
        if !e.expert {
            self.shared -= key.1;
        } else if !self.pinned_experts {
            self.experts.remove(&(e.last, key));
        }
    }

    // Every weight consumer synchronizes before releasing the memory borrow.
    // Only an in-progress batch's own slabs need protection here.
    pub(super) fn trim(
        &mut self,
        target: usize,
        protected: &HashSet<Key>,
        stats: &mut DeviceStats,
    ) {
        while stats.weight_bytes > target {
            let key = self
                .resident
                .iter()
                .find(|(_, key)| !protected.contains(key))
                .expect("protected weights exceed checked working set")
                .1;
            self.unload(key, stats);
            if self.pinned_experts {
                self.forget(key);
            }
        }
    }

    // Reclaim physical copies only. An already resident slab in the
    // upcoming launch cannot be evicted, even under external pressure.
    pub(super) fn reclaim(
        &mut self,
        missing: usize,
        protected: &HashSet<Key>,
        stats: &mut DeviceStats,
    ) -> io::Result<()> {
        let held: usize = protected
            .iter()
            .filter(|&&k| self.get(k).is_some())
            .map(|k| k.1)
            .sum();
        if missing > stats.weight_bytes - held {
            return Err(error("the current weight panel needs more CUDA room"));
        }
        self.trim(stats.weight_bytes - missing, protected, stats);
        Ok(())
    }

    pub(super) fn resize(&mut self, limit: usize, stats: &mut DeviceStats) {
        self.trim(limit, &HashSet::new(), stats);
        self.limit = limit;
    }

    /// Check a complete launch without changing the logical or physical LRU.
    pub(super) fn eligible(
        &self,
        mut keys: impl Iterator<Item = Key>,
        expert: bool,
        configured: usize,
    ) -> io::Result<bool> {
        let required = keys
            .try_fold(0usize, |sum, k| sum.checked_add(k.1))
            .ok_or_else(|| error("CUDA batch weight size overflow"))?;
        // Legacy expert launches leave the logical shared set untouched.
        // Pinned launches may evict any immutable copy outside this launch.
        if required > configured
            || (expert && !self.pinned_experts && required > configured - self.shared)
        {
            return Ok(false);
        }
        if required > self.limit {
            return Err(error("CUDA weight working set exceeds stage reservation"));
        }
        Ok(true)
    }

    /// Keys are distinct. A batch protects every referenced slab, including
    /// those already present. False preserves the original CPU fallback.
    pub(super) fn prepare(
        &mut self,
        keys: impl Iterator<Item = Key> + Clone,
        expert: bool,
        protected: &HashSet<Key>,
        configured: usize,
        stats: &mut DeviceStats,
    ) -> io::Result<bool> {
        if !self.eligible(keys.clone(), expert, configured)? {
            return Ok(false);
        }
        if self.pinned_experts {
            let upload: usize = keys.filter(|k| self.get(*k).is_none()).map(|k| k.1).sum();
            self.trim(self.limit.min(configured) - upload, protected, stats);
            return Ok(true);
        }
        let missing: usize = keys
            .clone()
            .filter(|k| !self.entries.contains_key(k))
            .map(|k| k.1)
            .sum();
        while self.logical > configured - missing {
            let key = self
                .experts
                .iter()
                .find(|(_, key)| !protected.contains(key))
                .map(|(_, key)| *key)
                .or_else(|| {
                    self.entries
                        .iter()
                        .filter(|(key, _)| !protected.contains(key))
                        .min_by_key(|(key, e)| (e.last, **key))
                        .map(|(key, _)| *key)
                })
                .ok_or_else(|| error("inconsistent CUDA weight accounting"))?;
            self.unload(key, stats);
            self.forget(key);
        }
        let upload: usize = keys.filter(|k| self.get(*k).is_none()).map(|k| k.1).sum();
        self.trim(self.limit - upload, protected, stats);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch(
        cache: &mut Cache<usize>,
        stats: &mut DeviceStats,
        keys: &[Key],
        expert: bool,
    ) -> io::Result<bool> {
        let protected = keys.iter().copied().collect();
        if !cache.prepare(keys.iter().copied(), expert, &protected, 12, stats)? {
            return Ok(false);
        }
        for &key in keys {
            if cache.get(key).is_none() {
                cache.admit(key, key.0, expert, stats);
            }
            cache.touch(key, stats.launches);
        }
        stats.launches += 1;
        assert!(stats.weight_bytes <= cache.limit);
        assert_eq!(
            cache.resident.iter().map(|(_, k)| k.1).sum::<usize>(),
            stats.weight_bytes
        );
        assert_eq!(
            cache.entries.keys().map(|k| k.1).sum::<usize>(),
            cache.logical
        );
        Ok(true)
    }

    #[test]
    fn pressure_reclaims_only_unprotected_copies_and_allows_refill() -> io::Result<()> {
        let (a, b, c) = ((1, 5), (2, 3), (3, 4));
        for pinned in [false, true] {
            let mut cache = Cache::new();
            cache.pinned_experts = pinned;
            let mut stats = DeviceStats::default();
            assert!(launch(&mut cache, &mut stats, &[a, b], true)?);
            let batch = HashSet::from([a, c]);
            assert!(cache.reclaim(4, &batch, &mut stats).is_err());
            assert_eq!(stats.evictions, 0);
            cache.reclaim(2, &batch, &mut stats)?;
            assert_eq!(stats.weight_bytes, 5);
            assert_eq!(cache.get(a), Some(&1));
            assert_eq!(cache.get(b), None);
            assert!(launch(&mut cache, &mut stats, &[a, b, c], true)?);
            assert_eq!(stats.weight_bytes, 12);
            assert_eq!(stats.evictions, 1);
        }
        Ok(())
    }

    #[test]
    fn trim_preserves_eligibility_and_protects_every_slab() -> io::Result<()> {
        let mut cache = Cache::new();
        let mut stats = DeviceStats::default();
        let (s, a, b, c) = ((1, 5), (2, 3), (3, 2), (4, 2));
        assert!(launch(&mut cache, &mut stats, &[s], false)?);
        assert!(launch(&mut cache, &mut stats, &[a, b], true)?);
        cache.resize(5, &mut stats);
        assert_eq!(stats.weight_bytes, 5);
        assert_eq!(cache.get(s), None);
        // The shared allocation was released, but it still counts against
        // the original seven bytes available to a routed launch.
        assert!(!launch(&mut cache, &mut stats, &[(5, 4), (6, 4)], true)?);
        assert!(launch(&mut cache, &mut stats, &[(7, 6)], false).is_err());
        assert!(launch(&mut cache, &mut stats, &[(7, usize::MAX), (8, 1)], true).is_err());
        assert_eq!((stats.evictions, stats.weight_upload_bytes), (1, 10));
        assert!(launch(&mut cache, &mut stats, &[a, c], true)?);
        assert_eq!(cache.get(b), None);
        assert_eq!(stats.weight_upload_bytes, 12);
        assert_eq!((stats.expert_uploads, stats.expert_upload_bytes), (3, 7));
        cache.resize(12, &mut stats);
        assert!(launch(&mut cache, &mut stats, &[s], false)?);
        assert_eq!((cache.logical, cache.shared), (12, 5));
        assert_eq!((stats.weight_bytes, stats.expert_weight_bytes), (10, 5));
        assert!(launch(&mut cache, &mut stats, &[b], true)?);
        assert_eq!(stats.weight_bytes, 12);
        assert_eq!((stats.expert_uploads, stats.expert_upload_bytes), (4, 9));
        Ok(())
    }

    #[test]
    fn pinned_experts_reclaim_shared_copies_without_changing_eligibility() -> io::Result<()> {
        let mut cache = Cache::new();
        cache.pinned_experts = true;
        let mut stats = DeviceStats::default();
        let (shared, a, b) = ((1, 8), (2, 4), (3, 4));
        for limit in [12, 8] {
            cache.resize(limit, &mut stats);
            assert!(launch(&mut cache, &mut stats, &[shared], false)?);
            assert!(launch(&mut cache, &mut stats, &[a], true)?);
            let uploads = stats.weight_upload_bytes;
            assert!(launch(&mut cache, &mut stats, &[a, b], true)?);
            assert_eq!(stats.weight_upload_bytes - uploads, 4);
            assert_eq!(cache.shared, 0);
            assert_eq!(stats.expert_weight_bytes, 8);
            assert_eq!(cache.get(shared), None);
        }
        // Violating the physical reservation is an error, never a CPU retry.
        cache.resize(7, &mut stats);
        assert!(launch(&mut cache, &mut stats, &[a, b], true).is_err());
        assert!(launch(&mut cache, &mut stats, &[shared], false).is_err());
        Ok(())
    }

    #[test]
    fn a_hot_slab_outlasts_two_scans_but_cannot_stay_forever() -> io::Result<()> {
        let mut cache = Cache::new();
        cache.pinned_experts = true;
        let mut stats = DeviceStats::default();
        let hot = (0, 3);
        assert!(launch(&mut cache, &mut stats, &[hot], true)?);
        assert!(launch(&mut cache, &mut stats, &[hot], true)?);
        for i in [1, 4, 7] {
            assert!(launch(
                &mut cache,
                &mut stats,
                &[(i, 3), (i + 1, 3), (i + 2, 3)],
                true
            )?);
            assert!(cache.get(hot).is_some());
        }
        assert!(launch(&mut cache, &mut stats, &[(10, 3)], true)?);
        assert!(cache.get(hot).is_none());
        Ok(())
    }

    #[test]
    fn native_scan_keeps_shared_matrices_across_a_physical_trim() -> io::Result<()> {
        let mut cache = Cache::new();
        cache.pinned_experts = true;
        let mut stats = DeviceStats::default();
        let (a, b, c) = ((1, 4), (2, 4), (3, 4));
        for shared in [a, b, c] {
            assert!(launch(&mut cache, &mut stats, &[shared], false)?);
        }
        cache.resize(8, &mut stats);
        assert_eq!((cache.logical, cache.shared), (8, 8));
        assert_eq!(cache.get(c), None);
        assert!(launch(&mut cache, &mut stats, &[(4, 4)], true)?);
        assert_eq!(cache.get(a), Some(&1));
        assert!(launch(&mut cache, &mut stats, &[a, b], false)?);
        assert_eq!(stats.expert_weight_bytes, 0);
        assert_eq!(stats.weight_upload_bytes, 20);
        Ok(())
    }

    #[test]
    fn virtual_evictions_match_unconstrained_run() -> io::Result<()> {
        let (mut a, mut b) = (Cache::new(), Cache::new());
        let (mut sa, mut sb) = (DeviceStats::default(), DeviceStats::default());
        for i in 0..120 {
            b.resize(6 + i % 7, &mut sb);
            let keys = [(i % 11, 3), ((i + 1) % 11, 3)];
            let (keys, expert) = if i % 5 == 0 {
                (&[(11 + i % 3, 5)][..], false)
            } else {
                (&keys[..], true)
            };
            assert_eq!(
                launch(&mut a, &mut sa, keys, expert)?,
                launch(&mut b, &mut sb, keys, expert)?
            );
            assert_eq!(
                (a.shared, a.logical, &a.experts),
                (b.shared, b.logical, &b.experts)
            );
        }
        assert!(sb.evictions > sa.evictions);
        Ok(())
    }
}
