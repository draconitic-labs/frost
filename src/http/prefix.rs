//! Worker-local checkpoints and atomic admission. A prompt checkpoint is
//! reusable by exact token prefix. A decoded turn also needs its response ID
//! so a new prompt never silently inherits the generation program.
use super::{Active, Request, Result, SLOTS, TopKPolicy, Worker};
use draconitic::engine::{Allocation, Claim};

const SNAPSHOTS: usize = 256 << 20;
pub(super) const INTERVAL: usize = 1024;

// Keep the last complete 16-token page before the template's assistant
// control. The future caller must still match every token in this page.
pub(super) fn before_assistant(ids: &[u32], marker: u32) -> Option<usize> {
    ids.iter()
        .rposition(|&id| id == marker)
        .map(|i| i / 16 * 16)
        .filter(|&p| p > 0)
}

pub(super) struct Entry {
    owner: u64,
    turn: Option<String>,
    pending: Option<u32>,
    saved: Saved,
}

enum Saved {
    Pages(Request),
    Private { request: Request, bytes: usize },
    Image { ids: Vec<u32>, bytes: Vec<u8> },
}

// This worker owns one immutable model. For FP32 host state every cached
// byte is private and already included in host. Keep all live grants intact.
fn private_room(limit: usize, host: usize, cached: usize, incoming: usize) -> Option<usize> {
    let live = host.checked_sub(cached)?;
    SNAPSHOTS
        .min(limit.checked_sub(live)?)
        .checked_sub(incoming)
}

impl Entry {
    fn ids(&self) -> &[u32] {
        match &self.saved {
            Saved::Pages(r) | Saved::Private { request: r, .. } => r.tokens(),
            Saved::Image { ids, .. } => ids,
        }
    }
    fn charge(&self) -> usize {
        match &self.saved {
            // Page payloads are charged by allocation identity in the model.
            Saved::Pages(r) => r.tokens().len() * 4 + 4096,
            Saved::Private { bytes, .. } => *bytes,
            Saved::Image { ids, bytes } => ids.capacity() * 4 + bytes.capacity(),
        }
    }
    fn matches(&self, ids: &[u32], previous: Option<&str>) -> bool {
        if !ids.starts_with(self.ids()) {
            return false;
        }
        match self.turn.as_deref() {
            None => true,
            Some(name) => {
                Some(name) == previous
                    && self
                        .pending
                        .is_none_or(|id| ids.get(self.ids().len()) == Some(&id))
            }
        }
    }
}

impl Active {
    fn claim(&self) -> Claim<'_> {
        Claim {
            state: Some(&self.req),
            extent: self.prompt.len() + self.limit,
            idle: false,
            host_extra: self.host_extra,
        }
    }
}

impl Worker {
    pub(super) fn usage(&self, extra: Option<Claim<'_>>) -> Result<Allocation> {
        self.usage_with(self.prefixes.iter(), extra)
    }

    fn usage_with<'a>(
        &self,
        prefixes: impl Iterator<Item = &'a Entry>,
        extra: Option<Claim<'_>>,
    ) -> Result<Allocation> {
        let mut claims: Vec<_> = self.active.values().map(Active::claim).collect();
        let mut snapshots = 0;
        for entry in prefixes {
            match &entry.saved {
                Saved::Pages(r) => claims.push(Claim {
                    state: Some(r),
                    extent: r.tokens().len(),
                    idle: true,
                    host_extra: 0,
                }),
                Saved::Image { .. } | Saved::Private { .. } => snapshots += entry.charge(),
            }
        }
        claims.extend(extra);
        self.model
            .allocation(&claims, snapshots + super::streams::LOG_BYTES)
    }

    // Reclaim idle leases before declining a request. The last step resizes
    // the on-demand weight caches under unchanged logical execution rules.
    pub(super) fn refresh(&mut self) -> Result<()> {
        loop {
            let usage = self.usage(None)?;
            if self.capacity.limiting(&usage).is_some() && self.prefixes.pop_front().is_some() {
                continue;
            }
            return self.model.reserve(&self.capacity, &usage);
        }
    }

    pub(super) fn admit(
        &mut self,
        ids: &[u32],
        extent: usize,
        policy: TopKPolicy,
        previous: Option<&str>,
        host_extra: usize,
    ) -> Result<(Request, bool, usize)> {
        // Try oldest-first eviction without changing the actual cache on
        // refusal. Keep the matching claim last so its sealed pages count
        // as shared until that entry too must be evicted.
        let mut ordered: Vec<_> = self.prefixes.iter().collect();
        let hit = ordered
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.matches(ids, previous))
            .max_by_key(|(_, e)| (e.turn.is_some(), e.ids().len()))
            .map(|(i, _)| i);
        if let Some(i) = hit {
            let item = ordered.remove(i);
            ordered.push(item);
        }
        let mut skip = 0;
        loop {
            let kept = &ordered[skip..];
            let cached = hit.and_then(|_| kept.last().copied());
            let shared = cached.and_then(|e| match &e.saved {
                Saved::Pages(r) => Some(r),
                _ => None,
            });
            let claim = Claim {
                state: shared,
                extent,
                idle: false,
                host_extra,
            };
            let usage = self.usage_with(kept.iter().copied(), Some(claim))?;
            if let Some(reason) = self.capacity.limiting(&usage) {
                if !kept.is_empty() {
                    skip += 1;
                    continue;
                }
                let (mut lo, mut hi) = (0, extent);
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    let trial = self.usage_with(
                        std::iter::empty(),
                        Some(Claim {
                            state: None,
                            extent: mid,
                            idle: false,
                            host_extra,
                        }),
                    )?;
                    if self.capacity.limiting(&trial).is_some() {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return Err(format!(
                    "admission refused by {reason}, at most {lo} total positions fit"
                )
                .into());
            }
            self.model.reserve(&self.capacity, &usage)?;
            if let Some(i) = hit {
                let item = self.prefixes.remove(i).unwrap();
                self.prefixes.push_back(item);
            }
            self.prefixes.drain(..skip);
            let cached = hit.and_then(|_| self.prefixes.back());
            let mut request = match cached.map(|c| &c.saved) {
                None => self.model.request(policy)?,
                Some(Saved::Pages(r) | Saved::Private { request: r, .. }) => {
                    self.model.fork(r, policy)?
                }
                Some(Saved::Image { bytes, .. }) => self.model.restore_prefix(bytes, policy)?,
            };
            let continuation = cached.is_some_and(|e| e.turn.is_some());
            if continuation {
                request.begin_generation();
            }
            let saved = usage.shared_kv - self.usage(None)?.shared_kv;
            return Ok((request, continuation, saved));
        }
    }

    pub(super) fn save(&mut self, id: u64, turn: bool) -> Result<()> {
        let a = &self.active[&id];
        let turn = turn || a.continuation;
        let r = &a.req;
        // A native live fork shares immutable accumulators and sealed pages.
        // Preflight the extra host and stage grant before copying. Only
        // identical sealed KV payloads can reduce a fork's reservation.
        // The existing image path still works on a tight or idle GPU.
        let live = self.hot_prefixes
            && self.model.native_hybrid()
            && self
                .capacity
                .limiting(&self.usage(Some(Claim {
                    state: Some(r),
                    extent: r.tokens().len(),
                    idle: true,
                    host_extra: 0,
                }))?)
                .is_none();
        let saved = if self.model.uses_bf16_kv() || live {
            Saved::Pages(self.model.fork(r, r.policy())?)
        } else if self.model.native_hybrid() {
            let (payload, scratch) = self.model.native_image_cost(r)?;
            let image = payload + 4 * r.tokens().len();
            if image > SNAPSHOTS
                || self.usage(None)?.host.saturating_add(image + scratch) > self.capacity.host
            {
                return Ok(());
            }
            Saved::Image {
                ids: r.tokens().to_vec(),
                bytes: self.model.snapshot(r)?,
            }
        } else if (self.hot_prefixes || self.model.device_stats().is_none())
            && let Some(bytes) = self.model.ordered_prefix_bytes(r)?
        {
            // A first draw consumes no new row. Keeping a second private
            // copy here can evict the identical, reusable prompt.
            if turn && !a.continuation && r.tokens().len() == a.prompt.len() {
                return Ok(());
            }
            let mut used = self.prefixes.iter().map(Entry::charge).sum();
            let Some(keep) = private_room(self.capacity.host, self.usage(None)?.host, used, bytes)
            else {
                return Ok(());
            };
            // Retire old copies before cloning, including at the cache ceiling.
            while used > keep {
                used -= self.prefixes.pop_front().unwrap().charge();
            }
            Saved::Private {
                request: self.model.fork(r, r.policy())?,
                bytes,
            }
        } else {
            return Ok(());
        };
        let entry = Entry {
            owner: id,
            turn: turn.then(|| a.response_id.clone()),
            pending: r.ready().filter(|&t| !self.model.is_stop(t)),
            saved,
        };
        if entry.charge() > SNAPSHOTS {
            return Ok(());
        }
        self.prefixes
            .retain(|e| e.turn != entry.turn || e.ids() != entry.ids());
        // At most one additional stable prefix for this dense chat.
        // The global entry, snapshot and per-device limits are unchanged.
        let per_request = 2 + usize::from(a.stable_page.is_some());
        if self.prefixes.iter().filter(|e| e.owner == id).count() >= per_request
            && let Some(i) = self.prefixes.iter().position(|e| e.owner == id)
        {
            self.prefixes.remove(i);
        }
        self.prefixes.push_back(entry);
        // Hybrid forks each hold a recurrent state even at short lengths.
        let entries = if self.hot_prefixes && self.model.native_hybrid() {
            2
        } else {
            2 * SLOTS
        };
        while self.prefixes.len() > entries
            || self.prefixes.iter().map(Entry::charge).sum::<usize>() > SNAPSHOTS
        {
            self.prefixes.pop_front();
        }
        self.refresh()
    }

    pub(super) fn retire(&mut self, id: u64, cancelled: bool) -> Result<()> {
        if self.active.remove(&id).is_some() && cancelled {
            self.cancelled += 1;
        }
        self.refresh()
    }
}

#[cfg(test)]
mod tests {
    use super::{SNAPSHOTS, private_room};

    #[test]
    fn chat_checkpoint_precedes_only_the_last_template_control() {
        let mut ids = [0u32; 48];
        assert_eq!(super::before_assistant(&ids, 1), None);
        ids[15] = 1;
        assert_eq!(super::before_assistant(&ids, 1), None);
        ids[16] = 1;
        assert_eq!(super::before_assistant(&ids, 1), Some(16));
        ids[44] = 1;
        assert_eq!(super::before_assistant(&ids, 1), Some(32));
    }

    #[test]
    fn prefix_must_match_every_token_and_a_turn_needs_its_own_response() {
        let mut entry = super::Entry {
            owner: 1,
            turn: None,
            pending: None,
            saved: super::Saved::Image {
                ids: vec![51, 98, 7],
                bytes: vec![],
            },
        };
        assert!(entry.matches(&[51, 98, 7, 4], None));
        assert!(!entry.matches(&[51, 97, 7, 4], None));
        assert!(!entry.matches(&[51, 98], None));
        entry.turn = Some("prior".into());
        entry.pending = Some(4);
        assert!(!entry.matches(&[51, 98, 7, 4], None));
        assert!(!entry.matches(&[51, 98, 7, 4], Some("other")));
        assert!(!entry.matches(&[51, 98, 7, 5], Some("prior")));
        assert!(entry.matches(&[51, 98, 7, 4], Some("prior")));
    }

    #[test]
    fn private_forks_must_fit_with_all_live_claims_before_the_copy() {
        assert_eq!(private_room(100, 95, 15, 20), Some(0));
        assert_eq!(private_room(100, 95, 15, 21), None);
        assert_eq!(private_room(100, 95, 15, 10), Some(10));
        assert_eq!(private_room(usize::MAX, 0, 0, SNAPSHOTS + 1), None);
        assert_eq!(
            private_room(usize::MAX, SNAPSHOTS, SNAPSHOTS, SNAPSHOTS),
            Some(0)
        );
        assert_eq!(private_room(100, 90, 0, usize::MAX), None);
    }
}
