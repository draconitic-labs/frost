//! Request-local observations of the 40 target routers. All union counts
//! distinguish (layer, expert) pairs and exclude the always-on shared expert.
//! They measure distinct demand, independent of dispatch mode and cache hits.
use super::{
    PANEL,
    moe::{ACTIVE, EXPERTS},
    text::DEPTH,
};
use serde::Serialize;

/// Counts for a completed verification, or sums of these counts across
/// verifications. Replay counters remain for compatibility with older runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct VerificationRoutes {
    pub panels: usize,
    /// Target inputs including the pending anchor and rejected suffix.
    pub rows: usize,
    /// Consumed inputs including the anchor. Excludes the next pending ID.
    pub kept_rows: usize,
    /// Distinct layer/expert pairs in the entire attempted panel.
    pub union: usize,
    /// Pairs added by proposals beyond the anchor.
    pub speculative_new: usize,
    /// Pairs absent from the kept prefix, even if multiple rejected rows used them.
    pub rejected_only: usize,
    pub replay_rows: usize,
    pub replay_union: usize,
}

/// Observations since request creation, restore or enabling tracking.
/// Each of the last 16 committed inputs contributes 8 experts at each of
/// 40 layers. Adjacent overlap is the sum of intersections of successive
/// inputs, with recent_adjacent_assignments as its denominator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RouteStats {
    pub recent_rows: usize,
    pub recent_union: usize,
    pub recent_adjacent_overlap: usize,
    pub recent_adjacent_assignments: usize,
    /// Most recent target panel, including rejected rows.
    pub latest_rows: usize,
    pub latest_union: usize,
    pub latest_verification: Option<VerificationRoutes>,
    pub verification_totals: VerificationRoutes,
}

/// 256 bits per layer, 1,280 bytes per target input.
#[derive(Clone, Copy)]
pub(super) struct Mask([[u64; EXPERTS / 64]; DEPTH]);

impl Mask {
    pub(super) const EMPTY: Self = Self([[0; EXPERTS / 64]; DEPTH]);

    pub(super) fn set(&mut self, layer: usize, ids: &[usize; ACTIVE]) {
        let bits = &mut self.0[layer];
        bits.fill(0);
        for &id in ids {
            bits[id / 64] |= 1 << (id % 64);
        }
    }

    fn include(&mut self, row: &Self) {
        for (dst, src) in self
            .0
            .as_flattened_mut()
            .iter_mut()
            .zip(row.0.as_flattened())
        {
            *dst |= src;
        }
    }

    fn overlap(&self, other: &Self) -> usize {
        self.0
            .as_flattened()
            .iter()
            .zip(other.0.as_flattened())
            .map(|(a, b)| (a & b).count_ones() as usize)
            .sum()
    }

    fn count(&self) -> usize {
        self.0
            .as_flattened()
            .iter()
            .map(|v| v.count_ones() as usize)
            .sum()
    }
}

// One full panel fits, including every possible verification window. The
// candidate's ring is private until commit. Checkpoints omit this observer.
#[derive(Clone)]
pub(super) struct History {
    rows: [Mask; PANEL],
    next: usize,
    stats: RouteStats,
}

impl Default for History {
    fn default() -> Self {
        Self {
            rows: [Mask::EMPTY; PANEL],
            next: 0,
            stats: RouteStats::default(),
        }
    }
}

impl History {
    fn last(&self, count: usize) -> impl Iterator<Item = &Mask> {
        debug_assert!(count <= self.stats.recent_rows);
        (0..count).map(move |i| &self.rows[(self.next + PANEL - count + i) % PANEL])
    }

    pub(super) fn append(&mut self, rows: &[Mask]) {
        debug_assert!((1..=PANEL).contains(&rows.len()));
        let mut union = Mask::EMPTY;
        for row in rows {
            union.include(row);
            self.rows[self.next] = *row;
            self.next = (self.next + 1) % PANEL;
        }
        self.stats.recent_rows = (self.stats.recent_rows + rows.len()).min(PANEL);
        self.stats.latest_rows = rows.len();
        self.stats.latest_union = union.count();
    }

    pub(super) fn stats(&self) -> RouteStats {
        let mut report = self.stats;
        let mut union = Mask::EMPTY;
        let mut previous = None;
        for row in self.last(report.recent_rows) {
            if let Some(prev) = previous {
                report.recent_adjacent_overlap += row.overlap(prev);
                report.recent_adjacent_assignments += DEPTH * ACTIVE;
            }
            union.include(row);
            previous = Some(row);
        }
        report.recent_union = union.count();
        report
    }

    /// Only committed masks enter the ring. Count the speculative union
    /// before discarding the rejected suffix, even when the ring wraps.
    pub(super) fn commit(&mut self, masks: &[Mask], keep: usize) {
        let rows = masks.len();
        debug_assert!((1..=rows).contains(&keep));
        let mut attempted = masks[0];
        let anchor = attempted.count();
        for row in &masks[1..] {
            attempted.include(row);
        }
        let union = attempted.count();
        self.append(&masks[..keep]);
        let panel = VerificationRoutes {
            panels: 1,
            rows,
            kept_rows: keep,
            union,
            speculative_new: union - anchor,
            rejected_only: union - self.stats.latest_union,
            ..Default::default()
        };
        self.stats.latest_rows = rows;
        self.stats.latest_union = union;
        self.stats.latest_verification = Some(panel);
        let total = &mut self.stats.verification_totals;
        total.panels += 1;
        total.rows += panel.rows;
        total.kept_rows += panel.kept_rows;
        total.union += panel.union;
        total.speculative_new += panel.speculative_new;
        total.rejected_only += panel.rejected_only;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(start: usize) -> Mask {
        let mut mask = Mask::EMPTY;
        for layer in 0..DEPTH {
            let ids = std::array::from_fn(|i| (start + layer + i) % EXPERTS);
            mask.set(layer, &ids);
        }
        mask
    }

    #[test]
    fn all_acceptance_cuts_across_ring_wrap_charge_distinct_attempted_experts() {
        assert_eq!(size_of::<Mask>(), 1280);
        let mut committed = History::default();
        assert_eq!(committed.stats(), RouteStats::default());
        let rows = [248, 252, 252, 4, 4].map(row);
        committed.append(&[rows[0]; PANEL - 1]);
        let before = committed.stats();
        // Eight IDs per layer. The second group overlaps the first by
        // four, the third repeats, and the fourth introduces eight more.
        let distinct = [8, 12, 12, 20, 20];
        let adjacent = [0, 4, 12, 12, 20];
        for n in 1..=rows.len() {
            for keep in 1..=n {
                let mut candidate = committed.clone();
                candidate.commit(&rows[..n], keep);
                let report = candidate.stats();
                assert_eq!(report.latest_rows, n);
                assert_eq!(report.latest_union, distinct[n - 1] * DEPTH);
                assert_eq!(report.recent_rows, PANEL);
                assert_eq!(report.recent_union, distinct[keep - 1] * DEPTH);
                assert_eq!(
                    report.recent_adjacent_overlap,
                    ((PANEL - keep) * ACTIVE + adjacent[keep - 1]) * DEPTH
                );
                assert_eq!(
                    report.recent_adjacent_assignments,
                    (PANEL - 1) * ACTIVE * DEPTH
                );
                let v = report.latest_verification.unwrap();
                assert_eq!(report.verification_totals, v);
                assert_eq!(v.speculative_new, (distinct[n - 1] - ACTIVE) * DEPTH);
                assert_eq!(
                    v.rejected_only,
                    (distinct[n - 1] - distinct[keep - 1]) * DEPTH
                );
                assert_eq!((v.replay_rows, v.replay_union), (0, 0));
                assert_eq!(committed.stats(), before);
            }
        }
    }

    #[test]
    fn discarded_routes_stay_out_of_history_and_totals_outlive_the_ring() {
        let mut history = History::default();
        history.commit(&[row(0), row(4), row(100)], 2);
        let v = history.stats().latest_verification.unwrap();
        assert_eq!(v.union, 20 * DEPTH);
        assert_eq!(v.rejected_only, 8 * DEPTH);
        assert_eq!(history.stats().recent_union, 12 * DEPTH);
        history.commit(&[row(63), row(64)], 2);
        history.append(&[row(127); PANEL]);
        let s = history.stats();
        assert_eq!(s.recent_union, 8 * DEPTH);
        assert_eq!(s.latest_verification.unwrap().union, 9 * DEPTH);
        assert_eq!(
            s.verification_totals,
            VerificationRoutes {
                panels: 2,
                rows: 5,
                kept_rows: 4,
                union: 29 * DEPTH,
                speculative_new: 13 * DEPTH,
                rejected_only: 8 * DEPTH,
                replay_rows: 0,
                replay_union: 0,
            }
        );
        let json = serde_json::to_value(s).unwrap();
        assert_eq!(json["verification_totals"]["replay_rows"], 0);
    }

    #[test]
    fn reused_panel_replaces_only_the_current_layer() {
        let mut mask = row(0);
        let boundary = [0, 63, 64, 127, 128, 191, 192, 255];
        mask.set(0, &boundary);
        assert_eq!(mask.count(), ACTIVE * DEPTH);
        assert_eq!(mask.overlap(&row(0)), ACTIVE * (DEPTH - 1) + 1);
        mask.set(0, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(mask.overlap(&row(0)), ACTIVE * DEPTH);
    }
}
