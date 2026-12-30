//! Draconitic inference, request state and numerical kernels.
mod activation;
mod catalog;
mod checkpoint;
pub mod conditional;
mod decoder;
pub mod delta;
pub mod device;
pub mod engine;
pub mod format;
mod gather;
mod gguf;
pub mod greedy;
pub mod library;
pub mod loss;
pub mod pack;
pub mod placement;
pub mod ple;
pub mod qsa;
pub mod qwen;
pub mod sampling;
pub mod strata;
pub mod vulkan;
pub mod weights;
use format::invalid;
pub use gather::Reads;
use std::io::Result;

pub const HEADS: usize = 16;
pub const ROW_BYTES: usize = 136;
pub const BUNDLE_BYTES: usize = 8 * ROW_BYTES;
pub const TOKEN_BYTES: usize = 2 * BUNDLE_BYTES;

// Only independent host rows enter the pool. Keep the reductions within
// each row in their original order and small decode windows on the caller.
fn activation_rows(data: &mut [f32], width: usize, row: impl Fn(usize, &mut [f32]) + Sync) {
    use rayon::prelude::*;
    debug_assert!(data.len().is_multiple_of(width));
    if data.len() / width >= qwen::PANEL {
        data.par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(i, dst)| row(i, dst));
    } else {
        for (i, dst) in data.chunks_exact_mut(width).enumerate() {
            row(i, dst);
        }
    }
}

#[derive(Clone, Copy)]
pub struct Table<'a> {
    bytes: &'a [u8],
    file_offset: usize,
    width: usize,
}

impl<'a> Table<'a> {
    fn new(file: &'a [u8], off: usize, rows: usize, width: usize) -> Result<Self> {
        if width == 0 {
            return Err(invalid("zero-width table"));
        }
        let end = rows
            .checked_mul(width)
            .and_then(|n| off.checked_add(n))
            .ok_or_else(|| invalid("table extent overflow"))?;
        let bytes = file
            .get(off..end)
            .ok_or_else(|| invalid("table truncated"))?;
        Ok(Self {
            bytes,
            file_offset: off,
            width,
        })
    }
    pub fn row(&self, i: usize) -> Option<&'a [u8]> {
        if i >= self.rows() {
            return None;
        }
        Some(&self.bytes[i * self.width..(i + 1) * self.width])
    }
    pub fn rows(&self) -> usize {
        self.bytes.len() / self.width
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn file_offset(&self) -> usize {
        self.file_offset
    }

    /// Copy rows in caller order from this mapping. Multiple readers can keep
    /// independent page faults in flight. Each writes a disjoint output slice.
    pub fn gather_rows(&self, ids: &[u32], out: &mut [u8], readers: usize) -> Result<()> {
        if readers == 0 || ids.len().checked_mul(self.width) != Some(out.len()) {
            return Err(invalid("invalid gather dimensions or reader count"));
        }
        if ids.iter().any(|&id| id as usize >= self.rows()) {
            return Err(invalid("row outside table"));
        }
        let copy = |ids: &[u32], dst: &mut [u8]| {
            gather::gather::<256, _>(
                self.bytes,
                self.width,
                ids,
                dst,
                self.width,
                |row, target| target.copy_from_slice(row),
            );
        };
        if readers == 1 || ids.len() < 2 {
            copy(ids, out);
            return Ok(());
        }
        let rows_per_chunk = ids.len().div_ceil(readers);
        let launched = std::thread::scope(|scope| {
            let mut chunks = ids
                .chunks(rows_per_chunk)
                .zip(out.chunks_mut(rows_per_chunk * self.width));
            let (first_ids, first_dst) = chunks.next().unwrap();
            for (rows, dst) in chunks {
                if std::thread::Builder::new()
                    .spawn_scoped(scope, move || copy(rows, dst))
                    .is_err()
                {
                    return false;
                }
            }
            copy(first_ids, first_dst);
            true
        });
        // Thread creation can fail under process limits. All launched workers
        // have joined at this point, so one reader can safely finish the batch.
        if !launched {
            copy(ids, out);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct HashSpec {
    eos: u32,
    vocab: u32,
    multipliers: [u64; 3],
    offsets: [u64; HEADS],
    sizes: [u64; HEADS],
    reciprocals: [u64; HEADS],
}

// m = floor((2^64 - 1)/d). The exact quotient before flooring exceeds
// x*m/2^64 by at most x/2^64 < 1. Thus this remainder needs at most one
// correction, including divisors of 2^64 and d=1.
#[inline]
fn remainder(x: u64, d: u64, m: u64) -> u64 {
    let q = ((u128::from(x) * u128::from(m)) >> 64) as u64;
    let r = x - q * d;
    if r >= d { r - d } else { r }
}

impl HashSpec {
    fn new(
        eos: u32,
        vocab: u32,
        multipliers: [u64; 3],
        offsets: [u64; HEADS],
        sizes: [u64; HEADS],
    ) -> Result<Self> {
        if eos >= vocab {
            return Err(invalid("invalid EOS"));
        }
        if multipliers.iter().any(|m| {
            m.checked_mul(u64::from(vocab - 1))
                .is_none_or(|x| x > i64::MAX as u64)
        }) {
            return Err(invalid("hash products exceed the supported signed domain"));
        }
        let mut end = 0;
        for (&start, &size) in offsets.iter().zip(&sizes) {
            if start != end || size == 0 {
                return Err(invalid("invalid head partitions"));
            }
            end = start
                .checked_add(size)
                .filter(|x| *x <= u64::from(u32::MAX))
                .ok_or_else(|| invalid("head partition overflow"))?;
        }
        Ok(Self {
            eos,
            vocab,
            multipliers,
            offsets,
            sizes,
            reciprocals: sizes.map(|d| u64::MAX / d),
        })
    }
    pub fn eos(&self) -> u32 {
        self.eos
    }
    pub fn vocabulary(&self) -> u32 {
        self.vocab
    }
    fn high_water(&self) -> usize {
        (self.offsets[15] + self.sizes[15]) as usize
    }

    fn keys(&self, token: u32, history: &mut History) -> [u64; 2] {
        let [prev, older] = history.0;
        let current = u64::from(token) * self.multipliers[0];
        let bigram = current ^ (u64::from(prev) * self.multipliers[1]);
        let trigram = bigram ^ (u64::from(older) * self.multipliers[2]);
        history.0 = if token == self.eos {
            [self.eos; 2]
        } else {
            [token, prev]
        };
        [bigram, trigram]
    }
    pub fn history(&self) -> History {
        History([self.eos; 2])
    }
    fn indices(&self, bank: usize, key: u64) -> [u32; 8] {
        std::array::from_fn(|i| {
            let h = bank * 8 + i;
            (self.offsets[h] + remainder(key, self.sizes[h], self.reciprocals[h])) as u32
        })
    }
    pub fn row_ids(&self, tokens: &[u32], history: &mut History) -> Result<Vec<u32>> {
        self.check_input(tokens, history)?;
        let count = tokens
            .len()
            .checked_mul(HEADS)
            .ok_or_else(|| invalid("trace too large"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(std::io::Error::other)?;
        for &token in tokens {
            for (bank, key) in self.keys(token, history).into_iter().enumerate() {
                out.extend(self.indices(bank, key));
            }
        }
        Ok(out)
    }
    fn check_input(&self, tokens: &[u32], history: &History) -> Result<()> {
        if history.0.iter().chain(tokens).any(|x| *x >= self.vocab) {
            return Err(invalid("token outside model vocabulary"));
        }
        Ok(())
    }
}

/// Caller-owned sequence history. Saving it preserves the exact next lookup after a switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct History([u32; 2]);

#[derive(Clone, Copy, Default, Debug)]
pub struct Counts {
    pub bigram_hits: usize,
    pub trigram_hits: usize,
    pub source_rows: usize,
}

/// Entries belong to one immutable table and one hash specification. Each bank
/// maps a full 64-bit hash to its concatenation of eight original Q8_0 rows.
pub struct Lookup<'a> {
    spec: HashSpec,
    rows: &'a [[u8; ROW_BYTES]],
    tags: Vec<u64>,
    order: Vec<[u8; 4]>,
    data: Vec<[u8; BUNDLE_BYTES]>,
    ways: usize,
    set_mask: usize,
}

impl<'a> Lookup<'a> {
    /// Zero slots selects direct gather. Positive power-of-two capacities use
    /// up to four ways per set, ordered from most to least recently used.
    pub fn new(spec: HashSpec, table: Table<'a>, slots_per_bank: usize) -> Result<Self> {
        Self::with_associativity(spec, table, slots_per_bank, 4)
    }
    pub fn with_associativity(
        spec: HashSpec,
        table: Table<'a>,
        slots_per_bank: usize,
        ways: usize,
    ) -> Result<Self> {
        if table.width() != ROW_BYTES || table.rows() < spec.high_water() {
            return Err(invalid("table does not cover its hash partitions"));
        }
        if !matches!(ways, 1 | 2 | 4) || (slots_per_bank != 0 && !slots_per_bank.is_power_of_two())
        {
            return Err(invalid(
                "cache requires a power-of-two capacity and one, two or four ways",
            ));
        }
        let n = slots_per_bank
            .checked_mul(2)
            .ok_or_else(|| invalid("cache capacity overflow"))?;
        let ways = ways.min(slots_per_bank).max(1);
        let sets_per_bank = slots_per_bank / ways;
        let mut data = Vec::new();
        data.try_reserve_exact(n).map_err(std::io::Error::other)?;
        data.resize(n, [0; BUNDLE_BYTES]);
        let mut tags = Vec::new();
        tags.try_reserve_exact(n).map_err(std::io::Error::other)?;
        // Valid hash products and their XOR are in the nonnegative i64 domain.
        tags.resize(n, u64::MAX);
        let mut order = Vec::new();
        order
            .try_reserve_exact(n / ways)
            .map_err(std::io::Error::other)?;
        order.resize(n / ways, [0, 1, 2, 3]);
        Ok(Self {
            spec,
            rows: table.bytes.as_chunks::<ROW_BYTES>().0,
            tags,
            order,
            data,
            ways,
            set_mask: sets_per_bank.saturating_sub(1),
        })
    }
    pub fn cache_bytes(&self) -> usize {
        self.data.capacity() * BUNDLE_BYTES
            + self.tags.capacity() * std::mem::size_of::<u64>()
            + self.order.capacity() * 4
    }
    pub fn clear(&mut self) {
        self.tags.fill(u64::MAX);
        self.order.fill([0, 1, 2, 3]);
    }
    pub fn gather(
        &mut self,
        tokens: &[u32],
        history: &mut History,
        out: &mut [u8],
    ) -> Result<Counts> {
        self.spec.check_input(tokens, history)?;
        if tokens.len().checked_mul(TOKEN_BYTES) != Some(out.len()) {
            return Err(invalid("invalid gather output length"));
        }
        let mut counts = Counts::default();
        if self.tags.is_empty() && tokens.len() > 1 {
            for (ids, dst) in tokens
                .chunks(gather::PANEL)
                .zip(out.chunks_mut(gather::PANEL * TOKEN_BYTES))
            {
                let keys = ids.iter().map(|&token| self.spec.keys(token, history));
                counts.source_rows += gather::lexical(
                    self.rows,
                    &self.spec,
                    keys,
                    dst,
                    ROW_BYTES,
                    |row, target| target.copy_from_slice(row),
                )
                .rows;
            }
            return Ok(counts);
        }
        for (&token, target) in tokens.iter().zip(out.chunks_exact_mut(TOKEN_BYTES)) {
            for (bank, key) in self.spec.keys(token, history).into_iter().enumerate() {
                let dst = &mut target[bank * BUNDLE_BYTES..(bank + 1) * BUNDLE_BYTES];
                if self.tags.is_empty() {
                    fill_bundle(self.rows, &self.spec.indices(bank, key), dst);
                } else {
                    let mixed = (key ^ (key >> 31)).wrapping_mul(0x9e3779b97f4a7c15);
                    let set = bank * (self.set_mask + 1)
                        + (((mixed ^ (mixed >> 32)) as usize) & self.set_mask);
                    let base = set * self.ways;
                    let found = self.tags[base..base + self.ways]
                        .iter()
                        .position(|&tag| tag == key);
                    let order = &mut self.order[set][..self.ways];
                    let way = found.unwrap_or(usize::from(order[self.ways - 1]));
                    if order[0] as usize != way {
                        let rank = order.iter().position(|&i| i as usize == way).unwrap();
                        order.copy_within(..rank, 1);
                        order[0] = way as u8;
                    }
                    let slot = base + way;
                    if found.is_some() {
                        if bank == 0 {
                            counts.bigram_hits += 1;
                        } else {
                            counts.trigram_hits += 1;
                        }
                        dst.copy_from_slice(&self.data[slot]);
                        continue;
                    }
                    fill_bundle(
                        self.rows,
                        &self.spec.indices(bank, key),
                        &mut self.data[slot],
                    );
                    self.tags[slot] = key;
                    dst.copy_from_slice(&self.data[slot]);
                }
                counts.source_rows += 8;
            }
        }
        Ok(counts)
    }
}
fn fill_bundle(rows: &[[u8; ROW_BYTES]], ids: &[u32; 8], out: &mut [u8]) {
    for (&id, dst) in ids.iter().zip(out.chunks_exact_mut(ROW_BYTES)) {
        dst.copy_from_slice(&rows[id as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> (HashSpec, Vec<u8>) {
        let spec = HashSpec::new(
            20,
            32,
            [19, 7, 3],
            std::array::from_fn(|i| i as u64 * 7),
            [7; HEADS],
        )
        .unwrap();
        let file = (0..(HEADS * 7 * ROW_BYTES))
            .map(|i| (i / ROW_BYTES) as u8)
            .collect();
        (spec, file)
    }

    #[test]
    fn prepared_remainder_matches_division() {
        let mut x = 0xf7cda3e8302d5510_u64;
        for d in [1, 2, 3, 8, 23, 65521, 10000019, 10000339, u32::MAX as u64] {
            let m = u64::MAX / d;
            let last = (u64::MAX / d) * d;
            for v in [
                0,
                1,
                d - 1,
                d,
                d + 1,
                last - 1,
                last,
                last.saturating_add(1),
                u64::MAX,
            ] {
                assert_eq!(remainder(v, d, m), v % d);
            }
            for _ in 0..2048 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                assert_eq!(remainder(x, d, m), x % d);
            }
        }
    }

    #[test]
    fn gathered_rows_preserve_order_duplicates_and_straddles() {
        let bytes: Vec<_> = (0..16384).map(|x| (x * 17 + x / 123) as u8).collect();
        let table = Table::new(&bytes, 25, 93, 173).unwrap();
        let ids = [23, 0, 23, 87, 92, 49, 1];
        let oracle: Vec<u8> = ids
            .iter()
            .flat_map(|&id| table.row(id as usize).unwrap().iter().copied())
            .collect();
        for readers in [1, 2, 3, 8] {
            let mut out = vec![0; oracle.len()];
            table.gather_rows(&ids, &mut out, readers).unwrap();
            assert_eq!(out, oracle);
            table.gather_rows(&[], &mut [], readers).unwrap();
            assert!(table.gather_rows(&[93; 7], &mut out, readers).is_err());
            assert!(table.gather_rows(&ids, &mut out[1..], readers).is_err());
            assert!(table.gather_rows(&ids, &mut out, 0).is_err());
            assert_eq!(out, oracle);
        }
    }

    #[test]
    fn switches_collisions_and_sequence_boundaries() {
        let (spec, a) = example();
        let b: Vec<_> = a.iter().map(|x| !x).collect();
        let make =
            |bytes| Lookup::new(spec, Table::new(bytes, 0, 112, ROW_BYTES).unwrap(), 1).unwrap();
        let mut first = make(&a);
        let mut second = make(&b);
        let tokens = [2, 0, 1, 20, 3, 4, 2, 3, 4, 0, 0];
        let mut full = vec![0; tokens.len() * TOKEN_BYTES];
        let mut other = vec![0; full.len()];
        let mut split = other.clone();
        first
            .gather(&tokens, &mut spec.history(), &mut full)
            .unwrap();
        let mut h = spec.history();
        let n = 4 * TOKEN_BYTES;
        first.gather(&tokens[..4], &mut h, &mut split[..n]).unwrap();
        second
            .gather(&tokens, &mut spec.history(), &mut other)
            .unwrap();
        first.gather(&tokens[4..], &mut h, &mut split[n..]).unwrap();
        assert_eq!(full, split);
        assert!(other.iter().zip(&full).all(|(&x, &y)| x == !y));
        assert_eq!(
            spec.row_ids(&[2, 20, 3], &mut spec.history()).unwrap()[2 * HEADS..],
            spec.row_ids(&[3], &mut spec.history()).unwrap()
        );
    }

    #[test]
    fn associative_caches_survive_collisions_and_chunk_boundaries() {
        let (spec, file) = example();
        let table = Table::new(&file, 0, 112, ROW_BYTES).unwrap();
        let mut direct = Lookup::new(spec, table, 0).unwrap();
        let mut input: Vec<_> = (0..128).map(|i| (i * 3 + i / 7) % 27).collect();
        input.extend([4; 48]);
        let mut expected = vec![0; input.len() * TOKEN_BYTES];
        let mut end = spec.history();
        let reads = direct.gather(&input, &mut end, &mut expected).unwrap();
        assert!(reads.source_rows < input.len() * HEADS);
        for slots in [1, 2, 4, 16] {
            for ways in [1, 2, 4] {
                let mut lookup = Lookup::with_associativity(spec, table, slots, ways).unwrap();
                let mut output = vec![0; expected.len()];
                let mut history = spec.history();
                let mut hits = 0;
                for (ids, dst) in input.chunks(5).zip(output.chunks_mut(5 * TOKEN_BYTES)) {
                    let s = lookup.gather(ids, &mut history, dst).unwrap();
                    hits += s.bigram_hits + s.trigram_hits;
                }
                assert!(hits > 0);
                assert_eq!(history, end);
                assert_eq!(output, expected);
                lookup.clear();
                assert_eq!(
                    lookup
                        .gather(&[4], &mut spec.history(), &mut output[..TOKEN_BYTES])
                        .unwrap()
                        .source_rows,
                    HEADS
                );
            }
        }
    }

    #[test]
    fn bad_input_preserves_history_and_output() {
        let (spec, bytes) = example();
        let mut lookup =
            Lookup::new(spec, Table::new(&bytes, 0, 112, ROW_BYTES).unwrap(), 0).unwrap();
        let mut h = spec.history();
        let old = h;
        let mut output = vec![111; 2 * TOKEN_BYTES];
        assert!(lookup.gather(&[1, 32], &mut h, &mut output).is_err());
        assert!(lookup.gather(&[1], &mut h, &mut output).is_err());
        assert_eq!(h, old);
        assert!(output.iter().all(|&b| b == 111));
        assert_eq!(lookup.gather(&[], &mut h, &mut []).unwrap().source_rows, 0);
    }
}
