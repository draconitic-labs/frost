//! LSB-first bit packing.

#[derive(Default)]
pub struct BitWriter {
    pub out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append the low `k` bits of `v` (k <= 57).
    #[inline]
    pub fn put(&mut self, v: u64, k: u32) {
        debug_assert!(k <= 57 && (k == 64 || v >> k == 0));
        self.acc |= v << self.n;
        self.n += k;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    pub fn bit_len(&self) -> usize {
        self.out.len() * 8 + self.n as usize
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Reads bits written by `BitWriter`. Reading past the end yields zeros.
#[derive(Clone, Copy)]
pub struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize, // next byte to load
    acc: u64,
    n: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let mut r = BitReader { buf, pos: 0, acc: 0, n: 0 };
        r.refill();
        r
    }

    #[inline]
    fn refill(&mut self) {
        if self.pos + 8 <= self.buf.len() {
            let w = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
            self.acc |= w << self.n;
            let take = (63 - self.n) >> 3;
            self.pos += take as usize;
            self.n += take * 8;
        } else {
            while self.n <= 56 && self.pos < self.buf.len() {
                self.acc |= (self.buf[self.pos] as u64) << self.n;
                self.pos += 1;
                self.n += 8;
            }
            if self.pos >= self.buf.len() && self.n < 57 {
                self.n = 64; // pad with zeros
            }
        }
    }

    /// Read `k` bits (k <= 64).
    #[inline]
    pub fn get64(&mut self, k: u32) -> u64 {
        if k <= 56 {
            self.get(k)
        } else {
            let lo = self.get(32);
            lo | (self.get(k - 32) << 32)
        }
    }

    /// Read `k` bits (k <= 56).
    #[inline]
    pub fn get(&mut self, k: u32) -> u64 {
        if self.n < k {
            self.refill();
        }
        let v = self.acc & ((1u64 << k) - 1);
        self.acc >>= k;
        self.n -= k;
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let mut w = BitWriter::new();
        let mut items = Vec::new();
        let mut s = 12345u64;
        for i in 0..10000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let k = (i % 57) as u32;
            let v = if k == 0 { 0 } else { (s >> 7) & ((1u64 << k) - 1) };
            w.put(v, k);
            items.push((v, k));
        }
        let b = w.finish();
        let mut r = BitReader::new(&b);
        for (v, k) in items {
            assert_eq!(r.get(k), v);
        }
    }
}
