//! Literal and chat encoding from the tokenizer embedded in the Qwen4 GGUF.
mod chat;
use crate::format::{header, invalid};
pub(crate) use chat::dense_chat;
use fancy_regex::Regex;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io::{Error, Result};

pub(crate) const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pre-tokenizer follows the published Qwen4 tiktoken pattern. Ordinary
/// token IDs are merge ranks. Special-marker text in a literal prompt stays ordinary.
pub struct TextTokenizer<'a> {
    pieces: Vec<&'a str>,
    template: Option<&'a str>,
    bytes: HashMap<char, u8>,
    encoder: std::cell::OnceCell<Encoder>,
    stops: [u32; 2],
}

struct Encoder {
    ranks: HashMap<Vec<u8>, u32>,
    singles: [u32; 256],
    max_piece: usize,
    pattern: Regex,
}

fn alphabet() -> HashMap<char, u8> {
    let mut extra = 256;
    (0..=255_u8)
        .map(|b| {
            let c = if matches!(b,33..=126 | 161..=172 | 174..=255) {
                u32::from(b)
            } else {
                let code = extra;
                extra += 1;
                code
            };
            (char::from_u32(c).unwrap(), b)
        })
        .collect()
}

impl<'a> TextTokenizer<'a> {
    pub fn open(body: &'a [u8]) -> Result<Self> {
        let (mut c, _, keys) = header(body)?;
        let mut pieces = None;
        let mut template = None;
        for _ in 0..keys {
            let name = c.string()?;
            let kind = c.u32()?;
            if name == "tokenizer.chat_template" {
                if kind != 8 || template.is_some() {
                    return Err(invalid("invalid or duplicate Qwen4 chat template"));
                }
                template = Some(c.string()?);
                continue;
            }
            if name != "tokenizer.ggml.tokens" {
                c.skip(kind)?;
                continue;
            }
            if kind != 9 || c.u32()? != 8 || pieces.is_some() {
                return Err(invalid("unexpected GGUF vocabulary type"));
            }
            let count = c.count()?;
            if count != 248_320 {
                return Err(invalid("unexpected Qwen4 vocabulary size"));
            }
            pieces = Some((0..count).map(|_| c.string()).collect::<Result<Vec<_>>>()?);
        }
        let pieces = pieces.ok_or_else(|| invalid("missing GGUF vocabulary"))?;
        let first = pieces
            .iter()
            .position(|s| *s == "<|endoftext|>")
            .ok_or_else(|| invalid("missing end-of-text token"))?;
        let last = pieces
            .iter()
            .position(|s| *s == "<|im_end|>")
            .ok_or_else(|| invalid("missing end-of-message token"))?;
        Ok(Self {
            pieces,
            template,
            bytes: alphabet(),
            encoder: std::cell::OnceCell::new(),
            stops: [first as u32, last as u32],
        })
    }

    fn encoder(&self) -> Result<&Encoder> {
        if let Some(encoder) = self.encoder.get() {
            return Ok(encoder);
        }
        let first = self.stops[0] as usize;
        let mut ranks = HashMap::with_capacity(first);
        let mut max_piece = 0;
        for (i, s) in self.pieces[..first].iter().enumerate() {
            let word = s
                .chars()
                .map(|c| {
                    self.bytes
                        .get(&c)
                        .copied()
                        .ok_or_else(|| invalid("invalid byte-level vocabulary entry"))
                })
                .collect::<Result<Vec<_>>>()?;
            if word.is_empty() {
                return Err(invalid("empty ordinary token"));
            }
            max_piece = max_piece.max(word.len());
            if ranks.insert(word, i as u32).is_some() {
                return Err(invalid("duplicate byte-level vocabulary entry"));
            }
        }
        let mut singles = [0; 256];
        for (b, id) in singles.iter_mut().enumerate() {
            *id = *ranks
                .get(&[b as u8][..])
                .ok_or_else(|| invalid("missing byte token"))?;
        }
        let prepared = Encoder {
            ranks,
            singles,
            max_piece,
            pattern: Regex::new(PATTERN).map_err(Error::other)?,
        };
        Ok(self.encoder.get_or_init(|| prepared))
    }

    pub fn is_stop(&self, token: u32) -> bool {
        self.stops.contains(&token)
    }

    pub(crate) fn byte_piece(piece: &str) -> Vec<u8> {
        static CODES: std::sync::LazyLock<HashMap<char, u8>> = std::sync::LazyLock::new(alphabet);
        piece
            .chars()
            .map(|c| CODES.get(&c).copied())
            .collect::<Option<Vec<_>>>()
            .unwrap_or_else(|| piece.as_bytes().to_vec())
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<Vec<u8>> {
        let mut raw = Vec::new();
        for &t in tokens {
            let s = self
                .pieces
                .get(t as usize)
                .ok_or_else(|| invalid("token outside vocabulary"))?;
            if t < self.stops[0] {
                raw.extend(s.chars().map(|c| self.bytes[&c]));
            } else {
                raw.extend_from_slice(s.as_bytes());
            }
        }
        Ok(raw)
    }

    pub fn encode_literal(&self, text: &str) -> Result<Vec<u32>> {
        let encoder = self.encoder()?;
        let mut ids = Vec::new();
        let mut end = 0;
        for found in encoder.pattern.find_iter(text) {
            let m = found.map_err(Error::other)?;
            if end != m.start() {
                return Err(invalid("pre-tokenizer skipped input"));
            }
            encoder.encode_piece(m.as_str().as_bytes(), &mut ids);
            end = m.end();
        }
        if end != text.len() {
            return Err(invalid("pre-tokenizer left unmatched input"));
        }
        Ok(ids)
    }
}

impl Encoder {
    fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.ranks.get(piece) {
            out.push(id);
            return;
        }
        // Live neighbors partition the original byte slice. The heap chooses the
        // minimum merge rank, then the leftmost candidate. A changed right
        // endpoint invalidates stale candidates without rescanning the word.
        struct Symbol {
            prev: usize,
            next: usize,
            end: usize,
            id: u32,
        }
        let n = piece.len();
        if n == 0 {
            return;
        }
        let mut symbols: Vec<_> = piece
            .iter()
            .enumerate()
            .map(|(i, &b)| Symbol {
                prev: if i == 0 { n } else { i - 1 },
                next: i + 1,
                end: i + 1,
                id: self.singles[b as usize],
            })
            .collect();
        let mut heap = BinaryHeap::new();
        let offer = |i: usize, s: &[Symbol], h: &mut BinaryHeap<_>| {
            if i == n || s[i].next == n {
                return;
            }
            let j = s[i].next;
            let end = s[j].end;
            if end - i <= self.max_piece
                && let Some(&rank) = self.ranks.get(&piece[i..end])
            {
                h.push(Reverse((rank, i, j, end)));
            }
        };
        for i in 0..n - 1 {
            offer(i, &symbols, &mut heap);
        }
        while let Some(Reverse((rank, i, j, end))) = heap.pop() {
            if symbols[i].next != j || symbols[j].end != end {
                continue;
            }
            let right = symbols[j].next;
            symbols[i].next = right;
            symbols[i].end = end;
            symbols[i].id = rank;
            if right < n {
                symbols[right].prev = i;
            }
            symbols[j].next = n;
            symbols[j].end = 0;
            offer(symbols[i].prev, &symbols, &mut heap);
            offer(i, &symbols, &mut heap);
        }
        let mut i = 0;
        while i < n {
            out.push(symbols[i].id);
            i = symbols[i].next;
        }
    }
}
