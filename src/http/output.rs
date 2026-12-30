//! Delay raw token bytes and probability records together. No client can see
//! an incomplete scalar or the unconfirmed prefix of a stop in a token label.
use super::Result;
use draconitic::sampling::Sample;
use serde_json::{Value, json};
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct Delivery {
    pending: Vec<u8>,
    pieces: VecDeque<(usize, Sample)>,
    chars: usize,
    pub(super) delivered: usize,
}

// Keep the incomplete suffix. A definitely malformed subsequence can be
// decoded lossily without influencing the next byte-level token.
fn complete(data: &[u8]) -> usize {
    let mut i = 0;
    while let Err(e) = std::str::from_utf8(&data[i..]) {
        i += e.valid_up_to();
        if let Some(n) = e.error_len() {
            i += n;
        } else {
            return i;
        }
    }
    data.len()
}

fn visible(data: &[u8], stops: &[String], last: bool) -> (usize, bool) {
    if let Some(n) = stops
        .iter()
        .filter_map(|s| data.windows(s.len()).position(|w| w == s.as_bytes()))
        .min()
    {
        return (complete(&data[..n]), true);
    }
    let mut end = complete(data);
    if !last {
        for stop in stops {
            for n in 1..stop.len().min(data.len() + 1) {
                if data.ends_with(&stop.as_bytes()[..n]) {
                    end = end.min(data.len() - n);
                }
            }
        }
    }
    (end, false)
}

impl Delivery {
    pub(super) fn push(&mut self, sample: Sample, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        self.pieces.push_back((bytes.len(), sample));
    }

    /// A partial UTF-8 scalar may not straddle answer and reasoning fields.
    pub(super) fn end_channel(&mut self) {
        self.pieces.clear();
        self.pending.clear();
        self.chars = 0;
    }

    pub(super) fn flushed(&self) -> bool {
        self.pending.is_empty()
    }

    pub(super) fn publish(
        &mut self,
        stops: &[String],
        last: bool,
        decode: impl Fn(u32) -> Result<Vec<u8>>,
    ) -> Result<(String, Vec<Value>, bool)> {
        let (safe, stop) = visible(&self.pending, stops, last);
        let mut end = 0;
        let mut offset = 0;
        for (length, _) in &self.pieces {
            offset += length;
            if offset > safe {
                break;
            }
            if complete(&self.pending[..offset]) == offset {
                end = offset;
            }
        }
        // A matched stop may start inside a token. Its legal text prefix
        // can be sent, but that token's log probability would reveal the stop.
        if stop || last {
            end = safe;
        }
        let mut logs = Vec::new();
        let mut start = 0;
        while self.pieces.front().is_some_and(|(n, _)| start + n <= end) {
            let (n, s) = self.pieces.pop_front().unwrap();
            if let Some(p) = s.logprob {
                let prefix = &self.pending[..start];
                let pos = self.chars
                    + String::from_utf8_lossy(&prefix[..complete(prefix)])
                        .chars()
                        .count();
                let bytes = &self.pending[start..start + n];
                let mut top = Vec::new();
                for (id, value) in s.top_logprobs {
                    let b = decode(id)?;
                    top.push(
                        json!({"token":String::from_utf8_lossy(&b),"bytes":b,"logprob":value}),
                    );
                }
                logs.push(json!({"token":String::from_utf8_lossy(bytes),"bytes":bytes,
                    "logprob":p,"top_logprobs":top,"offset":pos}));
            }
            self.delivered += 1;
            start += n;
        }
        let text = String::from_utf8_lossy(&self.pending[..end]).into_owned();
        self.pending.drain(..end);
        self.chars += text.chars().count();
        Ok((text, logs, stop))
    }
}

pub(super) fn probabilities(chat: bool, mut logs: Vec<Value>) -> Value {
    if chat {
        for item in &mut logs {
            item.as_object_mut().unwrap().remove("offset");
        }
        return json!({"content":logs});
    }
    let mut result = json!({"tokens":[],"token_logprobs":[],"top_logprobs":[],"text_offset":[]});
    for mut item in logs {
        let mut top = serde_json::Map::new();
        for t in item["top_logprobs"].as_array_mut().unwrap() {
            top.insert(t["token"].as_str().unwrap().to_owned(), t["logprob"].take());
        }
        for (dest, key) in [
            ("tokens", "token"),
            ("token_logprobs", "logprob"),
            ("text_offset", "offset"),
        ] {
            result[dest].as_array_mut().unwrap().push(item[key].take());
        }
        result["top_logprobs"]
            .as_array_mut()
            .unwrap()
            .push(Value::Object(top));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    fn draw() -> Sample {
        Sample {
            token: 1,
            logprob: Some(-0.8),
            top_logprobs: vec![],
        }
    }
    #[test]
    fn no_partial_token_probability_or_broken_utf8_escapes() -> Result<()> {
        let mut d = Delivery::default();
        let stops = vec!["界!".to_owned(), "abc".to_owned()];
        let bytes = "世".as_bytes();
        d.push(draw(), &bytes[..1]);
        assert_eq!(
            d.publish(&stops, false, |_| unreachable!())?,
            (String::new(), vec![], false)
        );
        d.push(draw(), &bytes[1..]);
        let (text, logs, stop) = d.publish(&stops, false, |_| unreachable!())?;
        assert_eq!(text, "世");
        assert_eq!(logs.len(), 2);
        assert!(!stop);
        d.push(draw(), "ok界".as_bytes());
        assert!(d.publish(&stops, false, |_| unreachable!())?.0.is_empty());
        d.push(draw(), b"!hidden");
        let (text, logs, stop) = d.publish(&stops, false, |_| unreachable!())?;
        assert!(stop && logs.is_empty());
        assert_eq!(text, "ok");
        assert_eq!(d.delivered, 2);
        Ok(())
    }
    #[test]
    fn terminal_stop_prefix_is_released_and_incomplete_scalar_stays_buffered() {
        let stops = vec!["abc".to_owned()];
        assert_eq!(visible(b"goab", &stops, false), (2, false));
        assert_eq!(visible(b"goab", &stops, true), (4, false));
        assert_eq!(visible(b"goabc", &stops, false), (2, true));
        assert_eq!(visible(b"go\xe4", &stops, true), (2, false));
    }
}
