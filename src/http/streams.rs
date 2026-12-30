//! Process-local, opt-in acknowledged SSE. One socket at a time owns a
//! publisher. The worker keeps its decoder carry and numerical reservation.
use super::{
    Completion, Link, Result, SLOTS, begin_stream, chunk, finish_stream, json_response, reject,
    transport::Request,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    io::{Read, Write},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc::{Receiver, RecvTimeoutError},
    },
    time::{Duration, Instant},
};

const MAX_CREDIT: usize = 8;
const TURN_BYTES: usize = 128 << 10;
const MAX_STREAMS: usize = SLOTS * 2;
pub(super) const LOG_BYTES: usize = MAX_STREAMS * MAX_CREDIT * TURN_BYTES;
const IDLE: Duration = Duration::from_secs(30);

pub(super) fn options(stream: bool, value: Option<Value>) -> Option<(bool, Option<usize>)> {
    let mut opts = match value {
        None | Some(Value::Null) => return Some((false, None)),
        Some(Value::Object(map)) if stream && !map.is_empty() => map,
        _ => return None,
    };
    let usage = match opts.remove("include_usage") {
        None => false,
        Some(v) => v.as_bool()?,
    };
    let credit = match opts.remove("delivery_credit") {
        None => None,
        Some(v) => {
            let n = usize::try_from(v.as_u64()?).ok()?;
            if !(1..=MAX_CREDIT).contains(&n) {
                return None;
            }
            Some(n)
        }
    };
    opts.is_empty().then_some((usage, credit))
}

#[derive(Default)]
pub(super) struct Streams {
    entries: Mutex<HashMap<String, Arc<Slot>>>,
    reserved: Arc<AtomicUsize>,
}

// Reserve before asking the worker to allocate a request. A removed key
// can still have a socket writing its frames, so charge through log drop.
pub(super) struct Permit {
    credit: usize,
    reserved: Arc<AtomicUsize>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.reserved.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(super) struct Slot {
    id: u64,
    // Expiry and cancellation remain available during a blocked write
    // or worker turn. The publisher lock serializes only this stream.
    expires: Mutex<Instant>,
    publisher: Mutex<Publisher>,
}

impl Slot {
    pub(super) fn live(&self) -> bool {
        *self.expires.lock().unwrap() > Instant::now()
    }

    // Only new work or a strictly advancing acknowledgement renews a
    // lease. Retrying the same window cannot pin a worker indefinitely.
    pub(super) fn progress(&self) {
        let mut expires = self.expires.lock().unwrap();
        let now = Instant::now();
        if *expires > now {
            *expires = now + IDLE;
        }
    }
}

struct Publisher {
    completion: Completion,
    log: Log,
    permit: Permit,
}

#[derive(Default)]
struct Log {
    acknowledged: u64,
    offered: u64,
    frames: VecDeque<Box<str>>,
    terminal: bool,
}

impl Log {
    fn acknowledge(&mut self, after: u64) -> std::result::Result<(), (u16, &'static str)> {
        if after < self.acknowledged {
            return Err((410, "event already released"));
        }
        if after > self.offered {
            return Err((409, "event not yet offered"));
        }
        self.frames.drain(..(after - self.acknowledged) as usize);
        self.acknowledged = after;
        Ok(())
    }

    // Reserve an entire turn, including both possible terminal frames,
    // before sending any of it. A partial write can be retried byte for byte.
    fn record(&mut self, payloads: Vec<String>, terminal: bool) -> bool {
        let fits = payloads.iter().map(|s| s.len() + 40).sum::<usize>() <= TURN_BYTES;
        let payloads = if fits {
            payloads
        } else {
            vec![json!({"error":{"message":"delivery event too large"}}).to_string()]
        };
        for payload in payloads {
            let id = self.acknowledged + self.frames.len() as u64 + 1;
            self.frames
                .push_back(format!("id: {id}\ndata: {payload}\n\n").into_boxed_str());
        }
        self.terminal = terminal || !fits;
        fits
    }
}

impl Publisher {
    fn send(
        &mut self,
        req: &mut Request,
        link: &Link,
        name: &str,
        slot: &Arc<Slot>,
    ) -> std::io::Result<()> {
        for index in 0..self.permit.credit {
            if index == self.log.frames.len() {
                if self.log.terminal {
                    break;
                }
                let (payloads, done) = match self.completion.next(req, link, name, Some(slot)) {
                    Ok(turn) => turn,
                    Err(e)
                        if e.to_string() == "client disconnected" || e.is::<std::io::Error>() =>
                    {
                        break;
                    }
                    Err(e) => {
                        // A malformed worker turn cannot be reconstructed by
                        // stepping again. Retain an explicit terminal error.
                        let _ = close(link, slot.id);
                        (
                            vec![json!({"error":{"message":e.to_string()}}).to_string()],
                            true,
                        )
                    }
                };
                if !slot.live() {
                    break;
                }
                if !self.log.record(payloads, done) && !done {
                    let _ = close(link, slot.id);
                }
                slot.progress();
            }
            if !slot.live() || !req.alive()? {
                break;
            }
            self.log.offered = self
                .log
                .offered
                .max(self.log.acknowledged + index as u64 + 1);
            chunk(req.writer(), &self.log.frames[index])?;
        }
        finish_stream(req)
    }

    fn attach(
        &mut self,
        req: &mut Request,
        link: &Link,
        name: &str,
        key: &str,
        slot: &Arc<Slot>,
    ) -> bool {
        if !req.alive().unwrap_or(false)
            || begin_stream(req, &format!("Draconitic-Stream-Key: {key}\r\n")).is_err()
        {
            return false;
        }
        // After headers, a transport error detaches only this socket.
        // Future attempts get exactly the retained bytes.
        let _ = self.send(req, link, name, slot);
        true
    }
}

fn close(link: &Link, id: u64) -> Result<()> {
    link.call(json!({"op":"close","id":id}), None, 0, None)?;
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    stream_key: String,
    after: Option<u64>,
}

impl Streams {
    pub(super) fn reserve(&self, credit: usize) -> Option<Permit> {
        self.reserved
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < MAX_STREAMS).then_some(n + 1)
            })
            .ok()?;
        Some(Permit {
            credit,
            reserved: self.reserved.clone(),
        })
    }

    pub(super) fn start(
        &self,
        mut req: Request,
        link: &Link,
        name: &str,
        completion: Completion,
        permit: Permit,
    ) -> Result<()> {
        // An unguessable capability is independent of predictable public
        // response IDs. Never put this key in a URL, status or model state.
        let mut bytes = [0; 16];
        File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        let key = format!("{:032x}", u128::from_le_bytes(bytes));
        let slot = Arc::new(Slot {
            id: completion.id,
            expires: Mutex::new(Instant::now() + IDLE),
            publisher: Mutex::new(Publisher {
                completion,
                log: Log::default(),
                permit,
            }),
        });
        let mut publisher = slot.publisher.lock().unwrap();
        let mut entries = self.entries.lock().unwrap();
        if entries.contains_key(&key) {
            drop(entries);
            close(link, publisher.completion.id)?;
            return Ok(reject(req, 429, "retained stream limit reached")?);
        }
        entries.insert(key.clone(), slot.clone());
        drop(entries);
        if !publisher.attach(&mut req, link, name, &key, &slot) {
            // The key was never successfully sent. Nobody can resume.
            self.entries.lock().unwrap().remove(&key);
            close(link, slot.id)?;
        }
        Ok(())
    }

    pub(super) fn control(&self, mut req: Request, link: &Link, name: &str) -> Result<()> {
        let Ok(Control {
            stream_key: key,
            after,
        }) = serde_json::from_slice(req.body())
        else {
            return Ok(reject(req, 400, "invalid stream control")?);
        };
        let cancel = req.url() == "/v1/streams/cancel";
        if cancel == after.is_some()
            || key.len() != 32
            || !key.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Ok(reject(req, 400, "invalid stream key or cursor")?);
        }
        let slot = {
            let mut entries = self.entries.lock().unwrap();
            if cancel {
                entries.remove(&key)
            } else {
                entries.get(&key).cloned()
            }
        };
        let Some(slot) = slot else {
            return Ok(reject(req, 410, "stream unavailable")?);
        };
        if cancel {
            *slot.expires.lock().unwrap() = Instant::now();
            // A queued close interrupts panel dispatch at the next fence.
            close(link, slot.id)?;
            drop(slot.publisher.lock().unwrap());
            return Ok(json_response(req, 200, json!({"cancelled":true}))?);
        }
        let Ok(mut publisher) = slot.publisher.try_lock() else {
            return Ok(reject(req, 409, "stream already attached")?);
        };
        if !slot.live() {
            return Ok(reject(req, 410, "stream unavailable")?);
        }
        let after = after.unwrap();
        let advanced = after > publisher.log.acknowledged;
        if let Err((status, message)) = publisher.log.acknowledge(after) {
            return Ok(reject(req, status, message)?);
        }
        if advanced {
            slot.progress();
        }
        if publisher.log.terminal && publisher.log.frames.is_empty() {
            self.entries.lock().unwrap().remove(&key);
            return Ok(req
                .writer()
                .write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")?);
        }
        publisher.attach(&mut req, link, name, &key, &slot);
        Ok(())
    }

    fn expired(&self, now: Instant) -> Vec<u64> {
        let mut close = Vec::new();
        self.entries.lock().unwrap().retain(|_, slot| {
            if *slot.expires.lock().unwrap() > now {
                return true;
            }
            close.push(slot.id);
            false
        });
        close
    }

    pub(super) fn reap(&self, link: &Link, stop: Receiver<()>) {
        while stop.recv_timeout(Duration::from_secs(1)) == Err(RecvTimeoutError::Timeout) {
            for id in self.expired(Instant::now()) {
                let _ = close(link, id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_log_is_charged_before_the_key_exists_until_the_last_owner_drops() {
        let streams = Streams::default();
        let mut pending = (0..MAX_STREAMS)
            .map(|_| Arc::new(streams.reserve(1).unwrap()))
            .collect::<Vec<_>>();
        let writing = pending.last().unwrap().clone();
        pending.pop();
        assert!(streams.reserve(1).is_none());
        drop(writing);
        assert!(streams.reserve(1).is_some());
    }

    #[test]
    fn only_offered_complete_events_can_be_released() {
        let mut log = Log::default();
        assert!(log.record(vec!["one".into()], false));
        assert!(log.record(vec!["two".into(), "usage".into(), "[DONE]".into()], true));
        log.offered = 2;
        assert_eq!(log.acknowledge(3).unwrap_err().0, 409);
        assert_eq!(log.frames.len(), 4);
        log.acknowledge(1).unwrap();
        log.acknowledge(1).unwrap();
        assert_eq!(log.acknowledge(0).unwrap_err().0, 410);
        assert_eq!(&*log.frames[0], "id: 2\ndata: two\n\n");
        assert_eq!(&*log.frames[2], "id: 4\ndata: [DONE]\n\n");
        log.offered = 4;
        log.acknowledge(4).unwrap();
        assert!(log.terminal && log.frames.is_empty());
    }

    #[test]
    fn oversized_turn_fails_as_a_single_bounded_event() {
        let mut log = Log::default();
        assert!(!log.record(vec!["x".repeat(TURN_BYTES), "[DONE]".into()], true));
        assert!(log.terminal);
        assert_eq!(log.frames.len(), 1);
        assert!(log.frames[0].len() < 256);
        assert!(log.frames[0].contains("delivery event too large"));
    }
}
