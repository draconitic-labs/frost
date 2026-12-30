//! One pending credit per client. The dispatcher alone owns the worker socket.
//! It rechecks disconnects and ready competitors at numerical panel fences.
use super::{Result, SLOTS, streams::Slot, transport};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Write},
    net::TcpStream,
    os::unix::net::UnixStream,
    sync::{
        Arc,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Close,
    Start,
    Decode,
    Prompt(usize),
}
struct Job {
    kind: Kind,
    message: Value,
    watch: Option<TcpStream>,
    retained: Option<Arc<Slot>>,
    reply: SyncSender<Value>,
}

#[derive(Clone)]
pub(super) struct Link(SyncSender<Job>);

impl Link {
    pub(super) fn open(socket: BufReader<UnixStream>) -> (Self, impl FnOnce() + Send) {
        let (send, recv) = sync_channel(SLOTS);
        (Self(send), move || {
            let _ = dispatch(socket, recv);
        })
    }

    pub(super) fn call(
        &self,
        message: Value,
        request: Option<&mut transport::Request>,
        prompt: usize,
        retained: Option<&Arc<Slot>>,
    ) -> Result<Value> {
        let kind = match message["op"].as_str() {
            Some("close") => Kind::Close,
            Some("start" | "status" | "engine" | "count") => Kind::Start,
            Some("step") if prompt != 0 => Kind::Prompt(prompt),
            Some("step") => Kind::Decode,
            _ => return Err("invalid dispatcher command".into()),
        };
        let (reply, result) = sync_channel(1);
        let watch = request.map(|r| r.writer().try_clone()).transpose()?;
        self.0
            .send(Job {
                kind,
                message,
                watch,
                retained: retained.cloned(),
                reply,
            })
            .map_err(|_| "worker exited")?;
        let response = result.recv().map_err(|_| "worker exited")?;
        if let Some(e) = response["error"].as_str() {
            return Err(e.to_owned().into());
        }
        Ok(response)
    }
}

#[derive(Default)]
struct Fair {
    decode_turns: usize,
}

impl Fair {
    // FIFO within a class. In a mixed queue, no waiting prompt is denied
    // its fourth eligible turn. Control traffic does not advance this clock.
    fn next(&mut self, kinds: &[Kind]) -> (usize, usize) {
        for control in [Kind::Close, Kind::Start] {
            if let Some(i) = kinds.iter().position(|&k| k == control) {
                return (i, 0);
            }
        }
        let decode = kinds.iter().position(|k| *k == Kind::Decode);
        let prompt = kinds.iter().position(|k| matches!(k, Kind::Prompt(_)));
        if let Some(i) = decode
            && (prompt.is_none() || self.decode_turns < 3)
        {
            self.decode_turns = if prompt.is_some() {
                self.decode_turns + 1
            } else {
                0
            };
            return (i, 0);
        }
        self.decode_turns = 0;
        let i = prompt.expect("nonempty ready queue");
        let Kind::Prompt(panel) = kinds[i] else {
            unreachable!()
        };
        let cap = if decode.is_some() {
            panel
        } else if kinds.len() > 1 {
            128
        } else {
            512
        };
        (i, cap)
    }
}

fn dispatch(mut socket: BufReader<UnixStream>, recv: Receiver<Job>) -> Result<()> {
    let mut fair = Fair::default();
    let mut queue = VecDeque::new();
    let mut line = String::new();
    loop {
        if queue.is_empty() {
            let Ok(job) = recv.recv() else {
                return Ok(());
            };
            queue.push_back(job);
        }
        queue.extend(recv.try_iter());
        let (i, mut budget) = fair.next(&queue.iter().map(|j| j.kind).collect::<Vec<_>>());
        let mut job = queue.remove(i).unwrap();
        let response = loop {
            if job.retained.as_ref().is_some_and(|slot| !slot.live())
                || job
                    .watch
                    .as_ref()
                    .is_some_and(|watch| !transport::alive(watch).unwrap_or(false))
            {
                break json!({"error":"client disconnected"});
            }
            if let Kind::Prompt(panel) = job.kind {
                job.message["rows"] = json!(panel.min(budget));
                budget = budget.saturating_sub(panel);
            }
            writeln!(socket.get_mut(), "{}", job.message)?;
            line.clear();
            if socket.read_line(&mut line)? == 0 {
                return Err("worker exited".into());
            }
            let response: Value = serde_json::from_str(&line)?;
            // A single client call can cover 512 prompt rows. Refresh
            // at each committed panel even while the caller is waiting.
            if response["prefill"] == true
                && let Some(slot) = &job.retained
            {
                slot.progress();
            }
            if budget == 0 || response["prefill"] != true {
                break response;
            }
            queue.extend(recv.try_iter());
            if !queue.is_empty() {
                break response;
            }
        };
        let _ = job.reply.send(response);
    }
}

#[cfg(test)]
mod tests {
    use super::{Fair, Kind::*};
    #[test]
    fn waiting_prefill_gets_a_panel_after_three_decode_turns() {
        let mut fair = Fair::default();
        for panel in [16, 64, 128] {
            for _ in 0..3 {
                assert_eq!(fair.next(&[Prompt(panel), Decode, Decode]), (1, 0));
            }
            assert_eq!(fair.next(&[Prompt(panel), Start, Close]), (2, 0));
            assert_eq!(
                fair.next(&[Decode, Prompt(panel), Prompt(panel)]),
                (1, panel)
            );
            assert_eq!(fair.next(&[Prompt(panel), Prompt(panel)]), (0, 128));
            assert_eq!(fair.next(&[Prompt(panel)]), (0, 512));
        }
    }
}
