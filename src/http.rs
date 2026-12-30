//! A loopback frontend. Only the child owns model state. Each client grants
//! one worker turn at a time, so a slow reader cannot build an output queue.
mod chat;
mod output;
mod prefix;
mod queue;
mod streams;
mod transport;
use super::{Hardware, LoadPool, Model, Request, Result, TopKPolicy};
use draconitic::{conditional::Conditional, sampling::Processors};
use queue::Link;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    io::{self, BufRead, BufReader, Write},
    os::{fd::OwnedFd, unix::net::UnixStream},
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use transport::Server;

const SLOTS: usize = 4;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    prompt: Option<String>,
    previous_response_id: Option<String>,
    logprobs: Option<Value>,
    #[serde(default)]
    lookup: bool,
    #[serde(default)]
    mtp: Option<bool>,
    draft_ids: Option<Vec<u32>>,
    #[serde(skip)]
    processors: Processors,
    messages: Option<Value>,
    tools: Option<Value>,
    tool_choice: Option<String>,
    parallel_tool_calls: Option<bool>,
    reasoning_effort: Option<String>,
    reasoning_budget_tokens: Option<usize>,
    max_tokens: Option<usize>,
    context_tokens: Option<usize>,
    #[serde(default)]
    temperature: f64,
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    stop: Option<Value>,
    enable_thinking: Option<bool>,
}
impl Input {
    fn parse(mut msg: Value) -> Result<Self> {
        let fields = msg.as_object_mut().ok_or("expected an input object")?;
        let mut controls = serde_json::Map::new();
        for field in [
            "allowed_ids",
            "logit_bias",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "top_p",
            "min_p",
            "top_logprobs",
        ] {
            if let Some(v) = fields.remove(field) {
                controls.insert(field.into(), v);
            }
        }
        let mut ops: Processors = serde_json::from_value(Value::Object(controls))?;
        let mut input: Self = serde_json::from_value(msg)?;
        ops.top_logprobs = match (
            input.messages.is_some(),
            input.logprobs.take(),
            ops.top_logprobs,
        ) {
            (_, None, None) | (true, Some(Value::Bool(false)), None) => None,
            (true, Some(Value::Bool(true)), n) => Some(n.unwrap_or(0)),
            (false, Some(n), None) => {
                Some(n.as_u64().ok_or("text logprobs requires an integer")? as usize)
            }
            _ => return Err("invalid logprobs options for this endpoint".into()),
        };
        input.processors = ops;
        Ok(input)
    }

    // Count the complete rendered input, including any prefix hit. Neither
    // a client estimate nor an output limit bounds a long pasted prompt.
    fn extent(&self, prompt: usize, ceiling: usize) -> Result<(usize, usize)> {
        let limit = self.max_tokens.unwrap_or(16);
        if prompt == 0 || limit == 0 {
            return Err("invalid prompt or output allowance".into());
        }
        let extent = prompt.saturating_add(limit);
        if extent > ceiling {
            return Err(format!("model context permits at most {ceiling} total positions").into());
        }
        if let Some(window) = self.context_tokens
            && extent > window
        {
            return Err(format!(
                "requested context permits at most {window} total positions ({prompt} input plus {limit} reserved)"
            )
            .into());
        }
        Ok((limit, extent))
    }
}
struct Active {
    req: Request,
    prompt: Vec<u32>,
    stable_page: Option<usize>,
    choices: usize,
    // Time only sampling steps after the first choice. Prefill, waiting for
    // other requests and the client's socket are not decode work.
    decode_time: Duration,
    delivery: output::Delivery,
    chat: Option<chat::Chat>,
    closed_thoughts: usize,
    reasoning_tokens: usize,
    processors: Processors,
    conditional: Option<Box<Conditional>>,
    forced: bool,
    limit: usize,
    stop: Vec<String>,
    response_id: String,
    continuation: bool,
    host_extra: usize,
}
struct Worker {
    model: Model,
    hot_prefixes: bool,
    document_input: bool,
    template: Option<String>,
    active: HashMap<u64, Active>,
    prefixes: VecDeque<prefix::Entry>,
    capacity: draconitic::engine::Capacity,
    advertised_context: usize,
    cancelled: u64,
    prefill_rows: u64,
    decode_rows: u64,
}
fn stop_strings(value: Option<Value>) -> Result<Vec<String>> {
    let stops = match value {
        None => Vec::new(),
        Some(Value::String(s)) => vec![s],
        Some(v) => serde_json::from_value::<Vec<String>>(v)?,
    };
    if stops.len() > 4 || stops.iter().any(|s| s.is_empty() || s.len() > 256) {
        return Err("invalid stop sequence".into());
    }
    Ok(stops)
}
impl Worker {
    fn open(
        path: &Path,
        hardware: &Hardware,
        host_limit: usize,
        hot_prefixes: bool,
        document_input: bool,
    ) -> Result<Self> {
        // The log can outlive a numerical claim. Reserve it before planning
        // or loading so a near-limit model cannot spend the same bytes.
        // Up to five receiving sockets plus one serial worker. In document
        // mode allow eight body-sized buffers per slot for encoded and
        // parsed messages, IPC, template rendering and tokenizer scratch.
        let ingress = if document_input {
            (SLOTS + 2) * 8 * transport::body_limit(true)
        } else {
            0
        };
        let host = host_limit
            .min(draconitic::placement::host_limit()?)
            .checked_sub(ingress)
            .ok_or("admission refused by host memory for document input")?;
        let available = host
            .checked_sub(streams::LOG_BYTES)
            .ok_or("admission refused by host memory for retained delivery logs")?;
        let model = hardware.open_in(path, &LoadPool::with_claims(&[], available)?)?;
        let template = if let Some(t) = model.embedded_template() {
            Some(t.to_owned())
        } else if model.is_compact()
            || (!model.is_hybrid() && path.is_dir() && path.join("tokenizer_config.json").is_file())
        {
            // The original BF16 Qwen3 sources and converted packs share
            // the tokenizer's chat template. Preserve raw completion-only
            // reference models that do not specify a template.
            let config: Value =
                serde_json::from_slice(&fs::read(path.join("tokenizer_config.json"))?)?;
            let template = config["chat_template"].as_str();
            if model.is_compact() && template.is_none() {
                return Err("missing chat template".into());
            }
            template.map(str::to_owned)
        } else {
            None
        };
        let mut capacity = model.capacity()?;
        capacity.host = capacity.host.min(host);
        // Recheck after placement against the current physical limit.
        let base = model.allocation(&[], streams::LOG_BYTES)?;
        LoadPool::with_claims(&[(&model, base)], capacity.host)?;
        // Advertise a single empty worker's usable extent, not the RoPE
        // ceiling. Concurrency and options still require atomic admission.
        let mut lo = 0;
        let mut hi = hardware
            .plan_positions
            .unwrap_or(usize::MAX)
            .min(model.context_limit());
        while lo < hi {
            let extent = lo + (hi - lo).div_ceil(2);
            let base = model.allocation(
                &[draconitic::engine::Claim {
                    state: None,
                    extent,
                    idle: false,
                    host_extra: (1 << 20) + extent * 256,
                }],
                streams::LOG_BYTES,
            )?;
            if capacity.limiting(&base).is_none() {
                lo = extent;
            } else {
                hi = extent - 1;
            }
        }
        Ok(Self {
            advertised_context: lo,
            document_input,
            hot_prefixes: hot_prefixes
                && (model.native_hybrid()
                    || model.uses_bf16_kv()
                    || hardware.program == super::Program::Offload),
            model,
            template,
            active: HashMap::new(),
            prefixes: VecDeque::new(),
            capacity,
            cancelled: 0,
            prefill_rows: 0,
            decode_rows: 0,
        })
    }
    fn start(&mut self, id: u64, response_id: String, mut input: Input) -> Result<Value> {
        if self.active.len() >= SLOTS || self.active.contains_key(&id) {
            return Err("all slots occupied".into());
        }
        let (ids, chat) = if let Some(text) = &input.prompt {
            if input.messages.is_some()
                || input.tools.is_some()
                || input.tool_choice.is_some()
                || input.parallel_tool_calls.is_some()
                || input.enable_thinking.is_some()
                || input.reasoning_effort.is_some()
                || input.reasoning_budget_tokens.is_some()
            {
                return Err("chat settings require messages".into());
            }
            (self.model.encode(text)?, None)
        } else {
            self.chat(&mut input)?
        };
        // The next rendering can omit a reasoning preamble or change the
        // assistant header. Keep an earlier exact prompt prefix too, only at
        // an existing panel boundary. This never includes a sampled token.
        let stable_page =
            if self.hot_prefixes && input.messages.is_some() && !self.model.native_hybrid() {
                let marker = match self.model.chat_family() {
                    "nemochonk" => "[/INST]",
                    "gemma4" => "<|turn>",
                    "muse-glimmer" => "<|start|>",
                    "inkling2_loop" => "<|message_model|>",
                    _ => "<|im_start|>",
                };
                self.model
                    .marker_id(marker)?
                    .and_then(|id| prefix::before_assistant(&ids, id))
            } else {
                None
            };
        let (limit, extent) = input.extent(ids.len(), self.model.context_limit())?;
        let stop = stop_strings(input.stop)?;
        let k = input.top_k.unwrap_or_else(|| {
            if input.temperature == 0. {
                1
            } else {
                self.model.vocabulary()
            }
        });
        let policy = TopKPolicy::new(k, input.temperature, input.seed.unwrap_or_default())?;
        policy.count(self.model.vocabulary())?;
        let processors = input.processors;
        let forced = processors.forced(self.model.vocabulary(), None)?.is_some();
        let report = processors.top_logprobs.is_some();
        if let Some(allowed) = &processors.allowed_ids {
            for &id in allowed {
                self.model.token_bytes(id)?;
            }
        }
        let explicit_mtp = input.mtp == Some(true);
        let sampled = chat.is_some()
            && self.model.native_hybrid()
            && input.mtp != Some(false)
            && (explicit_mtp
                || (self.model.device_stats().is_some()
                    && std::env::var("DRACONITIC_CHAT_MTP").as_deref() == Ok("1")))
            && input.seed.is_none()
            && input.tools.is_none()
            && input.draft_ids.is_none()
            && processors.cutoffs_only()
            && input.temperature > 0.
            && (2..=50).contains(&k)
            && k < self.model.vocabulary()
            && stop.is_empty()
            && limit >= 4;
        let mut conditional = if sampled {
            let markers = chat.as_ref().unwrap().markers();
            match Conditional::sampled_chat(&mut self.model, input.lookup, markers) {
                Ok(c) => Some(Box::new(c)),
                Err(e) if explicit_mtp => return Err(e),
                Err(e) => {
                    eprintln!("Qwen4 draft unavailable, using direct generation: {e}");
                    None
                }
            }
        } else if explicit_mtp {
            Some(Box::new(Conditional::with_mtp(
                &mut self.model,
                input.lookup,
            )?))
        } else if input.lookup
            && let Some(c) = &chat
        {
            Some(Box::new(Conditional::chat_lookup(
                &self.model,
                c.markers(),
            )?))
        } else if input.lookup {
            Some(Box::new(Conditional::new(&self.model, true, None)?))
        } else {
            None
        };
        if let Some(shortlist) = input.draft_ids {
            conditional
                .as_mut()
                .ok_or("draft_ids requires mtp")?
                .reduce_head(&self.model, shortlist)?;
        }
        // The initial choice and a direct calibration step precede the
        // first verification. Chat keeps markers as the last pending choice.
        let safe_channel = chat.is_none()
            || sampled
            || (self.model.native_hybrid() && input.lookup && !explicit_mtp);
        let can_draft = safe_channel && stop.is_empty() && !forced && limit >= 4;
        if !can_draft {
            conditional = None;
        }
        let capture = conditional.as_ref().is_some_and(|c| c.stats().mtp);
        // Reserve the non-streaming response and the outstanding credit.
        let cost = processors.top_logprobs.map_or(0, |n| (n + 1) * 4096);
        let host_extra =
            (1 << 20) + limit.saturating_mul(256 + cost) + if capture { 4 << 20 } else { 0 };
        let (mut req, continuation, shared) = self.admit(
            &ids,
            extent,
            policy,
            input.previous_response_id.as_deref(),
            host_extra,
        )?;
        req.set_mtp_capture(capture);
        let reused = req.tokens().len();
        let count = ids.len();
        self.active.insert(
            id,
            Active {
                req,
                prompt: ids,
                stable_page,
                choices: 0,
                decode_time: Duration::ZERO,
                delivery: output::Delivery::default(),
                chat,
                closed_thoughts: 0,
                reasoning_tokens: 0,
                processors,
                conditional,
                forced,
                limit,
                stop,
                response_id,
                continuation,
                host_extra,
            },
        );
        let panel = if reused == count {
            0
        } else if !self.model.native_hybrid() {
            16
        } else if self.model.vulkan_stats().is_some() {
            128
        } else {
            64
        };
        Ok(
            json!({"prompt_tokens":count,"reused":reused,"logprobs":report,"shared_kv_bytes":shared,"panel":panel}),
        )
    }
    fn step(&mut self, id: u64, rows: usize) -> Result<Value> {
        let a = self.active.get_mut(&id).ok_or("stale request")?;
        let pos = a.req.tokens().len();
        if pos < a.prompt.len() {
            let fence = (pos / prefix::INTERVAL + 1) * prefix::INTERVAL;
            // Keep cold starts responsive. The scheduler can pair two
            // native grids once the worker has processed its first page.
            let cap = if pos >= prefix::INTERVAL && self.model.vulkan_stats().is_some() {
                128
            } else {
                64
            };
            let end = (pos + rows.clamp(1, cap)).min(a.prompt.len()).min(fence);
            // Earlier prompt chunks cannot survive the predictor's suffix.
            // Enable capture in time to retain the preceding carry too.
            if let Some(c) = &a.conditional {
                a.req
                    .set_mtp_capture(c.capture_prompt(a.prompt.len() - end));
            }
            self.model.push(&mut a.req, &a.prompt[pos..end])?;
            self.prefill_rows += (end - pos) as u64;
            let partial = end < a.prompt.len();
            if !partial || end == fence || a.stable_page == Some(end) {
                self.save(id, false)?;
            }
            if partial {
                let mut progress = json!({"text":"","prefill":true,"processed":end});
                // A panel is committed only after all Vulkan fences complete.
                // Publish actual cumulative work at that same boundary.
                if let Some(stats) = self.model.vulkan_stats() {
                    progress["vulkan"] = json!({
                        "vendor_id":stats.vendor_id, "device_id":stats.device_id,
                        "layers":stats.layers, "device_heap_bytes":stats.device_heap_bytes,
                        "launches":stats.launches, "evictions":stats.evictions
                    });
                }
                return Ok(progress);
            }
        }
        let a = self.active.get_mut(&id).unwrap();
        let before = a.req.tokens().len();
        let started = Instant::now();
        let thinking = a.chat.as_ref().is_some_and(|c| c.thinking);
        let samples = if let Some(token) = a.chat.as_ref().and_then(chat::Chat::close_id) {
            // Consume the pending anchor once for each required boundary ID.
            let choice = self
                .model
                .sample_next(&mut a.req, &a.processors, Some(&[token]))?;
            a.closed_thoughts += 1;
            vec![choice]
        } else if a.choices > 0
            && let Some(c) = a.conditional.as_mut()
        {
            let left = a.limit - a.choices;
            let remaining = a.chat.as_ref().map_or(left, |c| c.lookup_limit(left));
            c.advance_samples(&mut self.model, &mut a.req, remaining, &a.processors)?
        } else {
            vec![self.model.sample_next(&mut a.req, &a.processors, None)?]
        };
        if a.choices > 0 {
            a.decode_time += started.elapsed();
        }
        self.decode_rows += (a.req.tokens().len() - before) as u64;
        let mut eos = false;
        let mut boundary = false;
        let mut call = None;
        for sample in samples {
            a.choices += 1;
            if self.model.is_stop(sample.token) {
                eos = true;
                break;
            }
            let piece = self.model.token_bytes(sample.token)?;
            match a
                .chat
                .as_mut()
                .map(|c| c.accept(sample.token, &piece, &a.response_id))
                .transpose()?
            {
                None | Some(chat::Piece::Text) => {
                    if thinking {
                        a.reasoning_tokens += 1;
                    }
                    a.delivery.push(sample, &piece);
                }
                Some(chat::Piece::Boundary) => boundary = true,
                Some(chat::Piece::Argument) => (),
                Some(chat::Piece::Private) => a.reasoning_tokens += 1,
                Some(chat::Piece::Call(v)) => call = Some(v),
            }
        }
        let last = a.choices >= a.limit;
        let (delta, logs, stop) =
            a.delivery
                .publish(&a.stop, boundary || eos || last, |token| {
                    self.model.token_bytes(token)
                })?;
        if boundary && !stop {
            a.delivery.end_channel();
        }
        let finished = eos || stop || last;
        if finished && let Some(chat) = &a.chat {
            chat.validate_finish()?;
        }
        let has_calls = a.chat.as_ref().is_some_and(|c| c.calls > 0);
        let finish = if finished && has_calls {
            Some("tool_calls")
        } else if eos || stop {
            Some("stop")
        } else if last {
            Some("length")
        } else {
            None
        };
        let stats = a.conditional.as_deref().map(Conditional::stats);
        if finish.is_some()
            && let Some(stats) = stats
            && std::env::var("DRACONITIC_WINDOW_STATS").as_deref() == Ok("1")
        {
            eprintln!("WINDOW {}", serde_json::to_string(stats)?);
        }
        let usage = json!({
            "consumed_inputs":a.req.tokens().len(),
            "delivered_ids":a.delivery.delivered,
            "forced_choices":if a.forced {a.choices}else{a.closed_thoughts},
            "proposed":stats.map_or(0,|s|s.proposed),
            "accepted":stats.map_or(0,|s|s.accepted),
            "replayed":stats.map_or(0,|s|s.replayed),
            "draft_inputs":stats.map_or(0,|s|s.draft_inputs),
            "evaluated_rows":a.req.tokens().len()+stats.map_or(0,|s|s.target_rows-s.consumed),
        });
        let reply = json!({"decode_s":a.decode_time.as_secs_f64(),"text":delta,"thinking":thinking,"reasoning_tokens":a.reasoning_tokens,"call":call,"finish":finish,"count":a.choices,"logs":logs,"usage":usage});
        if finish.is_some() {
            // A stop can split the last token. Never expose that hidden suffix
            // as a turn checkpoint for a visible conversation.
            if !stop && a.delivery.flushed() && (a.delivery.delivered != 0 || has_calls) {
                self.save(id, true)?;
            }
            self.retire(id, false)?;
        }
        Ok(reply)
    }
    fn handle(&mut self, mut msg: Value) -> Result<Value> {
        let id = msg["id"].as_u64().ok_or("missing request ID")?;
        match msg["op"].as_str() {
            Some("engine") => Ok(json!({
                "context_tokens":self.advertised_context,
                "program_key":self.model.key(),
                "hot_prefixes":self.hot_prefixes,
                "max_request_bytes":transport::body_limit(self.document_input),
                "device_stats":[self.model.device_stats(),self.model.second_stats()],
                "model_context_tokens":self.model.context_limit(),
                "chat_token_count":self.template.is_some(),
                "chat_family":self.model.chat_family(),
                "reasoning_levels":self.model.reasoning_levels(),
                "chat_template":self.template.is_some(),
                "controls":["prefill_progress"],
                "vulkan":self.model.vulkan_stats()
            })),
            Some("status") => Ok(
                json!({"active":self.active.len(),"idle":self.prefixes.len(),"cancelled":self.cancelled,
                "vulkan":self.model.vulkan_stats(),
                "device_stats":[self.model.device_stats(),self.model.second_stats()],
                "prefill_rows":self.prefill_rows,"decode_rows":self.decode_rows,"progressive_head":self.model.progressive_head_stats(),"capacity":self.capacity,"reserved":self.usage(None)?,
                "delivery_log_bytes":streams::LOG_BYTES}),
            ),
            Some("count") => {
                // Same renderer and tokenizer as start(), without admission,
                // a prefix lookup, prefill or any change to the live worker.
                let mut input = Input::parse(msg["input"].take())?;
                let (tokens, _) = self.chat(&mut input)?;
                Ok(json!({"prompt_tokens":tokens.len()}))
            }
            Some("start") => {
                let name = msg["response_id"]
                    .as_str()
                    .ok_or("missing response ID")?
                    .to_owned();
                let result = self.start(id, name, Input::parse(msg["input"].take())?);
                if result.is_err() {
                    self.refresh()?;
                }
                result
            }
            Some("step") => {
                let result = self.step(id, msg["rows"].as_u64().unwrap_or(1) as usize);
                if result.is_err() {
                    self.retire(id, false)?;
                }
                result
            }
            Some("close") => {
                self.retire(id, true)?;
                Ok(Value::Null)
            }
            _ => Err("unknown worker command".into()),
        }
    }
}

fn worker(
    path: &Path,
    hardware: &Hardware,
    host_limit: usize,
    hot_prefixes: bool,
    document_input: bool,
) -> Result<()> {
    let mut w = Worker::open(path, hardware, host_limit, hot_prefixes, document_input)?;
    let mut out = io::stdout().lock();
    writeln!(out, "ready")?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let reply = match w.handle(serde_json::from_str(&line?)?) {
            Ok(v) => v,
            Err(e) => json!({"error":e.to_string()}),
        };
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}
fn json_response(mut req: transport::Request, code: u16, v: Value) -> io::Result<()> {
    req.respond(code, &serde_json::to_vec(&v)?)
}
fn reject(req: transport::Request, code: u16, msg: &str) -> io::Result<()> {
    json_response(
        req,
        code,
        json!({"error":{"message":msg,"type":"invalid_request_error"}}),
    )
}
fn chunk(writer: &mut impl Write, s: &str) -> io::Result<()> {
    write!(writer, "{:x}\r\n{}\r\n", s.len(), s)?;
    writer.flush()
}
fn begin_stream(req: &mut transport::Request, extra: &str) -> io::Result<()> {
    let w = req.writer();
    write!(
        w,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-store\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n{extra}\r\n"
    )?;
    w.flush()
}
fn finish_stream(req: &mut transport::Request) -> io::Result<()> {
    req.writer().write_all(b"0\r\n\r\n")?;
    req.writer().flush()
}

fn serve_one(
    mut req: transport::Request,
    link: &Link,
    id: u64,
    name: &str,
    streams: &streams::Streams,
) -> Result<()> {
    if req.method() == "POST" && matches!(req.url(), "/v1/streams/resume" | "/v1/streams/cancel") {
        return streams.control(req, link, name);
    }
    let count = req.url() == "/v1/chat/count_tokens";
    let chat = count || req.url() == "/v1/chat/completions";
    if req.method() == "GET" && matches!(req.url(), "/v1/status" | "/v1/engine") {
        let op = if req.url() == "/v1/engine" {
            "engine"
        } else {
            "status"
        };
        let status = link.call(json!({"op":op,"id":id}), Some(&mut req), 0, None)?;
        return Ok(json_response(req, 200, status)?);
    }
    if req.method() == "GET" && req.url() == "/v1/models" {
        return Ok(json_response(
            req,
            200,
            json!({"object":"list","data":[{"id":name,"object":"model","owned_by":"local"}]}),
        )?);
    }
    if req.method() != "POST" || (!chat && req.url() != "/v1/completions") {
        return Ok(reject(req, 404, "unknown endpoint")?);
    }
    let mut input: Value = match serde_json::from_slice(req.body()) {
        Ok(v) => v,
        Err(_) => return Ok(reject(req, 400, "invalid JSON")?),
    };
    if input["model"] != name
        || chat != input["messages"].is_array()
        || chat == input["prompt"].is_string()
    {
        return Ok(reject(req, 400, "check model and request type")?);
    }
    let fields = input.as_object_mut().unwrap();
    fields.remove("model");
    let stream = match fields.remove("stream") {
        None => false,
        Some(Value::Bool(v)) => v,
        _ => return Ok(reject(req, 400, "stream must be boolean")?),
    };
    // Opt-in metadata only. Existing SSE clients keep their original
    // sequence of deltas and resumable IDs.
    let report_prefill = match fields.remove("prefill_progress") {
        None => false,
        Some(Value::Bool(v)) if stream => v,
        _ => {
            return Ok(reject(
                req,
                400,
                "prefill_progress requires a boolean and streaming",
            )?);
        }
    };
    let Some((include_usage, credit)) = streams::options(stream, fields.remove("stream_options"))
    else {
        return Ok(reject(
            req,
            400,
            "invalid stream_options or delivery_credit",
        )?);
    };
    if count {
        // Accept a copy of the normal chat request, including stream options.
        // Counting always replies with one JSON object and owns no stream.
        match link.call(
            json!({"op":"count","id":id,"input":input}),
            Some(&mut req),
            0,
            None,
        ) {
            Ok(result) => json_response(req, 200, result)?,
            Err(e) if e.to_string() == "worker exited" => reject(req, 503, "worker exited")?,
            Err(e) => reject(req, 400, &e.to_string())?,
        }
        return Ok(());
    }
    let permit = match credit {
        None => None,
        Some(n) => match streams.reserve(n) {
            Some(permit) => Some(permit),
            None => return Ok(reject(req, 429, "retained stream limit reached")?),
        },
    };
    let created = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let response_id = format!("local-{}-{created}-{id}", std::process::id());
    let start = match link.call(
        json!({"op":"start","id":id,"response_id":response_id,"input":input}),
        Some(&mut req),
        0,
        None,
    ) {
        Ok(v) => v,
        Err(e) => {
            let msg = e.to_string();
            let code = if msg == "worker exited" {
                503
            } else if msg.starts_with("admission refused") || msg == "all slots occupied" {
                429
            } else {
                400
            };
            return Ok(reject(req, code, &msg)?);
        }
    };
    let mut completion = Completion {
        id,
        response_id,
        created,
        chat,
        stream,
        include_usage,
        report_prefill,
        first: true,
        panel: start["panel"].as_u64().unwrap_or_default() as usize,
        start,
    };
    if let Some(permit) = permit {
        return streams.start(req, link, name, completion, permit);
    }
    if stream {
        begin_stream(&mut req, "")?;
    }
    loop {
        let (payloads, done) = match completion.next(&mut req, link, name, None) {
            Ok(result) => result,
            Err(e) if !stream && e.to_string() != "client disconnected" => {
                return Ok(reject(req, 500, &e.to_string())?);
            }
            Err(e) => return Err(e),
        };
        if !stream {
            return Ok(req.respond(200, payloads[0].as_bytes())?);
        }
        for payload in payloads {
            chunk(req.writer(), &format!("data: {payload}\n\n"))?;
        }
        if done {
            return Ok(finish_stream(&mut req)?);
        }
    }
}

// A worker turn can produce a delta, final usage and [DONE]. Format the
// whole turn once before its first byte is offered to a resumable client.
struct Completion {
    id: u64,
    response_id: String,
    created: u64,
    chat: bool,
    stream: bool,
    include_usage: bool,
    report_prefill: bool,
    first: bool,
    panel: usize,
    start: Value,
}
impl Completion {
    fn next(
        &mut self,
        req: &mut transport::Request,
        link: &Link,
        name: &str,
        retained: Option<&std::sync::Arc<streams::Slot>>,
    ) -> Result<(Vec<String>, bool)> {
        let (chat, stream) = (self.chat, self.stream);
        let start = &self.start;
        let object = match (chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut logs = Vec::new();
        loop {
            if !req.alive()? || retained.is_some_and(|slot| !slot.live()) {
                return Err("client disconnected".into());
            }
            let mut event = match link.call(
                json!({"id":self.id,"op":"step"}),
                Some(req),
                self.panel,
                retained,
            ) {
                Ok(v) => v,
                Err(e) if stream && e.to_string() != "client disconnected" => {
                    let error = json!({"error":{"message":e.to_string()}});
                    return Ok((vec![error.to_string()], true));
                }
                Err(e) => return Err(e),
            };
            if event["prefill"] == true {
                if self.report_prefill {
                    let mut progress = json!({
                        "model":name, "id":self.response_id, "object":object, "created":self.created,
                        "choices":[], "timings":{"prefill_processed":event["processed"],
                            "prompt_n":start["prompt_tokens"],"cache_n":start["reused"]}
                    });
                    if let Some(stats) = event.get("vulkan") {
                        progress["timings"]["vulkan"] = stats.clone();
                    }
                    return Ok((vec![progress.to_string()], false));
                }
                continue;
            }
            if retained.is_none() && !req.alive()? {
                return Err("client disconnected".into());
            }
            // Once a worker step has committed, record it even if the peer
            // disconnected during that step. Suspension never finalizes text.
            self.panel = 0;
            if start["logprobs"] == true && event["thinking"] != true {
                logs.append(
                    event["logs"]
                        .as_array_mut()
                        .ok_or("missing token probabilities")?,
                );
            }
            if !event["call"].is_null() {
                let mut item = event["call"].take();
                if !stream {
                    item.as_object_mut()
                        .ok_or("malformed tool call")?
                        .remove("index");
                }
                calls.push(item);
            }
            let delta = event["text"].as_str().ok_or("missing worker text")?;
            let done = !event["finish"].is_null();
            if event["thinking"] == true {
                reasoning.push_str(delta);
            } else {
                text.push_str(delta);
            }
            if !done && (!stream || (retained.is_none() && delta.is_empty() && calls.is_empty())) {
                continue;
            }
            let mut choice = json!({"index":0,"finish_reason":event["finish"]});
            if chat {
                let key = if stream { "delta" } else { "message" };
                choice[key] = json!({"content":text});
                if !reasoning.is_empty() {
                    choice[key]["reasoning_content"] = Value::String(reasoning);
                }
                if !calls.is_empty() {
                    choice[key]["tool_calls"] = Value::Array(calls);
                }
                if self.first {
                    choice[key]["role"] = json!("assistant");
                }
            } else {
                choice["text"] = Value::String(text);
            }
            if start["logprobs"] == true {
                choice["logprobs"] = output::probabilities(chat, logs);
            }
            self.first = false;
            let mut reply = json!({"model":name,"id":self.response_id,"object":object,"created":self.created,"choices":[choice]});
            let n = start["prompt_tokens"].as_u64().unwrap();
            let m = event["count"].as_u64().unwrap();
            let mut work = event["usage"].clone();
            work["evaluated_rows"] =
                json!(work["evaluated_rows"].as_u64().unwrap() - start["reused"].as_u64().unwrap());
            let usage = json!({
                "prompt_tokens":n,"completion_tokens":m,"total_tokens":n+m,
                "draconitic":work,
                "completion_tokens_details":{"reasoning_tokens":event["reasoning_tokens"]},
                "prompt_tokens_details":{"cached_tokens":start["reused"],"shared_kv_bytes":start["shared_kv_bytes"]}
            });
            if done && let Some(seconds) = event["decode_s"].as_f64().filter(|s| *s > 0.0 && m > 1)
            {
                reply["timings"] = json!({
                    "cache_n":start["reused"],"predicted_n":m-1,
                    "predicted_ms":seconds * 1000.,"predicted_per_second":(m-1) as f64 / seconds
                });
            }
            if !stream {
                reply["usage"] = usage;
                return Ok((vec![reply.to_string()], true));
            }
            if self.include_usage {
                reply["usage"] = Value::Null;
            }
            let mut payloads = vec![reply.to_string()];
            if done {
                if self.include_usage {
                    reply["choices"] = json!([]);
                    reply["usage"] = usage;
                    payloads.push(reply.to_string());
                }
                payloads.push("[DONE]".to_owned());
            }
            return Ok((payloads, done));
        }
    }
}

pub(super) fn run(
    path: &Path,
    port: u16,
    child: bool,
    hardware: &Hardware,
    host_limit: usize,
    hot_prefixes: bool,
    document_input: bool,
) -> Result<()> {
    if child {
        return worker(path, hardware, host_limit, hot_prefixes, document_input);
    }
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("local")
        .trim_start_matches('@')
        .to_owned();
    let server = Server::bind(port, document_input)?;
    let (a, b) = UnixStream::pair()?;
    let mut child = Command::new(std::env::current_exe()?)
        .args(std::env::args_os().skip(1))
        .arg("--worker")
        .stdin(Stdio::from(OwnedFd::from(b.try_clone()?)))
        .stdout(Stdio::from(OwnedFd::from(b)))
        .spawn()?;
    let mut socket = BufReader::new(a);
    let mut line = String::new();
    socket.read_line(&mut line)?;
    if line != "ready\n" {
        let _ = child.wait();
        return Err("failed to load model in worker".into());
    }
    let (link, dispatch) = Link::open(socket);
    eprintln!("Serving {name} at http://{}/v1", server.local_addr()?);
    let next = std::sync::atomic::AtomicU64::new(1);
    let streams = streams::Streams::default();
    std::thread::scope(|scope| {
        scope.spawn(dispatch);
        let (shutdown, stop) = std::sync::mpsc::channel();
        let cleanup = link.clone();
        let streams = &streams;
        scope.spawn(move || streams.reap(&cleanup, stop));
        // Four publishing sockets must leave a receiver for cancellation,
        // status or admission refusal. Worker capacity is still SLOTS.
        for _ in 0..=SLOTS {
            let link = link.clone();
            let (server, next, name) = (&server, &next, &name);
            scope.spawn(move || {
                while let Ok(req) = server.recv() {
                    let Ok(id) = next.fetch_update(
                        std::sync::atomic::Ordering::Relaxed,
                        std::sync::atomic::Ordering::Relaxed,
                        |n| n.checked_add(1),
                    ) else {
                        break;
                    };
                    let result = serve_one(req, &link, id, name, streams);
                    if result.is_err() {
                        let _ = link.call(json!({"op":"close","id":id}), None, 0, None);
                    }
                }
            });
        }
        drop(link);
        let status = child.wait();
        drop(shutdown);
        server.unblock();
        status
    })?;
    Err("inference worker exited".into())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn client_window_counts_rendered_input_and_reserved_completion() -> Result<()> {
        let mut input = Input::parse(json!({"messages": [], "context_tokens": 4096}))?;
        assert_eq!(input.extent(4080, 8192)?, (16, 4096));
        assert!(input.extent(4081, 8192).is_err());
        input.max_tokens = Some(2048);
        assert_eq!(input.extent(2048, 8192)?, (2048, 4096));
        assert!(input.extent(2049, 8192).is_err());
        assert!(input.extent(1, 2048).is_err());
        input.context_tokens = None;
        assert_eq!(input.extent(2049, 8192)?, (2048, 4097));
        assert!(input.extent(usize::MAX, 8192).is_err());
        Ok(())
    }

    #[test]
    fn validates_probabilities_and_unknown_fields() -> Result<()> {
        let input =
            Input::parse(json!({"prompt":"a","logprobs":2,"top_p":0.3,"logit_bias":{"5":3.0}}))?;
        assert_eq!(input.processors.top_logprobs, Some(2));
        assert_eq!(input.processors.logit_bias[&5], 3.);
        assert!(Input::parse(json!({"prompt":"a","logprobs":true})).is_err());
        assert!(Input::parse(json!({"messages":[],"top_logprobs":2})).is_err());
        assert!(Input::parse(json!({"messages":[],"logprobs":true,"top_logprobs":2})).is_ok());
        assert!(Input::parse(json!({"messages":[],"unsupported":0})).is_err());
        assert!(stop_strings(Some(json!([""]))).is_err());
        Ok(())
    }
}
