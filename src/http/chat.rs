//! Text-only Qwen chat. Delimiters are vocabulary IDs. Ordinary message text
//! cannot start a tool invocation merely by spelling a control token.
use super::{Input, Result, Worker};
use serde::de::{Deserializer, Error, MapAccess, Visitor};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

const MAX_CALL: usize = 64 << 10;

pub(super) enum Piece {
    Text,
    Boundary,
    Argument,
    Private,
    Call(Value),
}

enum Channel {
    Plain,
    Inkling,
    Header(Vec<u8>),
    Private,
    Visible,
}

pub(super) struct Chat {
    channel: Channel,
    think: [u32; 2],
    call: [u32; 2],
    enabled: bool,
    pub thinking: bool,
    budget: Option<usize>,
    separators: Option<(u32, u32)>,
    functions: BTreeMap<String, Value>,
    argument: Option<Vec<u8>>,
    pub calls: usize,
    parallel: bool,
}

fn identifier(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

fn functions(tools: Option<&Value>) -> Result<BTreeMap<String, Value>> {
    let mut functions = BTreeMap::new();
    if let Some(v) = tools {
        for spec in v.as_array().ok_or("tools must be an array")? {
            let f = &spec["function"];
            let name = f["name"].as_str().ok_or("missing function name")?;
            if spec["type"] != "function"
                || !identifier(name)
                || f.get("parameters").is_some_and(|schema| {
                    !schema.is_object()
                        || schema.get("type").is_some_and(|t| t != "object")
                        || schema.get("properties").is_some_and(|v| !v.is_object())
                })
                || functions
                    .insert(name.into(), f["parameters"]["properties"].clone())
                    .is_some()
            {
                return Err("invalid or duplicate function".into());
            }
        }
    }
    Ok(functions)
}

// The dense template only understands strings. Fold consecutive text
// fragments before rendering so a literal marker is still encoded as data.
fn dense_text(msg: &mut Value) -> Result<()> {
    if let Some(parts) = msg["content"].as_array() {
        let mut content = String::new();
        for part in parts {
            let text = part
                .as_str()
                .or_else(|| {
                    let obj = part.as_object()?;
                    if obj.len() != 2 || part["type"] != "text" {
                        return None;
                    }
                    part["text"].as_str()
                })
                .ok_or("expected text-only content parts")?;
            content.push_str(text);
        }
        msg["content"] = Value::String(content);
    }
    Ok(())
}

impl Worker {
    pub(super) fn chat(&self, input: &mut Input) -> Result<(Vec<u32>, Option<Chat>)> {
        let messages = input.messages.as_mut().ok_or("expected chat messages")?;
        if messages.as_array().is_none_or(Vec::is_empty) || input.prompt.is_some() {
            return Err("expected a nonempty chat history".into());
        }
        let q4 = self.model.is_hybrid();
        let qwen35 = matches!(self.model.chat_family(), "qwen35" | "qwen38");
        let mistral = self.model.chat_family() == "nemochonk";
        let glimmer = self.model.chat_family() == "muse-glimmer";
        let inkling = self.model.chat_family() == "inkling2_loop";
        if (mistral || glimmer || inkling) && input.tools.is_some() {
            return Err("this model currently supports text chat only".into());
        }
        let effort = input.reasoning_effort.as_deref().unwrap_or(
            if input.enable_thinking.unwrap_or(q4 || mistral || glimmer) {
                if self.model.chat_family() == "qwen38" {
                    "medium"
                } else {
                    "high"
                }
            } else {
                "off"
            },
        );
        let enabled = effort != "off";
        if input.enable_thinking.is_some_and(|v| v != enabled)
            || !self.model.reasoning_levels().contains(&effort)
            || (input.reasoning_budget_tokens.is_some() && !enabled)
        {
            return Err("unsupported or inconsistent reasoning settings".into());
        }
        if input.tool_choice.as_deref().is_some_and(|v| v != "auto")
            || (input.tools.is_none()
                && (input.tool_choice.is_some() || input.parallel_tool_calls.is_some()))
        {
            return Err("expected tools and tool_choice auto".into());
        }
        let functions = functions(input.tools.as_ref())?;
        let ids = if q4 {
            self.model
                .encode_hybrid_chat(messages, input.tools.as_ref(), effort)?
        } else {
            for msg in messages.as_array_mut().unwrap() {
                dense_text(msg)?;
                let role = msg["role"].as_str().ok_or("missing chat role")?;
                if !matches!(role, "user" | "assistant" | "system" | "tool")
                    || !(msg["content"].is_string()
                        || (role == "assistant"
                            && msg["content"].is_null()
                            && msg["tool_calls"]
                                .as_array()
                                .is_some_and(|calls| !calls.is_empty())))
                    || msg.as_object().unwrap().keys().any(|k| {
                        !matches!(
                            k.as_str(),
                            "role"
                                | "content"
                                | "tool_calls"
                                | "name"
                                | "tool_call_id"
                                | "reasoning_content"
                        )
                    })
                {
                    return Err("unsupported chat message".into());
                }
            }
            let template = self.template.as_deref().ok_or("chat requires a template")?;
            self.model
                .encode_text_chat(template, messages, input.tools.as_ref(), effort)?
        };
        if !enabled && functions.is_empty() && !inkling && !qwen35 {
            return Ok((ids, None));
        }
        let id = |s: &str| -> Result<u32> {
            self.model
                .marker_id(s)?
                .ok_or_else(|| format!("missing chat marker {s}").into())
        };
        let gemma = self.model.chat_family() == "gemma4";
        let think = if inkling {
            [id("<|content_thinking|>")?, id("<|end_message|>")?]
        } else if glimmer {
            [id("<|message|>")?, id("<|eom|>")?]
        } else if gemma {
            [id("<|channel>")?, id("<channel|>")?]
        } else if mistral {
            [id("[THINK]")?, id("[/THINK]")?]
        } else {
            [id("<think>")?, id("</think>")?]
        };
        if input.reasoning_budget_tokens.is_some()
            && input
                .processors
                .allowed_ids
                .as_ref()
                .is_some_and(|v| !v.contains(&think[1]))
        {
            return Err("allowed_ids excludes the requested reasoning boundary".into());
        }
        let call = if inkling {
            [id("<|message_model|>")?, id("<|content_text|>")?]
        } else if glimmer {
            [id("<|start|>")?, id("<|eot|>")?]
        } else if gemma {
            [id("<|tool_call>")?, id("<tool_call|>")?]
        } else if mistral {
            [id("[TOOL_CALLS]")?, id("[ARGS]")?]
        } else {
            [id("<tool_call>")?, id("</tool_call>")?]
        };
        Ok((
            ids,
            Some(Chat {
                channel: if inkling {
                    Channel::Inkling
                } else if glimmer {
                    Channel::Header(Vec::new())
                } else {
                    Channel::Plain
                },
                think,
                call,
                enabled,
                thinking: enabled && (q4 || qwen35 || self.model.chat_family() == "minicpm5_moe"),
                // A forced close halfway through a sentence must finish the
                // same separator as the template's direct-answer preamble.
                separators: if qwen35 && enabled && input.processors.allowed_ids.is_none() {
                    self.model.marker_id("Ċ")?.zip(self.model.marker_id("ĊĊ")?)
                } else {
                    None
                },
                budget: input.reasoning_budget_tokens,
                functions,
                argument: None,
                calls: 0,
                parallel: input.parallel_tool_calls.unwrap_or(true),
            }),
        ))
    }
}

impl Chat {
    pub(super) fn markers(&self) -> [u32; 4] {
        [self.think[0], self.think[1], self.call[0], self.call[1]]
    }

    pub(super) fn lookup_limit(&self, remaining: usize) -> usize {
        if self.argument.is_some() {
            return remaining.min(1);
        }
        if self.thinking
            && let Some(budget) = self.budget
        {
            return remaining.min(budget.saturating_sub(usize::from(self.separators.is_some())));
        }
        remaining
    }

    pub(super) fn close_id(&self) -> Option<u32> {
        match (self.budget, self.thinking, self.separators) {
            (Some(1), true, Some((before, _))) => Some(before),
            (Some(0), true, _) => Some(self.think[1]),
            (Some(0), false, Some((_, after))) => Some(after),
            _ => None,
        }
    }

    pub(super) fn accept(&mut self, token: u32, bytes: &[u8], response: &str) -> Result<Piece> {
        // Glimmer addresses each message to an explicit recipient. The
        // "self" channel must never enter the reply or visible reasoning.
        match &mut self.channel {
            Channel::Header(header) => {
                if token == self.think[0] {
                    let to = std::str::from_utf8(header)?.trim();
                    self.channel = match to.strip_prefix("assistant ").unwrap_or(to) {
                        "to=self" => Channel::Private,
                        "to=user" | "to=commentary" => Channel::Visible,
                        _ => return Err("unrecognized Glimmer recipient".into()),
                    };
                    self.thinking = matches!(self.channel, Channel::Private);
                } else if token == self.call[0] {
                    header.clear();
                } else if header.len() + bytes.len() <= 96 {
                    header.extend_from_slice(bytes);
                } else {
                    return Err("oversize Glimmer recipient".into());
                }
                return Ok(Piece::Boundary);
            }
            Channel::Private | Channel::Visible => {
                if token == self.think[1] || token == self.call[0] {
                    self.thinking = false;
                    self.channel = Channel::Header(Vec::new());
                    return Ok(Piece::Boundary);
                }
                if self.thinking {
                    if let Some(left) = &mut self.budget {
                        *left = left.saturating_sub(1);
                    }
                    return Ok(Piece::Private);
                }
                return Ok(Piece::Text);
            }
            Channel::Inkling => {
                if self.think.contains(&token) || self.call.contains(&token) {
                    self.thinking = token == self.think[0];
                    return Ok(Piece::Boundary);
                }
                if self.thinking
                    && let Some(left) = &mut self.budget
                {
                    *left = left.saturating_sub(1);
                }
                return Ok(Piece::Text);
            }
            Channel::Plain => {}
        }
        if self.separators.is_some() && self.close_id() == Some(token) && token != self.think[1] {
            if self.thinking {
                self.budget = Some(0);
            } else {
                self.separators = None;
            }
            return Ok(Piece::Boundary);
        }
        if let Some(buf) = &mut self.argument {
            if token == self.call[1] {
                let text = std::str::from_utf8(buf)?.trim();
                let (name, args) = parse(text, &self.functions)?;
                let i = self.calls;
                self.calls += 1;
                self.argument = None;
                return Ok(Piece::Call(
                    json!({"index":i, "id":format!("call_{response}_{i}"),
                    "type":"function", "function":{"name":name,"arguments":args.to_string()}}),
                ));
            }
            if buf.len() + bytes.len() > MAX_CALL || token == self.call[0] {
                return Err("oversized or nested tool call".into());
            }
            buf.extend_from_slice(bytes);
            return Ok(Piece::Argument);
        }
        if self.thinking {
            if token == self.think[1] {
                self.thinking = false;
                self.enabled = false;
                return Ok(Piece::Boundary);
            }
            if let Some(left) = &mut self.budget {
                *left = left.saturating_sub(1);
            }
        } else if self.enabled && token == self.think[0] {
            self.thinking = true;
            return Ok(Piece::Boundary);
        } else if self.think.contains(&token) {
            // Some models repeat a close after the budget has already
            // closed that channel. Only special IDs are protocol markers.
            return Ok(Piece::Boundary);
        } else if token == self.call[0] && !self.functions.is_empty() {
            if !self.parallel && self.calls != 0 {
                return Err("multiple calls with parallel_tool_calls disabled".into());
            }
            self.argument = Some(Vec::new());
            return Ok(Piece::Boundary);
        }
        Ok(Piece::Text)
    }

    // Arguments are buffered until the closing marker. Even the first
    // unfinished call must be visible as an error to a streaming client.
    pub(super) fn validate_finish(&self) -> Result<()> {
        if self.argument.is_some() {
            return Err("incomplete function".into());
        }
        Ok(())
    }
}

// Do not collapse repeated parameters to the last value before the client
// can validate a proposed action. Compare the decoded keys, including escapes.
fn parameters<'de, D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Value, D::Error> {
    struct Parameters;
    impl<'de> Visitor<'de> for Parameters {
        type Value = Value;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("an object with distinct parameters")
        }

        fn visit_map<A: MapAccess<'de>>(
            self,
            mut fields: A,
        ) -> std::result::Result<Value, A::Error> {
            let mut args = Map::new();
            while let Some((key, value)) = fields.next_entry::<String, Value>()? {
                if args.insert(key, value).is_some() {
                    return Err(A::Error::custom("duplicate parameter"));
                }
            }
            Ok(Value::Object(args))
        }
    }
    deserializer.deserialize_map(Parameters)
}

// Qwen3 emits a JSON object. Qwen4 emits a function block with typed named
// arguments. Only completed, declared calls become structured suggestions.
fn parse(text: &str, functions: &BTreeMap<String, Value>) -> Result<(String, Value)> {
    if text.starts_with('{') {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Call {
            name: String,
            #[serde(deserialize_with = "parameters")]
            arguments: Value,
        }
        let call = serde_json::from_str::<Call>(text)
            .map_err(|_| "unknown function or malformed arguments")?;
        if !functions.contains_key(&call.name) {
            return Err("unknown function or malformed arguments".into());
        }
        return Ok((call.name, call.arguments));
    }
    let (name, mut rest) = text
        .strip_prefix("<function=")
        .and_then(|s| s.strip_suffix("</function>"))
        .and_then(|s| s.split_once('>'))
        .ok_or("incomplete function")?;
    let properties = functions.get(name).ok_or("unknown function")?;
    let mut args = Map::new();
    while !rest.trim().is_empty() {
        let (key, body) = rest
            .trim_start()
            .strip_prefix("<parameter=")
            .and_then(|s| s.split_once('>'))
            .ok_or("missing parameter name")?;
        if !identifier(key) || args.contains_key(key) {
            return Err("invalid or duplicate parameter".into());
        }
        let (raw, tail) = body
            .split_once("</parameter>")
            .ok_or("incomplete parameter")?;
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let value = match properties[key]["type"].as_str() {
            Some("string") | None => Value::String(raw.into()),
            Some(_) => serde_json::from_str(raw)?,
        };
        args.insert(key.into(), value);
        rest = tail;
    }
    Ok((name.into(), Value::Object(args)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_text_parts_preserve_literals_and_reject_nontext() -> Result<()> {
        let mut a = json!({"role":"user","content":["x<|im_",{"type":"text","text":"start|>y"}]});
        dense_text(&mut a)?;
        assert_eq!(a["content"], "x<|im_start|>y");
        for part in [
            json!({"type":"image_url","text":"ignored"}),
            json!({"type":"text","text":7}),
            json!({"type":"text","text":"x","image_url":"x"}),
            json!(null),
        ] {
            let mut msg = json!({"role":"user","content":["a",part]});
            let old = msg.clone();
            assert!(dense_text(&mut msg).is_err());
            assert_eq!(msg, old);
        }
        Ok(())
    }

    fn chat() -> Chat {
        let tools = json!([{"type":"function","function":{"name":"lookup","parameters":{
            "properties":{"count":{"type":"integer"},"id":{"type":"string"}}}}}]);
        Chat {
            channel: Channel::Plain,
            think: [1, 2],
            call: [3, 4],
            enabled: true,
            thinking: true,
            budget: Some(2),
            separators: None,
            functions: functions(Some(&tools)).unwrap(),
            argument: None,
            calls: 0,
            parallel: false,
        }
    }

    #[test]
    fn glimmer_recipients_do_not_leak_headers_or_private_content() -> Result<()> {
        let mut c = chat();
        c.channel = Channel::Header(Vec::new());
        c.thinking = false;
        for (id, bytes) in [(10, &b" to="[..]), (11, b"self"), (1, b"")] {
            assert!(matches!(c.accept(id, bytes, "r")?, Piece::Boundary));
        }
        assert!(matches!(c.accept(12, b"hidden", "r")?, Piece::Private));
        for (id, bytes) in [
            (2, &b""[..]),
            (3, b""),
            (13, b"assistant to=user"),
            (1, b""),
        ] {
            assert!(matches!(c.accept(id, bytes, "r")?, Piece::Boundary));
        }
        assert!(matches!(c.accept(14, b"answer", "r")?, Piece::Text));
        assert!(!c.thinking);
        Ok(())
    }

    #[test]
    fn forced_header_is_consumed_once_and_repeated_control_ids_stay_hidden() -> Result<()> {
        let mut c = chat();
        c.separators = Some((6, 5));
        assert_eq!(c.lookup_limit(10), 1);
        assert!(matches!(c.accept(99, b"input", "r")?, Piece::Text));
        assert_eq!(c.close_id(), Some(6));
        assert!(matches!(c.accept(6, b"\n", "r")?, Piece::Boundary));
        assert_eq!(c.close_id(), Some(2));
        assert!(matches!(c.accept(2, b"</think>", "r")?, Piece::Boundary));
        assert_eq!(c.close_id(), Some(5));
        assert!(matches!(c.accept(5, b"\n\n", "r")?, Piece::Boundary));
        assert_eq!(c.close_id(), None);
        assert!(matches!(c.accept(2, b"</think>", "r")?, Piece::Boundary));
        assert!(matches!(c.accept(99, b"</think>", "r")?, Piece::Text));
        assert!(matches!(c.accept(5, b"\n\n", "r")?, Piece::Text));
        let mut natural = chat();
        natural.separators = Some((6, 5));
        assert!(matches!(
            natural.accept(2, b"</think>", "r")?,
            Piece::Boundary
        ));
        assert_eq!(natural.close_id(), None);
        Ok(())
    }

    #[test]
    fn markers_are_ids_and_tool_payloads_are_complete() -> Result<()> {
        let mut c = chat();
        assert_eq!(c.lookup_limit(50), 2);
        assert!(matches!(c.accept(99, b"</think>", "r")?, Piece::Text));
        assert!(matches!(c.accept(3, b"<tool_call>", "r")?, Piece::Text));
        assert_eq!(c.close_id(), Some(2));
        assert_eq!(c.lookup_limit(50), 0);
        assert!(matches!(c.accept(2, b"</think>", "r")?, Piece::Boundary));
        assert_eq!(c.close_id(), None);
        assert_eq!(c.lookup_limit(50), 50);
        assert!(matches!(c.accept(99, b"<tool_call>", "r")?, Piece::Text));
        assert!(matches!(c.accept(3, b"<tool_call>", "r")?, Piece::Boundary));
        assert_eq!(
            c.validate_finish().unwrap_err().to_string(),
            "incomplete function"
        );
        assert_eq!(c.lookup_limit(50), 1);
        let payload = "<function=lookup>\n<parameter=count>\n3\n</parameter>\n<parameter=id>\n001\n</parameter>\n</function>";
        for part in payload.as_bytes().chunks(7) {
            assert!(matches!(c.accept(8, part, "r")?, Piece::Argument));
        }
        let Piece::Call(call) = c.accept(4, b"</tool_call>", "r")? else {
            panic!()
        };
        c.validate_finish()?;
        assert_eq!(call["index"], 0);
        assert_eq!(call["function"]["name"], "lookup");
        assert_eq!(
            serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap())?,
            json!({"count":3,"id":"001"})
        );
        assert!(c.accept(3, b"<tool_call>", "r").is_err());
        c.parallel = true;
        c.accept(3, b"<tool_call>", "r")?;
        c.accept(8, b"<function=lookup>", "r")?;
        assert_eq!(
            c.validate_finish().unwrap_err().to_string(),
            "incomplete function"
        );
        Ok(())
    }

    #[test]
    fn json_and_xml_reject_unbound_or_incomplete_invocations() -> Result<()> {
        let f = chat().functions;
        let call = parse(r#"{"name":"lookup","arguments":{"id":"good"}}"#, &f)?;
        assert_eq!(call.1["id"], "good");
        for payload in [
            r#"{"name":"other","arguments":{}}"#,
            r#"{"name":"lookup","name":"lookup","arguments":{}}"#,
            r#"{"name":"lookup","arguments":{},"arguments":{}}"#,
            r#"{"name":"lookup","arguments":{"id":"good","\u0069d":"bad"}}"#,
            r#"{"name":"lookup","arguments":{},"extra":true}"#,
            r#"{"name":"lookup","arguments":[]}"#,
            r#"{"name":"lookup","arguments":{}} {}"#,
            "<function=lookup>",
            "<function=lookup><parameter=x>abc</function>",
            "<function=lookup><parameter=id>one</parameter><parameter=id>two</parameter></function>",
        ] {
            assert!(parse(payload, &f).is_err());
        }
        Ok(())
    }
}
