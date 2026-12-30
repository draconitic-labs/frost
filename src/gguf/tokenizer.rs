use super::*;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

// Qwen3's qwen2 pre-tokenizer. Byte-level conversion runs after this split,
// with no automatic prefix space, BOS, EOS, or additional regex pass.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl<'a> Metadata<'a> {
    fn strings(&self, key: &str) -> Result<Vec<&'a str>> {
        let mut c = self.field(key, 9)?;
        if c.u32()? != 8 {
            return Err(format!("invalid string array {key}").into());
        }
        let len = c.count()?;
        if len > 1 << 20 {
            return Err(format!("oversize array {key}").into());
        }
        Ok((0..len)
            .map(|_| c.string())
            .collect::<std::io::Result<_>>()?)
    }
}

pub(super) fn build(meta: &Metadata<'_>) -> Result<(Vec<u8>, Vec<u32>, usize)> {
    // Tekken v15 groups numbers from the right, unlike the Qwen patterns.
    const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const MINI: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const GLIMMER: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let (pre, pattern) = match meta.optional_text("general.architecture")? {
        Some("inkling2_loop") => ("inkling2", GLIMMER),
        Some("muse-glimmer") => ("llama4", GLIMMER),
        Some("gemma4") => ("gemma4", ""),
        Some("nemochonk") => ("tekken-num3", TEKKEN),
        Some("minicpm5_moe") => ("minicpm5", MINI),
        Some("qwen35") => ("qwen35", crate::qwen::BPE_PATTERN),
        _ => ("qwen2", PATTERN),
    };
    let tekken = pre == "tekken-num3";
    let gemma = pre == "gemma4";
    let glimmer = pre == "llama4";
    let inkling = pre == "inkling2";
    if gemma {
        if meta.optional_text("tokenizer.ggml.model")? != Some("gemma4")
            || meta
                .field("tokenizer.ggml.add_space_prefix", 7)?
                .boolean()?
            || meta.optional_u32("tokenizer.ggml.eos_token_id")? != Some(1)
        {
            return Err("invalid Gemma 4 tokenizer metadata".into());
        }
    } else if meta.optional_text("tokenizer.ggml.model")? != Some("gpt2")
        || meta.optional_text("tokenizer.ggml.pre")? != Some(pre)
    {
        return Err(format!("expected byte-level BPE metadata for {pre}").into());
    }
    for key in [
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.add_prefix_space",
        "tokenizer.ggml.ignore_merges",
    ] {
        if (gemma || tekken || glimmer) && key == "tokenizer.ggml.add_bos_token" {
            if !meta.field(key, 7)?.boolean()?
                || meta.optional_u32("tokenizer.ggml.bos_token_id")?
                    != Some(if gemma {
                        2
                    } else if glimmer {
                        200000
                    } else {
                        1
                    })
            {
                return Err("expected chat BOS token".into());
            }
            continue;
        }
        if meta.0.contains_key(key) && meta.field(key, 7)?.boolean()? {
            return Err(format!("unsupported tokenizer option {key}").into());
        }
    }
    let tokens = meta.strings("tokenizer.ggml.tokens")?;
    let mut types = meta.field("tokenizer.ggml.token_type", 9)?;
    if !matches!(types.u32()?, 4 | 5) || types.count()? != tokens.len() {
        return Err("invalid GGUF token types".into());
    }
    let alphabet = ByteLevel::alphabet();
    let mut vocab = BTreeMap::new();
    let mut added = Vec::new();
    let mut ready = vec![false; tokens.len()];
    let mut kinds = Vec::with_capacity(tokens.len());
    for (id, &word) in tokens.iter().enumerate() {
        if word.is_empty() || vocab.insert(word, id).is_some() {
            return Err("empty or duplicate GGUF token".into());
        }
        let kind = types.u32()?;
        kinds.push(kind);
        match kind {
            1 => {
                let mut chars = word.chars();
                ready[id] =
                    (alphabet.contains(&chars.next().unwrap()) || gemma) && chars.next().is_none();
            }
            3 | 4 => added.push(json!({
                "id": id, "content": word, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": kind == 3,
            })),
            6 if gemma => {}
            5 => {} // Unused padding IDs are not recognized as literal control markers.
            _ => return Err("unsupported GGUF BPE token kind".into()),
        }
    }
    if gemma {
        if (0..=255u8).any(|b| {
            vocab
                .get(format!("<0x{b:02X}>").as_str())
                .is_none_or(|&i| kinds[i] != 6)
        }) || vocab.get("<bos>") != Some(&2)
            || vocab.get("<eos>") != Some(&1)
        {
            return Err("incomplete Gemma byte fallback or boundaries".into());
        }
    } else if ready.iter().filter(|&&raw| raw).count() != 256 {
        return Err("GGUF tokenizer does not cover all bytes".into());
    }
    // The Qwen3.5 vocabulary retains ordinary decode-only pieces.
    // A merge may refer forward to another known piece. Validate names
    // and kinds independently of whether a piece is reachable on input.
    let forward = pre == "qwen35" || tekken || gemma || glimmer || inkling;
    let mut merges = Vec::new();
    for pair in meta.strings("tokenizer.ggml.merges")? {
        let (a, b) = pair.split_once(' ').ok_or("invalid GGUF BPE merge")?;
        if ![a, b].iter().all(|piece| {
            vocab
                .get(piece)
                .is_some_and(|&i| ready[i] || forward && kinds[i] == 1)
        }) {
            return Err("unknown or out-of-order GGUF BPE operand".into());
        }
        let joined = format!("{a}{b}");
        let &id = vocab
            .get(joined.as_str())
            .ok_or("missing GGUF BPE result")?;
        // Tekken may list several valid splits of the same output token.
        if kinds[id] != 1 || !tekken && !gemma && !glimmer && !inkling && ready[id] {
            return Err("invalid or duplicate GGUF BPE result".into());
        }
        ready[id] = true;
        merges.push((a, b));
    }
    if !gemma
        && !inkling
        && pre != "qwen35"
        && kinds
            .iter()
            .zip(ready)
            .any(|(&kind, reachable)| kind == 1 && !reachable)
    {
        return Err("unreachable ordinary GGUF token".into());
    }
    let eos = meta.field("tokenizer.ggml.eos_token_id", 4)?.u32()?;
    let mut stops = vec![eos];
    for name in ["<|endoftext|>", "<|im_end|>"] {
        if let Some(&id) = vocab.get(name)
            && !stops.contains(&(id as u32))
        {
            stops.push(id as u32);
        }
    }
    if let Some(eot) = meta.optional_u32("tokenizer.ggml.eot_token_id")?
        && !stops.contains(&eot)
    {
        stops.push(eot);
    }
    if stops.iter().any(|&id| kinds.get(id as usize) != Some(&3)) {
        return Err("invalid GGUF stop token".into());
    }
    for key in [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.padding_token_id",
    ] {
        if meta
            .optional_u32(key)?
            .is_some_and(|id| id as usize >= tokens.len())
        {
            return Err(format!("invalid token ID {key}").into());
        }
    }
    if gemma {
        let turn = *vocab.get("<turn|>").ok_or("missing Gemma turn boundary")?;
        if !matches!(kinds[turn], 3 | 4) {
            return Err("invalid Gemma turn boundary".into());
        }
        stops.push(turn as u32);
        let data = serde_json::to_vec(&json!({
            "version":"1.0","added_tokens":added,
            "normalizer":{"type":"Replace","pattern":{"String":" "},"content":"▁"},
            "pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},
            "decoder":{"type":"Sequence","decoders":[
                {"type":"Replace","pattern":{"String":"▁"},"content":" "},
                {"type":"ByteFallback"},{"type":"Fuse"}]},
            "model":{"type":"BPE","vocab":vocab,"merges":merges,"unk_token":"<unk>","byte_fallback":true,"fuse_unk":true}
        }))?;
        return Ok((data, stops, tokens.len()));
    }
    let byte =
        json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
    let tokenizer = serde_json::to_vec(&json!({
        "version":"1.0", "normalizer":if tekken||glimmer||inkling||pre=="minicpm5"{serde_json::Value::Null}else{json!({"type":"NFC"})}, "added_tokens":added,
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{"Regex":pattern},"behavior":"Isolated","invert":false}, byte
        ]},
        "post_processor":byte, "decoder":byte,
        "model":{"type":"BPE","vocab":vocab,"merges":merges}
    }))?;
    Ok((tokenizer, stops, tokens.len()))
}
