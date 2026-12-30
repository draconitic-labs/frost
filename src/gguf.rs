//! Standalone and split GGUF v3 text models. Borrow weight blocks unchanged, translating
//! only metadata and tensor names into the dense decoder's contract.
use crate::{
    catalog,
    engine::Result,
    format::{Cursor, header},
    weights::{Tensor, Weights},
};
use memmap2::Mmap;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path};

#[cfg(test)]
pub(crate) mod tests;
mod tokenizer;

pub(crate) struct ModelFile {
    pub weights: Vec<Mmap>,
    pub config: Vec<u8>,
    pub tokenizer: Vec<u8>,
    pub stops: Vec<u32>,
    pub template: Option<String>,
    pub digest: [u8; 32],
}

// A numbered two-part download can be a Qwen4 + lexical table or an
// ordinary tensor split. Do not send an ordinary split to the paired loader.
pub(crate) fn architecture(path: &Path) -> Option<String> {
    use std::io::Read;
    let mut bytes = [0u8; 2048];
    let n = std::fs::File::open(path).ok()?.read(&mut bytes).ok()?;
    let (mut c, _, count) = header(&bytes[..n]).ok()?;
    for _ in 0..count {
        let key = c.string().ok()?;
        let kind = c.u32().ok()?;
        if key == "general.architecture" && kind == 8 {
            return Some(c.string().ok()?.to_owned());
        }
        c.skip(kind).ok()?;
    }
    None
}

pub(crate) fn open(path: &Path) -> Result<ModelFile> {
    let (first, file_hash) = catalog::weights(path)?;
    let (meta, tensors) = Metadata::read(&first)?;
    let arch = meta
        .optional_text("general.architecture")?
        .ok_or("missing GGUF architecture")?;
    if !matches!(
        arch,
        "qwen3"
            | "qwen35"
            | "nemochonk"
            | "minicpm5_moe"
            | "gemma4"
            | "muse-glimmer"
            | "inkling2_loop"
    ) || meta
        .optional_text("general.type")?
        .is_some_and(|t| t != "model")
        || meta
            .optional_u32("general.quantization_version")?
            .is_some_and(|v| v != 2)
        || (meta.0.contains_key("split.count") && arch != "nemochonk")
    {
        return Err(format!("unsupported GGUF architecture or file set: {arch}").into());
    }
    let (tokenizer, stops, vocab) = tokenizer::build(&meta)?;
    let config = meta.config(tensors, vocab)?;
    let template = meta
        .optional_text("tokenizer.chat_template")?
        .map(str::to_owned);
    let mut hash = Sha256::new();
    if arch == "nemochonk" {
        hash.update(b"draconitic/gguf-nemochonk/v2/mxfp4-gdp3-sdsa/");
    } else if arch == "inkling2_loop" {
        hash.update(b"draconitic/gguf-inkling2/v1/three-passes-situ/");
        hash.update(Sha256::digest(include_bytes!("../kernels/projection.ptx")));
    } else if arch == "muse-glimmer" {
        hash.update(b"draconitic/gguf-glimmer/v1/iq3s-gqa-nope/");
        hash.update(Sha256::digest(include_bytes!("../kernels/projection.ptx")));
    } else if arch == "gemma4" {
        hash.update(b"draconitic/gguf-gemma4/v1/ple-kv-share-24/");
    } else if arch == "minicpm5_moe" {
        hash.update(b"draconitic/gguf-minicpm5/v1/gated-grouped-moe/");
        hash.update(Sha256::digest(include_bytes!("../kernels/projection.ptx")));
    } else if arch == "qwen35" {
        hash.update(b"draconitic/gguf-qwen35/v1/fp32-gated-delta/rope64/");
    } else {
        hash.update(b"draconitic/gguf-qwen3/v1/fp32-kv/qwen2-bpe/");
    }
    hash.update(file_hash);
    let mut others = Vec::new();
    if arch == "nemochonk" {
        let (index, count, total) = meta.split()?;
        if index != 0 || !matches!(count, 2 | 6) || total > 4096 {
            return Err("expected first nemochonk shard".into());
        }
        let prefix = path
            .file_name()
            .and_then(|p| p.to_str())
            .and_then(|s| s.strip_suffix(&format!("-00001-of-{count:05}.gguf")))
            .ok_or("shard name does not match GGUF metadata")?;
        let mut found = tensors;
        for i in 1..count {
            let shard = path.with_file_name(format!("{prefix}-{:05}-of-{count:05}.gguf", i + 1));
            if !shard.symlink_metadata()?.is_file() {
                return Err("expected a regular GGUF shard".into());
            }
            let (part, digest) = catalog::weights(&shard)?;
            let (metadata, n) = Metadata::read(&part)?;
            if metadata.split()? != (i, count, total) || n == 0 {
                return Err(format!("wrong GGUF shard {}", i + 1).into());
            }
            found += n;
            hash.update(digest);
            others.push(part);
        }
        if found != total {
            return Err("wrong total GGUF tensor count".into());
        }
    }
    let mut weights = vec![first];
    weights.append(&mut others);
    hash.update(Sha256::digest(&config));
    hash.update(Sha256::digest(&tokenizer));
    for &stop in &stops {
        hash.update(stop.to_le_bytes());
    }
    Ok(ModelFile {
        weights,
        config,
        tokenizer,
        stops,
        template,
        digest: hash.finalize().into(),
    })
}

// Keep a checked cursor at each value. Large arrays are borrowed from the
// mapping and only interpreted by their consumer after checking type and size.
struct Metadata<'a>(BTreeMap<&'a str, (u32, Cursor<'a>)>);
impl<'a> Metadata<'a> {
    fn read(bytes: &'a [u8]) -> Result<(Self, usize)> {
        let (mut c, tensors, keys) = header(bytes)?;
        if keys > 4096 || tensors > 11 * 1024 + 3 {
            return Err("unsupported dense GGUF directory size".into());
        }
        let mut fields = BTreeMap::new();
        for _ in 0..keys {
            let name = c.string()?;
            let kind = c.u32()?;
            if name.is_empty() || fields.insert(name, (kind, c)).is_some() {
                return Err("empty or duplicate GGUF metadata key".into());
            }
            c.skip(kind)?;
        }
        Ok((Self(fields), tensors))
    }

    fn split(&self) -> Result<(usize, usize, usize)> {
        let index = self.field("split.no", 2)?.u16()? as usize;
        let count = self.field("split.count", 2)?.u16()? as usize;
        let total = self.field("split.tensors.count", 5)?.u32()? as usize;
        Ok((index, count, total))
    }

    fn field(&self, key: &str, kind: u32) -> Result<Cursor<'a>> {
        match self.0.get(key) {
            Some(&(k, c)) if k == kind => Ok(c),
            _ => Err(format!("missing or invalid GGUF metadata {key}").into()),
        }
    }

    fn optional_text(&self, key: &str) -> Result<Option<&'a str>> {
        if !self.0.contains_key(key) {
            return Ok(None);
        }
        Ok(Some(self.field(key, 8)?.string()?))
    }

    fn optional_u32(&self, key: &str) -> Result<Option<u32>> {
        if !self.0.contains_key(key) {
            return Ok(None);
        }
        Ok(Some(self.field(key, 4)?.u32()?))
    }

    fn dimension(&self, key: &str) -> Result<usize> {
        let n = self.field(key, 4)?.u32()? as usize;
        if n == 0 || n > 1 << 24 {
            return Err(format!("invalid GGUF dimension {key}").into());
        }
        Ok(n)
    }

    fn positive(&self, key: &str) -> Result<f32> {
        let n = f32::from_bits(self.field(key, 6)?.u32()?);
        if !n.is_finite() || n <= 0. {
            return Err(format!("invalid GGUF parameter {key}").into());
        }
        Ok(n)
    }

    // Text-only Gated DeltaNet + full attention. Ollama encodes the KV
    // schedule per layer. Other exporters use a scalar and append NextN.
    fn qwen35(&self, vocab: usize) -> Result<Vec<u8>> {
        let n = self.dimension("qwen35.embedding_length")?;
        let depth = self.dimension("qwen35.block_count")?;
        let next = self
            .optional_u32("qwen35.nextn_predict_layers")?
            .unwrap_or(0) as usize;
        let layers = depth
            .checked_sub(next)
            .ok_or("invalid qwen35 NextN count")?;
        let heads = self.dimension("qwen35.attention.head_count")?;
        let ffn = self.dimension("qwen35.feed_forward_length")?;
        let values = self.dimension("qwen35.ssm.time_step_rank")?;
        let tied = match (layers, n, heads, ffn, values) {
            (32, 2560, 16, 9216, 32) => true,
            (64, 5120, 24, 17408, 48) => false,
            _ => return Err("unsupported qwen35 text geometry".into()),
        };
        let kv_key = "qwen35.attention.head_count_kv";
        let kv_valid = match self.0.get(kv_key).copied() {
            Some((4, mut c)) => c.u32()? == 4,
            Some((9, mut c)) => {
                matches!(c.u32()?, 4 | 5)
                    && c.count()? == layers
                    && (0..layers).all(|i| c.u32().ok() == Some(if i % 4 == 3 { 4 } else { 0 }))
            }
            _ => false,
        };
        if !kv_valid
            || vocab != 248_320
            || next > 1
            || self.dimension("qwen35.attention.key_length")? != 256
            || self.dimension("qwen35.attention.value_length")? != 256
            || self.dimension("qwen35.rope.dimension_count")? != 64
            || self.dimension("qwen35.full_attention_interval")? != 4
            || self.dimension("qwen35.ssm.conv_kernel")? != 4
            || self.dimension("qwen35.ssm.group_count")? != 16
            || self.dimension("qwen35.ssm.state_size")? != 128
            || self.dimension("qwen35.ssm.inner_size")? != 128 * values
            || self
                .optional_text("qwen35.rope.scaling.type")?
                .is_some_and(|s| s != "none")
            || self.0.keys().any(|k| {
                k.starts_with("qwen35.attention.sliding") || k.starts_with("qwen35.expert")
            })
            || self.0.contains_key("qwen35.ssm.v_head_reordered")
                && !self.field("qwen35.ssm.v_head_reordered", 7)?.boolean()?
        {
            return Err("unsupported qwen35 attention, SSM or rotary layout".into());
        }
        Ok(serde_json::to_vec(&json!({
            "model_type":"qwen35","hidden_act":"silu","attention_bias":false,
            "hidden_size":n,"intermediate_size":ffn,"num_hidden_layers":layers,
            "vocab_size":vocab,"tie_word_embeddings":tied,"num_attention_heads":heads,
            "num_key_value_heads":4,"head_dim":256,
            "max_position_embeddings":self.dimension("qwen35.context_length")?,
            "rms_norm_eps":self.positive("qwen35.attention.layer_norm_rms_epsilon")?,
            "rope_theta":self.positive("qwen35.rope.freq_base")?,
        }))?)
    }

    fn nemochonk(&self, vocab: usize) -> Result<Vec<u8>> {
        let dim = |k: &str| self.dimension(&format!("nemochonk.{k}"));
        let layers = dim("block_count")?;
        let n = dim("embedding_length")?;
        let heads = dim("attention.head_count")?;
        let groups = dim("ssm.group_count")?;
        let latent = dim("moe_latent_size")?;
        let (bias, parts, total) = match (layers, n, heads, groups, latent) {
            (40, 3072, 16, 24, 768) => ("score", 2, 1048),
            (52, 5632, 32, 40, 1536) => ("logit", 6, 1348),
            _ => return Err("unsupported nemochonk geometry".into()),
        };
        if self.split()? != (0, parts, total)
            || vocab != 262144
            || dim("vocab_size")? != vocab
            || dim("attention.head_count")? != heads
            || dim("attention.key_length")? != 256
            || dim("attention.value_length")? != 256
            || dim("attention.indexer.top_k")? != 2048
            || dim("attention.indexer.key_length")? != 128
            || dim("attention.indexer.head_count")? != heads / 4
            || dim("expert_count")? != 512
            || dim("expert_used_count")? != 10
            || dim("expert_shared_count")? != 1
            || dim("expert_gating_func")? != 2
            || !self.field("nemochonk.expert_weights_norm", 7)?.boolean()?
            || self.optional_text("nemochonk.router_bias_space")? != Some(bias)
            || self.positive("nemochonk.expert_weights_scale")? != 3.16
            || dim("ssm.inner_size")? != groups * 64
            || dim("ssm.conv_kernel")? != 4
            || dim("ssm.state_size")? != 128
            || dim("ssm.time_step_rank")? != groups
            || dim("hyper_connection.count")? != 3
            || self.0.contains_key("nemochonk.nextn_predict_layers")
            || self.0.contains_key("nemochonk.ssm.decay_min") != (layers == 52)
            || (layers == 52
                && f32::from_bits(self.field("nemochonk.ssm.decay_min", 6)?.u32()?) != -20.)
        {
            return Err("unsupported nemochonk routing, mixing or attention options".into());
        }
        for (key, ffn) in [
            ("attention.head_count_kv", false),
            ("expert_feed_forward_length", true),
        ] {
            let mut r = self.field(&format!("nemochonk.{key}"), 9)?;
            if !matches!(r.u32()?, 4 | 5) || r.count()? != layers {
                return Err("bad nemochonk layer schedule".into());
            }
            for i in 0..layers {
                let (_, routed, mqa) = crate::decoder::nemochonk::layer(layers, i);
                let expected = if ffn {
                    if routed {
                        if layers == 40 { 4096 } else { 7168 }
                    } else {
                        0
                    }
                } else {
                    usize::from(mqa)
                };
                if r.u32()? as usize != expected {
                    return Err(format!("wrong nemochonk {key} at layer {i}").into());
                }
            }
        }
        Ok(serde_json::to_vec(&json!({
            "model_type":"nemochonk","hidden_act":"relu2","attention_bias":false,
            "hidden_size":n,"intermediate_size":4*n,"num_hidden_layers":layers,
            "vocab_size":vocab,"tie_word_embeddings":false,"num_attention_heads":heads,
            "num_key_value_heads":1,"head_dim":256,"max_position_embeddings":dim("context_length")?,
            "index_norm_eps":self.positive("nemochonk.attention.layer_norm_epsilon")?,
            "rms_norm_eps":self.positive("nemochonk.attention.layer_norm_rms_epsilon")?,
            "rope_theta":self.positive("nemochonk.rope.freq_base")?
        }))?)
    }

    fn minicpm(&self, tensors: usize, vocab: usize) -> Result<Vec<u8>> {
        let dim = |k: &str| self.dimension(&format!("minicpm5_moe.{k}"));
        if tensors != 418
            || vocab != 130560
            || dim("vocab_size")? != vocab
            || dim("block_count")? != 28
            || dim("embedding_length")? != 2048
            || dim("feed_forward_length")? != 8192
            || dim("attention.head_count")? != 32
            || dim("attention.head_count_kv")? != 2
            || dim("attention.key_length")? != 128
            || dim("attention.value_length")? != 128
            || dim("expert_count")? != 160
            || dim("expert_used_count")? != 16
            || dim("expert_shared_count")? != 1
            || dim("leading_dense_block_count")? != 1
            || dim("expert_feed_forward_length")? != 512
            || !self
                .field("minicpm5_moe.expert_weights_norm", 7)?
                .boolean()?
            || self.positive("minicpm5_moe.expert_weights_scale")? != 3.66
            || dim("rope.dimension_count")? != 128
            || self.0.contains_key("minicpm5_moe.rope.scaling.type")
            || self.0.contains_key("minicpm5_moe.attention.sliding_window")
        {
            return Err("unsupported MiniCPM5 MoE layout".into());
        }
        Ok(serde_json::to_vec(&json!({
            "model_type":"minicpm5_moe","hidden_act":"silu","attention_bias":false,
            "hidden_size":2048,"intermediate_size":8192,"num_hidden_layers":28,
            "vocab_size":vocab,"tie_word_embeddings":false,"num_attention_heads":32,
            "num_key_value_heads":2,"head_dim":128,"max_position_embeddings":dim("context_length")?,
            "rms_norm_eps":self.positive("minicpm5_moe.attention.layer_norm_rms_epsilon")?,
            "rope_theta":self.positive("minicpm5_moe.rope.freq_base")?
        }))?)
    }

    fn gemma(&self, tensors: usize, vocab: usize) -> Result<Vec<u8>> {
        let dim = |k: &str| self.dimension(&format!("gemma4.{k}"));
        let mut schedule = self.field("gemma4.attention.sliding_window_pattern", 9)?;
        if tensors != 720
            || vocab != 262144
            || dim("block_count")? != 42
            || dim("embedding_length")? != 2560
            || dim("feed_forward_length")? != 10240
            || dim("attention.head_count")? != 8
            || dim("attention.head_count_kv")? != 2
            || dim("attention.key_length")? != 512
            || dim("attention.value_length")? != 512
            || dim("attention.key_length_swa")? != 256
            || dim("attention.value_length_swa")? != 256
            || dim("attention.shared_kv_layers")? != 18
            || dim("attention.sliding_window")? != 512
            || dim("embedding_length_per_layer_input")? != 256
            || dim("rope.dimension_count")? != 512
            || dim("rope.dimension_count_swa")? != 256
            || self.positive("gemma4.rope.freq_base_swa")? != 10000.
            || self.positive("gemma4.final_logit_softcapping")? != 30.
            || schedule.u32()? != 7
            || schedule.count()? != 42
        {
            return Err("unsupported Gemma 4 layout".into());
        }
        for i in 0..42 {
            if schedule.boolean()? != (i % 6 != 5) {
                return Err("unsupported Gemma 4 window schedule".into());
            }
        }
        Ok(serde_json::to_vec(&json!({
            "model_type":"gemma4","hidden_act":"gelu_pytorch_tanh","attention_bias":false,
            "hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":42,
            "vocab_size":vocab,"tie_word_embeddings":true,"num_attention_heads":8,
            "num_key_value_heads":2,"head_dim":512,"max_position_embeddings":dim("context_length")?,
            "rms_norm_eps":self.positive("gemma4.attention.layer_norm_rms_epsilon")?,
            "rope_theta":self.positive("gemma4.rope.freq_base")?
        }))?)
    }

    fn glimmer(&self, tensors: usize, vocab: usize) -> Result<Vec<u8>> {
        let dim = |k: &str| self.dimension(&format!("muse-glimmer.{k}"));
        let mut schedule = self.field("muse-glimmer.attention.sliding_window_pattern", 9)?;
        if tensors != 731
            || vocab != 202048
            || dim("block_count")? != 52
            || dim("embedding_length")? != 6656
            || dim("feed_forward_length")? != 19968
            || dim("attention.head_count")? != 32
            || dim("attention.head_count_kv")? != 2
            || dim("attention.key_length")? != 128
            || dim("attention.value_length")? != 128
            || dim("attention.sliding_window")? != 2048
            || self.positive("muse-glimmer.final_logit_softcapping")? != 20.
            || self.positive("muse-glimmer.logit_scale")? != 0.19611613
            || schedule.u32()? != 7
            || schedule.count()? != 52
        {
            return Err("unsupported Glimmer layout".into());
        }
        for i in 0..52 {
            if schedule.boolean()? != (i % 4 != 3) {
                return Err("unsupported Glimmer window schedule".into());
            }
        }
        Ok(serde_json::to_vec(&json!({
            "model_type":"muse-glimmer","hidden_act":"silu","attention_bias":false,
            "hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":52,
            "vocab_size":vocab,"tie_word_embeddings":false,"num_attention_heads":32,
            "num_key_value_heads":2,"head_dim":128,"max_position_embeddings":dim("context_length")?,
            "rms_norm_eps":self.positive("muse-glimmer.attention.layer_norm_rms_epsilon")?,
            "rope_theta":self.positive("muse-glimmer.rope.freq_base")?
        }))?)
    }

    fn inkling(&self, tensors: usize, vocab: usize) -> Result<Vec<u8>> {
        let dim = |k: &str| self.dimension(&format!("inkling2_loop.{k}"));
        let par = |k: &str| self.positive(&format!("inkling2_loop.{k}"));
        let mut schedule = self.field("inkling2_loop.attention.sliding_window_pattern", 9)?;
        if tensors != 704
            || vocab != 200058
            || dim("vocab_size_unpadded")? != vocab
            || dim("vocab_size")? != 201024
            || dim("block_count")? != 24
            || dim("embedding_length")? != 2304
            || dim("feed_forward_length")? != 1152
            || dim("attention.key_length")? != 128
            || dim("attention.value_length")? != 128
            || dim("attention.key_length_swa")? != 128
            || dim("attention.value_length_swa")? != 128
            || dim("expert_count")? != 128
            || dim("expert_used_count")? != 8
            || dim("expert_feed_forward_length")? != 1152
            || par("expert_weights_scale")? != 8.
            || dim("attention.sliding_window")? != 1024
            || dim("attention.relative_length")? != 16
            || dim("attention.relative_extent")? != 1024
            || par("attention.qk_clip")? != 22.627417
            || par("attention.relative_clip")? != 8.
            || dim("attention.log_scale_floor")? != 8192
            || par("attention.log_scale_alpha")? != 0.1
            || par("attention.layer_norm_rms_epsilon")? != 1e-6
            || dim("shortconv.l_cache")? != 4
            || dim("attn_res.block_size")? != 6
            || par("activation.situ_beta")? != 4.
            || par("activation.situ_linear_beta")? != 25.
            || dim("loop.start")? != 6
            || dim("loop.end")? != 18
            || dim("loop.count")? != 3
            || dim("loop.gate_rank")? != 64
            || self.field("inkling2_loop.loop.varying", 7)?.boolean()?
            || self.optional_u32("inkling2_loop.rope.dimension_count")? != Some(0)
            || par("final_logit_softcapping")? != 30.
            || schedule.u32()? != 7
            || schedule.count()? != 24
        {
            return Err("unsupported Inkling 2 Mini layout".into());
        }
        for (key, heads) in [("head_count", 24), ("head_count_kv", 8)] {
            let mut counts = self.field(&format!("inkling2_loop.attention.{key}"), 9)?;
            if !matches!(counts.u32()?, 4 | 5)
                || counts.count()? != 24
                || !(0..24).all(|_| counts.u32().ok() == Some(heads))
            {
                return Err("unsupported Inkling attention heads".into());
            }
        }
        for i in 0..24 {
            if schedule.boolean()? != (i % 6 != 5) {
                return Err("unsupported Inkling window schedule".into());
            }
        }
        // The shared core occupies three independent sets of history slots.
        Ok(serde_json::to_vec(&json!({
            "model_type":"inkling2_loop","hidden_act":"situ","attention_bias":false,
            "hidden_size":2304,"intermediate_size":1152,"num_hidden_layers":48,
            "vocab_size":vocab,"tie_word_embeddings":false,"num_attention_heads":24,
            "num_key_value_heads":8,"head_dim":128,"max_position_embeddings":dim("context_length")?,
            "rms_norm_eps":1e-6,"rope_theta":1.
        }))?)
    }

    fn config(&self, tensors: usize, vocab: usize) -> Result<Vec<u8>> {
        if self.optional_text("general.architecture")? == Some("inkling2_loop") {
            return self.inkling(tensors, vocab);
        }
        if self.optional_text("general.architecture")? == Some("muse-glimmer") {
            return self.glimmer(tensors, vocab);
        }
        if self.optional_text("general.architecture")? == Some("gemma4") {
            return self.gemma(tensors, vocab);
        }
        if self.optional_text("general.architecture")? == Some("minicpm5_moe") {
            return self.minicpm(tensors, vocab);
        }
        if self.optional_text("general.architecture")? == Some("nemochonk") {
            return self.nemochonk(vocab);
        }
        if self.optional_text("general.architecture")? == Some("qwen35") {
            return self.qwen35(vocab);
        }
        // Reject unimplemented model modifiers instead of silently ignoring
        // sliding attention, alternate RoPE schedules, soft caps or experts.
        for name in self.0.keys().filter_map(|s| s.strip_prefix("qwen3.")) {
            if !matches!(
                name,
                "block_count"
                    | "embedding_length"
                    | "feed_forward_length"
                    | "context_length"
                    | "attention.head_count"
                    | "attention.head_count_kv"
                    | "attention.key_length"
                    | "attention.value_length"
                    | "attention.layer_norm_rms_epsilon"
                    | "rope.freq_base"
                    | "rope.dimension_count"
                    | "rope.scaling.type"
                    | "vocab_size"
            ) {
                return Err(format!("unsupported Qwen3 GGUF field {name}").into());
            }
        }
        let layers = self.dimension("qwen3.block_count")?;
        let n = self.dimension("qwen3.embedding_length")?;
        let f = self.dimension("qwen3.feed_forward_length")?;
        let heads = self.dimension("qwen3.attention.head_count")?;
        let kv = self.dimension("qwen3.attention.head_count_kv")?;
        let d = match self.optional_u32("qwen3.attention.key_length")? {
            Some(d) => d as usize,
            None if n.is_multiple_of(heads) => n / heads,
            _ => return Err("missing GGUF attention key length".into()),
        };
        if n > 1 << 20
            || f > 1 << 20
            || layers > 1024
            || !heads.is_multiple_of(kv)
            || d == 0
            || !d.is_multiple_of(2)
            || heads.checked_mul(d).is_none_or(|w| w > 1 << 20)
            || self
                .optional_u32("qwen3.attention.value_length")?
                .is_some_and(|v| v as usize != d)
            || self
                .optional_u32("qwen3.rope.dimension_count")?
                .is_some_and(|r| r as usize != d)
            || self
                .optional_u32("qwen3.vocab_size")?
                .is_some_and(|v| v as usize != vocab)
            || self
                .optional_text("qwen3.rope.scaling.type")?
                .is_some_and(|s| s != "none")
        {
            return Err("unsupported Qwen3 GGUF geometry or rotary scaling".into());
        }
        // Eleven required tensors per block plus embedding and output norm.
        // Decoder binding checks every name and extent, including an untied head.
        let tied = tensors == 11 * layers + 2;
        if !tied && tensors != 11 * layers + 3 {
            return Err("unexpected Qwen3 GGUF tensor count".into());
        }
        Ok(serde_json::to_vec(&json!({
            "model_type": "qwen3", "hidden_act": "silu", "attention_bias": false,
            "hidden_size": n, "intermediate_size": f, "num_hidden_layers": layers,
            "vocab_size": vocab, "tie_word_embeddings": tied,
            "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": d,
            "max_position_embeddings": self.dimension("qwen3.context_length")?,
            "rms_norm_eps": self.positive("qwen3.attention.layer_norm_rms_epsilon")?,
            "rope_theta": self.positive("qwen3.rope.freq_base")?,
        }))?)
    }
}

pub(crate) fn tensor<'a>(weights: &Weights<'a>, name: &str, dims: &[usize]) -> Result<Tensor<'a>> {
    let key = match name {
        "model.embed_tokens.weight" => "token_embd.weight".to_owned(),
        "model.norm.weight" => "output_norm.weight".to_owned(),
        "lm_head.weight" => "output.weight".to_owned(),
        _ => {
            let (layer, part) = name
                .strip_prefix("model.layers.")
                .and_then(|s| s.strip_suffix(".weight"))
                .and_then(|s| s.split_once('.'))
                .ok_or("invalid dense weight name")?;
            let role = match part {
                "input_layernorm" => "attn_norm",
                "post_attention_layernorm" => "ffn_norm",
                "self_attn.q_proj" => "attn_q",
                "self_attn.k_proj" => "attn_k",
                "self_attn.v_proj" => "attn_v",
                "self_attn.o_proj" => "attn_output",
                "self_attn.q_norm" => "attn_q_norm",
                "self_attn.k_norm" => "attn_k_norm",
                "mlp.gate_proj" => "ffn_gate",
                "mlp.up_proj" => "ffn_up",
                "mlp.down_proj" => "ffn_down",
                _ => return Err(format!("unsupported dense role {part}").into()),
            };
            format!("blk.{layer}.{role}.weight")
        }
    };
    let t = weights
        .tensor(&key)
        .map_err(|_| format!("missing GGUF tensor {key}"))?;
    // The Inkling matrices include 966 pad rows outside the vocabulary.
    // Exclude them from both token lookup and all sampling paths.
    if matches!(key.as_str(), "token_embd.weight" | "output.weight")
        && dims == [2304, 200058]
        && t.dims() == [2304, 201024]
    {
        return Ok(t.first_rows(dims[1])?);
    }
    if t.dims() != dims {
        return Err(format!("unexpected GGUF shape for {key}").into());
    }
    Ok(t)
}
