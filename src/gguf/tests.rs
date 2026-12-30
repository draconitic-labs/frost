use super::*;
use crate::{
    checkpoint::{dense_bytes, dense_state},
    decoder::{Decoder, Source},
    device::Device,
};
use tokenizers::{Tokenizer, pre_tokenizers::byte_level::ByteLevel};

fn string(s: &str) -> Vec<u8> {
    [(s.len() as u64).to_le_bytes().as_slice(), s.as_bytes()].concat()
}

pub(crate) fn fixture(tied: bool) -> Vec<u8> {
    mixed(tied, 1, 256)
}

fn mixed(tied: bool, layers: u32, intermediate: u32) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((11 * u64::from(layers) + 3 - u64::from(tied)).to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let mut keys = 0u64;
    let mut field = |name: &str, kind: u32, data: &[u8]| {
        keys += 1;
        bytes.extend(string(name));
        bytes.extend(kind.to_le_bytes());
        bytes.extend(data);
    };
    for (key, value) in [
        ("general.architecture", "qwen3"),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen2"),
        ("tokenizer.chat_template", "test"),
    ] {
        field(key, 8, &string(value));
    }
    for (key, value) in [
        ("qwen3.block_count", layers),
        ("qwen3.context_length", 32),
        ("qwen3.embedding_length", 256),
        ("qwen3.feed_forward_length", intermediate),
        ("qwen3.attention.head_count", 2),
        ("qwen3.attention.head_count_kv", 1),
        ("qwen3.attention.key_length", 128),
        ("qwen3.attention.value_length", 128),
        ("tokenizer.ggml.eos_token_id", 258),
    ] {
        field(key, 4, &value.to_le_bytes());
    }
    field("qwen3.rope.freq_base", 6, &10000f32.to_le_bytes());
    field(
        "qwen3.attention.layer_norm_rms_epsilon",
        6,
        &1e-6f32.to_le_bytes(),
    );
    field("tokenizer.ggml.add_bos_token", 7, &[0]);
    let mut words: Vec<_> = ByteLevel::alphabet()
        .into_iter()
        .map(|v| v.to_string())
        .collect();
    words.sort();
    words.extend(["ab", "<|endoftext|>", "<|im_end|>", "<think>"].map(str::to_owned));
    let array = |kind: u32, n: u64| [kind.to_le_bytes().as_slice(), &n.to_le_bytes()].concat();
    let mut tokens = array(8, 260);
    for word in words {
        tokens.extend(string(&word));
    }
    field("tokenizer.ggml.tokens", 9, &tokens);
    let mut types = array(5, 260);
    for kind in [1u32; 257].into_iter().chain([3, 3, 4]) {
        types.extend(kind.to_le_bytes());
    }
    field("tokenizer.ggml.token_type", 9, &types);
    field(
        "tokenizer.ggml.merges",
        9,
        &[array(8, 1), string("a b")].concat(),
    );
    bytes[16..24].copy_from_slice(&keys.to_le_bytes());

    // A real mixed directory in GGML dimension order. Each encoding has
    // nonzero data and modest scales, so every projection affects the output.
    let mut data = Vec::new();
    let mut tensor = |name: &str, dims: &[u64], kind: u32| {
        bytes.extend(string(&format!("{name}.weight")));
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend((data.len() as u64).to_le_bytes());
        let (width, stride) = match kind {
            0 => (1, 4),
            1 | 30 => (1, 2),
            8 => (32, 34),
            12 => (256, 144),
            13 => (256, 176),
            14 => (256, 210),
            23 => (256, 136),
            _ => unreachable!(),
        };
        for i in 0..dims.iter().product::<u64>() / width {
            let value = if dims.len() == 1 {
                1.
            } else {
                ((i * 13 % 31) as f32 - 15.) * 0.0005
            };
            match kind {
                0 => data.extend(value.to_le_bytes()),
                1 => data.extend(half::f16::from_f32(value).to_le_bytes()),
                30 => data.extend(half::bf16::from_f32(value).to_le_bytes()),
                _ => {
                    let mut block: Vec<u8> = (0..stride).map(|j| (i * 19 + j * 23) as u8).collect();
                    let scale = if kind == 8 { 0.001 } else { 0.000003 };
                    let at = if kind == 14 { 208 } else { 0 };
                    block[at..at + 2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                    if matches!(kind, 12 | 13) {
                        block[2..4].fill(0);
                    }
                    data.extend(block);
                }
            }
        }
        data.resize(data.len().next_multiple_of(32), 0);
    };
    tensor("token_embd", &[256, 260], 8);
    if !tied {
        tensor("output", &[256, 260], 14);
    }
    tensor("output_norm", &[256], 0);
    for layer in 0..layers {
        for (role, size) in [
            ("attn_norm", 256),
            ("ffn_norm", 256),
            ("attn_q_norm", 128),
            ("attn_k_norm", 128),
        ] {
            tensor(&format!("blk.{layer}.{role}"), &[size], 0);
        }
        for (role, rows, kind) in [
            ("attn_q", 256, 12),
            ("attn_k", 128, 13),
            ("attn_v", 128, 1),
            ("attn_output", 256, 23),
            ("ffn_gate", u64::from(intermediate), 30),
            ("ffn_up", u64::from(intermediate), 0),
            ("ffn_down", 256, 14),
        ] {
            let cols = if role == "ffn_down" {
                u64::from(intermediate)
            } else {
                256
            };
            tensor(&format!("blk.{layer}.{role}"), &[cols, rows], kind);
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend(data);
    bytes
}

fn bind<'a>(file: &'a ModelFile, device: Option<&'a Device>) -> Result<Decoder<'a>> {
    Decoder::load(
        &file.config,
        Source::Gguf(Weights::open_set(&file.weights)?.on_device(device)),
    )
}

fn load(bytes: &[u8]) -> Result<ModelFile> {
    let tmp = tempfile::NamedTempFile::new()?;
    std::fs::write(tmp.path(), bytes)?;
    open(tmp.path())
}

fn run(model: &Decoder<'_>) -> Result<Vec<f32>> {
    let ids = [21, 6, 175, 77, 256];
    let mut batch = model.empty();
    let mut scores = vec![0.; ids.len() * 260];
    model.push(&mut batch, &ids, Some(&mut scores))?;
    assert!(scores.iter().all(|x| x.is_finite()));
    assert!(scores.windows(2).any(|w| w[0] != w[1]));
    let mut serial = model.empty();
    for (&id, row) in ids.iter().zip(scores.chunks_exact(260)) {
        model.push(&mut serial, &[id], None)?;
        assert_eq!(model.logits(&serial)?, row);
    }
    let saved = dense_bytes(&batch)?;
    assert_eq!(saved, dense_bytes(&serial)?);
    let mut restored = dense_state(model, ids.len(), &saved)?;
    assert!(model.push(&mut restored, &[0, 260], None).is_err());
    assert!(model.push(&mut restored, &[0], Some(&mut [1.; 4])).is_err());
    assert_eq!(saved, dense_bytes(&restored)?);
    model.push(&mut restored, &[19], None)?;
    model.push(&mut serial, &[19], None)?;
    assert_eq!(dense_bytes(&restored)?, dense_bytes(&serial)?);
    Ok(scores)
}

#[test]
fn standalone_bpe_mixed_weights_and_tied_or_separate_output() -> Result<()> {
    for tied in [true, false] {
        let bytes = fixture(tied);
        let file = load(&bytes)?;
        assert_eq!(file.stops, [258, 257]);
        assert_eq!(file.template.as_deref(), Some("test"));
        let tokenizer = Tokenizer::from_bytes(&file.tokenizer)?;
        assert_eq!(
            tokenizer.encode("ab<think><|im_end|>", false)?.get_ids(),
            [256, 259, 258]
        );
        let ids = tokenizer.encode("🌍 café", false)?;
        assert_eq!(tokenizer.decode(ids.get_ids(), false)?, "🌍 café");
        let model = bind(&file, None)?;
        assert_eq!(model.cfg.tie_word_embeddings, tied);
        run(&model)?;
        assert_eq!(file.digest, load(&bytes)?.digest);
        let mut other = bytes.clone();
        *other.last_mut().unwrap() ^= 1;
        assert_ne!(file.digest, load(&other)?.digest);
    }
    Ok(())
}

#[test]
fn reject_unrepresentable_metadata_and_tensor_layouts() -> Result<()> {
    let bytes = fixture(false);
    for (name, offset) in [
        ("general.architecture", 12),
        ("qwen3.attention.value_length", 4),
        ("tokenizer.ggml.eos_token_id", 4),
        ("tokenizer.ggml.add_bos_token", 4),
        ("tokenizer.ggml.merges", 24),
        ("blk.0.attn_k.weight", 4),
        ("blk.0.ffn_up.weight", 21),
    ] {
        let mut broken = bytes.clone();
        let at = broken
            .windows(name.len())
            .position(|w| w == name.as_bytes())
            .unwrap()
            + name.len()
            + offset;
        broken[at] ^= 1;
        let result = load(&broken).and_then(|f| bind(&f, None).map(|_| ()));
        assert!(result.is_err(), "{name}");
    }
    let truncated = load(&bytes[..bytes.len() - 32])?;
    assert!(bind(&truncated, None).is_err());
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_and_cpu_mixed_projection_panels_match() -> Result<()> {
    let gpu = Device::new(0, 16 << 20)?;
    let file = load(&fixture(false))?;
    let host = run(&bind(&file, None)?)?;
    let device = run(&bind(&file, Some(&gpu))?)?;
    assert_eq!(host, device);
    assert!(gpu.stats().launches >= 8);
    Ok(())
}

#[test]
fn resident_gguf_geometry_is_checked_without_a_device() -> Result<()> {
    let mut bytes = fixture(true);
    let file = load(&bytes)?;
    let mut host = bind(&file, None)?;
    assert!(host.supports_resident_gguf());
    assert_eq!(host.head.data.len(), 260 * 8 * 34);
    assert!(host.prepare_cuda(true, &Default::default(), 0).is_err());
    assert!(!host.uses_bf16_kv());
    // Q4_0 fits inside the original F16 extent. It is valid GGUF and
    // supported on the host, but has no resident projection kernel.
    let name = b"blk.0.attn_v.weight";
    let at = bytes.windows(name.len()).position(|w| w == name).unwrap() + name.len() + 4 + 2 * 8;
    bytes[at..at + 4].copy_from_slice(&2u32.to_le_bytes());
    let unsupported = load(&bytes)?;
    assert!(!bind(&unsupported, None)?.supports_resident_gguf());
    Ok(())
}

#[test]
#[ignore = "requires two CUDA devices"]
fn native_gguf_preserves_pages_across_panels_and_split() -> Result<()> {
    use crate::engine::{Claim, Model, Placement, Program};
    use crate::sampling::TopKPolicy;
    let tmp = tempfile::NamedTempFile::new()?;
    std::fs::write(tmp.path(), mixed(false, 2, 512))?;
    let device = Placement::Cuda {
        ordinal: 0,
        weight_bytes: 16 << 20,
    };
    let open = |program, split| Model::open_program(tmp.path(), device, None, split, program);
    let reference = open(Program::Reference, None)?;
    let auto = open(Program::Auto, None)?;
    assert_eq!(auto.key(), reference.key());
    assert!(!auto.uses_bf16_kv());
    let tiny = Placement::Cuda {
        ordinal: 0,
        weight_bytes: 1,
    };
    assert!(Model::open_program(tmp.path(), tiny, None, None, Program::Native).is_err());
    let mut native = open(Program::Native, None)?;
    let mut split = open(Program::Native, Some((1, 1)))?;
    assert!(native.uses_bf16_kv() && !native.is_compact());
    assert_ne!(native.key(), auto.key());
    assert_ne!(split.key(), native.key());
    let policy = TopKPolicy::new(1, 0., 9)?;
    let ids: Vec<_> = (0..16).map(|n| (n * 71 + 7) % 260).collect();
    let mut one = native.request(policy)?;
    let mut scores = vec![0.; ids.len() * 260];
    native.push_scored(&mut one, &ids, &mut scores)?;
    assert!(scores.iter().all(|v| v.is_finite()));
    let mut serial = native.request(policy)?;
    for (&id, row) in ids.iter().zip(scores.chunks_exact(260)) {
        native.push(&mut serial, &[id])?;
        assert_eq!(native.scores(&mut serial)?, row);
    }
    let saved = native.snapshot(&one)?;
    assert_eq!(native.snapshot(&serial)?, saved);
    assert!(reference.restore(&saved).is_err());
    assert!(split.restore(&saved).is_err());
    let mut root = split.request(policy)?;
    let mut actual = vec![0.; scores.len()];
    split.push_scored(&mut root, &ids, &mut actual)?;
    assert_eq!(scores, actual);
    let parent = split.snapshot(&root)?;
    let mut child = split.fork(&root, policy)?;
    let usage = split.allocation(
        &[
            Claim {
                state: Some(&root),
                extent: 16,
                idle: true,
                host_extra: 0,
            },
            Claim {
                state: Some(&child),
                extent: 17,
                idle: false,
                host_extra: 0,
            },
        ],
        0,
    )?;
    let page = 16 * 128 * 4;
    assert_eq!(usage.shared_kv, 2 * page);
    assert_eq!(usage.cuda, [3 * page, 3 * page]);
    let mut limit = split.capacity()?;
    assert!(split.reserve(&limit, &usage).is_ok());
    limit.host = usage.host - 1;
    assert!(split.reserve(&limit, &usage).is_err());
    limit.host = usage.host;
    limit.cuda[1] = usage.cuda[1] - 1;
    assert!(split.reserve(&limit, &usage).is_err());
    let mut restored = split.restore(&parent)?;
    for state in [&mut child, &mut restored] {
        split.push(state, &[6, 17, 21, 37, 135])?;
    }
    assert_eq!(split.snapshot(&child)?, split.snapshot(&restored)?);
    assert_eq!(split.snapshot(&root)?, parent);
    assert_eq!(split.device_stats().unwrap().dense_relay_panels, 3);
    assert_eq!(split.second_stats().unwrap().dense_stage_panels, 3);
    if std::env::var("DRACONITIC_CUDA_GRAPHS").as_deref() == Ok("1") {
        assert!(split.device_stats().unwrap().dense_graph_replays > 0);
        assert!(split.second_stats().unwrap().dense_graph_replays > 0);
    }
    // A resident GGUF keeps its direct full-support categorical sampler.
    // Sharing compact KV handling must not select the Q8 Gumbel stream.
    let ops = crate::sampling::Processors {
        frequency_penalty: 0.3,
        top_logprobs: Some(2),
        allowed_ids: Some((0..250).collect()),
        ..Default::default()
    };
    let policy = TopKPolicy::new(260, 0.8, 782)?;
    let mut a = split.fork(&root, policy)?;
    let mut b = split.fork(&root, policy)?;
    let mut samples = (0..5)
        .map(|_| split.sample_next(&mut a, &ops, None))
        .collect::<Result<Vec<_>>>()?;
    let proposals: Vec<_> = samples[1..4].iter().map(|s| s.token).collect();
    assert_eq!(
        split.sample_next(&mut b, &ops, None)?.token,
        samples.remove(0).token
    );
    assert_eq!(split.verify_samples(&mut b, &proposals, 4, &ops)?, samples);
    assert_eq!(split.snapshot(&a)?, split.snapshot(&b)?);
    let mut streamed = Vec::new();
    split.write_snapshot(&b, &mut streamed)?;
    assert_eq!(
        split.snapshot(&split.restore(&streamed)?)?,
        split.snapshot(&a)?
    );
    Ok(())
}

#[test]
fn mixed_recurrent_state_checks_lengths_and_values() -> Result<()> {
    let file = load(&fixture(true))?;
    let mut model = bind(&file, None)?;
    let cfg = &mut model.cfg;
    cfg.model_type = "qwen35".into();
    cfg.num_hidden_layers = 4;
    let (history, memory) = cfg.state_widths(0, 2);
    let kv = cfg.kv_width() * 2;
    let n = cfg.hidden_size + 3 * (history + memory) + 2 * kv;
    let mut b = vec![0u8; n * 4];
    for (i, word) in b.chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&(i as f32).to_le_bytes());
    }
    let restored = dense_state(&model, 2, &b)?;
    assert_eq!(dense_bytes(&restored)?, b);
    assert!(dense_state(&model, 1, &b).is_err());
    assert!(dense_state(&model, 2, &b[4..]).is_err());
    let last = b.len() - 4;
    b[last..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(dense_state(&model, 2, &b).is_err());
    Ok(())
}
