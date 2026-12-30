use crate::engine::Result;
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use std::path::{Path, PathBuf};
use std::{collections::BTreeMap, fs};

// A one-layer, 32-channel Qwen3 checkpoint. A one-hot embedding and head
// implement a known token transition, with zero residual branches.
pub(crate) fn write(
    root: &Path,
    next: [usize; 8],
    compact: bool,
    unknown: &str,
) -> Result<PathBuf> {
    let cfg = serde_json::json!({
        "model_type":"qwen3","hidden_size":32,"intermediate_size":32,
        "num_attention_heads":1,"num_key_value_heads":1,"num_hidden_layers":1,
        "vocab_size":8,"max_position_embeddings":if compact {64} else {8},
        "rms_norm_eps":0.00001,"rope_theta":10000.0,"hidden_act":"silu",
        "attention_bias":false,"tie_word_embeddings":false,"eos_token_id":7
    });
    fs::write(root.join("config.json"), serde_json::to_vec(&cfg)?)?;
    fs::write(
        root.join("tokenizer_config.json"),
        br#"{"chat_template":"test"}"#,
    )?;
    tokenizers::Tokenizer::new(
        tokenizers::models::wordlevel::WordLevel::builder()
            .unk_token(unknown.to_owned())
            .build()?,
    )
    .save(root.join("tokenizer.json"), false)?;
    let norm = [0, 0x3f].repeat(32);
    let zeros = vec![0; 32 * 32 * 2];
    let mut embedding = vec![0; 8 * 32 * 2];
    let mut head = embedding.clone();
    for (i, id) in next.into_iter().enumerate() {
        embedding[2 * (32 * i + i) + 1] = 0x3f;
        head[2 * (32 * id + i) + 1] = 0x3f;
    }
    let mut tensors = BTreeMap::new();
    for stem in [
        "model.norm",
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
        "model.layers.0.self_attn.q_norm",
        "model.layers.0.self_attn.k_norm",
    ] {
        tensors.insert(
            format!("{stem}.weight"),
            TensorView::new(Dtype::BF16, vec![32], &norm)?,
        );
    }
    for stem in [
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.o",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    ] {
        tensors.insert(
            format!("model.layers.0.{stem}_proj.weight"),
            TensorView::new(Dtype::BF16, vec![32, 32], &zeros)?,
        );
    }
    tensors.insert(
        "model.embed_tokens.weight".into(),
        TensorView::new(Dtype::BF16, vec![8, 32], &embedding)?,
    );
    tensors.insert(
        "lm_head.weight".into(),
        TensorView::new(Dtype::BF16, vec![8, 32], &head)?,
    );
    serialize_to_file(tensors, None, &root.join("model.safetensors"))?;
    if compact {
        let dest = root.join("packed");
        crate::pack::import(root, &dest, false)?;
        Ok(dest)
    } else {
        Ok(root.to_owned())
    }
}
