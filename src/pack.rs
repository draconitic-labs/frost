//! Immutable dense packs. Validate all source shapes before writing a layer, then
//! reserve a fresh name and atomically publish the verified directory.
#[cfg(test)]
pub(crate) mod fixture;
pub(crate) mod quant;
use crate::{
    catalog,
    decoder::{Decoder, Source},
    engine::Result,
};
use memmap2::Mmap;
use safetensors::{
    Dtype, SafeTensors,
    tensor::{TensorView, serialize_to_file},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
use tokenizers::Tokenizer;

pub(crate) const INDEX: &str = "model.safetensors.index.json";
const TALON_V1: &str = "draconitic/smollm2-135m-v1";
const TALON: &str = "draconitic/smollm2-135m-v2";
// The named rank-four recipe uses the original SmolLM2-135M literal IDs.
const SMOL_TOKENIZER: &str = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c";
const FORMAT: &str = "draconitic/qwen3-e2m1-q8-v1";
#[derive(Default, Serialize, Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
    #[serde(default)]
    draconitic: Option<Manifest>,
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    format: String,
    sha256: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    correction_metric_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    diagonal_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    talon: Option<Box<Talon>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Talon {
    training_base_sha256: String,
    training_execution: String,
    program: String,
    input: String,
    output: String,
    ties: serde_json::Value,
    adapter: serde_json::Value,
}

impl Index {
    fn talon(&self) -> bool {
        self.draconitic
            .as_ref()
            .is_some_and(|m| matches!(m.format.as_str(), TALON | TALON_V1))
    }

    // A serving program has exactly two shards. Validate the operation
    // and all roles before using any path supplied by the manifest.
    fn check_talon(&self, dir: &Path) -> Result<()> {
        let m = self.draconitic.as_ref().ok_or("missing Talon manifest")?;
        let t = m.talon.as_ref().ok_or("missing Talon program")?;
        let sha = |v: &str| {
            v.len() == 64
                && v.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        };
        if !sha(&t.training_base_sha256)
            || !t.training_execution.starts_with("matrix-v2/")
            || t.program != "cpu-ordered-fma-f32-libm-f64-v1"
            || t.input != "literal-no-special-tokens"
            || t.output != "logits-f32"
            || t.ties != serde_json::json!({"lm_head.weight":"model.embed_tokens.weight"})
            || t.adapter
                != serde_json::json!({"target": "model.layers.29.self_attn.v_proj.weight",
                "a": "adapter.A", "b": "adapter.B", "rank": 4, "scale": 1})
            || m.diagonal_only
            || m.correction_metric_sha256.is_some()
            || m.sha256.keys().map(String::as_str).ne([
                "adapter.safetensors",
                "base.safetensors",
                "config.json",
                "tokenizer.json",
            ])
            || m.sha256.values().any(|v| !sha(v))
            || m.sha256["tokenizer.json"] != SMOL_TOKENIZER
            || self.weight_map.len() != 274
            || self.weight_map.iter().any(|(name, file)| {
                file != if matches!(name.as_str(), "adapter.A" | "adapter.B") {
                    "adapter.safetensors"
                } else {
                    "base.safetensors"
                }
            })
            || !["adapter.A", "adapter.B"]
                .iter()
                .all(|&key| self.weight_map.contains_key(key))
        {
            return Err("unsupported Talon program or member map".into());
        }
        // Publishing copies only listed members. Reject an override at the
        // source too, before staging could silently discard the conflict.
        if dir.join("generation_config.json").try_exists()? {
            return Err("unexpected Talon generation overrides".into());
        }
        Ok(())
    }
}

impl Manifest {
    fn check_adapter(&self, bytes: &[u8]) -> Result<()> {
        let (_, header) = SafeTensors::read_metadata(bytes)?;
        let metadata = header
            .metadata()
            .as_ref()
            .ok_or("missing Talon adapter binding")?;
        let base = &self.sha256["base.safetensors"];
        if self.format == TALON_V1 {
            if metadata.get("base_sha256") != Some(base) {
                return Err("Talon adapter belongs to a different base".into());
            }
            return Ok(());
        }
        let t = self.talon.as_ref().ok_or("missing Talon program")?;
        let binding: serde_json::Value = serde_json::from_str(
            metadata
                .get("talon_binding")
                .ok_or("missing Talon adapter binding")?,
        )?;
        if binding["base_sha256"] != *base {
            return Err("Talon adapter belongs to a different base".into());
        }
        if metadata.len() != 1
            || binding
                != serde_json::json!({
                    "base_sha256": base,
                    "config_sha256": self.sha256["config.json"],
                    "tokenizer_sha256": self.sha256["tokenizer.json"],
                    "training_base_sha256": t.training_base_sha256,
                    "training_execution": t.training_execution,
                })
        {
            return Err("Talon adapter binding disagrees with the manifest".into());
        }
        Ok(())
    }
}

/// A Talon pack carries a fixed CPU policy. An unrelated prefix must
/// never silently substitute the base and drop its trained correction.
pub fn requires_ordered_cpu(path: &Path) -> Result<bool> {
    if !path.is_dir() || !path.join(INDEX).try_exists()? {
        return Ok(false);
    }
    Ok(serde_json::from_slice::<Index>(&fs::read(path.join(INDEX))?)?.talon())
}

pub(crate) struct Shards {
    files: BTreeMap<String, Mmap>,
    index: Option<Index>,
}
pub(crate) type Tensors<'a> = BTreeMap<String, TensorView<'a>>;
impl Shards {
    pub(crate) fn open(dir: &Path) -> Result<(Self, [u8; 32])> {
        let path = dir.join(INDEX);
        if !path.try_exists()? {
            let (m, h) = catalog::weights(&dir.join("model.safetensors"))?;
            return Ok((
                Self {
                    files: BTreeMap::from([("model.safetensors".into(), m)]),
                    index: None,
                },
                h,
            ));
        }
        let bytes = fs::read(path)?;
        let index: Index = serde_json::from_slice(&bytes)?;
        if index.talon() {
            index.check_talon(dir)?;
        } else if index.draconitic.as_ref().is_some_and(|m| m.talon.is_some())
            || index.weight_map.contains_key("adapter.A")
            || index.weight_map.contains_key("adapter.B")
        {
            return Err("adapter requires a supported Talon manifest".into());
        }
        let mut hash = Sha256::new();
        hash.update(Sha256::digest(bytes));
        let mut files = BTreeMap::new();
        let mut digests = BTreeMap::new();
        for name in index.weight_map.values().collect::<BTreeSet<_>>() {
            if !name.ends_with(".safetensors") || name.contains(['/', '\\']) {
                return Err("invalid shard name".into());
            }
            let (m, h) = catalog::weights(&dir.join(name))?;
            hash.update(h);
            digests.insert(name.clone(), hex(&h));
            files.insert(name.clone(), m);
        }
        if let Some(manifest) = &index.draconitic {
            let sidecars = if index.talon() {
                manifest.check_adapter(&files["adapter.safetensors"])?;
                vec!["config.json", "tokenizer.json"]
            } else {
                sidecars(dir)?
            };
            for name in sidecars {
                digests.insert(name.into(), hex(&Sha256::digest(fs::read(dir.join(name))?)));
            }
            if !matches!(manifest.format.as_str(), FORMAT | TALON | TALON_V1)
                || manifest.sha256 != digests
            {
                return Err("unsupported or damaged model pack".into());
            }
        }
        Ok((
            Self {
                files,
                index: Some(index),
            },
            hash.finalize().into(),
        ))
    }
    pub(crate) fn packed(&self) -> bool {
        self.index
            .as_ref()
            .is_some_and(|i| i.draconitic.is_some() && !i.talon())
    }
    pub(crate) fn talon(&self) -> bool {
        self.index.as_ref().is_some_and(Index::talon)
    }
    pub(crate) fn tensors(&self) -> Result<Tensors<'_>> {
        let mut views = Tensors::new();
        for (file, mapping) in &self.files {
            for (name, view) in SafeTensors::deserialize(mapping)?.tensors() {
                if self
                    .index
                    .as_ref()
                    .is_some_and(|i| i.weight_map.get(&name) != Some(file))
                    || views.insert(name, view).is_some()
                {
                    return Err("duplicate tensor or incorrect shard assignment".into());
                }
            }
        }
        if views.is_empty()
            || self
                .index
                .as_ref()
                .is_some_and(|i| i.weight_map.len() != views.len())
        {
            return Err("incomplete tensor index".into());
        }
        Ok(views)
    }
}
pub(crate) fn hex(hash: &[u8]) -> String {
    hash.iter().map(|x| format!("{x:02x}")).collect()
}
const REQUIRED: [&str; 3] = ["config.json", "tokenizer.json", "tokenizer_config.json"];

/// Check the complete allowlist before a publisher opens any member path.
pub(crate) fn indexed_members(dir: &Path, bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let index: Index = serde_json::from_slice(bytes)?;
    if index.talon() {
        index.check_talon(dir)?;
        return Ok(index.draconitic.unwrap().sha256);
    }
    let manifest = index
        .draconitic
        .ok_or("expected an imported compact pack")?;
    let mut names: BTreeSet<_> = index.weight_map.values().map(String::as_str).collect();
    if manifest.format != FORMAT
        || manifest.talon.is_some()
        || names.is_empty()
        || names
            .iter()
            .any(|name| !name.ends_with(".safetensors") || name.contains(['/', '\\']))
    {
        return Err("invalid compact pack format or shard name".into());
    }
    names.extend(REQUIRED);
    if manifest.sha256.contains_key("generation_config.json") {
        names.insert("generation_config.json");
    }
    if names
        .into_iter()
        .ne(manifest.sha256.keys().map(String::as_str))
    {
        return Err("compact manifest and expected members disagree".into());
    }
    Ok(manifest.sha256)
}

fn sidecars(dir: &Path) -> Result<Vec<&'static str>> {
    let mut names = REQUIRED.to_vec();
    if dir.join("generation_config.json").try_exists()? {
        names.push("generation_config.json")
    }
    Ok(names)
}

pub(crate) fn validate_sidecars(dir: &Path, config: &[u8], vocab: usize) -> Result<()> {
    let tok = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let meta: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("tokenizer_config.json"))?)?;
    if tok.get_vocab(true).values().any(|&i| i as usize >= vocab)
        || meta["chat_template"].as_str().is_none_or(str::is_empty)
        || crate::engine::stops(config, dir)?
            .iter()
            .any(|&i| i as usize >= vocab)
    {
        return Err("invalid tokenizer, template or stop IDs".into());
    }
    Ok(())
}

/// Rows of F describe the positive semidefinite second moment FᵀF.
/// A diagonal is supplied directly, avoiding the quadratic matrix.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Moments {
    Diagonal(Vec<Vec<f32>>),
    Factors(Vec<Vec<Vec<f32>>>),
}

impl Moments {
    fn validate(&mut self, layers: usize, cols: usize) -> Result<()> {
        fn validate_layer(rows: &mut [Vec<f32>], cols: usize, diagonal: bool) -> Result<()> {
            if rows.is_empty()
                || rows.iter().any(|r| {
                    r.len() != cols || r.iter().any(|&x| !x.is_finite() || (diagonal && x < 0.))
                })
            {
                return Err("invalid second moment values or hidden width".into());
            }
            // A common scale cancels from every fit and the 90% comparison.
            let scale = rows.iter().flatten().map(|x| x.abs()).fold(0f32, f32::max);
            if scale > 0. {
                for x in rows.iter_mut().flatten() {
                    *x /= scale;
                }
            }
            Ok(())
        }
        match self {
            Self::Diagonal(v) if v.len() == layers => {
                for r in v {
                    validate_layer(std::slice::from_mut(r), cols, true)?;
                }
            }
            Self::Factors(v) if v.len() == layers => {
                for r in v {
                    validate_layer(r, cols, false)?;
                }
            }
            _ => return Err("second moments must cover every layer".into()),
        }
        Ok(())
    }
    fn layer(&self, i: usize) -> quant::Metric<'_> {
        match self {
            Self::Diagonal(v) => quant::Metric::Diagonal(&v[i]),
            Self::Factors(v) => quant::Metric::Factors(&v[i]),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Correction {
    None,
    Diagonal,
    Auto,
}

pub fn import(dir: &Path, dest: &Path, correct: bool) -> Result<()> {
    import_with(
        dir,
        dest,
        if correct {
            Correction::Auto
        } else {
            Correction::None
        },
        None,
    )
}

pub fn import_with(
    dir: &Path,
    dest: &Path,
    mode: Correction,
    moments: Option<&Path>,
) -> Result<()> {
    if dest.try_exists()? {
        return Err("pack destination already exists".into());
    }
    let (shards, _) = Shards::open(dir)?;
    if shards.packed() || shards.talon() {
        return Err("import requires original BF16 tensors".into());
    }
    let config = fs::read(dir.join("config.json"))?;
    let mut tensors = shards.tensors()?;
    let cfg = Decoder::load(&config, Source::Safe(tensors.clone(), false, None))?.cfg;
    if cfg.tie_word_embeddings
        && let Some(head) = tensors.remove("lm_head.weight")
        && head != tensors["model.embed_tokens.weight"]
    {
        return Err("conflicting tied output and embedding weights".into());
    }
    if cfg.model_type != "qwen3"
        || tensors.len() != cfg.num_hidden_layers * 11 + 3 - usize::from(cfg.tie_word_embeddings)
    {
        return Err("expected a complete Qwen3 text checkpoint".into());
    }
    validate_sidecars(dir, &config, cfg.vocab_size)?;
    let (metric, correction_metric_sha256) = if let Some(path) = moments {
        if mode == Correction::None {
            return Err("second moments require correction".into());
        }
        let bytes = fs::read(path)?;
        let mut m: Moments = serde_json::from_slice(&bytes)?;
        m.validate(cfg.num_hidden_layers, cfg.hidden_size)?;
        (Some(m), Some(hex(&Sha256::digest(&bytes))))
    } else {
        (None, None)
    };
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let tmp = tempfile::tempdir_in(parent)?;
    let mut index = Index::default();
    let mut hashes = BTreeMap::new();
    for name in sidecars(dir)? {
        let data = fs::read(dir.join(name))?;
        hashes.insert(name.into(), hex(&Sha256::digest(&data)));
        let path = tmp.path().join(name);
        fs::write(&path, data)?;
        fs::File::open(&path)?.sync_all()?;
    }
    for layer in 0..=cfg.num_hidden_layers {
        let last = layer == cfg.num_hidden_layers;
        let prefix = format!("model.layers.{layer}.");
        let mut packed = BTreeMap::new();
        let mut views = Tensors::new();
        for (name, t) in &tensors {
            if !(if last {
                !name.starts_with("model.layers.")
            } else {
                name.starts_with(&prefix)
            }) {
                continue;
            }
            match t.shape() {
                [_] => {
                    views.insert(name.clone(), t.clone());
                }
                [_, cols] => {
                    packed.insert(name.clone(), quant::encode(t.data(), *cols, last)?);
                }
                _ => return Err("invalid source rank".into()),
            }
        }
        // A scheduling hint only. Actual elimination always uses the bounds
        // computed from the row's own high digits and exact half scale.
        let maxima;
        if last {
            let output = if cfg.tie_word_embeddings {
                "model.embed_tokens.weight"
            } else {
                "lm_head.weight"
            };
            let data = &packed[output].0;
            maxima = quant::max_scales(data, data.len() / cfg.vocab_size)
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>();
            views.insert(
                "lm_head.max_scales".into(),
                TensorView::new(Dtype::F32, vec![cfg.hidden_size / 32], &maxima)?,
            );
        }
        let mix;
        if !last && mode != Correction::None {
            let g = format!("{prefix}mlp.gate_proj.weight");
            let u = format!("{prefix}mlp.up_proj.weight");
            let (p, ps) = &packed[&g];
            let (q, qs) = &packed[&u];
            let (width, bytes) = quant::corrections(
                cfg.hidden_size,
                tensors[&g].data(),
                tensors[&u].data(),
                (p, *ps),
                (q, *qs),
                metric
                    .as_ref()
                    .map_or(quant::Metric::Identity, |m| m.layer(layer)),
                mode == Correction::Diagonal,
            );
            mix = bytes;
            if width != 0 {
                views.insert(
                    format!("{prefix}mlp.mix"),
                    TensorView::new(Dtype::F16, vec![cfg.intermediate_size, width], &mix)?,
                );
            }
        }
        let scales: BTreeMap<_, _> = packed
            .iter()
            .map(|(name, (_, s))| (name, s.to_le_bytes()))
            .collect();
        for (name, (data, _)) in &packed {
            let rows = tensors[name].shape()[0];
            views.insert(
                name.clone(),
                TensorView::new(Dtype::U8, vec![rows, data.len() / rows], data)?,
            );
            if !last {
                views.insert(
                    format!("{name}.scale"),
                    TensorView::new(Dtype::F32, vec![1], &scales[name])?,
                );
            }
        }
        let file = format!("weights-{layer:03}.safetensors");
        for name in views.keys() {
            index.weight_map.insert(name.clone(), file.clone());
        }
        let path = tmp.path().join(&file);
        serialize_to_file(views, None, &path)?;
        let (f, h) = catalog::identified_file(&path)?;
        f.sync_all()?;
        hashes.insert(file, hex(&h));
    }
    index.draconitic = Some(Manifest {
        format: FORMAT.into(),
        sha256: hashes,
        correction_metric_sha256,
        diagonal_only: mode == Correction::Diagonal,
        talon: None,
    });
    fs::write(tmp.path().join(INDEX), serde_json::to_vec_pretty(&index)?)?;
    fs::File::open(tmp.path().join(INDEX))?.sync_all()?;
    fs::File::open(tmp.path())?.sync_all()?;
    let (check, _) = Shards::open(tmp.path())?;
    Decoder::load(&config, Source::Safe(check.tensors()?, true, None))?;
    // Some FUSE volumes reject RENAME_NOREPLACE. mkdir is
    // exclusive and rename can only replace our still-empty reservation.
    fs::create_dir(dest)?;
    if let Err(e) = fs::rename(tmp.path(), dest) {
        let _ = fs::remove_dir(dest);
        return Err(e.into());
    }
    fs::File::open(parent)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn supplied_metric_is_validated_and_bound_to_the_pack() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = fixture::write(root.path(), [1, 2, 3, 4, 5, 6, 7, 0], false, "unknown")?;
        let path = source.join("metric.json");
        let dest = source.join("weighted");
        for invalid in [
            r#"{"diagonal":[]}"#,
            r#"{"diagonal":[[1,-2]]}"#,
            r#"{"factors":[[]]}"#,
        ] {
            fs::write(&path, invalid)?;
            assert!(import_with(&source, &dest, Correction::Auto, Some(&path)).is_err());
            assert!(!dest.exists());
        }
        assert!(
            Moments::Diagonal(vec![vec![-1.; 32]])
                .validate(1, 32)
                .is_err()
        );
        let json = serde_json::to_vec(&serde_json::json!({"diagonal":[vec![1.;32]]}))?;
        fs::write(&path, &json)?;
        assert!(import_with(&source, &dest, Correction::None, Some(&path)).is_err());
        import_with(&source, &dest, Correction::Diagonal, Some(&path))?;
        let (shards, _) = Shards::open(&dest)?;
        let meta = shards.index.unwrap().draconitic.unwrap();
        assert!(meta.diagonal_only);
        assert_eq!(
            meta.correction_metric_sha256,
            Some(hex(&Sha256::digest(&json)))
        );
        Ok(())
    }
}
