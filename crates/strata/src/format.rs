//! The strata container.
//!
//! ```text
//! [magic "STRATA01"][u64 index length][index JSON][pad to 4096]
//! [layer 0 region][layer 1 region] ... [layer L-1 region]
//! ```
//!
//! Layer regions are global: all tensors' layer-0 segments, then all layer-1 segments, and so on.
//! Any byte prefix that ends on a layer boundary is therefore a complete, lower-precision copy of
//! every tensor, and a reader wanting precision k reads exactly the first k regions.
//!
//! A tensor's segment in a layer is `[u32 payload length per chunk][payloads]`. Tensors stored
//! verbatim ("raw" codec: small, non-float or explicitly exact) put their bytes in layer 0.

use crate::ebp::{self, FloatFmt, Plan};
use crate::json::Json;
use crate::num::DType;
use crate::sys::{self, Mmap};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const MAGIC: &[u8; 8] = b"STRATA01";
pub const ALIGN: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Raw,
    Ebp,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub codec: Codec,
    /// (offset within layer region, length) per layer.
    pub segments: Vec<(u64, u64)>,
    /// Signal-to-noise ratio (dB) after each layer prefix (infinite = exact).
    pub snr_db: Vec<f64>,
    /// Layer bounds of this tensor when they differ from its dtype's plan.
    pub bounds: Option<Vec<u32>>,
}

impl Entry {
    pub fn numel(&self) -> u64 {
        self.shape.iter().product()
    }
    pub fn nbytes(&self) -> u64 {
        self.numel() * self.dtype.size() as u64
    }
}

/// Options for writing.
#[derive(Clone, Debug)]
pub struct WriteOptions {
    pub plan_bf16: Plan,
    pub plan_f16: Plan,
    pub plan_f32: Plan,
    /// Tensors smaller than this, or with fewer than two dimensions, are stored verbatim.
    pub min_ebp_elems: u64,
    pub raw_1d: bool,
    /// Per-tensor layer bounds: the first entry whose name fragment the tensor name contains
    /// replaces its plan's bounds (same number of layers).
    pub tensor_bounds: Vec<(String, Vec<u32>)>,
}

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            plan_bf16: Plan::default_for(FloatFmt::of(DType::BF16).unwrap()),
            plan_f16: Plan::default_for(FloatFmt::of(DType::F16).unwrap()),
            plan_f32: Plan::default_for(FloatFmt::of(DType::F32).unwrap()),
            min_ebp_elems: 4096,
            raw_1d: true,
            tensor_bounds: Vec::new(),
        }
    }
}

impl WriteOptions {
    fn plan(&self, dt: DType) -> &Plan {
        match dt {
            DType::BF16 => &self.plan_bf16,
            DType::F16 => &self.plan_f16,
            _ => &self.plan_f32,
        }
    }
}

/// Source of tensors for the writer.
pub struct InTensor<'a> {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub data: &'a [u8],
}

fn plan_json(p: &Plan) -> Json {
    let mut m = BTreeMap::new();
    m.insert("block".into(), Json::Num(p.block as f64));
    m.insert("chunk".into(), Json::Num(p.chunk as f64));
    m.insert("seg".into(), Json::Num(p.seg as f64));
    m.insert("bounds".into(), Json::Arr(p.bounds.iter().map(|&b| Json::Num(b as f64)).collect()));
    m.insert("dmax".into(), Json::Num(p.dmax as f64));
    Json::Obj(m)
}

fn plan_from_json(j: &Json) -> Option<Plan> {
    Some(Plan {
        block: j.get("block")?.as_u64()? as usize,
        chunk: j.get("chunk")?.as_u64()? as usize,
        seg: j.get("seg")?.as_u64()? as usize,
        bounds: j.get("bounds")?.as_arr()?.iter().map(|b| b.as_u64().map(|x| x as u32)).collect::<Option<_>>()?,
        dmax: j.get("dmax")?.as_u64()? as u32,
    })
}

fn words_of(fmt: FloatFmt, data: &[u8]) -> Vec<u32> {
    if fmt.width == 16 {
        data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect()
    } else {
        data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

/// Write tensors to `path`. Layers are staged in temporary files next to the output.
pub fn write(path: &Path, tensors: &[InTensor], opts: &WriteOptions, metadata: &BTreeMap<String, String>) -> io::Result<WriteReport> {
    for dt in [DType::BF16, DType::F16, DType::F32] {
        opts.plan(dt).validate(FloatFmt::of(dt).unwrap()).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    }
    let nl = [&opts.plan_bf16, &opts.plan_f16, &opts.plan_f32].iter().map(|p| p.layers()).max().unwrap();
    let tmpdir = PathBuf::from(format!("{}.staging", path.display()));
    std::fs::create_dir_all(&tmpdir)?;
    let mut stage: Vec<BufWriter<File>> = (0..nl)
        .map(|l| File::create(tmpdir.join(format!("layer{l}"))).map(|f| BufWriter::with_capacity(1 << 22, f)))
        .collect::<io::Result<_>>()?;
    let mut lens = vec![0u64; nl];
    let mut entries = Vec::new();
    let t0 = sys::now();
    let mut raw_bytes = 0u64;
    for t in tensors {
        raw_bytes += t.data.len() as u64;
        let numel: u64 = t.shape.iter().product();
        let fmt = FloatFmt::of(t.dtype);
        let use_ebp = fmt.is_some() && numel >= opts.min_ebp_elems && !(opts.raw_1d && t.shape.len() < 2);
        let mut segs = vec![(0u64, 0u64); nl];
        let mut snr = vec![f64::INFINITY; nl];
        if !use_ebp {
            segs[0] = (lens[0], t.data.len() as u64);
            stage[0].write_all(t.data)?;
            lens[0] += t.data.len() as u64;
            entries.push(Entry { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone(), codec: Codec::Raw, segments: segs, snr_db: snr, bounds: None });
            continue;
        }
        let fmt = fmt.unwrap();
        let base = opts.plan(t.dtype);
        let own = opts.tensor_bounds.iter().find(|(n, _)| t.name.contains(n.as_str())).map(|(_, b)| b.clone()).filter(|b| *b != base.bounds);
        let owned;
        let plan = match &own {
            Some(b) => {
                owned = Plan { bounds: b.clone(), ..base.clone() };
                if b.len() != base.bounds.len() {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{}: bounds need {} entries", t.name, base.bounds.len())));
                }
                owned.validate(fmt).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{}: {e}", t.name)))?;
                &owned
            }
            None => base,
        };
        let words = words_of(fmt, t.data);
        let nchunks = words.len().div_ceil(plan.chunk);
        let results: Vec<Mutex<Option<(Vec<Vec<u8>>, Vec<f64>)>>> = (0..nchunks).map(|_| Mutex::new(None)).collect();
        sys::par_for(nchunks, |c| {
            let lo = c * plan.chunk;
            let hi = (lo + plan.chunk).min(words.len());
            let r = ebp::encode_chunk(fmt, plan, &words[lo..hi]);
            *results[c].lock().unwrap() = Some(r);
        });
        let results: Vec<(Vec<Vec<u8>>, Vec<f64>)> = results.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect();
        let sig: f64 = words.iter().map(|&w| fmt.to_f64(w)).filter(|v| v.is_finite()).map(|v| v * v).sum();
        let tl = plan.layers();
        for l in 0..tl {
            let start = lens[l];
            let mut table = Vec::with_capacity(nchunks * 4);
            for r in &results {
                table.extend_from_slice(&(r.0[l].len() as u32).to_le_bytes());
            }
            stage[l].write_all(&table)?;
            let mut len = table.len() as u64;
            for r in &results {
                stage[l].write_all(&r.0[l])?;
                len += r.0[l].len() as u64;
            }
            lens[l] += len;
            segs[l] = (start, len);
            let err: f64 = results.iter().map(|r| r.1[l]).sum();
            snr[l] = if err == 0.0 { f64::INFINITY } else { 10.0 * (sig / err).log10() };
        }
        entries.push(Entry { name: t.name.clone(), dtype: t.dtype, shape: t.shape.clone(), codec: Codec::Ebp, segments: segs, snr_db: snr, bounds: own });
    }
    for s in stage.iter_mut() {
        s.flush()?;
    }
    drop(stage);
    let encode_s = sys::now() - t0;

    // Index.
    let mut idx = BTreeMap::new();
    idx.insert("version".into(), Json::Num(VERSION as f64));
    let mut plans = BTreeMap::new();
    plans.insert("BF16".into(), plan_json(&opts.plan_bf16));
    plans.insert("F16".into(), plan_json(&opts.plan_f16));
    plans.insert("F32".into(), plan_json(&opts.plan_f32));
    idx.insert("plans".into(), Json::Obj(plans));
    let mut off = 0u64;
    let mut layers = Vec::new();
    for &l in &lens {
        let mut m = BTreeMap::new();
        m.insert("offset".into(), Json::Num(off as f64));
        m.insert("length".into(), Json::Num(l as f64));
        layers.push(Json::Obj(m));
        off += l;
    }
    idx.insert("layers".into(), Json::Arr(layers));
    let mut tj = Vec::new();
    for e in &entries {
        let mut m = BTreeMap::new();
        m.insert("name".into(), Json::Str(e.name.clone()));
        m.insert("dtype".into(), Json::Str(e.dtype.st_name().into()));
        m.insert("shape".into(), Json::Arr(e.shape.iter().map(|&s| Json::Num(s as f64)).collect()));
        m.insert("codec".into(), Json::Str(if e.codec == Codec::Raw { "raw" } else { "ebp" }.into()));
        m.insert(
            "segments".into(),
            Json::Arr(e.segments.iter().map(|&(o, l)| Json::Arr(vec![Json::Num(o as f64), Json::Num(l as f64)])).collect()),
        );
        m.insert(
            "snr_db".into(),
            Json::Arr(e.snr_db.iter().map(|&s| if s.is_finite() { Json::Num((s * 100.0).round() / 100.0) } else { Json::Null }).collect()),
        );
        if let Some(b) = &e.bounds {
            m.insert("bounds".into(), Json::Arr(b.iter().map(|&x| Json::Num(x as f64)).collect()));
        }
        tj.push(Json::Obj(m));
    }
    idx.insert("tensors".into(), Json::Arr(tj));
    idx.insert("metadata".into(), Json::Obj(metadata.iter().map(|(k, v)| (k.clone(), Json::Str(v.clone()))).collect()));
    let idx = Json::Obj(idx).to_string();

    let mut f = BufWriter::with_capacity(1 << 22, File::create(path)?);
    f.write_all(MAGIC)?;
    f.write_all(&(idx.len() as u64).to_le_bytes())?;
    f.write_all(idx.as_bytes())?;
    let hdr = 16 + idx.len() as u64;
    let data_start = hdr.div_ceil(ALIGN) * ALIGN;
    f.write_all(&vec![0u8; (data_start - hdr) as usize])?;
    f.flush()?;
    let mut f = f.into_inner().map_err(|e| e.into_error())?;
    for l in 0..nl {
        let p = tmpdir.join(format!("layer{l}"));
        let mut src = File::open(&p)?;
        io::copy(&mut src, &mut f)?;
        std::fs::remove_file(&p)?;
    }
    f.sync_all()?;
    std::fs::remove_dir(&tmpdir)?;
    let total = data_start + lens.iter().sum::<u64>();
    Ok(WriteReport { raw_bytes, layer_bytes: lens, header_bytes: data_start, total_bytes: total, encode_s })
}

#[derive(Debug)]
pub struct WriteReport {
    pub raw_bytes: u64,
    pub layer_bytes: Vec<u64>,
    pub header_bytes: u64,
    pub total_bytes: u64,
    pub encode_s: f64,
}

/// Source of a strata file's bytes: a whole-file map, or a prefix held in memory.
pub enum Backing {
    Map(Mmap),
    Bytes(Vec<u8>),
}

impl std::ops::Deref for Backing {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Backing::Map(m) => m,
            Backing::Bytes(b) => b,
        }
    }
}

pub struct Strata {
    pub data: Backing,
    pub data_start: u64,
    pub layers: Vec<(u64, u64)>,
    pub entries: Vec<Entry>,
    pub plans: BTreeMap<String, Plan>,
    pub metadata: BTreeMap<String, String>,
}

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// Parse magic and index from the start of a file. Returns (index json, data_start).
/// Layout version: 3 = chunks cut into independently decodable segments (one rANS stream each,
/// per-segment bit lengths in every layer); pair-coded layer-0 symbols; per-tensor bounds.
pub const VERSION: u64 = 3;

pub fn parse_index(head: &[u8]) -> io::Result<(Json, u64)> {
    if head.len() < 16 || &head[..8] != MAGIC {
        return Err(bad("not a strata file"));
    }
    let n = usize::try_from(u64::from_le_bytes(head[8..16].try_into().unwrap()))
        .map_err(|_| bad("index length overflow"))?;
    let index = head[16..].get(..n).ok_or_else(|| bad("truncated index"))?;
    let j = Json::parse(std::str::from_utf8(index).map_err(|e| bad(e.to_string()))?).map_err(bad)?;
    let v = j.get("version").and_then(|v| v.as_u64()).unwrap_or(0);
    if v != VERSION {
        return Err(bad(format!("strata layout version {v}; this build reads version {VERSION} (re-convert the file)")));
    }
    Ok((j, ((16 + n) as u64).checked_next_multiple_of(ALIGN).ok_or_else(|| bad("index length overflow"))?))
}

impl Strata {
    pub fn open(path: &Path) -> io::Result<Strata> {
        let m = Mmap::open(path)?;
        Self::from_backing(Backing::Map(m))
    }

    /// Read only the index and the first `k` layers into memory (what a reader that wants
    /// precision k must fetch). `k = None` reads everything.
    pub fn open_prefix(path: &Path, k: Option<usize>) -> io::Result<Strata> {
        let mut f = File::open(path)?;
        let mut head = vec![0u8; 16];
        f.read_exact(&mut head)?;
        let end = u64::from_le_bytes(head[8..16].try_into().unwrap()).checked_add(16)
            .ok_or_else(|| bad("index length overflow"))?;
        if end > f.metadata()?.len() || head[..8] != MAGIC[..] {
            return Err(bad("invalid index header"));
        }
        let n = usize::try_from(end).map_err(|_| bad("index length overflow"))?;
        head.try_reserve_exact(n - 16).map_err(|e| bad(e.to_string()))?;
        head.resize(n, 0);
        f.read_exact(&mut head[16..])?;
        let (j, ds) = parse_index(&head)?;
        let layers = parse_layers(&j)?;
        let k = k.unwrap_or(layers.len()).min(layers.len());
        let end = layers.iter().take(k).try_fold(ds, |size, &(off,len)| {
            ds.checked_add(off).and_then(|v| v.checked_add(len)).map(|v| size.max(v))
        }).ok_or_else(|| bad("prefix size overflow"))?;
        if end > f.metadata()?.len() {
            return Err(bad("truncated prefix"));
        }
        let got = head.len();
        let size = usize::try_from(end).map_err(|_| bad("prefix size overflow"))?;
        head.try_reserve_exact(size - got).map_err(|e| bad(e.to_string()))?;
        head.resize(size, 0);
        f.read_exact(&mut head[got..])?;
        Self::from_json(j, ds, Backing::Bytes(head))
    }

    pub fn from_backing(data: Backing) -> io::Result<Strata> {
        let (j, data_start) = parse_index(&data)?;
        Self::from_json(j, data_start, data)
    }

    /// `from_backing` with the index already parsed.
    fn from_json(j: Json, data_start: u64, data: Backing) -> io::Result<Strata> {
        let layers = parse_layers(&j)?;
        let mut plans = BTreeMap::new();
        if let Some(p) = j.get("plans").and_then(|p| p.as_obj()) {
            for (k, v) in p {
                plans.insert(k.clone(), plan_from_json(v).ok_or_else(|| bad("bad plan"))?);
            }
        }
        let mut entries = Vec::new();
        for t in j.get("tensors").and_then(|t| t.as_arr()).ok_or_else(|| bad("no tensors"))? {
            let name = t.get("name").and_then(|v| v.as_str()).ok_or_else(|| bad("name"))?.to_string();
            let dtype = t.get("dtype").and_then(|v| v.as_str()).and_then(DType::from_st_name).ok_or_else(|| bad("dtype"))?;
            let shape = t.get("shape").and_then(|v| v.as_arr()).ok_or_else(|| bad("shape"))?.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
            let codec = match t.get("codec").and_then(|v| v.as_str()) {
                Some("raw") => Codec::Raw,
                Some("ebp") => Codec::Ebp,
                _ => return Err(bad("codec")),
            };
            let segments = t
                .get("segments")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| bad("segments"))?
                .iter()
                .map(|s| {
                    let a = s.as_arr().filter(|a| a.len() == 2).ok_or_else(|| bad("segment extent"))?;
                    Ok((a[0].as_u64().ok_or_else(|| bad("segment offset"))?,
                        a[1].as_u64().ok_or_else(|| bad("segment length"))?))
                })
                .collect::<io::Result<Vec<_>>>()?;
            let snr_db = t
                .get("snr_db")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().map(|x| if let Json::Num(n) = x { *n } else { f64::INFINITY }).collect())
                .unwrap_or_default();
            let bounds = t.get("bounds").and_then(|v| v.as_arr()).map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect());
            entries.push(Entry { name, dtype, shape, codec, segments, snr_db, bounds });
        }
        let mut metadata = BTreeMap::new();
        if let Some(m) = j.get("metadata").and_then(|m| m.as_obj()) {
            for (k, v) in m {
                metadata.insert(k.clone(), v.as_str().unwrap_or_default().to_string());
            }
        }
        Ok(Strata { data, data_start, layers, entries, plans, metadata })
    }

    /// Number of layers whose bytes are present.
    pub fn available_layers(&self) -> usize {
        self.layers.iter().take_while(|&&(off, len)| {
            self.data_start.checked_add(off).and_then(|v| v.checked_add(len))
                .is_some_and(|end| end <= self.data.len() as u64)
        }).count()
    }

    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }

    pub fn plan(&self, dt: DType) -> &Plan {
        &self.plans[dt.st_name()]
    }

    /// The plan a tensor was encoded with (its dtype's plan, with its own bounds if it has them).
    pub fn tensor_plan(&self, e: &Entry) -> Plan {
        let base = self.plan(e.dtype);
        match &e.bounds {
            Some(b) => Plan { bounds: b.clone(), ..base.clone() },
            None => base.clone(),
        }
    }

    fn segment(&self, e: &Entry, l: usize) -> &[u8] {
        let (o, n) = e.segments[l];
        let base = self.data_start + self.layers[l].0 + o;
        &self.data[base as usize..(base + n) as usize]
    }

    /// Decode a tensor from its first `k` layers (None: all available) into little-endian bytes of
    /// its own dtype. Chunks decode in parallel.
    pub fn read(&self, e: &Entry, k: Option<usize>) -> io::Result<Vec<u8>> {
        let mut out = vec![0u8; e.nbytes() as usize];
        self.read_into(e, k, &mut out)?;
        Ok(out)
    }

    pub fn read_into(&self, e: &Entry, k: Option<usize>, out: &mut [u8]) -> io::Result<()> {
        self.read_many_into(&mut [(e, out)], k)
    }

    /// Decode several tensors from their first `k` layers; every chunk of every tensor is one
    /// job, so small tensors do not serialise the work.
    pub fn read_many_into(&self, items: &mut [(&Entry, &mut [u8])], k: Option<usize>) -> io::Result<()> {
        struct Job<'a> {
            fmt: FloatFmt,
            plan: usize,
            lays: Vec<&'a [u8]>,
            n: usize,
            dst: usize, // pointer into the caller's buffer
            raw: Option<&'a [u8]>,
        }
        let avail = self.available_layers();
        if avail == 0 {
            return Err(bad("layer 0 not present"));
        }
        let mut plans: Vec<Plan> = Vec::new();
        let mut jobs: Vec<Job> = Vec::new();
        for (e, out) in items.iter_mut() {
            if out.len() as u64 != e.nbytes() {
                return Err(bad("output buffer size"));
            }
            let dst0 = out.as_mut_ptr() as usize;
            if e.codec == Codec::Raw {
                jobs.push(Job { fmt: FloatFmt { width: 8, mbits: 0, ebits: 0 }, plan: 0, lays: Vec::new(), n: 0, dst: dst0, raw: Some(self.segment(e, 0)) });
                continue;
            }
            let fmt = FloatFmt::of(e.dtype).unwrap();
            let plan = self.tensor_plan(e);
            let kk = k.unwrap_or(plan.layers()).min(plan.layers()).min(avail).max(1);
            let n = e.numel() as usize;
            let nchunks = n.div_ceil(plan.chunk);
            let wb = (fmt.width / 8) as usize;
            let segs: Vec<&[u8]> = (0..kk).map(|l| self.segment(e, l)).collect();
            let mut pos = vec![nchunks * 4; kk];
            let pi = plans.len();
            for c in 0..nchunks {
                let lays = (0..kk)
                    .map(|l| {
                        let len = u32::from_le_bytes(segs[l][c * 4..c * 4 + 4].try_into().unwrap()) as usize;
                        let sl = &segs[l][pos[l]..pos[l] + len];
                        pos[l] += len;
                        sl
                    })
                    .collect();
                let lo = c * plan.chunk;
                jobs.push(Job { fmt, plan: pi, lays, n: (lo + plan.chunk).min(n) - lo, dst: dst0 + lo * wb, raw: None });
            }
            plans.push(plan);
        }
        sys::par_for(jobs.len(), |j| {
            let job = &jobs[j];
            // Safety: jobs write disjoint ranges of the callers' buffers.
            if let Some(src) = job.raw {
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), job.dst as *mut u8, src.len()) };
                return;
            }
            let wb = (job.fmt.width / 8) as usize;
            let dst = unsafe { std::slice::from_raw_parts_mut(job.dst as *mut u8, job.n * wb) };
            ebp::decode_chunk_bytes(job.fmt, &plans[job.plan], &job.lays, job.n, dst);
        });
        Ok(())
    }
}

fn parse_layers(j: &Json) -> io::Result<Vec<(u64, u64)>> {
    j.get("layers")
        .and_then(|l| l.as_arr())
        .ok_or_else(|| bad("no layers"))?
        .iter()
        .map(|l| Ok((l.get("offset").and_then(|v| v.as_u64()).ok_or_else(|| bad("offset"))?, l.get("length").and_then(|v| v.as_u64()).ok_or_else(|| bad("length"))?)))
        .collect()
}
