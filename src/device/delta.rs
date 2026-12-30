use super::*;

mod grid;
pub(crate) use grid::Grid;

enum Transfer<'a> {
    Host(&'a [f32], &'a mut [f32]),
    ResidentGrid(usize),
}

/// Exactly one authoritative copy of a recurrent accumulator. Disk images contain host-order FP32.
pub(crate) enum Accumulator {
    Zero,
    Host(Vec<f32>),
    Cuda(CudaSlice<f32>),
}
const SIZE: usize = 32 * 128 * 128;
pub(crate) const PANEL_IMAGE: &str = include_str!("../../kernels/delta_panel.ptx");
const CLOSE: u32 = 311;
const PRODUCTS: u32 = 312;
const FORWARD: u32 = 313;

impl Accumulator {
    pub fn host(&mut self) -> io::Result<&mut Vec<f32>> {
        match self {
            Self::Zero => *self = Self::Host(vec![0.; SIZE]),
            Self::Cuda(m) => *self = Self::Host(m.stream().clone_dtoh(m).map_err(error)?),
            Self::Host(_) => (),
        }
        let Self::Host(m) = self else { unreachable!() };
        Ok(m)
    }
    pub fn image(&self) -> io::Result<std::borrow::Cow<'_, [f32]>> {
        Ok(match self {
            Self::Host(m) => std::borrow::Cow::Borrowed(m),
            Self::Zero => std::borrow::Cow::Owned(vec![0.; SIZE]),
            Self::Cuda(m) => std::borrow::Cow::Owned(m.stream().clone_dtoh(m).map_err(error)?),
        })
    }
    /// Read only committed records, excluding spare capacity and rejected suffixes.
    pub fn prefix_image(&self, words: usize) -> io::Result<std::borrow::Cow<'_, [f32]>> {
        Ok(match self {
            Self::Host(data) if words <= data.len() => std::borrow::Cow::Borrowed(&data[..words]),
            Self::Cuda(data) if words != 0 && words <= data.len() => std::borrow::Cow::Owned(
                data.stream()
                    .clone_dtoh(&data.slice(..words))
                    .map_err(error)?,
            ),
            _ if words == 0 => std::borrow::Cow::Borrowed(&[]),
            _ => return Err(error("invalid recurrent journal length")),
        })
    }
    pub fn device_bytes(&self) -> usize {
        if let Self::Cuda(m) = self {
            m.len() * 4
        } else {
            0
        }
    }
    pub fn host_bytes(&self) -> usize {
        if let Self::Host(v) = self {
            v.capacity() * 4
        } else {
            0
        }
    }
    fn device(&mut self, stream: &Arc<CudaStream>) -> io::Result<&mut CudaSlice<f32>> {
        if let Self::Cuda(m) = self
            && m.ordinal() != stream.context().ordinal()
        {
            self.host()?;
        }
        match self {
            Self::Zero => *self = Self::Cuda(stream.alloc_zeros(SIZE).map_err(error)?),
            Self::Host(v) => *self = Self::Cuda(stream.clone_htod(v).map_err(error)?),
            Self::Cuda(_) => (),
        }
        let Self::Cuda(m) = self else { unreachable!() };
        Ok(m)
    }
}
impl Device {
    pub(crate) fn replay_delta(&self, records: &[f32]) -> io::Result<Accumulator> {
        const RECORD: usize = 32 + 2048 + 4096;
        if records.is_empty() || !records.len().is_multiple_of(RECORD) || records.len() > SIZE {
            return Err(error("invalid recurrent journal"));
        }
        let journal = self.stream.clone_htod(records).map_err(error)?;
        let count = (records.len() / RECORD) as i32;
        let mut matrix = unsafe { self.stream.alloc::<f32>(SIZE) }.map_err(error)?;
        let cfg = LaunchConfig {
            grid_dim: (128, 32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // Every matrix entry has one writer. Journal and output share this stream with the next step.
        unsafe {
            self.stream
                .launch_builder(&self.functions[&301])
                .arg(&journal)
                .arg(&count)
                .arg(&mut matrix)
                .launch(cfg)
        }
        .map_err(error)?;
        let mut mem = self.memory.borrow_mut();
        mem.stats.activation_upload_bytes += records.len() as u64 * 4;
        mem.stats.recurrent_launches += 1;
        Ok(Accumulator::Cuda(matrix))
    }

    pub(crate) fn delta_step(
        &self,
        matrix: &mut Accumulator,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        if input.len() != 8256 || !matches!(output.len(), 4096 | 8192) {
            return Err(error("incompatible recurrent step geometry"));
        }
        let state = matrix.device(&self.stream)?;
        let mut mem = self.memory.borrow_mut();
        let m = &mut *mem;
        if m.input.len() < input.len() {
            m.input = self.stream.alloc_zeros(input.len()).map_err(error)?
        }
        if m.output.len() < 8192 {
            m.output = self.stream.alloc_zeros(8192).map_err(error)?
        }
        self.stream
            .memcpy_htod(input, &mut m.input)
            .map_err(error)?;
        let cfg = LaunchConfig {
            grid_dim: (32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.functions[&300])
                .arg(state)
                .arg(&m.input)
                .arg(&mut m.output)
                .launch(cfg)
        }
        .map_err(error)?;
        self.stream
            .memcpy_dtoh(&m.output.slice(..output.len()), output)
            .map_err(error)?;
        self.stream.synchronize().map_err(error)?;
        m.stats.recurrent_launches += 1;
        m.stats.activation_upload_bytes += input.len() as u64 * 4;
        m.stats.result_download_bytes += output.len() as u64 * 4;
        Ok(())
    }
}

pub(super) fn register(
    ctx: &Arc<CudaContext>,
    functions: &mut HashMap<u32, CudaFunction>,
) -> io::Result<()> {
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../kernels/delta_native.ptx"
        )))
        .map_err(error)?;
    functions.insert(310, module.load_function("delta_native").map_err(error)?);
    Ok(())
}

impl Device {
    pub(crate) fn enable_delta_tiles(&mut self) -> io::Result<()> {
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(PANEL_IMAGE))
            .map_err(error)?;
        for (id, name) in [
            (CLOSE, "delta_close"),
            (PRODUCTS, "delta_products"),
            (FORWARD, "delta_forward"),
        ] {
            self.functions
                .insert(id, module.load_function(name).map_err(error)?);
        }
        Ok(())
    }

    /// Keep the base and open records on their owning stage. A shared journal
    /// needs one private prefix copy on append. At a merge write a fresh pair.
    pub(crate) fn native_delta(
        &self,
        state: &mut crate::delta::native::Native,
        merge: bool,
        capacity: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        self.solve_delta(state, merge, capacity, Transfer::Host(input, output))
    }

    fn solve_delta(
        &self,
        state: &mut crate::delta::native::Native,
        merge: bool,
        capacity: usize,
        transfer: Transfer<'_>,
    ) -> io::Result<()> {
        use crate::delta::{
            RECORD, VALUE,
            native::{GRID, ROW},
        };
        let rows = match &transfer {
            Transfer::Host(input, output) => {
                if !input.len().is_multiple_of(ROW) || output.len() != input.len() / ROW * VALUE {
                    return Err(error("incompatible native recurrent buffers"));
                }
                input.len() / ROW
            }
            Transfer::ResidentGrid(n) => *n,
        };
        let fold = if merge { state.count } else { 0 };
        let start = state.count - fold;
        if rows == 0 || fold > GRID || start + rows > capacity || capacity > GRID {
            return Err(error("incompatible native recurrent geometry"));
        }
        let stream = &self.stream;
        let mut uploaded = 0;
        // A request may be transferred to an equivalent model on this same
        // ordinal. A device ID alone does not imply stream-ordered lifetimes.
        if !matches!(&*state.base, Accumulator::Zero)
            && !matches!(&*state.base, Accumulator::Cuda(m) if Arc::ptr_eq(m.stream(), stream))
        {
            uploaded += SIZE;
            let base = stream.clone_htod(&*state.base.image()?).map_err(error)?;
            state.base = Arc::new(Accumulator::Cuda(base));
        }
        let base = match &*state.base {
            Accumulator::Zero => None,
            Accumulator::Cuda(m) => Some(m),
            Accumulator::Host(_) => unreachable!(),
        };
        if state.count != 0
            && !matches!(&*state.records, Accumulator::Cuda(r) if Arc::ptr_eq(r.stream(), stream))
        {
            // A restored tail about to fold only needs its committed prefix.
            let slots = if merge { state.count } else { capacity };
            let mut buffer = stream.alloc_zeros(slots * RECORD).map_err(error)?;
            uploaded += state.count * RECORD;
            stream
                .memcpy_htod(
                    &*state.records.prefix_image(state.count * RECORD)?,
                    &mut buffer,
                )
                .map_err(error)?;
            state.records = Arc::new(Accumulator::Cuda(buffer));
        }

        let closed = merge.then(|| state.records.clone());
        let source = match closed.as_deref() {
            Some(Accumulator::Cuda(records)) => Some(records),
            Some(_) => return Err(error("invalid closed native journal")),
            None => None,
        };
        let mut private = None;
        if merge
            || Arc::strong_count(&state.records) != 1
            || !matches!(&*state.records, Accumulator::Cuda(r) if Arc::ptr_eq(r.stream(), stream) && r.len() >= capacity * RECORD)
        {
            let mut dest = stream.alloc_zeros(capacity * RECORD).map_err(error)?;
            if start > 0 {
                let Accumulator::Cuda(records) = &*state.records else {
                    unreachable!()
                };
                stream
                    .memcpy_dtod(&records.slice(..start * RECORD), &mut dest)
                    .map_err(error)?;
            }
            private = Some(Arc::new(Accumulator::Cuda(dest)));
        }
        let target = private.as_mut().unwrap_or(&mut state.records);
        let Accumulator::Cuda(records) = Arc::get_mut(target).unwrap() else {
            unreachable!()
        };
        if base.is_some_and(|m| m.len() != SIZE)
            || source.is_some_and(|m| m.len() < fold * RECORD)
            || records.len() < (start + rows) * RECORD
        {
            return Err(error("invalid native recurrent buffers"));
        }

        let mut memory = self.memory.borrow_mut();
        let m = &mut *memory;
        if let Transfer::Host(input, _) = &transfer {
            if m.input.len() < input.len() {
                m.input = stream.alloc_zeros(input.len()).map_err(error)?;
            }
            stream.memcpy_htod(*input, &mut m.input).map_err(error)?;
            uploaded += input.len();
        } else {
            debug_assert!(m.input.len() >= rows * ROW);
        }
        let tiles = self.functions.contains_key(&PRODUCTS);
        let panel = tiles && rows.is_multiple_of(16);
        let close = tiles && fold != 0;
        // Output, then two base products per lane and two key products
        // per key head and past row. At 64 inputs this is 3.5 MiB, below
        // the charged indexed partial buffer peak.
        let words = if panel {
            rows * (3 * VALUE + 2 * 16 * GRID)
        } else {
            rows * VALUE
        };
        if m.output.len() < words {
            m.output = stream.alloc_zeros(words).map_err(error)?;
        }
        let mut next = if fold != 0 {
            // SAFETY: the first tile or the separate close kernel writes
            // every cell on this stream. Publish only after validation.
            Some(unsafe { stream.alloc::<f32>(SIZE) }.map_err(error)?)
        } else {
            None
        };
        let cfg = LaunchConfig {
            grid_dim: (32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (fold, start, rows) = (fold as i32, start as i32, rows as i32);
        let zero_base = i32::from(base.is_none());
        if close {
            // 16 strips per head, eight disjoint rows per strip.
            let mut call = stream.launch_builder(&self.functions[&CLOSE]);
            call.arg(base.unwrap_or(&m.input))
                .arg(source.unwrap())
                .arg(next.as_mut().unwrap())
                .arg(&fold)
                .arg(&zero_base);
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (32, 16, 1),
                    ..cfg
                })
            }
            .map_err(error)?;
            m.stats.native_parallel_folds += 1;
        }
        let implicit = i32::from(!close && base.is_none());
        if panel {
            let matrix = next.as_ref().or(base);
            let (mut output_rows, mut scratch) = m.output.split_at_mut(rows as usize * VALUE);
            // Only completed rows enter the old-key read. Current keys
            // come from input. The following solve owns the appended rows.
            let mut dots = stream.launch_builder(&self.functions[&PRODUCTS]);
            dots.arg(matrix.unwrap_or(&m.input))
                .arg(&*records)
                .arg(&m.input)
                .arg(&mut scratch)
                .arg(&start)
                .arg(&rows)
                .arg(&implicit);
            unsafe {
                dots.launch(LaunchConfig {
                    grid_dim: (48, rows as u32 / 16, 1),
                    ..cfg
                })
            }
            .map_err(error)?;
            let terms = scratch.as_view();
            let mut solve = stream.launch_builder(&self.functions[&FORWARD]);
            solve
                .arg(records)
                .arg(&m.input)
                .arg(&mut output_rows)
                .arg(&terms)
                .arg(&start)
                .arg(&rows);
            unsafe { solve.launch(cfg) }.map_err(error)?;
            m.stats.native_panel_rows += rows as u64;
        } else {
            // The original single-block kernel still owns every irregular
            // panel. When the close already ran, read the new frozen base.
            let mut call = stream.launch_builder(&self.functions[&310]);
            let pending = if close { 0 } else { fold };
            if close {
                call.arg(next.as_ref().unwrap()).arg(&m.input).arg(&m.input);
            } else {
                call.arg(base.unwrap_or(&m.input))
                    .arg(source.unwrap_or(&m.input));
                if let Some(matrix) = &mut next {
                    call.arg(matrix);
                } else {
                    call.arg(&m.input);
                }
            }
            call.arg(records)
                .arg(&m.input)
                .arg(&mut m.output)
                .arg(&pending)
                .arg(&start)
                .arg(&rows)
                .arg(&implicit);
            unsafe { call.launch(cfg) }.map_err(error)?;
        }
        if let Transfer::Host(_, output) = transfer {
            stream
                .memcpy_dtoh(&m.output.slice(..output.len()), output)
                .map_err(error)?;
            stream.synchronize().map_err(error)?;
            m.stats.result_download_bytes += output.len() as u64 * 4;
            if output.iter().any(|x| !x.is_finite()) {
                return Err(error("nonfinite native DeltaNet solve"));
            }
        }
        m.stats.recurrent_launches += 1 + u64::from(panel) + u64::from(close);
        m.stats.activation_upload_bytes += uploaded as u64 * 4;
        if fold != 0 || zero_base == 0 {
            // A separate close reads any old base then starts tile zero
            // from the materialized destination. A fused fold shares a read.
            let tiles = (rows as u64).div_ceil(16);
            let bytes = SIZE as u64 * 4;
            m.stats.native_base_read_bytes += (tiles + u64::from(close) - zero_base as u64) * bytes;
            m.stats.native_base_saved_bytes += (rows as u64 - tiles) * bytes;
        }
        // For a resident grid the caller owns a private candidate. Its
        // gate checks the solve before that candidate may be published.
        if let Some(next) = next {
            state.base = Arc::new(Accumulator::Cuda(next));
        }
        if let Some(private) = private {
            state.records = private;
        }
        Ok(())
    }
}
