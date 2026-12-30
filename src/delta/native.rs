//! Native v2. A half-open tail [position - count, position) acts on a frozen base.
//! A completed prompt block or eligible decode tail closes only on the next read.
//! The same causal solve continues an unfinished block after a park or a split.
use super::*;
use crate::device::{Accumulator, Device};
use std::sync::Arc;

mod cpu;
mod image;
pub(super) use image::restore;
#[cfg(test)]
mod tests;

pub(crate) const ROW: usize = CHANNELS + 2 * V_HEADS;
pub(crate) const GRID: usize = 64;
const WINDOW: usize = 8;
const CONTEXT: u64 = 1_048_576;

/// Different programs are distinct numerical identities. Legacy never opens v2 images.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeltaProgram {
    #[default]
    Legacy,
    /// Ordinary decode or irregular verification. Merge after at least 11 commits.
    Native11,
    /// Regular four-input windows. Merge after at least 24 commits.
    Native24,
}

impl DeltaProgram {
    fn threshold(self) -> usize {
        match self {
            Self::Legacy => unreachable!("legacy has no live tail"),
            Self::Native11 => 11,
            Self::Native24 => 24,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Native {
    program: DeltaProgram,
    prompt_end: Option<u64>,
    // Absolute 64-grid prompt cuts are implicit. Decode intervals can overshoot
    // their threshold when an admitted window crosses it. Save the actual lengths.
    merges: Vec<u8>,
    pub(crate) base: Arc<Accumulator>,
    pub(crate) records: Arc<Accumulator>,
    pub(crate) count: usize,
}

impl Native {
    pub(super) fn new(program: DeltaProgram) -> Option<Box<Self>> {
        (program != DeltaProgram::Legacy).then(|| {
            Box::new(Self {
                program,
                prompt_end: None,
                merges: Vec::new(),
                base: Arc::new(Accumulator::Zero),
                records: Arc::new(Accumulator::Host(Vec::new())),
                count: 0,
            })
        })
    }

    pub(super) fn device_bytes(&self) -> usize {
        self.base.device_bytes() + self.records.device_bytes()
    }

    pub(super) fn host_bytes(&self) -> usize {
        self.base.host_bytes() + self.records.host_bytes() + self.merges.capacity()
    }

    // A prompt tail and a full (possibly historical, overshooting) decode
    // window both fold on the next read. Only a live partial tail uses space.
    fn serial_room(&self, position: u64) -> usize {
        let threshold = self.program.threshold();
        if self.prompt_end.is_some_and(|end| position > end) && self.count < threshold {
            threshold - self.count
        } else {
            threshold
        }
    }

    pub(crate) fn geometry(&self, position: u64, rows: usize) -> (bool, usize, usize) {
        let merge = match self.prompt_end {
            None => self.count == GRID,
            Some(end) if end == position => self.count != 0,
            Some(_) => self.count >= self.program.threshold(),
        };
        let start = if merge { 0 } else { self.count };
        // A short prompt can grow once to the full grid without forcing a fold.
        // Decode always reserves room for a window starting below its threshold.
        let capacity = match self.prompt_end {
            None if start + rows <= WINDOW => WINDOW,
            None => GRID,
            Some(_) => self.program.threshold() + WINDOW - 1,
        };
        (merge, start, capacity)
    }

    pub(crate) fn commit_solve(&mut self, position: u64, merge: bool, start: usize, rows: usize) {
        if merge && self.prompt_end.is_some_and(|end| position > end) {
            self.merges.push(self.count as u8);
        }
        self.count = start + rows;
    }

    fn solve(
        &mut self,
        device: Option<&Device>,
        position: u64,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let rows = input.len() / ROW;
        let (merge, start, capacity) = self.geometry(position, rows);
        if rows == 0
            || start + rows > capacity
            || input.len() != rows * ROW
            || output.len() != rows * VALUE
            || (self.prompt_end.is_some() && rows > WINDOW)
            || input.iter().any(|x| !x.is_finite())
            || input
                .chunks_exact(ROW)
                .any(|r| r[CHANNELS..].iter().any(|v| !(0.0..=1.0).contains(v)))
        {
            return Err(invalid("invalid native DeltaNet window or gates"));
        }
        if let Some(gpu) = device {
            gpu.native_delta(self, merge, capacity, input, output)?;
        } else {
            self.host_solve(merge, capacity, input, output)?;
        }
        self.commit_solve(position, merge, start, rows);
        Ok(())
    }
}

impl DeltaState {
    pub fn program(&self) -> DeltaProgram {
        self.native
            .as_ref()
            .map_or(DeltaProgram::Legacy, |n| n.program)
    }

    pub fn prompt_end(&self) -> Option<u64> {
        self.native.as_ref().and_then(|n| n.prompt_end)
    }

    /// Automatic panels stop where serial decode would fold its live journal.
    /// A prompt tail or an already eligible tail folds before the next input.
    pub(crate) fn automatic_inputs(&self, requested: usize) -> usize {
        let Some(native) = &self.native else {
            return requested;
        };
        requested.min(native.serial_room(self.position))
    }

    /// Idempotent one-way transition. The last prompt block, even if short,
    /// will be folded as a unit when the next nonempty input arrives.
    pub fn begin_decode(&mut self) {
        if let Some(n) = &mut self.native {
            n.prompt_end.get_or_insert(self.position);
        }
    }

    /// Check that two different layers reached the same program cut.
    pub fn same_schedule(&self, other: &Self) -> bool {
        self.position == other.position
            && match (&self.native, &other.native) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.program == b.program
                        && a.prompt_end == b.prompt_end
                        && a.count == b.count
                        && a.merges == b.merges
                }
                _ => false,
            }
    }

    /// Share the immutable base and open records. First append gets private storage.
    pub fn fork(&self) -> Result<Self> {
        if self.native.is_none() {
            return Err(invalid("DeltaNet live fork requires a native program"));
        }
        Ok(Self {
            layer: self.layer,
            position: self.position,
            frames: self.frames.clone(),
            matrix: Accumulator::Zero,
            journal: None,
            native: self.native.clone(),
        })
    }

    /// A nonempty prefix of one private solve has the same merge, base and
    /// innovations as the full solve. Undo convolution writes in reverse. A
    /// slot's predecessor comes from the parent or an earlier row in this
    /// window. No journal entry after the cut can be read or serialized.
    pub(crate) fn retain_window(
        &mut self,
        parent: &Self,
        overwritten: &[f32],
        keep: usize,
    ) -> Result<()> {
        let rows = self.position.saturating_sub(parent.position) as usize;
        let native = self
            .native
            .as_mut()
            .ok_or_else(|| invalid("expected native DeltaNet"))?;
        if !(1..=WINDOW).contains(&rows)
            || !(1..=rows).contains(&keep)
            || native.count < rows
            || native.prompt_end.is_none()
            || overwritten.len() != rows.saturating_sub(PAST) * CHANNELS
        {
            return Err(invalid("invalid DeltaNet verification cut"));
        }
        for i in (keep..rows).rev() {
            let slot = (parent.position as usize + i) % PAST * CHANNELS;
            let previous = if i < PAST {
                &parent.frames[slot..]
            } else {
                &overwritten[(i - PAST) * CHANNELS..]
            };
            self.frames[slot..slot + CHANNELS].copy_from_slice(&previous[..CHANNELS]);
        }
        self.position = parent.position + keep as u64;
        native.count -= rows - keep;
        Ok(())
    }

    /// Retained bytes per layer, excluding transient solve and fork scratch.
    pub fn state_budget_for(positions: usize, program: DeltaProgram) -> usize {
        if program == DeltaProgram::Legacy {
            return Self::state_budget(positions);
        }
        4 * (PAST * CHANNELS + MATRIX + GRID * RECORD)
            + 2 * (positions.min(CONTEXT as usize) / program.threshold()).max(4)
    }
}

impl DeltaLayer<'_> {
    /// Select the program before creating or restoring requests.
    pub fn set_program(&mut self, program: DeltaProgram) {
        self.program = program;
    }

    /// Evaluate one private decode window. Discard the result to cancel.
    pub fn verify(
        &self,
        parent: &DeltaState,
        inputs: &[f32],
        outputs: &mut [f32],
    ) -> Result<DeltaWindow> {
        if parent.layer != self.id
            || parent.program() != self.program
            || parent.prompt_end().is_none()
            || inputs.is_empty()
            || inputs.len() > WINDOW * INPUT
            || !inputs.len().is_multiple_of(INPUT)
            || inputs.len() != outputs.len()
        {
            return Err(invalid("invalid native DeltaNet verification window"));
        }
        let mut candidate = parent.fork()?;
        let mut raw = Vec::new();
        self.run_native(&mut candidate, inputs, outputs, Some(&mut raw))?;
        Ok(DeltaWindow {
            parent: parent.fork()?,
            candidate,
            raw,
        })
    }

    pub(super) fn run_native(
        &self,
        state: &mut DeltaState,
        inputs: &[f32],
        outputs: &mut [f32],
        mut save_raw: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        let rows = inputs.len() / INPUT;
        if let Some(saved) = &mut save_raw {
            if state.prompt_end().is_none() || !(1..=WINDOW).contains(&rows) {
                return Err(invalid("expected one private DeltaNet decode window"));
            }
            saved.reserve_exact(rows.saturating_sub(PAST) * CHANNELS);
        }
        if state.position + rows as u64 > CONTEXT {
            return Err(invalid("native DeltaNet context exceeded"));
        }
        let native = state.native.as_mut().unwrap();
        // A private cut owns exactly one solve. Ordinary teacher input
        // must fold at the same positions as single-token generation.
        let stride = if rows <= WINDOW {
            rows
        } else if self.program == DeltaProgram::Native24 {
            4
        } else {
            1
        };
        let mut at = 0;
        while at < rows {
            let limit = if native.prompt_end.is_none() {
                GRID - state.position as usize % GRID
            } else if save_raw.is_some() {
                stride
            } else {
                stride.min(native.serial_room(state.position))
            };
            let n = (rows - at).min(limit);
            let x = &inputs[at * INPUT..(at + n) * INPUT];
            let y = &mut outputs[at * INPUT..(at + n) * INPUT];
            // Resident prompt grids and narrow decode panels use the same
            // fold schedule. A cold matrix takes the existing projection path.
            if ((n == GRID && native.prompt_end.is_none() && save_raw.is_none())
                || (n <= 5 && native.prompt_end.is_some()))
                && let Some(gpu) = self.qkvz.device()
                && [&self.beta_alpha, &self.out]
                    .iter()
                    .all(|t| t.device().is_some_and(|g| std::ptr::eq(g, gpu)))
                && gpu.delta_grid(
                    native,
                    crate::device::delta::Grid {
                        banks: [self.qkvz.bank(), self.beta_alpha.bank(), self.out.bank()],
                        activation: &self.activation,
                        frames: &mut state.frames,
                        position: state.position,
                        save_raw: save_raw.as_deref_mut(),
                        input: x,
                        output: y,
                    },
                )?
            {
                at += n;
                state.position += n as u64;
                continue;
            }
            let projected = crate::weights::attention(
                x,
                [
                    (&self.qkvz, CHANNELS + VALUE, n),
                    (&self.beta_alpha, 2 * V_HEADS, n),
                ],
            )?;
            if projected.iter().any(|x| !x.is_finite()) {
                return Err(invalid("nonfinite native DeltaNet projection"));
            }
            let (qkvz, ba) = projected.split_at(n * (CHANNELS + VALUE));
            let mut prepared = vec![0.; n * ROW];
            let ring = state.position as usize % PAST;
            let activation = &self.activation;
            crate::activation_rows(&mut prepared, ROW, |i, dst| {
                activation.prepare(
                    taps(&state.frames, ring, qkvz, i),
                    &ba[i * 2 * V_HEADS..(i + 1) * 2 * V_HEADS],
                    dst,
                );
            });
            // Only the final three frames survive. A speculative window
            // additionally saves overwritten frames for an early cut.
            let first = n.saturating_sub(PAST);
            let raw = |i: usize| &qkvz[i * (CHANNELS + VALUE)..][..CHANNELS];
            if let Some(saved) = &mut save_raw {
                for i in 0..first {
                    saved.extend_from_slice(raw(i));
                }
            }
            for i in first..n {
                let start = (ring + i) % PAST * CHANNELS;
                state.frames[start..start + CHANNELS].copy_from_slice(raw(i));
            }
            let mut gated = vec![0.; n * VALUE];
            native.solve(self.qkvz.device(), state.position, &prepared, &mut gated)?;
            crate::activation_rows(&mut gated, VALUE, |i, out| {
                let at = i * (CHANNELS + VALUE) + CHANNELS;
                activation.gate(out, &qkvz[at..at + VALUE]);
            });
            self.out.project_many(&gated, 0, INPUT, y)?;
            if y.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite native DeltaNet output"));
            }
            at += n;
            state.position += n as u64;
        }
        Ok(())
    }
}

/// A speculative result cannot mutate the parent. Its caller must publish all
/// layers and side state at the same cut, or discard the entire window.
pub struct DeltaWindow {
    parent: DeltaState,
    candidate: DeltaState,
    raw: Vec<f32>,
}

impl DeltaWindow {
    pub fn accept(mut self, count: usize) -> Result<DeltaState> {
        if count == 0 {
            return Ok(self.parent);
        }
        self.candidate
            .retain_window(&self.parent, &self.raw, count)?;
        Ok(self.candidate)
    }
}
