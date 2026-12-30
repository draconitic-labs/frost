use super::*;

const MATERIALIZED: &[u8; 8] = b"DRCDLT02";
const ZERO_BASE: &[u8; 8] = b"DRCDLT03";
const PREFIX: usize = 40;

fn extent(position: u64, count: usize, cuts: usize, implicit: bool) -> usize {
    let frames = position.min(PAST as u64) as usize;
    let base = if implicit { 0 } else { MATRIX };
    PREFIX + cuts + DIGEST + 4 * (frames * CHANNELS + base + count * RECORD)
}

impl DeltaState {
    pub(crate) fn native_image_bound(n: usize, program: DeltaProgram) -> usize {
        extent(n as u64, n.min(GRID), n / program.threshold(), false)
    }

    /// Exact size of this layer's native image, including its integrity digest.
    /// No device read or merge is needed to price a snapshot.
    pub fn native_snapshot_bytes(&self) -> Option<usize> {
        let n = self.native.as_ref()?;
        Some(extent(
            self.position,
            n.count,
            n.merges.len(),
            matches!(&*n.base, Accumulator::Zero),
        ))
    }
}

impl Native {
    // A direct image contains the actual materialized base. No replay of v1
    // updates, no forced terminal merge, no dependency on a live parent.
    pub(in crate::delta) fn encode(&self, state: &DeltaState) -> Result<Vec<u8>> {
        let frames = state.position.min(PAST as u64) as usize;
        let implicit = matches!(&*self.base, Accumulator::Zero);
        if implicit && state.position != self.count as u64 {
            return Err(invalid("missing merged DeltaNet base"));
        }
        let mut out = Vec::with_capacity(state.native_snapshot_bytes().unwrap());
        out.extend_from_slice(if implicit { ZERO_BASE } else { MATERIALIZED });
        out.extend_from_slice(&state.layer.to_le_bytes());
        out.extend_from_slice(&(self.program.threshold() as u32).to_le_bytes());
        out.extend_from_slice(&state.position.to_le_bytes());
        out.extend_from_slice(&self.prompt_end.unwrap_or(u64::MAX).to_le_bytes());
        out.extend_from_slice(&(self.count as u32).to_le_bytes());
        out.extend_from_slice(&(self.merges.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.merges);
        for p in state.position - frames as u64..state.position {
            let ring = p as usize % PAST;
            put_floats(
                &mut out,
                &state.frames[ring * CHANNELS..(ring + 1) * CHANNELS],
            );
        }
        if !implicit {
            put_floats(&mut out, &self.base.image()?);
        }
        put_floats(&mut out, &self.records.prefix_image(self.count * RECORD)?);
        out.extend_from_slice(&Sha256::digest(&out));
        Ok(out)
    }
}

pub(in crate::delta) fn restore(
    layer: u32,
    program: DeltaProgram,
    bytes: &[u8],
) -> Result<DeltaState> {
    let implicit = bytes.starts_with(ZERO_BASE);
    if bytes.len() < PREFIX + DIGEST || (!implicit && !bytes.starts_with(MATERIALIZED)) {
        return Err(invalid("invalid native DeltaNet image"));
    }
    let u32_at = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let u64_at = |i| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
    let position = u64_at(16);
    let prompt_end = (u64_at(24) != u64::MAX).then(|| u64_at(24));
    let count = u32_at(32) as usize;
    let cuts = u32_at(36) as usize;
    let threshold = program.threshold();
    if u32_at(8) != layer
        || u32_at(12) as usize != threshold
        || position > CONTEXT
        || prompt_end.is_some_and(|end| end > position)
        || (implicit && position != count as u64)
        || count > GRID
        || cuts > position as usize / threshold
    {
        return Err(invalid(
            "native DeltaNet layer, policy or position mismatch",
        ));
    }
    let live = position.min(PAST as u64) as usize;
    let end = extent(position, count, cuts, implicit) - DIGEST;
    if bytes.len() != end + DIGEST || Sha256::digest(&bytes[..end])[..] != bytes[end..] {
        return Err(invalid("native DeltaNet extent or checksum mismatch"));
    }
    let merges = &bytes[PREFIX..PREFIX + cuts];
    let generated = (position - prompt_end.unwrap_or(position)) as usize;
    let legal = if generated == 0 {
        let tail = if position == 0 {
            0
        } else {
            (position as usize - 1) % GRID + 1
        };
        count == tail && merges.is_empty()
    } else {
        (1..threshold + WINDOW).contains(&count)
            && merges
                .iter()
                .all(|&n| (threshold..threshold + WINDOW).contains(&(n as usize)))
            && count + merges.iter().map(|&n| n as usize).sum::<usize>() == generated
    };
    if !legal {
        return Err(invalid(
            "inconsistent native DeltaNet phase or merge history",
        ));
    }
    let mut cursor = PREFIX + cuts;
    let mut frames = vec![0.; PAST * CHANNELS];
    for p in position - live as u64..position {
        let ring = p as usize % PAST;
        take_floats(
            bytes,
            &mut cursor,
            &mut frames[ring * CHANNELS..(ring + 1) * CHANNELS],
        );
    }
    let base = if position == count as u64 {
        // Old images contain a literal all-+0 matrix before the first
        // merge. Validate every bit without allocating another copy.
        if !implicit {
            if bytes[cursor..cursor + 4 * MATRIX].iter().any(|&b| b != 0) {
                return Err(invalid("invalid initial DeltaNet base"));
            }
            cursor += 4 * MATRIX;
        }
        Accumulator::Zero
    } else {
        let mut base = vec![0.; MATRIX];
        take_floats(bytes, &mut cursor, &mut base);
        if !base.iter().all(|x| x.is_finite()) {
            return Err(invalid("nonfinite native DeltaNet base"));
        }
        Accumulator::Host(base)
    };
    let mut records = vec![0.; count * RECORD];
    take_floats(bytes, &mut cursor, &mut records);
    if frames.iter().chain(&records).any(|x| !x.is_finite())
        || records
            .chunks_exact(RECORD)
            .any(|r| r[..V_HEADS].iter().any(|x| !(0.0..=1.0).contains(x)))
    {
        return Err(invalid("invalid native DeltaNet base, frames or records"));
    }
    Ok(DeltaState {
        layer,
        position,
        frames,
        matrix: Accumulator::Zero,
        journal: None,
        native: Some(Box::new(Native {
            program,
            prompt_end,
            merges: merges.to_vec(),
            count,
            base: Arc::new(base),
            records: Arc::new(Accumulator::Host(records)),
        })),
    })
}
