use super::*;

impl Native {
    pub(super) fn host_solve(
        &mut self,
        merge: bool,
        capacity: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        if matches!(&*self.base, Accumulator::Cuda(_)) {
            self.base = Arc::new(Accumulator::Host(self.base.image()?.into_owned()));
        }
        let old = if merge { self.count } else { 0 };
        let start = self.count - old;
        let capacity = capacity * RECORD;
        let source = merge.then(|| self.records.clone());
        let mut private;
        let target = if merge
            || Arc::strong_count(&self.records) != 1
            || !matches!(&*self.records, Accumulator::Host(_))
        {
            let mut copy = Vec::with_capacity(capacity);
            if start != 0 {
                copy.extend_from_slice(&self.records.prefix_image(start * RECORD)?);
            }
            private = Some(Arc::new(Accumulator::Host(copy)));
            private.as_mut().unwrap()
        } else {
            private = None;
            &mut self.records
        };
        let Accumulator::Host(records) = Arc::get_mut(target).unwrap() else {
            unreachable!()
        };
        records.truncate(start * RECORD);
        records.reserve_exact(capacity - records.len());
        records.resize((start + input.len() / ROW) * RECORD, 0.);
        for (record, row) in records[start * RECORD..]
            .chunks_exact_mut(RECORD)
            .zip(input.chunks_exact(ROW))
        {
            record[..V_HEADS].copy_from_slice(&row[CHANNELS..CHANNELS + V_HEADS]);
            record[V_HEADS..V_HEADS + KEY].copy_from_slice(&row[KEY..2 * KEY]);
        }
        let closed = source
            .as_ref()
            .map(|r| r.prefix_image(old * RECORD))
            .transpose()?;
        let mut next = merge.then(|| vec![0.; MATRIX]);
        for h in 0..V_HEADS {
            let g = h % K_HEADS * WIDTH;
            let v = h * WIDTH;
            let head = v * WIDTH..(v + WIDTH) * WIDTH;
            // A +0 accumulator plus any finite sequence of signed-zero
            // products stays +0. Skip both contractions until the first fold.
            let mut matrix = match &*self.base {
                Accumulator::Host(base) => &base[head.clone()],
                Accumulator::Zero => &[][..],
                Accumulator::Cuda(_) => unreachable!(),
            };
            if let (Some(closed), Some(next)) = (&closed, &mut next) {
                let dest = &mut next[head];
                let mut weights = [0.; GRID];
                let scale = suffix_from(&closed[..old * RECORD], h, &mut weights, 1.);
                for (lane, row) in dest.chunks_exact_mut(WIDTH).enumerate() {
                    if matrix.is_empty() {
                        // Retain a negative zero decay product on the first fold.
                        row.fill(0. * scale);
                    } else {
                        for i in 0..WIDTH {
                            row[i] = matrix[lane * WIDTH + i] * scale;
                        }
                    }
                    for (entry, w) in closed.chunks_exact(RECORD).zip(weights).take(old) {
                        let k = w * entry[V_HEADS + g + lane];
                        let d = &entry[V_HEADS + KEY + v..];
                        for i in 0..WIDTH {
                            row[i] += k * d[i];
                        }
                    }
                }
                matrix = dest;
            }
            for (t, (row, y)) in input
                .chunks_exact(ROW)
                .zip(output.chunks_exact_mut(VALUE))
                .enumerate()
            {
                let (past, current) = records.split_at_mut((start + t) * RECORD);
                let q = &row[g..g + WIDTH];
                let k = &row[KEY + g..KEY + g + WIDTH];
                let beta = row[CHANNELS + V_HEADS + h];
                let value = &row[2 * KEY + v..];
                let delta = &mut current[V_HEADS + KEY + v..V_HEADS + KEY + v + WIDTH];
                let result = &mut y[v..v + WIDTH];
                result.fill(0.);
                for (j, line) in matrix.chunks_exact(WIDTH).enumerate() {
                    for i in 0..WIDTH {
                        delta[i] += line[i] * k[j];
                        result[i] += line[i] * q[j];
                    }
                }
                // Forward substitution for (I + L) delta = b, strictly lower
                // L_ij = beta_i * P_(j+1:i) * dot(k_j,k_i). Compute the matching
                // query triangle alongside it, using each previous key for both.
                let mut weights = [0.; GRID];
                let product = suffix_from(past, h, &mut weights, row[CHANNELS + h]);
                for i in 0..WIDTH {
                    delta[i] = (value[i] - product * delta[i]) * beta;
                    result[i] *= product;
                }
                for (entry, w) in past.chunks_exact(RECORD).zip(weights) {
                    let previous = &entry[V_HEADS + g..];
                    let d = &entry[V_HEADS + KEY + v..];
                    let (mut kk, mut kq) = (0., 0.);
                    for i in 0..WIDTH {
                        kk += previous[i] * k[i];
                        kq += previous[i] * q[i];
                    }
                    let lower = (beta * w) * kk;
                    let query = w * kq;
                    for i in 0..WIDTH {
                        delta[i] -= lower * d[i];
                        result[i] += query * d[i];
                    }
                }
                let mut diagonal = 0.;
                for i in 0..WIDTH {
                    diagonal += k[i] * q[i];
                }
                for i in 0..WIDTH {
                    result[i] += diagonal * delta[i];
                }
            }
        }
        if output
            .iter()
            .chain(&records[start * RECORD..])
            .any(|x| !x.is_finite())
            || next
                .as_ref()
                .is_some_and(|m| m.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid("nonfinite native DeltaNet solve"));
        }
        if let Some(next) = next {
            self.base = Arc::new(Accumulator::Host(next));
        }
        if let Some(private) = private {
            self.records = private;
        }
        Ok(())
    }
}

// Reverse products, including exact zeros and underflow. Emit the contribution
// of a reset row before multiplying its gate. Never divide cumulative products.
fn suffix_from(records: &[f32], h: usize, weights: &mut [f32; GRID], mut scale: f32) -> f32 {
    for (i, record) in records.chunks_exact(RECORD).enumerate().rev() {
        weights[i] = scale;
        scale *= record[h];
    }
    scale
}
