use super::*;

pub(super) struct Ranker {
    pub(super) launches: u64,
    tiles: CudaFunction,
    gather: CudaFunction,
    left: CudaSlice<u64>,
    right: CudaSlice<u64>,
    pairs: CudaSlice<u64>,
}
impl Ranker {
    pub(super) fn new(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> io::Result<Self> {
        let module = ctx
            .load_module(Ptx::from_src(include_str!("../../kernels/topk.ptx")))
            .map_err(error)?;
        Ok(Self {
            launches: 0,
            tiles: module.load_function("tiles").map_err(error)?,
            gather: module.load_function("gather").map_err(error)?,
            left: stream.alloc_zeros(1).map_err(error)?,
            right: stream.alloc_zeros(1).map_err(error)?,
            pairs: stream.alloc_zeros(1).map_err(error)?,
        })
    }
    pub(super) fn bytes(&self) -> usize {
        8 * (self.left.len() + self.right.len() + self.pairs.len())
    }
    pub(super) fn greedy(
        &mut self,
        stream: &Arc<CudaStream>,
        kernel: &CudaFunction,
        scores: &CudaSlice<f32>,
        rows: u32,
        batch: u32,
    ) -> io::Result<Vec<u64>> {
        let tiles = rows.div_ceil(256 * 8);
        let size = tiles as usize * batch as usize;
        if self.left.len() < size {
            self.left = stream.alloc_zeros(size).map_err(error)?;
        }
        if self.right.len() < batch as usize {
            self.right = stream.alloc_zeros(batch as usize).map_err(error)?;
        }
        // One independent reduction per position. The first pass reads only
        // scores. The second consumes exactly the keys produced by the first.
        let (mut input, mut output) = (&mut self.right, &mut self.left);
        for (n, blocks, first) in [(rows, tiles, 1u32), (tiles, 1, 0u32)] {
            let cfg = LaunchConfig {
                grid_dim: (blocks, batch, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(kernel)
                    .arg(scores)
                    .arg(&*input)
                    .arg(&mut *output)
                    .arg(&n)
                    .arg(&first)
                    .launch(cfg)
            }
            .map_err(error)?;
            self.launches += 1;
            std::mem::swap(&mut input, &mut output);
        }
        stream
            .clone_dtoh(&input.slice(..batch as usize))
            .map_err(error)
    }

    pub(super) fn select(
        &mut self,
        stream: &Arc<CudaStream>,
        scores: &CudaSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> io::Result<Vec<(usize, f32)>> {
        if k == 0
            || k > rows
            || k > 50
            || batch == 0
            || rows * batch > scores.len()
            || rows * batch > u32::MAX as usize
            || batch > u16::MAX as usize
        {
            return Err(error("invalid ranked panel extent"));
        }
        let size = rows.div_ceil(256) * k;
        if self.left.len() < size * batch {
            self.left = stream.alloc_zeros(size * batch).map_err(error)?
        }
        let second = size.div_ceil(256) * k;
        if self.right.len() < second * batch {
            self.right = stream.alloc_zeros(second * batch).map_err(error)?
        }
        if self.pairs.len() < k * batch {
            self.pairs = stream.alloc_zeros(k * batch).map_err(error)?
        }
        let (mut previous, mut output) = (&mut self.right, &mut self.left);
        let mut n = rows;
        let mut first = 1u32;
        loop {
            let grid = n.div_ceil(256);
            let cfg = LaunchConfig {
                grid_dim: (grid as u32, batch as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&self.tiles)
                    .arg(scores)
                    .arg(&*previous)
                    .arg(&mut *output)
                    .arg(&(n as u32))
                    .arg(&(k as u32))
                    .arg(&first)
                    .launch(cfg)
            }
            .map_err(error)?;
            self.launches += 1;
            std::mem::swap(&mut previous, &mut output);
            if grid == 1 {
                break;
            }
            first = 0;
            n = grid * k;
        }
        // The ranked branch ignores the winner argument. Both inputs remain alive on this stream.
        let cfg = LaunchConfig {
            grid_dim: (1, batch as u32, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&self.gather)
                .arg(scores)
                .arg(&*previous)
                .arg(&*previous)
                .arg(&mut self.pairs)
                .arg(&(k as u32))
                .arg(&0u32)
                .arg(&(rows as u32))
                .launch(cfg)
        }
        .map_err(error)?;
        self.launches += 1;
        let words = stream
            .clone_dtoh(&self.pairs.slice(..k * batch))
            .map_err(error)?;
        words
            .into_iter()
            .map(|word| {
                let id = word as u32 as usize;
                let value = f32::from_bits((word >> 32) as u32);
                // Verification validates each reached row before using it.
                // An unreachable suffix must not invalidate a committed cut.
                if batch == 1 && (id >= rows || !value.is_finite()) {
                    return Err(error("nonfinite vocabulary score"));
                }
                Ok((id, value))
            })
            .collect()
    }
}

#[test]
#[ignore = "requires CUDA"]
fn greedy_panel_ties_and_invalid_suffix() {
    const N: usize = 5003;
    let device = Device::new(0, 32 << 20).unwrap();
    let mut scores = vec![-10.; 5 * N];
    scores[255] = -0.;
    scores[N - 1] = 0.;
    scores[N + 256] = -2.;
    scores[N + 2049] = -2.;
    scores[3 * N - 1] = f32::MAX;
    scores[3 * N + 1] = f32::NEG_INFINITY;
    scores[5 * N - 1] = f32::NAN;
    let values = device.stream.clone_htod(&scores).unwrap();
    let keys = device
        .memory
        .borrow_mut()
        .ranker
        .greedy(
            &device.stream,
            &device.functions[&355],
            &values,
            N as u32,
            5,
        )
        .unwrap();
    let winners = Winners(keys);
    assert_eq!(winners.id(0, N).unwrap(), 255);
    assert_eq!(winners.id(1, N).unwrap(), 256);
    assert_eq!(winners.id(2, N).unwrap(), (N - 1) as u32);
    assert!(winners.id(3, N).is_err());
    assert!(winners.id(4, N).is_err());
    let ranked = device
        .memory
        .borrow_mut()
        .ranker
        .select(&device.stream, &values, N, 20, 5)
        .unwrap();
    let rows: Vec<_> = ranked.chunks_exact(20).collect();
    assert_eq!(rows[0][0].0, 255);
    assert_eq!(rows[0][0].1.to_bits(), (-0.0f32).to_bits());
    assert_eq!(rows[0][1].0, N - 1);
    assert_eq!(rows[1][..2], [(256, -2.), (2049, -2.)]);
    assert_eq!(rows[2][0], (N - 1, f32::MAX));
    assert!(!rows[3][0].1.is_finite() && !rows[4][0].1.is_finite());
}
