use anyhow::Result;
use cubecl::Device;
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::server::Handle;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use std::sync::LazyLock;
use std::time::Duration;

static GPU_BACKEND: LazyLock<Device> = LazyLock::new(|| {
    Device::cuda(0)
        .or_else(|_| Device::vulkan(Default::default()))
        .expect("failed to initialize GPU backend (CUDA or Vulkan)")
});

pub static DEVICE_INFO: LazyLock<DeviceInfo> = LazyLock::new(|| {
    let client = GPU_BACKEND.client();
    let prop = client.properties_shared();
    DeviceInfo {
        name: prop.identity.name.clone(),
        fingerprint: prop.identity.fingerprint.clone(),
        max_memory: prop
            .memory
            .max_memory()
            .map(|b| b.to_string())
            .unwrap_or_else(|| "unavailable".to_string()),
        max_shared_memory: prop.hardware.max_shared_memory_size,
        max_units_per_cube: prop.hardware.max_units_per_cube,
        max_cube_count: prop.hardware.max_cube_count,
        max_cube_dim: prop.hardware.max_cube_dim,
    }
});

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub fingerprint: String,
    pub max_memory: String,
    pub max_shared_memory: usize,
    pub max_units_per_cube: u32,
    pub max_cube_count: (u32, u32, u32),
    pub max_cube_dim: (u32, u32, u32),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TileConfig {
    block_m: u32,
    block_n: u32,
    block_k: u32,
    thread_m: u32,
    thread_n: u32,
}

impl TileConfig {
    pub fn new(block_m: u32, block_n: u32, block_k: u32, thread_m: u32, thread_n: u32) -> Self {
        Self {
            block_m,
            block_n,
            block_k,
            thread_m,
            thread_n,
        }
    }

    pub fn blocks(&self) -> (u32, u32, u32) {
        (self.block_k, self.block_m, self.block_n)
    }

    pub fn threads(&self) -> (u32, u32) {
        (self.thread_m, self.thread_n)
    }

    #[inline]
    pub fn is_valid(&self, m: usize, n: usize) -> bool {
        let info = &*DEVICE_INFO;

        if !self.block_m.is_multiple_of(self.thread_m)
            || !self.block_n.is_multiple_of(self.thread_n)
        {
            return false;
        }
        let tx = self.block_n / self.thread_n;
        let ty = self.block_m / self.thread_m;
        let threads = tx * ty;
        // cube should be a whole number of warps
        if !threads.is_multiple_of(32) || threads > info.max_units_per_cube {
            return false;
        }
        if tx > info.max_cube_dim.0 || ty > info.max_cube_dim.1 {
            return false;
        }

        // shared memory usage (double buffer)
        let smem_bytes = 2 * self.block_k * ((self.block_m + 4) + (self.block_n + 4)) * 4;
        if smem_bytes as usize > info.max_shared_memory {
            return false;
        }

        // accumulators per thread should not super large
        if self.thread_m * self.thread_n > 128 {
            return false;
        }

        // don't use blocks much bigger than the matrix
        if self.block_m as usize > m.next_power_of_two().max(32)
            || self.block_n as usize > n.next_power_of_two().max(32)
        {
            return false;
        }

        true
    }

    pub fn autotune(gemm_cfg: &GemmConfig, seed: u64) -> Self {
        // fallback
        let fallback_cfg = Self {
            block_m: 128,
            block_n: 128,
            block_k: 16,
            thread_m: 8,
            thread_n: 8,
        };

        // few candidates worth trying to find the best ones among
        fn candidates() -> Vec<TileConfig> {
            let mut cfgs = Vec::with_capacity(4 * 4 * 4 * 3 * 3);
            for &block_m in &[16, 32, 64, 128] {
                for &block_n in &[16, 32, 64, 128] {
                    for &block_k in &[4, 8, 16, 32] {
                        for &thread_m in &[2, 4, 8] {
                            for &thread_n in &[2, 4, 8] {
                                cfgs.push(TileConfig {
                                    block_m,
                                    block_n,
                                    block_k,
                                    thread_m,
                                    thread_n,
                                });
                            }
                        }
                    }
                }
            }
            cfgs
        }

        #[inline]
        fn bench_cfg(gemm: &mut Gemm, cutoff: Option<Duration>, r#final: bool) -> Option<Duration> {
            // warmup (also compiles the kernel for this config)
            gemm.launch(1.0, 0.0).ok()?;
            gemm.sync().ok()?;

            let (runs, batch) = if r#final {
                // calibrate one launch, then size a batch to about 5 ms
                let t = std::time::Instant::now();
                gemm.launch(1.0, 0.0).ok()?;
                gemm.sync().ok()?;
                let single = t.elapsed().as_nanos().max(1);
                let batch = (Duration::from_millis(5).as_nanos() / single).clamp(1, 20) as usize;
                (5usize, batch)
            } else {
                // two small batches are enough to rank configs
                (2usize, 2usize)
            };

            let mut times = Vec::with_capacity(runs);
            for _ in 0..runs {
                let t = std::time::Instant::now();
                for _ in 0..batch {
                    gemm.launch(1.0, 0.0).ok()?;
                }
                gemm.sync().ok()?;
                let avg = t.elapsed() / batch as u32;
                times.push(avg);

                // stop as soon as this config cannot beat the current best
                if let Some(cut) = cutoff
                    && avg > cut
                {
                    return Some(avg);
                }
            }
            times.sort();
            // screening keeps the optimistic (min) time so one noisy batch does
            // not drop a good config and the final pass uses the median
            Some(if r#final { times[runs / 2] } else { times[0] })
        }

        // search/find best tile config
        let fill = |buf: &mut [f32], seed: u64| {
            let mut rng = SmallRng::seed_from_u64(seed);
            for v in buf {
                *v = rng.random_range(0.0..1.0);
            }
        };

        let mut a = vec![0.0f32; gemm_cfg.a_len];
        let mut b = vec![0.0f32; gemm_cfg.b_len];
        fill(&mut a, seed.wrapping_sub(1));
        fill(&mut b, seed.wrapping_add(1));

        // few known-good configs first, so the cutoff prunes the rest early
        fn priority(c: &TileConfig) -> Option<usize> {
            const SEEDS: [(u32, u32, u32, u32, u32); 3] =
                [(64, 64, 16, 8, 8), (128, 128, 16, 8, 8), (64, 64, 8, 8, 8)];
            SEEDS
                .iter()
                .position(|s| (c.block_m, c.block_n, c.block_k, c.thread_m, c.thread_n) == *s)
        }

        // create candidate configs and sort by priority (known-good first)
        let k_pow2 = gemm_cfg.k.max(1).next_power_of_two();
        let mut valid: Vec<TileConfig> = candidates()
            .into_iter()
            .filter(|c| c.is_valid(gemm_cfg.m, gemm_cfg.n) && c.block_k as usize <= k_pow2)
            .collect();
        valid.sort_by_key(priority);
        if valid.is_empty() {
            return fallback_cfg;
        }

        // one set of device buffers shared by every candidate
        let mut gemm = match Gemm::new(gemm_cfg, &valid[0]) {
            Ok(g) => g,
            Err(_) => return fallback_cfg,
        };
        if gemm.upload_a(&a).is_err() || gemm.upload_b(&b).is_err() {
            return fallback_cfg;
        }

        // stage 1: cheap screening of every candidate
        let mut screened: Vec<(TileConfig, Duration)> = Vec::new();
        let mut best: Option<Duration> = None;
        for cfg in valid {
            gemm.set_tile_cfg(cfg);
            let cutoff = best.map(|t| t.mul_f64(1.1));
            // bad config can panic at compile/launch time get skipped it
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                bench_cfg(&mut gemm, cutoff, false)
            }));
            if let Ok(Some(t)) = res {
                screened.push((cfg, t));
                if best.is_none_or(|bt| t < bt) {
                    best = Some(t);
                }
            }
        }
        screened.sort_by_key(|(_, t)| *t);

        // stage 2: re-benchmark the closest contenders with better statistics
        let threshold = best.map(|t| t.mul_f64(1.125));
        let finalists: Vec<TileConfig> = screened
            .iter()
            .filter(|(_, t)| threshold.is_none_or(|th| *t <= th))
            .take(12)
            .map(|(c, _)| *c)
            .collect();

        let mut winner: Option<(Self, Duration)> = None;
        for cfg in finalists {
            gemm.set_tile_cfg(cfg);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                bench_cfg(&mut gemm, None, true)
            }));
            if let Ok(Some(t)) = res
                && winner.is_none_or(|(_, wt)| t < wt)
            {
                winner = Some((cfg, t));
            }
        }

        winner
            .map(|(cfg, _)| cfg)
            .or_else(|| screened.first().map(|(cfg, _)| *cfg))
            .unwrap_or(fallback_cfg)
    }
}

// ---

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GemmConfig {
    a_len: usize,
    b_len: usize,
    c_len: usize,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
    trans_a: bool,
    trans_b: bool,
}

impl GemmConfig {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> Self {
        // dimensions of A and B as "stored"
        let a_rows = if trans_a { k } else { m };
        let a_cols = if trans_a { m } else { k };
        let b_rows = if trans_b { n } else { k };
        let b_cols = if trans_b { k } else { n };

        // required slice length for a column-major rows x cols matrix with leading dim ld
        let need = |rows: usize, cols: usize, ld: usize| {
            if rows == 0 || cols == 0 {
                0
            } else {
                (cols - 1) * ld + rows
            }
        };

        if lda == 0 || lda < a_rows {
            panic!("lda must be >= rows of stored A and non-zero");
        }
        if ldb == 0 || ldb < b_rows {
            panic!("ldb must be >= rows of stored B and non-zero");
        }
        if ldc == 0 || ldc < m {
            panic!("ldc must be >= rows of C and non-zero");
        }

        let a_len = need(a_rows, a_cols, lda);
        let b_len = need(b_rows, b_cols, ldb);
        let c_len = need(m, n, ldc);

        Self {
            a_len,
            b_len,
            c_len,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            trans_a,
            trans_b,
        }
    }
}

// ---

pub struct Gemm {
    client: Client,
    handle_a: Handle,
    handle_b: Handle,
    handle_c: Handle,
    gemm_config: GemmConfig,
    tile_config: TileConfig,
}

impl Gemm {
    pub fn new(gemm_cfg: &GemmConfig, tile_cfg: &TileConfig) -> Result<Self> {
        let client = GPU_BACKEND.client();

        let handle_a = client.create_from_slice(f32::as_bytes(&vec![0.0f32; gemm_cfg.a_len]));
        let handle_b = client.create_from_slice(f32::as_bytes(&vec![0.0f32; gemm_cfg.b_len]));
        let handle_c = client.create_from_slice(f32::as_bytes(&vec![0.0f32; gemm_cfg.c_len]));

        Ok(Self {
            client,
            handle_a,
            handle_b,
            handle_c,
            gemm_config: *gemm_cfg,
            tile_config: *tile_cfg,
        })
    }

    pub fn set_tile_cfg(&mut self, cfg: TileConfig) {
        self.tile_config = cfg;
    }

    pub fn set_gemm_cfg(&mut self, cfg: GemmConfig) {
        self.gemm_config = cfg;
    }

    pub fn upload_a(&mut self, a: &[f32]) -> Result<()> {
        let excepted = self.gemm_config.a_len;
        if a.len() < excepted {
            panic!(
                "matrix A buffer too small, excepted {} but got {}",
                excepted,
                a.len()
            );
        }

        let a = a[..excepted].to_vec();
        self.client.write(&self.handle_a, Bytes::from_elems(a));
        Ok(())
    }
    pub fn upload_b(&mut self, b: &[f32]) -> Result<()> {
        let excepted = self.gemm_config.b_len;
        if b.len() < excepted {
            panic!(
                "matrix B buffer too small, excepted {} but got {}",
                excepted,
                b.len()
            );
        }

        let b = b[..excepted].to_vec();
        self.client.write(&self.handle_b, Bytes::from_elems(b));
        Ok(())
    }
    pub fn upload_c(&mut self, c: &[f32]) -> Result<()> {
        let excepted = self.gemm_config.c_len;
        if c.len() < excepted {
            panic!(
                "matrix C buffer too small, excepted {} but got {}",
                excepted,
                c.len()
            );
        }

        let c = c[..excepted].to_vec();
        self.client.write(&self.handle_c, Bytes::from_elems(c));
        Ok(())
    }

    pub fn launch(&self, alpha: f32, beta: f32) -> Result<()> {
        // required slice length for each matrix, as stored (column-major, leading dims ld)
        // A stored: m x k (N) or k x m (T)
        // B stored: k x n (N) or n x k (T)

        let m = self.gemm_config.m;
        let n = self.gemm_config.n;
        let k = self.gemm_config.k;

        let lda = self.gemm_config.lda;
        let ldb = self.gemm_config.ldb;
        let ldc = self.gemm_config.ldc;

        let a_len = if self.gemm_config.trans_a {
            (m - 1) * lda + k
        } else {
            (k - 1) * lda + m
        };
        let b_len = if self.gemm_config.trans_b {
            (k - 1) * ldb + n
        } else {
            (n - 1) * ldb + k
        };
        // scale the logical elements (cols - 1) * ldc + rows, padding is untouched
        let c_len = (n - 1) * ldc + m;

        let grid_y = (self.gemm_config.m as u32).div_ceil(self.tile_config.block_m);
        let grid_x = (self.gemm_config.n as u32).div_ceil(self.tile_config.block_n);

        let threads_y = self.tile_config.block_m / self.tile_config.thread_m;
        let threads_x = self.tile_config.block_n / self.tile_config.thread_n;

        if beta == 0.0 {
            unsafe {
                fill_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_2d(threads_x, threads_y),
                    m as u32,
                    n as u32,
                    ldc as u32,
                    self.tile_config.thread_m,
                    self.tile_config.thread_n,
                    BufferArg::from_raw_parts(self.handle_c.clone(), c_len),
                );
            }
        } else if beta != 1.0 {
            unsafe {
                scal_kernel::launch_unchecked(
                    &self.client,
                    CubeCount::Static(grid_x, grid_y, 1),
                    CubeDim::new_2d(threads_x, threads_y),
                    m as u32,
                    n as u32,
                    ldc as u32,
                    beta,
                    self.tile_config.thread_m,
                    self.tile_config.thread_n,
                    BufferArg::from_raw_parts(self.handle_c.clone(), c_len),
                );
            }
        }

        if k == 0 || alpha == 0.0 {
            return Ok(());
        }

        unsafe {
            gemm_kernel::launch_unchecked(
                &self.client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_2d(threads_x, threads_y),
                m as u32,
                n as u32,
                k as u32,
                lda as u32,
                ldb as u32,
                ldc as u32,
                alpha,
                self.tile_config.block_m,
                self.tile_config.block_n,
                self.tile_config.block_k,
                self.tile_config.thread_m,
                self.tile_config.thread_n,
                self.gemm_config.trans_a,
                self.gemm_config.trans_b,
                BufferArg::from_raw_parts(self.handle_a.clone(), a_len),
                BufferArg::from_raw_parts(self.handle_b.clone(), b_len),
                BufferArg::from_raw_parts(self.handle_c.clone(), c_len),
            );
        }

        Ok(())
    }

    pub fn sync(&mut self) -> Result<()> {
        cubecl::future::block_on(self.client.sync())?;
        Ok(())
    }

    pub fn download(&self, c: &mut [f32]) -> Result<()> {
        let excepted = self.gemm_config.c_len;
        if c.len() < excepted {
            panic!(
                "matrix C buffer too small, excepted {} but got {}",
                excepted,
                c.len()
            );
        }

        let c_bytes = self.client.read_one_unchecked(self.handle_c.clone());
        let c_elems = f32::from_bytes(&c_bytes);
        c[..excepted].copy_from_slice(&c_elems[..excepted]);
        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gemm(
    m: usize, // rows of C and op(A)
    n: usize, // cols of C and op(B)
    k: usize, // inner dimension
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
    is_trans_a: bool, // default layout is column-major
    is_trans_b: bool,
    tile_config: &TileConfig,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }

    // dimensions of A and B as "stored"
    let a_rows = if is_trans_a { k } else { m };
    let a_cols = if is_trans_a { m } else { k };
    let b_rows = if is_trans_b { n } else { k };
    let b_cols = if is_trans_b { k } else { n };

    // required slice length for a column-major rows x cols matrix with leading dim ld
    let need = |rows: usize, cols: usize, ld: usize| {
        if rows == 0 || cols == 0 {
            0
        } else {
            (cols - 1) * ld + rows
        }
    };

    if lda == 0 || lda < a_rows {
        panic!("lda must be >= rows of stored A and non-zero");
    }
    if ldb == 0 || ldb < b_rows {
        panic!("ldb must be >= rows of stored B and non-zero");
    }
    if ldc == 0 || ldc < m {
        panic!("ldc must be >= rows of C and non-zero");
    }

    let excepted_a = need(a_rows, a_cols, lda);
    if a.len() < excepted_a {
        panic!(
            "matrix A buffer too small, excepted {} but got {}",
            excepted_a,
            a.len()
        );
    }
    let excepted_b = need(b_rows, b_cols, ldb);
    if b.len() < excepted_b {
        panic!(
            "matrix B buffer too small, excepted {} but got {}",
            excepted_b,
            b.len()
        );
    }
    let excepted_c = need(m, n, ldc);
    if c.len() < excepted_c {
        panic!(
            "matrix C buffer too small, excepted {} but got {}",
            excepted_c,
            c.len()
        );
    }

    // init gpu backend and create handles for A, B, C
    let device: Device = GPU_BACKEND.dynamic_cast();

    let a_handle = device
        .client()
        .create_from_slice(f32::as_bytes(&a[..excepted_a]));
    let b_handle = device
        .client()
        .create_from_slice(f32::as_bytes(&b[..excepted_b]));
    let c_handle = device
        .client()
        .create_from_slice(f32::as_bytes(&c[..excepted_c]));

    let grid_y = (m as u32).div_ceil(tile_config.block_m);
    let grid_x = (n as u32).div_ceil(tile_config.block_n);

    let threads_y = tile_config.block_m / tile_config.thread_m;
    let threads_x = tile_config.block_n / tile_config.thread_n;

    // C = beta * C  (beta == 0 overwrites, so NaN/Inf already in C do not leak through)
    if beta == 0.0 {
        unsafe {
            fill_kernel::launch_unchecked(
                &device.client(),
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_2d(threads_x, threads_y),
                m as u32,
                n as u32,
                ldc as u32,
                tile_config.thread_m,
                tile_config.thread_n,
                BufferArg::from_raw_parts(c_handle.clone(), excepted_c),
            );
        }
    } else if beta != 1.0 {
        unsafe {
            scal_kernel::launch_unchecked(
                &device.client(),
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_2d(threads_x, threads_y),
                m as u32,
                n as u32,
                ldc as u32,
                beta,
                tile_config.thread_m,
                tile_config.thread_n,
                BufferArg::from_raw_parts(c_handle.clone(), excepted_c),
            );
        }
    }

    // nothing to compute below (k == 0 still applied beta above)
    if k == 0 || alpha == 0.0 {
        return Ok(());
    }

    unsafe {
        gemm_kernel::launch_unchecked(
            &device.client(),
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_2d(threads_x, threads_y),
            m as u32,
            n as u32,
            k as u32,
            lda as u32,
            ldb as u32,
            ldc as u32,
            alpha,
            tile_config.block_m,
            tile_config.block_n,
            tile_config.block_k,
            tile_config.thread_m,
            tile_config.thread_n,
            is_trans_a,
            is_trans_b,
            BufferArg::from_raw_parts(a_handle.clone(), excepted_a),
            BufferArg::from_raw_parts(b_handle.clone(), excepted_b),
            BufferArg::from_raw_parts(c_handle.clone(), excepted_c),
        );
    }

    // read back C from the device
    c[..excepted_c].copy_from_slice(f32::from_bytes(
        &device.client().read_one_unchecked(c_handle),
    ));

    Ok(())
}

#[allow(unused)]
fn scal(
    m: usize,
    n: usize,
    alpha: f32,
    x: &mut [f32],
    ldc: usize,
    tile_config: &TileConfig,
    device: &Device,
) -> Result<()> {
    if m == 0 || n == 0 || alpha == 1.0 {
        return Ok(());
    }
    // scale the logical elements (cols - 1) * ldc + rows, padding is untouched
    let x_len = (n - 1) * ldc + m;

    let client = device.client();
    let handle = client.create_from_slice(f32::as_bytes(&x[..x_len]));

    let grid_y = (m as u32).div_ceil(tile_config.block_m);
    let grid_x = (n as u32).div_ceil(tile_config.block_n);

    let threads_y = tile_config.block_m / tile_config.thread_m;
    let threads_x = tile_config.block_n / tile_config.thread_n;

    unsafe {
        scal_kernel::launch_unchecked(
            &client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_2d(threads_x, threads_y),
            m as u32,
            n as u32,
            ldc as u32,
            alpha,
            tile_config.thread_m,
            tile_config.thread_n,
            BufferArg::from_raw_parts(handle.clone(), x_len),
        );
    }

    x[..x_len].copy_from_slice(f32::from_bytes(&client.read_one_unchecked(handle)));
    Ok(())
}

#[cube(launch_unchecked)]
fn scal_kernel(m: u32, n: u32, ldc: u32, alpha: f32, thread_m: u32, thread_n: u32, x: &mut [f32]) {
    let thread_row = ABSOLUTE_POS_Y;
    let thread_col = ABSOLUTE_POS_X;

    for local_row in 0..thread_m {
        let row = thread_row * thread_m + local_row;
        if row >= m {
            continue;
        }

        for local_col in 0..thread_n {
            let col = thread_col * thread_n + local_col;
            if col < n {
                x[(col * ldc + row) as usize] *= alpha;
            }
        }
    }
}

#[cube(launch_unchecked)]
fn fill_kernel(m: u32, n: u32, ldc: u32, thread_m: u32, thread_n: u32, x: &mut [f32]) {
    let thread_row = ABSOLUTE_POS_Y;
    let thread_col = ABSOLUTE_POS_X;

    for local_row in 0..thread_m {
        let row = thread_row * thread_m + local_row;
        if row >= m {
            continue;
        }

        for local_col in 0..thread_n {
            let col = thread_col * thread_n + local_col;
            if col < n {
                x[(col * ldc + row) as usize] = f32::new(0.0);
            }
        }
    }
}

#[allow(unused)]
#[allow(clippy::too_many_arguments)]
fn gemm_impl(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    trans_a: bool,
    trans_b: bool,
    tile_config: &TileConfig,
    device: &Device,
) -> Result<()> {
    // required slice length for each matrix, as stored (column-major, leading dims ld)
    // A stored: m x k (N) or k x m (T)
    // B stored: k x n (N) or n x k (T)
    let a_len = if trans_a {
        (m - 1) * lda + k
    } else {
        (k - 1) * lda + m
    };
    let b_len = if trans_b {
        (k - 1) * ldb + n
    } else {
        (n - 1) * ldb + k
    };
    let c_len = (n - 1) * ldc + m;

    let client = device.client();
    let handle_a = client.create_from_slice(f32::as_bytes(&a[..a_len]));
    let handle_b = client.create_from_slice(f32::as_bytes(&b[..b_len]));
    let handle_c = client.create_from_slice(f32::as_bytes(&c[..c_len]));

    let grid_y = (m as u32).div_ceil(tile_config.block_m);
    let grid_x = (n as u32).div_ceil(tile_config.block_n);

    let threads_y = tile_config.block_m / tile_config.thread_m;
    let threads_x = tile_config.block_n / tile_config.thread_n;

    unsafe {
        gemm_kernel::launch_unchecked(
            &client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_2d(threads_x, threads_y),
            m as u32,
            n as u32,
            k as u32,
            lda as u32,
            ldb as u32,
            ldc as u32,
            alpha,
            tile_config.block_m,
            tile_config.block_n,
            tile_config.block_k,
            tile_config.thread_m,
            tile_config.thread_n,
            trans_a,
            trans_b,
            BufferArg::from_raw_parts(handle_a.clone(), a_len),
            BufferArg::from_raw_parts(handle_b.clone(), b_len),
            BufferArg::from_raw_parts(handle_c.clone(), c_len),
        );
    }

    c[..c_len].copy_from_slice(f32::from_bytes(&client.read_one_unchecked(handle_c)));
    Ok(())
}

#[cube(launch_unchecked)]
fn gemm_kernel(
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    alpha: f32,
    #[comptime] block_m: u32,
    #[comptime] block_n: u32,
    #[comptime] block_k: u32,
    #[comptime] thread_m: u32,
    #[comptime] thread_n: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    let threads_x = block_n / thread_n;
    let threads_y = block_m / thread_m;
    let num_threads = threads_x * threads_y;

    let tile_x = UNIT_POS_X;
    let tile_y = UNIT_POS_Y;
    let tile_idx = tile_y * threads_x + tile_x;

    let block_row = CUBE_POS_Y * block_m;
    let block_col = CUBE_POS_X * block_n;

    // both shared tiles are k-major: A is [kk][r], B is [kk][col]
    // rows are padded by 4 floats to avoid bank conflicts on strided writes
    let a_stride = comptime!(block_m + 4);
    let b_stride = comptime!(block_n + 4);

    // double shared buffer, two copies of each tile, back to back
    let a_buf_len = comptime!(block_k * a_stride);
    let b_buf_len = comptime!(block_k * b_stride);
    let mut a_shared = Shared::<[f32]>::new_slice((2 * a_buf_len) as usize);
    let mut b_shared = Shared::<[f32]>::new_slice((2 * b_buf_len) as usize);

    let num_k_tiles = k.div_ceil(block_k);
    let a_tile_len = block_m * block_k;
    let b_tile_len = block_k * block_n;

    // init the accumulator for this thread's thread_m x thread_n patch of C
    let mut acc = Array::<f32>::new((thread_m * thread_n) as usize);
    #[unroll]
    for i in 0..thread_m * thread_n {
        acc[i as usize] = f32::new(0.0);
    }
    // init the register for this thread's thread_m x thread_n patch of A and B
    let mut a_register = Array::<f32>::new(thread_m as usize);
    let mut b_register = Array::<f32>::new(thread_n as usize);

    // loop over k-tiles, loading A and B into shared memory, then computing the outer product
    // each tile is loaded into the shared buffer twice, back to back
    // LOAD tile kt into buffer at kt%2 and COMPUTE tile kt-1 from buffer at (kt-1)%2
    for kt in 0..num_k_tiles + 1 {
        let load_buf = kt % 2;
        let comp_buf = (kt + 1) % 2;

        // skip the last iteration, which is just used to computation
        if kt < num_k_tiles {
            let k_start = kt * block_k;

            // A: global -> shared
            // N: r is contiguous
            // T: k is contiguous
            // the fast thread index walks whichever dim is contiguous in global memory
            {
                let a_tile = a_shared.as_mut_slice();
                let a_off = load_buf * a_buf_len;
                #[unroll]
                for l in 0..a_tile_len.div_ceil(num_threads) {
                    let idx = tile_idx + l * num_threads;
                    if idx < a_tile_len {
                        let r = if trans_a {
                            idx / block_k
                        } else {
                            idx % block_m
                        };
                        let kk = if trans_a {
                            idx % block_k
                        } else {
                            idx / block_m
                        };
                        let g_r = block_row + r;
                        let g_k = k_start + kk;
                        a_tile[(a_off + kk * a_stride + r) as usize] = if g_r < m && g_k < k {
                            let a_idx = if trans_a {
                                g_k + g_r * lda
                            } else {
                                g_r + g_k * lda
                            };
                            a[a_idx as usize]
                        } else {
                            f32::new(0.0)
                        };
                    }
                }
            }

            // B: global -> shared
            // N: k is contiguous
            // T: cols are contiguous
            {
                let b_tile = b_shared.as_mut_slice();
                let b_off = load_buf * b_buf_len;
                #[unroll]
                for l in 0..b_tile_len.div_ceil(num_threads) {
                    let idx = tile_idx + l * num_threads;
                    if idx < b_tile_len {
                        let kk = if trans_b {
                            idx / block_n
                        } else {
                            idx % block_k
                        };
                        let col = if trans_b {
                            idx % block_n
                        } else {
                            idx / block_k
                        };
                        let g_k = k_start + kk;
                        let g_c = block_col + col;
                        b_tile[(b_off + kk * b_stride + col) as usize] = if g_k < k && g_c < n {
                            let b_idx = if trans_b {
                                g_c + g_k * ldb
                            } else {
                                g_k + g_c * ldb
                            };
                            b[b_idx as usize]
                        } else {
                            f32::new(0.0)
                        };
                    }
                }
            }
        }

        // COMPUTE tile kt-1 from the other buffer, skip first iteration
        if kt > 0 {
            // register-blocked outer products, accumulating into this thread's thread_m x thread_n patch
            let a_tile = a_shared.as_slice();
            let b_tile = b_shared.as_slice();
            let a_off = comp_buf * a_buf_len;
            let b_off = comp_buf * b_buf_len;
            #[unroll]
            for kk in 0..block_k {
                #[unroll]
                for i in 0..thread_m {
                    a_register[i as usize] =
                        a_tile[(a_off + kk * a_stride + tile_y * thread_m + i) as usize];
                }
                #[unroll]
                for j in 0..thread_n {
                    b_register[j as usize] =
                        b_tile[(b_off + kk * b_stride + tile_x * thread_n + j) as usize];
                }
                #[unroll]
                for i in 0..thread_m {
                    #[unroll]
                    for j in 0..thread_n {
                        acc[(i * thread_n + j) as usize] +=
                            a_register[i as usize] * b_register[j as usize];
                    }
                }
            }
        }

        sync_cube(); // no threads overwrite tiles until everyone is done reading
    }

    // write TM x TN block to C from the accumulator, also mul_add alpha
    #[unroll]
    for i in 0..thread_m {
        #[unroll]
        for j in 0..thread_n {
            let r = block_row + tile_y * thread_m + i;
            let col = block_col + tile_x * thread_n + j;
            if r < m && col < n {
                let idx = (r + col * ldc) as usize;
                c[idx] += alpha * acc[(i * thread_n + j) as usize];
            }
        }
    }
}
