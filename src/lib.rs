use anyhow::Result;
use cubecl::Device;
use cubecl::prelude::*;
use std::slice::{from_raw_parts, from_raw_parts_mut};

#[derive(Copy, Clone)]
pub struct TileConfig {
    pub block_m: u32,
    pub block_n: u32,
    pub block_k: u32,
    pub thread_m: u32,
    pub thread_n: u32,
}

impl Default for TileConfig {
    fn default() -> Self {
        Self {
            block_m: 128,
            block_n: 128,
            block_k: 8,
            thread_m: 8,
            thread_n: 8,
        }
    }
}

impl TileConfig {
    pub fn autotune() -> Self {
        todo!()
    }
}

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
    tile_config: TileConfig,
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

    let excepted = need(a_rows, a_cols, lda);
    if a.len() < excepted {
        panic!(
            "matrix A buffer too small, excepted {} but got {}",
            excepted,
            a.len()
        );
    }
    let excepted = need(b_rows, b_cols, ldb);
    if b.len() < excepted {
        panic!(
            "matrix B buffer too small, excepted {} but got {}",
            excepted,
            b.len()
        );
    }
    let excepted = need(m, n, ldc);
    if c.len() < excepted {
        panic!(
            "matrix C buffer too small, excepted {} but got {}",
            excepted,
            c.len()
        );
    }

    // init wgpu backend
    let device = Device::wgpu(Default::default())?;

    // C = beta * C  (beta == 0 overwrites, so NaN/Inf already in C do not leak through)
    if beta == 0.0 {
        for j in 0..n {
            c[j * ldc..j * ldc + m].fill(0.0);
        }
    } else if beta != 1.0 {
        unsafe { scal(m, n, beta, c, ldc, &tile_config, &device)? };
    }

    // nothing to accumulate (k == 0 still applied beta above)
    if k == 0 || alpha == 0.0 {
        return Ok(());
    }

    let (ap, bp, cp) = (a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    unsafe {
        match (is_trans_a, is_trans_b) {
            (false, false) => gemm_nn(
                m,
                n,
                k,
                alpha,
                ap,
                lda,
                bp,
                ldb,
                cp,
                ldc,
                &tile_config,
                &device,
            ),
            _ => todo!(), // (false, true) => gemm_nt(m, n, k, alpha, ap, lda, bp, ldb, cp, ldc, &tile_config, &device),
                          // (true, false) => gemm_tn(m, n, k, alpha, ap, lda, bp, ldb, cp, ldc, &tile_config, &device),
                          // (true, true) => gemm_tt(m, n, k, alpha, ap, lda, bp, ldb, cp, ldc, &tile_config, &device),
        }
    }

    Ok(())
}

unsafe fn scal(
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

    let client = device.client();
    let handle = client.create_from_slice(f32::as_bytes(x));

    let grid_y = (m as u32).div_ceil(tile_config.thread_m);
    let grid_x = (n as u32).div_ceil(tile_config.thread_n);

    let threads_y = tile_config.block_m / tile_config.thread_m;
    let threads_x = tile_config.block_n / tile_config.thread_n;

    unsafe {
        kernel::launch_unchecked(
            &client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_2d(threads_x, threads_y),
            m as u32,
            n as u32,
            ldc as u32,
            alpha,
            tile_config.thread_m,
            tile_config.thread_n,
            BufferArg::from_raw_parts(handle.clone(), x.len()),
        );
    }

    #[cube(launch_unchecked)]
    fn kernel(m: u32, n: u32, ldc: u32, alpha: f32, thread_m: u32, thread_n: u32, x: &mut [f32]) {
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
    x.copy_from_slice(f32::from_bytes(&client.read_one_unchecked(handle)));

    Ok(())
}

unsafe fn gemm_nn(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    tile_config: &TileConfig,
    device: &Device,
) {
    let client = device.client();
    let handle_a = client.create_from_slice(f32::as_bytes(unsafe { from_raw_parts(a, lda * k) }));
    let handle_b = client.create_from_slice(f32::as_bytes(unsafe { from_raw_parts(b, ldb * n) }));
    let handle_c =
        client.create_from_slice(f32::as_bytes(unsafe { from_raw_parts_mut(c, ldc * n) }));

    let grid_y = (m as u32).div_ceil(tile_config.block_m);
    let grid_x = (n as u32).div_ceil(tile_config.block_n);

    let threads_y = tile_config.block_m / tile_config.thread_m;
    let threads_x = tile_config.block_n / tile_config.thread_n;

    unsafe {
        kernel::launch_unchecked(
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
            BufferArg::from_raw_parts(handle_a.clone(), lda * k),
            BufferArg::from_raw_parts(handle_b.clone(), ldb * n),
            BufferArg::from_raw_parts(handle_c.clone(), ldc * n),
        );
    }

    #[cube(launch_unchecked)]
    fn kernel(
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
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) {
        let threads_x = comptime!(block_n / thread_n);
        let threads_y = comptime!(block_m / thread_m);
        let num_threads = comptime!((block_n / thread_n) * (block_m / thread_m));

        let title_x = UNIT_POS_X;
        let title_y = UNIT_POS_Y;
        let title_idx = title_y * threads_x + title_x;

        let block_row = CUBE_POS_Y * block_m;
        let block_col = CUBE_POS_X * block_n;

        // allocate shared memory for the tiles
        let mut a_shared = Shared::<[f32]>::new_slice((block_m * block_k) as usize);
        let mut b_shared = Shared::<[f32]>::new_slice((block_k * block_n) as usize);

        let num_k_tiles = k.div_ceil(block_k);

        // initialize accumulator to zero
        let mut acc = Array::<f32>::new((thread_m * thread_n) as usize);
        #[unroll]
        for i in 0..thread_m * thread_n {
            acc[i as usize] = f32::new(0.0);
        }

        let mut a_register = Array::<f32>::new(thread_m as usize);
        let mut b_register = Array::<f32>::new(thread_n as usize);

        // cooperative load of A and B tiles into shared memory, then compute outer products
        for kt in 0..num_k_tiles {
            let k_start = kt * block_k;

            // load A
            {
                let a_tile = a_shared.as_mut_slice();
                #[unroll]
                for l in 0..(block_m * block_k) / num_threads {
                    let idx = title_idx + l * num_threads;
                    let r = idx / block_k;
                    let col = idx % block_k;
                    let g_r = block_row + r;
                    let g_c = k_start + col;
                    a_tile[idx as usize] = if g_r < m && g_c < k {
                        a[(g_r * k + g_c) as usize]
                    } else {
                        f32::new(0.0)
                    };
                }
            }

            // load B
            {
                let b_tile = b_shared.as_mut_slice();
                #[unroll]
                for l in 0..(block_k * block_n) / num_threads {
                    let idx = title_idx + l * num_threads;
                    let r = idx / block_n;
                    let col = idx % block_n;
                    let g_r = k_start + r;
                    let g_c = block_col + col;
                    b_tile[idx as usize] = if g_r < k && g_c < n {
                        b[(g_r * n + g_c) as usize]
                    } else {
                        f32::new(0.0)
                    };
                }
            }

            sync_cube(); // wait for all to finish

            // register-blocked outer products and fill the accumulator
            {
                let a_tile = a_shared.as_slice();
                let b_tile = b_shared.as_slice();
                for kk in 0..block_k {
                    #[unroll]
                    for i in 0..thread_m {
                        a_register[i as usize] =
                            a_tile[((title_y * thread_m + i) * block_k + kk) as usize];
                    }
                    #[unroll]
                    for j in 0..thread_n {
                        b_register[j as usize] =
                            b_tile[(kk * block_n + title_x * thread_n + j) as usize];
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

            sync_cube();
        }

        // write TM x TN block to C from the accumulator
        #[unroll]
        for i in 0..thread_m {
            #[unroll]
            for j in 0..thread_n {
                let r = block_row + title_y * thread_m + i;
                let col = block_col + title_x * thread_n + j;
                if r < m && col < n {
                    c[(r * n + col) as usize] = acc[(i * thread_n + j) as usize];
                }
            }
        }
    }
}
