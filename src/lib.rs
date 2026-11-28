use anyhow::Result;
use cubecl::Device;
use cubecl::prelude::*;

#[derive(Copy, Clone, Default)]
pub struct TileConfig {
    pub block_m: u32,
    pub block_n: u32,
    pub block_k: u32,
    pub thread_m: u32,
    pub thread_n: u32,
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

    // TODO: dispatch all four GEMM variants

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
