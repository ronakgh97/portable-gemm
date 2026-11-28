#[derive(Copy, Clone, Default)]
pub struct TileConfig {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub tm: u32,
    pub tn: u32,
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
    is_trans_a: bool,
    is_trans_b: bool,
) {
    if m == 0 || n == 0 {
        return;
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
}
