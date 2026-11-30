use portable_gemm::{TileConfig, gemm};
use rand::{RngExt, rng};

// pub struct Gemm {
//     client: Client,
//     handle_a: Handle,
//     handle_b: Handle,
//     handle_c: Handle,
//     a_len: usize, b_len: usize, c_len: usize,
//     m: usize, n: usize, k: usize,
//     lda: usize, ldb: usize, ldc: usize,
//     trans_a: bool, trans_b: bool,
// }
//
// impl Gemm {
//     pub fn new(m, n, k, lda, ldb, ldc, trans_a, trans_b, tile: &TileConfig) -> Result<Self>;
//     pub fn upload(&mut self, a: &[f32], b: &[f32], c: &[f32]) -> Result<()>;  // or separate setters
//     pub fn launch(&self, alpha: f32, beta: f32) -> Result<()>;               // kernel only
//     pub fn readback(&self, c: &mut [f32]) -> Result<()>;
// }

#[inline]
#[allow(unused)]
#[allow(clippy::too_many_arguments)]
fn gemm_checker(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
    ta: bool,
    tb: bool,
) {
    if beta == 0.0 {
        for j in 0..n {
            c[j * ldc..j * ldc + m].fill(0.0);
        }
    } else if beta != 1.0 {
        for j in 0..n {
            for i in 0..m {
                c[j * ldc + i] *= beta;
            }
        }
    }

    #[inline]
    fn gemm_blocked<const TA: bool, const TB: bool>(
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
    ) {
        const MC: usize = 64;
        const NC: usize = 64;

        const MR: usize = 4;
        const NR: usize = 4;

        #[inline]
        fn micro_kernel_4x4<const TA: bool, const TB: bool>(
            k: usize,
            alpha: f32,
            a: &[f32],
            lda: usize,
            b: &[f32],
            ldb: usize,
            c: &mut [f32],
            ldc: usize,
            i: usize,
            j: usize,
            rows: usize,
            cols: usize,
        ) {
            let mut acc = [[0.0f32; MR]; NR];

            for p in 0..k {
                let mut av = [0.0f32; MR];
                let mut bv = [0.0f32; NR];
                for (r, av) in av.iter_mut().enumerate().take(rows) {
                    let ai = if TA {
                        p + (i + r) * lda
                    } else {
                        i + r + p * lda
                    };

                    *av = a[ai];
                }
                for (col, bv) in bv.iter_mut().enumerate().take(cols) {
                    let bi = if TB {
                        j + col + p * ldb
                    } else {
                        p + (j + col) * ldb
                    };

                    *bv = b[bi];
                }
                for (col, acc_col) in acc.iter_mut().enumerate().take(cols) {
                    for r in 0..rows {
                        acc_col[r] = av[r].mul_add(bv[col], acc_col[r]);
                    }
                }
            }

            for (col, acc_col) in acc.iter().enumerate().take(cols) {
                let cbase = (j + col) * ldc + i;
                for r in 0..rows {
                    c[cbase + r] = alpha.mul_add(acc_col[r], c[cbase + r]);
                }
            }
        }

        for jj in (0..n).step_by(NC) {
            let j_end = (jj + NC).min(n);
            for ii in (0..m).step_by(MC) {
                let i_end = (ii + MC).min(m);
                for j in (jj..j_end).step_by(NR) {
                    let cols = (j + NR).min(j_end) - j;
                    for i in (ii..i_end).step_by(MR) {
                        let rows = (i + MR).min(i_end) - i;
                        micro_kernel_4x4::<TA, TB>(
                            k, alpha, a, lda, b, ldb, c, ldc, i, j, rows, cols,
                        );
                    }
                }
            }
        }
    }

    match (ta, tb) {
        (false, false) => gemm_blocked::<false, false>(m, n, k, alpha, a, lda, b, ldb, c, ldc),
        (false, true) => gemm_blocked::<false, true>(m, n, k, alpha, a, lda, b, ldb, c, ldc),
        (true, false) => gemm_blocked::<true, false>(m, n, k, alpha, a, lda, b, ldb, c, ldc),
        (true, true) => gemm_blocked::<true, true>(m, n, k, alpha, a, lda, b, ldb, c, ldc),
    }
}

#[test]
fn numerical_correctness() {
    const M: usize = 1024;
    const N: usize = 1024;
    const K: usize = 1024;
    let mut rng = rng();

    let a: Vec<f32> = (0..M * K).map(|_| rng.random_range(0.0..1.0)).collect();
    let b: Vec<f32> = (0..K * N).map(|_| rng.random_range(0.0..1.0)).collect();
    let mut c: Vec<f32> = (0..M * N).map(|_| rng.random_range(0.0..1.0)).collect();

    let diff_tolerance = |c1: &[f32], c2: &[f32]| {
        for (i, (v1, v2)) in c1.iter().zip(c2.iter()).enumerate() {
            let diff = (v1 - v2).abs();
            assert!(
                diff <= 1e-4,
                "mismatch at index {}: {} vs {}, diff = {}",
                i,
                v1,
                v2,
                diff
            );
        }
    };

    let tile_config = TileConfig::default();

    let mut test_cases = |ta: bool, tb: bool| {
        let mut c1 = c.clone();
        let mut c2 = c.clone();
        gemm_checker(M, N, K, 1.0, &a, K, &b, N, 2.0, &mut c1, N, ta, tb);
        c.fill(1.0);
        gemm(
            M,
            N,
            K,
            1.0,
            &a,
            K,
            &b,
            N,
            2.0,
            &mut c2,
            N,
            ta,
            tb,
            &tile_config,
        )
        .unwrap();
        diff_tolerance(&c1, &c2);
        c.fill(1.0);
    };

    test_cases(false, false);
    test_cases(true, false);
    test_cases(false, true);
    test_cases(true, true);
}
