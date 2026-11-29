#[inline]
#[allow(unused)]
#[allow(clippy::too_many_arguments)]
fn gemm_fallback(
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
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    #[inline(always)]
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

        #[inline(always)]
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
                for r in 0..rows {
                    let ai = if TA {
                        p + (i + r) * lda
                    } else {
                        i + r + p * lda
                    };

                    av[r] = a[ai];
                }
                for col in 0..cols {
                    let bi = if TB {
                        j + col + p * ldb
                    } else {
                        p + (j + col) * ldb
                    };

                    bv[col] = b[bi];
                }
                for col in 0..cols {
                    for r in 0..rows {
                        acc[col][r] = av[r].mul_add(bv[col], acc[col][r]);
                    }
                }
            }
            for col in 0..cols {
                let cbase = (j + col) * ldc + i;
                for r in 0..rows {
                    c[cbase + r] = alpha.mul_add(acc[col][r], c[cbase + r]);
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
