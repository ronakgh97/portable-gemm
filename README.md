Portable-GPU `SGEMM` with `autotuning` using [cubeCL](https://github.com/tracel-ai/cubecl)

Reference: https://tracel.ai/blog/sota-multiplatform-matmul/

Unsage:

```rust
use portable_gemm::{Gemm, GemmConfig, TileConfig};
fn main() {
    let m = 4096;
    let n = 4096;
    let k = 4096;
    let mut gemm_cfg = GemmConfig::new(m, n, k, m, k, m, false, false);
    //                                      lda, ldb, ldc, trans_a, trans_b
    
    let tile_cfg = TileConfig::new(64, 64, 64, 8, 8);
    // auto-tuning takes mins for first time 
    // let tuned_cfg = TileConfig::autotune(&gemm_cfg, 96); // seed=96
    
    let gemm = Gemm::new(&gemm_cfg, &tile_cfg);
    gemm.upload_a(&vec![1.2345f32; m * k]);
    gemm.upload_b(&vec![6.7890f32; k * n]);
    gemm.upload_c(&vec![0.0f32; m * n]);
    
    gemm.launch(2.0, 1.0); // alpha=2.0, beta=1.0
    
    gemm.sync(); // wait for completion
    // gemm.download()
}
```

Benchmarks:

```shell
cargo bench --bench perf -- 12 64 4096 4096 4096

target device: NVIDIA GeForce RTX 5060 Laptop GPU
max memory: 8518369280
max shared memory: 101376
max units per cube: 1024
max cube count: (2147483647, 65535, 65535)
max cube dim: (1024, 1024, 64)

M: 4096, N: 4096, K: 4096
cube_y: 64
cube_x: 64
threads_y_per_cube: 8
threads_x_per_cube: 8

first: 8.20 TFLOPS
last: 5.71 TFLOPS
median: 7.57 TFLOPS
mean: 7.33 TFLOPS
std_dev: 0.68 TFLOPS
time took: 1.1994595s
```

```shell
cargo bench --bench autotune

target device: NVIDIA GeForce RTX 5060 Laptop GPU

shape cfg: m: 256, n: 256, k: 256
fixed cfgs GFLOPS: small: 771.37, medium: 716.98, big: 457.77
tuned cfgs GFLOPS: 964.21, tuning time: 152.65s, speedup over medium: 1.34x
tuned cfg: b16x32x32 t8x2

shape cfg: m: 1024, n: 1024, k: 1024
fixed cfgs GFLOPS: small: 5156.02, medium: 5302.43, big: 5056.47
tuned cfgs GFLOPS: 6395.13, tuning time: 20.78s, speedup over medium: 1.21x
tuned cfg: b128x32x16 t4x8

shape cfg: m: 2048, n: 2048, k: 2048
fixed cfgs GFLOPS: small: 5805.38, medium: 7143.10, big: 7153.81
tuned cfgs GFLOPS: 7155.89, tuning time: 131.32s, speedup over medium: 1.00x
tuned cfg: b64x64x16 t8x4

shape cfg: m: 4096, n: 64, k: 4096
fixed cfgs GFLOPS: small: 4431.46, medium: 3086.80, big: 2229.30
tuned cfgs GFLOPS: 5285.46, tuning time: 35.57s, speedup over medium: 1.71x
tuned cfg: b64x32x16 t4x4

shape cfg: m: 64, n: 4096, k: 4096
fixed cfgs GFLOPS: small: 3825.91, medium: 3089.02, big: 2260.51
tuned cfgs GFLOPS: 5216.14, tuning time: 35.81s, speedup over medium: 1.69x
tuned cfg: b64x32x16 t4x4

shape cfg: m: 1000, n: 1000, k: 1000
fixed cfgs GFLOPS: small: 4663.09, medium: 4932.18, big: 5022.60
tuned cfgs GFLOPS: 6305.17, tuning time: 19.65s, speedup over medium: 1.28x
tuned cfg: b128x32x8 t4x8

shape cfg: m: 64, n: 16384, k: 576
fixed cfgs GFLOPS: small: 2079.82, medium: 3158.89, big: 2744.12
tuned cfgs GFLOPS: 4979.22, tuning time: 23.46s, speedup over medium: 1.58x
tuned cfg: b64x32x16 t4x8

shape cfg: m: 16384, n: 64, k: 576
fixed cfgs GFLOPS: small: 4139.68, medium: 4300.32, big: 3017.64
tuned cfgs GFLOPS: 5383.06, tuning time: 21.28s, speedup over medium: 1.25x
tuned cfg: b128x32x8 t4x8
```