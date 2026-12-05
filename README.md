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
fingerprint: ptx_sm120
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
last: 5.90 TFLOPS
median: 7.80 TFLOPS
mean: 7.47 TFLOPS
std_dev: 0.69 TFLOPS
time took: 1.1770529s
```

```shell
cargo bench --bench autotune

target device: NVIDIA GeForce RTX 5060 Laptop GPU

shape cfg: m: 256, n: 256, k: 256
fixed cfgs GFLOPS: small: 431.85, medium: 468.64, big: 354.70
tuned cfgs GFLOPS: 760.87, tuning time: 133.06s, speedup over medium: 1.62x
tuned cfg: b8x16x16 t4x2

shape cfg: m: 1024, n: 1024, k: 1024
fixed cfgs GFLOPS: small: 4940.15, medium: 4516.26, big: 5037.49
tuned cfgs GFLOPS: 6791.54, tuning time: 20.18s, speedup over medium: 1.50x
tuned cfg: b16x128x32 t4x8

shape cfg: m: 2048, n: 2048, k: 2048
fixed cfgs GFLOPS: small: 5788.56, medium: 7431.70, big: 7201.49
tuned cfgs GFLOPS: 7792.03, tuning time: 138.58s, speedup over medium: 1.05x
tuned cfg: b16x128x64 t8x4

shape cfg: m: 4096, n: 64, k: 4096
fixed cfgs GFLOPS: small: 4246.56, medium: 3136.39, big: 2255.29
tuned cfgs GFLOPS: 5121.59, tuning time: 37.20s, speedup over medium: 1.63x
tuned cfg: b16x64x32 t4x4

shape cfg: m: 64, n: 4096, k: 4096
fixed cfgs GFLOPS: small: 4207.45, medium: 3418.47, big: 2178.86
tuned cfgs GFLOPS: 4995.31, tuning time: 37.63s, speedup over medium: 1.46x
tuned cfg: b16x32x64 t4x4

shape cfg: m: 1000, n: 1000, k: 1000
fixed cfgs GFLOPS: small: 4566.21, medium: 5099.44, big: 4731.49
tuned cfgs GFLOPS: 5932.96, tuning time: 20.33s, speedup over medium: 1.16x
tuned cfg: b16x128x32 t4x8

shape cfg: m: 64, n: 16384, k: 576
fixed cfgs GFLOPS: small: 2123.70, medium: 2963.59, big: 2289.54
tuned cfgs GFLOPS: 4782.10, tuning time: 24.26s, speedup over medium: 1.61x
tuned cfg: b16x64x32 t4x8

shape cfg: m: 16384, n: 64, k: 576
fixed cfgs GFLOPS: small: 3892.88, medium: 3950.16, big: 2805.29
tuned cfgs GFLOPS: 4859.05, tuning time: 22.14s, speedup over medium: 1.23x
tuned cfg: b8x128x32 t4x8
```