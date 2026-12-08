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
fixed cfgs GFLOPS: small: 676.50, medium: 576.54, big: 343.80
tuned cfgs GFLOPS: 726.29, tuning time: 176.05s, speedup over medium: 1.26x
tuned cfg: b8x16x16 t4x2

shape cfg: m: 1024, n: 1024, k: 1024
fixed cfgs GFLOPS: small: 3905.94, medium: 4234.00, big: 5227.56
tuned cfgs GFLOPS: 6715.08, tuning time: 1.16s, speedup over medium: 1.59x
tuned cfg: b16x128x32 t4x8

shape cfg: m: 2048, n: 2048, k: 2048
fixed cfgs GFLOPS: small: 5823.68, medium: 6745.40, big: 6841.03
tuned cfgs GFLOPS: 8118.65, tuning time: 7.07s, speedup over medium: 1.20x
tuned cfg: b8x128x64 t8x8

shape cfg: m: 4096, n: 64, k: 4096
fixed cfgs GFLOPS: small: 4730.14, medium: 3103.30, big: 2225.14
tuned cfgs GFLOPS: 5293.28, tuning time: 1.10s, speedup over medium: 1.71x
tuned cfg: b16x64x32 t4x4

shape cfg: m: 64, n: 4096, k: 4096
fixed cfgs GFLOPS: small: 3669.03, medium: 3337.19, big: 2315.35
tuned cfgs GFLOPS: 5273.78, tuning time: 1.26s, speedup over medium: 1.58x
tuned cfg: b16x32x64 t4x4

shape cfg: m: 1000, n: 1000, k: 1000
fixed cfgs GFLOPS: small: 4834.42, medium: 4985.04, big: 4846.14
tuned cfgs GFLOPS: 6303.18, tuning time: 1.15s, speedup over medium: 1.26x
tuned cfg: b8x128x32 t4x8

shape cfg: m: 64, n: 16384, k: 576
fixed cfgs GFLOPS: small: 1816.21, medium: 3241.10, big: 2820.36
tuned cfgs GFLOPS: 4367.17, tuning time: 862.07ms, speedup over medium: 1.35x
tuned cfg: b16x64x32 t8x4

shape cfg: m: 16384, n: 64, k: 576
fixed cfgs GFLOPS: small: 4026.53, medium: 3871.67, big: 2843.60
tuned cfgs GFLOPS: 5387.87, tuning time: 746.09ms, speedup over medium: 1.39x
tuned cfg: b8x128x32 t4x8
```