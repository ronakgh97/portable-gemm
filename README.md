Portable-GPU `SGEMM` with `autotuning` using [cubeCL](https://github.com/tracel-ai/cubecl)

Reference: https://tracel.ai/blog/sota-multiplatform-matmul/

Benchmark:

```terminaloutput
# cargo run --bin perf --release -- 8 32 4096 4096 4096

target device: NVIDIA GeForce RTX 5060 Laptop GPU
max memory: 8518369280
max shared memory: 101376
max units per cube: 1024
max cube count: (2147483647, 65535, 65535)
max cube dim: (1024, 1024, 64)

M: 4096, N: 4096, K: 4096
cube_y: 32
cube_x: 32
threads_y_per_cube: 16
threads_x_per_cube: 16

min: 7.78 TFLOPS
max: 6.35 TFLOPS
median: 7.66 TFLOPS
mean: 7.48 TFLOPS
std_dev: 0.34 TFLOPS
time took: 1.1761575s
```