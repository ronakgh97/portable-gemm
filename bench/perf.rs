use portable_gemm::{Gemm, GemmConfig};
use rand::{RngExt, rng};
use std::hint::black_box;

fn main() {
    let warmup: usize = std::env::args()
        .nth(1)
        .expect("missing argument: warmup")
        .parse()
        .expect("failed to parse warmup");

    let runs: usize = std::env::args()
        .nth(2)
        .expect("missing argument: runs")
        .parse()
        .expect("failed to parse runs");

    let m: usize = std::env::args()
        .nth(3)
        .expect("missing argument: M")
        .parse()
        .expect("failed to parse M");
    let n: usize = std::env::args()
        .nth(4)
        .expect("missing argument: N")
        .parse()
        .expect("failed to parse N");
    let k: usize = std::env::args()
        .nth(5)
        .expect("missing argument: K")
        .parse()
        .expect("failed to parse K");

    let mut rng = rng();
    let a: Vec<f32> = (0..m * k).map(|_| rng.random_range(0.0..1.0)).collect();
    let b: Vec<f32> = (0..k * n).map(|_| rng.random_range(0.0..1.0)).collect();
    let c: Vec<f32> = (0..m * n).map(|_| rng.random_range(0.0..1.0)).collect();
    black_box(&a);
    black_box(&b);
    black_box(&c);

    let tile_config = portable_gemm::TileConfig {
        block_m: 128,
        block_n: 128,
        block_k: 16,
        thread_m: 8,
        thread_n: 8,
    };

    // lda = m, ldb = k, ldc = m
    let gemm_cfg = GemmConfig::new(m, n, k, m, k, m, false, false);

    let info = &*portable_gemm::DEVICE_INFO;
    println!("target device: {}", info.name);
    println!("max memory: {}", info.max_memory);
    println!("max shared memory: {}", info.max_shared_memory);
    println!("max units per cube: {}", info.max_units_per_cube);
    println!("max cube count: {:?}", info.max_cube_count);
    println!("max cube dim: {:?}", info.max_cube_dim);
    println!();
    println!("M: {}, N: {}, K: {}", m, n, k);
    println!("cube_y: {}", (m as u32).div_ceil(tile_config.block_m));
    println!("cube_x: {}", (n as u32).div_ceil(tile_config.block_n));
    println!(
        "threads_y_per_cube: {}",
        tile_config.block_m / tile_config.thread_m,
    );
    println!(
        "threads_x_per_cube: {}",
        tile_config.block_n / tile_config.thread_n
    );

    println!();
    let mut gemm = Gemm::new(&gemm_cfg, &tile_config).expect("failed to create GEMM instance");
    gemm.upload_a(&a).expect("failed to upload A");
    gemm.upload_b(&b).expect("failed to upload B");
    gemm.upload_c(&c).expect("failed to upload C");

    for _ in 0..warmup {
        gemm.launch(1.2345, 1.0).expect("failed to launch GEMM");
    }
    gemm.sync().expect("failed to sync GEMM");

    let mut timings = Vec::with_capacity(runs);
    let total_time = std::time::Instant::now();
    for _ in 0..runs {
        let start = std::time::Instant::now();
        gemm.launch(1.2345, 1.0).expect("failed to launch GEMM");
        gemm.sync().expect("failed to sync GEMM");
        let end = start.elapsed();
        timings.push(end);
    }
    let total_time_elapsed = total_time.elapsed();
    timings.sort_unstable();

    let min = timings[0].as_secs_f64();
    let max = timings[runs - 1].as_secs_f64();
    let median = timings[timings.len() / 2].as_secs_f64();
    let mean = timings.iter().map(|d| d.as_secs_f64()).sum::<f64>() / timings.len() as f64;

    let tflops = |time: f64| 2.0 * m as f64 * n as f64 * k as f64 / time / 1e12;

    println!("min: {:.2} TFLOPS", tflops(min));
    println!("max: {:.2} TFLOPS", tflops(max));
    println!("median: {:.2} TFLOPS", tflops(median));
    println!("mean: {:.2} TFLOPS", tflops(mean));
    println!("std_dev: {:.2} TFLOPS", {
        let throughputs: Vec<f64> = timings.iter().map(|d| tflops(d.as_secs_f64())).collect();
        let mean_tflops = throughputs.iter().sum::<f64>() / throughputs.len() as f64;
        let variance = throughputs
            .iter()
            .map(|t| {
                let diff = t - mean_tflops;
                diff * diff
            })
            .sum::<f64>()
            / throughputs.len() as f64;
        variance.sqrt()
    });
    println!("time took: {:?}", total_time_elapsed);
}
