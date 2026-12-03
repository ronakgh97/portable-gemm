use portable_gemm::{DEVICE_INFO, Gemm, GemmConfig, TileConfig};
use rand::{RngExt, rng};
use std::time::{Duration, Instant};

fn run_cfg(g: &GemmConfig, cfg: &TileConfig, a: &[f32], b: &[f32]) -> Duration {
    const W: usize = 2;
    const R: usize = 8;

    let mut gemm = Gemm::new(g, cfg).expect("failed to create Gemm");
    gemm.upload_a(a).expect("failed to upload A");
    gemm.upload_b(b).expect("failed to upload B");

    for _ in 0..W {
        gemm.launch(1.0, 0.0).expect("failed to launch GEMM");
        gemm.sync().expect("failed to sync GEMM");
    }
    let mut times: Vec<Duration> = (0..R)
        .map(|_| {
            let t = Instant::now();
            gemm.launch(1.0, 0.0).expect("failed to launch GEMM");
            gemm.sync().expect("failed to sync GEMM");
            t.elapsed()
        })
        .collect();
    times.sort();
    times[R / 2]
}

fn main() {
    println!("target device: {}\n", DEVICE_INFO.name);

    // the "just pick something" configs people usually hard-code use
    let fixed: [(&str, TileConfig); 3] = [
        ("small", TileConfig::new(32, 32, 8, 4, 4)),
        ("medium", TileConfig::new(64, 64, 8, 8, 8)),
        ("big", TileConfig::new(128, 128, 16, 8, 8)),
    ];

    let shapes: [(&str, usize, usize, usize); 8] = [
        ("candidate_0", 256, 256, 256),
        ("candidate_1", 1024, 1024, 1024),
        ("candidate_2", 2048, 2048, 2048),
        ("candidate_3", 4096, 64, 4096),
        ("candidate_4", 64, 4096, 4096),
        ("candidate_5", 1000, 1000, 1000),
        ("candidate_6", 64, 16384, 576),
        ("candidate_7", 16384, 64, 576),
    ];

    fn gflops(m: usize, n: usize, k: usize, t: Duration) -> f64 {
        2.0 * m as f64 * n as f64 * k as f64 / t.as_secs_f64() / 1e9
    }

    for (_, m, n, k) in shapes {
        let g = GemmConfig::new(m, n, k, m, k, m, false, false);
        let a: Vec<f32> = (0..m * k).map(|_| rng().random_range(0.0..1.0)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng().random_range(0.0..1.0)).collect();

        // run the fixed configs and measure their performance
        let fixed_gf: Vec<f64> = fixed
            .iter()
            .map(|(_, c)| gflops(m, n, k, run_cfg(&g, c, &a, &b)))
            .collect();

        // run auto-tuning and measure its performance
        let t = Instant::now();
        let tuned = TileConfig::autotune(&g, 96); // seed=96
        let tune_time = t.elapsed();
        let tuned_gf = gflops(m, n, k, run_cfg(&g, &tuned, &a, &b));
        let default_gf = fixed_gf[1];

        println!("shape cfg: m: {}, n: {}, k: {}", m, n, k);
        println!(
            "fixed cfgs GFLOPS: small: {:.2}, medium: {:.2}, big: {:.2}",
            fixed_gf[0], fixed_gf[1], fixed_gf[2]
        );
        println!(
            "tuned cfgs GFLOPS: {:.2}, tuning time: {:.2?}, speedup over medium: {:.2}x",
            tuned_gf,
            tune_time,
            tuned_gf / default_gf
        );
        println!(
            "tuned cfg: b{}x{}x{} t{}x{}",
            tuned.block_m, tuned.block_n, tuned.block_k, tuned.thread_m, tuned.thread_n
        );
        println!();
    }
}
