use portable_gemm::{Gemm, GemmConfig};
use rand::{RngExt, rng};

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

    let tile_config = portable_gemm::TileConfig::default();
    let gemm_cfg = GemmConfig::new(m, n, k, k, n, m, false, false);

    let mut gemm = Gemm::new(&gemm_cfg, &tile_config).expect("failed to create GEMM instance");
    gemm.upload_a(&a).expect("failed to upload A");
    gemm.upload_b(&b).expect("failed to upload B");
    gemm.upload_c(&c).expect("failed to upload C");

    for _ in 0..warmup {
        gemm.launch(1.2345, 2.6789).expect("failed to launch GEMM");
    }
    gemm.sync().expect("failed to sync GEMM");

    let start = std::time::Instant::now();
    for _ in 0..runs {
        gemm.launch(1.2345, 2.6789).expect("failed to launch GEMM");
    }
    gemm.sync().expect("failed to sync GEMM");
    let end = start.elapsed().as_secs_f32();
    let tflops = 2.0 * m as f32 * n as f32 * k as f32 * runs as f32 / end / 1e12;

    println!("M: {}, N: {}, K: {}", m, n, k);
    println!("tile config: {:?}", tile_config);
    println!("tflops: {}", tflops);
    println!("time took: {} seconds", end);
}
