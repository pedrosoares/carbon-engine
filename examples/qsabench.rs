// QSA decode selection timing on synthetic data: `cargo run --release --features cuda --example
// qsabench -- [context] [rows]`; profile with nsys for per-kernel times.
use candle_core::{DType, Device, Tensor};
use carbon_engine::kernels::cuda::{qsa_select, QsaTables};

fn main() -> anyhow::Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let (ctx, rows) = (args.first().copied().unwrap_or(116_000), args.get(1).copied().unwrap_or(4));
    let dev = Device::new_cuda(0)?;
    let (nh, d, half, r, topk) = (4usize, 128usize, 32usize, 4usize, 512usize);
    let slots_n = ctx + 64;
    let pool = Tensor::randn(0f32, 1.0, (slots_n, d), &dev)?.to_dtype(DType::BF16)?;
    let knorm = Tensor::ones(d, DType::BF16, &dev)?;
    let ang = Tensor::arange(0u32, (slots_n * half) as u32, &dev)?.to_dtype(DType::F32)?.affine(1e-4, 0.0)?.reshape((slots_n, half))?;
    let (cos, sin) = (ang.cos()?.to_dtype(DType::BF16)?, ang.sin()?.to_dtype(DType::BF16)?);
    // rows of one sequence's multi-token step: row i sees ctx + i tokens
    let mut slots = Vec::new();
    let mut starts = vec![0u32];
    for i in 0..rows {
        slots.extend(0..(ctx + i) as u32);
        starts.push(slots.len() as u32);
    }
    let n = slots.len();
    let slots = Tensor::from_vec(slots, n, &dev)?;
    let starts = Tensor::from_vec(starts, rows + 1, &dev)?;
    let q = Tensor::randn(0f32, 1.0, (rows, nh, d), &dev)?.to_dtype(DType::BF16)?;
    let t = QsaTables { pool: &pool, knorm: &knorm, cos: &cos, sin: &sin, slots: &slots, starts: &starts, topk, ratio: r, max_blocks: slots_n / r + 1, eps: 1e-6, mrope: None };
    for _ in 0..5 {
        qsa_select(&q, &t)?;
    }
    dev.synchronize()?;
    let iters = 200;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        qsa_select(&q, &t)?;
    }
    dev.synchronize()?;
    println!("ctx {ctx}, rows {rows}: {:.1} us per qsa_select call (score + select)", t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    Ok(())
}
