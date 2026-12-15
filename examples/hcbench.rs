// Hyper-connection read (`kernels::step::hc_read`) timing and agreement on synthetic Q8 weights:
// `cargo run --release --features cuda --example hcbench -- [rows...]`. Each row count runs the
// portable kernels (CARBON_HC_Q8=0) and the coalesced ones, and prints both times and their
// largest difference.
use candle_core::{DType, Device, Tensor};
use carbon_engine::kernels::step::{hc_read, HcWeights};

/// `rows x cols` Q8 weights in carbon's packed layout (272-byte blocks: 8 f16 scales, 256 codes).
fn q8(rows: usize, cols: usize, dev: &Device) -> anyhow::Result<Tensor> {
    let blocks = rows * cols / 256;
    let codes = Tensor::rand(0f32, 255.99, blocks * 272, &Device::Cpu)?.to_dtype(DType::U8)?;
    let mut bytes = codes.to_vec1::<u8>()?;
    let scale = half::f16::from_f32(0.004).to_le_bytes();
    for b in bytes.chunks_exact_mut(272) {
        for g in 0..8 {
            b[2 * g..2 * g + 2].copy_from_slice(&scale);
        }
    }
    Ok(Tensor::from_vec(bytes, blocks * 272, dev)?)
}

fn main() -> anyhow::Result<()> {
    let rows: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let rows = if rows.is_empty() { vec![1, 2, 4] } else { rows };
    let dev = Device::new_cuda(0)?;
    let (h, g, r) = (2048usize, 4usize, 256usize);
    let c = h * g;
    let down = q8(r, c, &dev)?;
    let up = q8(c, r, &dev)?;
    let inject = q8(g, c, &dev)?;
    let norm = (Tensor::rand(0.5f32, 1.5, c, &dev)?).to_dtype(DType::F32)?;
    let w = HcWeights { norm: &norm, down: &down, up: &up, inject: Some(&inject), q8: true, eps: 1e-6 };
    for t in rows {
        let x = Tensor::randn(0f32, 1.0, (t, c), &dev)?.to_dtype(DType::BF16)?;
        let y = Tensor::randn(0f32, 1.0, (t, h), &dev)?.to_dtype(DType::BF16)?;
        let yi = Tensor::randn(0f32, 1.0, (t, g), &dev)?.to_dtype(DType::BF16)?;
        let mut outs = Vec::new();
        for q8 in ["0", "1"] {
            std::env::set_var("CARBON_HC_Q8", q8);
            let run = || hc_read(&x, Some((&y, &yi)), &w);
            for _ in 0..10 {
                run()?;
            }
            dev.synchronize()?;
            let iters = 500;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                run()?;
            }
            dev.synchronize()?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let o = run()?;
            println!("rows {t}, CARBON_HC_Q8={q8}: {us:.1} us per read (both launches, host side included)");
            outs.push((o.mixed.to_dtype(DType::F32)?, o.inject.expect("inject").to_dtype(DType::F32)?, o.x.to_dtype(DType::F32)?));
        }
        let d = |a: &Tensor, b: &Tensor| -> anyhow::Result<f32> {
            let scale = a.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-6);
            Ok((a - b)?.abs()?.max_all()?.to_scalar::<f32>()? / scale)
        };
        println!(
            "rows {t}: max rel diff mixed {:.2e}, inject {:.2e}, streams {:.2e}",
            d(&outs[0].0, &outs[1].0)?,
            d(&outs[0].1, &outs[1].1)?,
            d(&outs[0].2, &outs[1].2)?
        );
    }
    Ok(())
}
