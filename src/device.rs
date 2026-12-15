// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! Device parsing, dtype selection and memory queries.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};

/// Parse a device spec: `cpu`, `cuda`, `cuda:N`, `metal`, `metal:N`.
pub fn parse_device(spec: &str) -> Result<Device> {
    let spec = spec.trim().to_ascii_lowercase();
    let (kind, idx) = match spec.split_once(':') {
        Some((k, i)) => (
            k.to_string(),
            i.parse::<usize>()
                .with_context(|| format!("bad device index in '{spec}'"))?,
        ),
        None => (spec.clone(), 0),
    };
    match kind.as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "gpu" => new_cuda(idx, &spec),
        "metal" => new_metal(idx, &spec),
        _ => bail!("unknown device '{spec}' (expected cpu, cuda:N or metal:N)"),
    }
}

#[cfg(feature = "cuda")]
fn new_cuda(idx: usize, _spec: &str) -> Result<Device> {
    Ok(Device::new_cuda(idx)?)
}

#[cfg(not(feature = "cuda"))]
fn new_cuda(_idx: usize, spec: &str) -> Result<Device> {
    bail!("device '{spec}' requested but carbon-engine was built without the `cuda` feature")
}

#[cfg(feature = "metal")]
fn new_metal(idx: usize, _spec: &str) -> Result<Device> {
    Ok(Device::new_metal(idx)?)
}

#[cfg(not(feature = "metal"))]
fn new_metal(_idx: usize, spec: &str) -> Result<Device> {
    bail!("device '{spec}' requested but carbon-engine was built without the `metal` feature")
}

/// Expand a comma separated device list. `cuda:all` expands to every visible GPU.
pub fn parse_device_list(spec: &str) -> Result<Vec<String>> {
    let mut out = vec![];
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if part.eq_ignore_ascii_case("cuda:all") || part.eq_ignore_ascii_case("all") {
            let n = cuda_device_count();
            if n == 0 {
                bail!("'{part}' requested but no CUDA devices are visible");
            }
            out.extend((0..n).map(|i| format!("cuda:{i}")));
        } else {
            parse_device(part)?;
            out.push(part.to_ascii_lowercase());
        }
    }
    if out.is_empty() {
        out.push(default_device_name());
    }
    Ok(out)
}

pub fn default_device_name() -> String {
    if cuda_device_count() > 0 {
        "cuda:0".into()
    } else {
        "cpu".into()
    }
}

pub fn cuda_device_count() -> usize {
    #[cfg(feature = "cuda")]
    {
        candle_core::cuda_backend::cudarc::driver::result::init()
            .and_then(|_| candle_core::cuda_backend::cudarc::driver::result::device::get_count())
            .map(|n| n as usize)
            .unwrap_or(0)
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

pub fn parse_dtype(s: &str) -> Result<Option<DType>> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "auto" | "" => None,
        "f32" | "float32" | "float" => Some(DType::F32),
        "f16" | "float16" | "half" => Some(DType::F16),
        "bf16" | "bfloat16" => Some(DType::BF16),
        other => bail!("unsupported dtype '{other}'"),
    })
}

/// Default activation/weight dtype for a device: bf16 on CUDA when this GPU and build have the
/// kernels (candle compiles bf16 only for compute capability >= 8.0), else f16, else f32;
/// f16 on Metal; f32 on CPU.
pub fn default_dtype(device: &Device) -> DType {
    if device.is_cuda() {
        static CHOSEN: std::sync::OnceLock<
            parking_lot::Mutex<std::collections::HashMap<String, DType>>,
        > = std::sync::OnceLock::new();
        let key = device_name(device);
        let cache = CHOSEN.get_or_init(Default::default);
        if let Some(d) = cache.lock().get(&key) {
            return *d;
        }
        let mut chosen = DType::F32;
        for d in [DType::BF16, DType::F16, DType::F32] {
            let failures: Vec<_> = kernel_selftest(device, d)
                .into_iter()
                .filter_map(|(op, r)| r.err().map(|e| (op, e)))
                .collect();
            if failures.is_empty() {
                chosen = d;
                break;
            }
            for (op, e) in &failures {
                tracing::warn!("{key} [{}]: kernel check '{op}' failed: {e}", dtype_name(d));
            }
        }
        if chosen != DType::BF16 {
            tracing::warn!(
                "{key}: bf16 kernels are unavailable (GPU older than compute capability 8.0, or carbon was built with a lower CUDA_COMPUTE_CAP); using {}",
                dtype_name(chosen)
            );
        }
        cache.lock().insert(key, chosen);
        chosen
    } else if device.is_metal() {
        DType::F16
    } else {
        DType::F32
    }
}

/// Run the ops a forward pass needs in `dtype` on `device`; false if any kernel is missing.
pub fn dtype_works(device: &Device, dtype: DType) -> bool {
    kernel_selftest(device, dtype)
        .iter()
        .all(|(_, r)| r.is_ok())
}

/// Run every tensor op the engine uses, one at a time, on `device` with activations in `dtype`.
/// Returns each op's name and its error, so a missing GPU kernel can be named precisely.
pub fn kernel_selftest(device: &Device, dtype: DType) -> Vec<(&'static str, Result<(), String>)> {
    use candle_core::D;
    type Op<'a> = Box<dyn Fn() -> candle_core::Result<()> + 'a>;
    let d = device;
    let t = |shape: (usize, usize)| -> candle_core::Result<Tensor> {
        Tensor::arange(0f32, (shape.0 * shape.1) as f32, d)?
            .reshape(shape)?
            .affine(0.01, -0.1)?
            .to_dtype(dtype)
    };
    let f = |shape: (usize, usize)| -> candle_core::Result<Tensor> {
        Tensor::arange(0f32, (shape.0 * shape.1) as f32, d)?
            .reshape(shape)?
            .affine(0.01, -0.1)
    };
    let idx = || Tensor::new(&[0u32, 2], d);
    let ops: Vec<(&'static str, Op)> = vec![
        (
            "cast f32->dtype->f32",
            Box::new(|| t((4, 8))?.to_dtype(DType::F32).map(|_| ())),
        ),
        (
            "zeros/ones",
            Box::new(|| {
                Tensor::zeros((4, 8), dtype, d)?
                    .add(&Tensor::ones((4, 8), dtype, d)?)
                    .map(|_| ())
            }),
        ),
        (
            "matmul (linear)",
            Box::new(|| t((4, 8))?.matmul(&t((6, 8))?.t()?).map(|_| ())),
        ),
        (
            "batched matmul 3d",
            Box::new(|| {
                t((8, 4))?
                    .reshape((2, 4, 4))?
                    .matmul(&t((8, 4))?.reshape((2, 4, 4))?)
                    .map(|_| ())
            }),
        ),
        (
            "batched matmul 4d",
            Box::new(|| {
                t((8, 4))?
                    .reshape((2, 1, 4, 4))?
                    .matmul(&t((8, 4))?.reshape((2, 1, 4, 4))?)
                    .map(|_| ())
            }),
        ),
        (
            "broadcast add/mul",
            Box::new(|| {
                t((4, 8))?
                    .broadcast_add(&t((1, 8))?)?
                    .broadcast_mul(&t((4, 1))?)
                    .map(|_| ())
            }),
        ),
        (
            "index_select u32 (embed/gather)",
            Box::new(|| t((4, 8))?.index_select(&idx()?, 0).map(|_| ())),
        ),
        (
            "index_select u8 on f32 (fp8/nvfp4 lut)",
            Box::new(|| {
                f((16, 1))?
                    .flatten_all()?
                    .index_select(&Tensor::new(&[1u8, 7, 15], d)?, 0)
                    .map(|_| ())
            }),
        ),
        (
            "cast u8->f32",
            Box::new(|| Tensor::new(&[1u8, 2], d)?.to_dtype(DType::F32).map(|_| ())),
        ),
        (
            "scatter_set u32 (kv write)",
            Box::new(|| {
                let pool = Tensor::zeros((4, 8), dtype, d)?;
                pool.scatter_set(
                    &idx()?.reshape((2, 1))?.broadcast_as((2, 8))?.contiguous()?,
                    &t((2, 8))?,
                    0,
                )
            }),
        ),
        (
            "scatter_set f32 (recurrent state)",
            Box::new(|| {
                let pool = Tensor::zeros((4, 8), DType::F32, d)?;
                pool.scatter_set(
                    &idx()?.reshape((2, 1))?.broadcast_as((2, 8))?.contiguous()?,
                    &f((2, 8))?,
                    0,
                )
            }),
        ),
        (
            "index_add u32 (moe combine)",
            Box::new(|| {
                Tensor::zeros((4, 8), dtype, d)?
                    .index_add(&idx()?, &t((2, 8))?, 0)
                    .map(|_| ())
            }),
        ),
        (
            "rms_norm",
            Box::new(|| {
                candle_nn::ops::rms_norm(&t((4, 8))?, &Tensor::ones(8, dtype, d)?, 1e-6).map(|_| ())
            }),
        ),
        (
            "rope_thd",
            Box::new(|| {
                let cs = t((2, 4))?;
                candle_nn::rotary_emb::rope_thd(
                    &t((2, 8))?.reshape((1, 2, 1, 8))?.contiguous()?,
                    &cs,
                    &cs,
                )
                .map(|_| ())
            }),
        ),
        (
            "softmax_last_dim f32",
            Box::new(|| candle_nn::ops::softmax_last_dim(&f((4, 8))?).map(|_| ())),
        ),
        (
            "silu / sigmoid / gelu",
            Box::new(|| {
                let x = t((4, 8))?;
                candle_nn::ops::silu(&x)?;
                candle_nn::ops::sigmoid(&x)?;
                x.gelu().map(|_| ())
            }),
        ),
        (
            "arange u32 + broadcast_gt + cast (masks)",
            Box::new(|| {
                let j = Tensor::arange(0u32, 8, d)?.reshape((1, 8))?;
                let p = Tensor::arange(2u32, 6, d)?.reshape((4, 1))?;
                j.broadcast_gt(&p)?.to_dtype(DType::F32).map(|_| ())
            }),
        ),
        (
            "argmax f32 (greedy sampling)",
            Box::new(|| f((4, 8))?.argmax(1)?.to_vec1::<u32>().map(|_| ())),
        ),
        (
            "cat / narrow / transpose / permute",
            Box::new(|| {
                let x = Tensor::cat(&[t((2, 8))?, t((2, 8))?], 0)?;
                x.narrow(1, 2, 4)?.contiguous()?.t()?.contiguous()?;
                x.reshape((2, 2, 8))?
                    .permute((2, 0, 1))?
                    .contiguous()
                    .map(|_| ())
            }),
        ),
        (
            "stack",
            Box::new(|| Tensor::stack(&[f((2, 2))?, f((2, 2))?], 1).map(|_| ())),
        ),
        (
            "reductions f32",
            Box::new(|| {
                let x = f((4, 8))?;
                x.sum_keepdim(D::Minus1)?;
                x.mean_keepdim(D::Minus1)?;
                x.max_keepdim(D::Minus1).map(|_| ())
            }),
        ),
        (
            "unary f32 (exp/log/sqrt/recip/abs/neg/relu)",
            Box::new(|| {
                let x = (f((4, 8))?.abs()? + 0.5)?;
                x.exp()?.log()?.sqrt()?.recip()?.neg()?.relu().map(|_| ())
            }),
        ),
        (
            "cumsum / eye f32 (linear attention)",
            Box::new(|| {
                f((4, 8))?.cumsum(1)?;
                Tensor::eye(8, DType::F32, d).map(|_| ())
            }),
        ),
        (
            "device -> host copy",
            Box::new(|| f((4, 8))?.to_vec2::<f32>().map(|_| ())),
        ),
    ];
    #[cfg(feature = "cuda")]
    let ops = {
        let mut ops = ops;
        if d.is_cuda() {
            ops.push((
                "carbon nvfp4 kernels (gemv + dequant vs cpu)",
                Box::new(move || check_quant_kernels(d, dtype, true)),
            ));
            ops.push((
                "carbon fp8 kernels (gemv + dequant vs cpu)",
                Box::new(move || check_quant_kernels(d, dtype, false)),
            ));
            ops.push(("carbon greedy pick (argmax + probability vs cpu)", Box::new(move || check_logit_pick(d))));
            ops.push((
                "carbon q4_k kernels (gemv + dequant vs cpu)",
                Box::new(move || check_kquant_kernels(d, dtype, crate::gguf::KKind::Q4K)),
            ));
            ops.push((
                "carbon q5_k kernels (gemv + dequant vs cpu)",
                Box::new(move || check_kquant_kernels(d, dtype, crate::gguf::KKind::Q5K)),
            ));
            ops.push((
                "carbon q6_k kernels (gemv + dequant vs cpu)",
                Box::new(move || check_kquant_kernels(d, dtype, crate::gguf::KKind::Q6K)),
            ));
            ops.push(("carbon hyper-connection kernels (vs tensor ops)", Box::new(move || check_hc_kernels(d, dtype))));
            ops.push((
                "carbon q8_0 kernels (gemv + dequant vs cpu)",
                Box::new(move || check_kquant_kernels(d, dtype, crate::gguf::KKind::Q8)),
            ));
            for (name, kind) in [
                ("carbon iq4_xs kernels (gemv + dequant vs cpu)", crate::gguf::KKind::Iq4Xs),
                ("carbon iq3_xxs kernels (gemv + dequant vs cpu)", crate::gguf::KKind::Iq3Xxs),
                ("carbon iq3_s kernels (gemv + dequant vs cpu)", crate::gguf::KKind::Iq3S),
            ] {
                ops.push((name, Box::new(move || check_kquant_kernels(d, dtype, kind))));
            }
            for (name, fmt) in [
                ("carbon moe kernels, dense experts (vs cpu)", 0),
                ("carbon moe kernels, fp8 experts (vs cpu)", 1),
                ("carbon moe kernels, nvfp4 experts (vs cpu)", 2),
                ("carbon moe kernels, q5_k / q6_k experts (vs cpu)", 3),
                ("carbon moe kernels, q4_k / q5_k experts (vs cpu)", 4),
                ("carbon moe kernels, iq3_xxs / iq3_s experts (vs cpu)", 6),
                ("carbon moe kernels, iq3_xxs / iq4_xs experts (vs cpu)", 7),
                ("carbon moe kernels, q6_k / q8_0 experts (vs cpu)", 5),
            ] {
                ops.push((name, Box::new(move || check_moe_kernels(d, dtype, fmt))));
            }
            ops.push((
                "carbon gated deltanet decode (vs generic path)",
                Box::new(move || {
                    let (ey, es) = crate::model::gdn::fused_decode_selftest(d, dtype)
                        .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
                    let tol = if dtype == DType::F32 { 1e-4 } else { 5e-2 };
                    if ey > tol || es > tol {
                        candle_core::bail!(
                            "mismatch: output rel err {ey:.2e}, state rel err {es:.2e}"
                        );
                    }
                    Ok(())
                }),
            ));
            ops.push((
                "carbon gated deltanet prefill (vs generic path)",
                Box::new(move || {
                    let (ey, es) = crate::model::gdn::fused_prefill_selftest(d, dtype)
                        .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
                    let tol = if dtype == DType::F32 { 1e-4 } else { 5e-2 };
                    if ey > tol || es > tol {
                        candle_core::bail!("mismatch: output rel err {ey:.2e}, state rel err {es:.2e}");
                    }
                    Ok(())
                }),
            ));
            ops.push((
                "carbon prefill attention (vs cpu)",
                Box::new(move || check_flash_prefill(d, dtype)),
            ));
            ops.push((
                "carbon gated deltanet prefill recurrence (vs cpu)",
                Box::new(move || check_gdn_sequence(d)),
            ));
            ops.push((
                "carbon paged decode attention (vs cpu)",
                Box::new(move || check_paged_decode(d, dtype)),
            ));
            // (the tensor-core attention module: not in the ROCm builds)
            if dtype != DType::F32 && matches!(d, Device::Cuda(c) if crate::kernels::cuda::has_tensor_cores(c)) {
                ops.push((
                    "carbon attention prep, turbo4 pools (vs tensor ops)",
                    Box::new(move || check_attn_prep(d, dtype)),
                ));
            }
        }
        ops
    };
    ops.into_iter()
        .map(|(name, op)| (name, op().map_err(|e| e.to_string())))
        .collect()
}

/// Compare carbon's CUDA quantized kernels with the CPU reference on random data.
#[cfg(feature = "cuda")]
fn check_quant_kernels(d: &Device, dtype: DType, nvfp4: bool) -> candle_core::Result<()> {
    use crate::kernels::cuda as k;
    let cpu = Device::Cpu;
    let (n, kk) = (40usize, 256usize);
    let err = |e: anyhow::Error| candle_core::Error::Msg(format!("{e:#}"));
    let x = Tensor::rand(-1f32, 1.0, (3, kk), &cpu)?.to_dtype(dtype)?;
    let (w_ref, y_gpu, w_gpu) = if nvfp4 {
        let packed = Tensor::rand(0f32, 255.0, (n, kk / 2), &cpu)?.to_dtype(DType::U8)?;
        let scale = Tensor::rand(0.3f32, 2.0, (n, kk / 16), &cpu)?.to_dtype(DType::F8E4M3)?;
        let scale = crate::weights::fp8_codes(&scale).map_err(err)?;
        let q = crate::weights::Nvfp4 {
            packed: packed.clone(),
            scale: scale.clone(),
            global: 0.5,
        };
        let w_ref = crate::weights::dequant_nvfp4(&q, DType::F32).map_err(err)?;
        let (p, s) = (packed.to_device(d)?, scale.to_device(d)?);
        (
            w_ref,
            k::nvfp4_gemv(&x.to_device(d)?, &p, &s, 0.5)?,
            k::nvfp4_dequant(&p, &s, 0.5, dtype)?,
        )
    } else {
        let w = Tensor::rand(-2f32, 2.0, (n, kk), &cpu)?.to_dtype(DType::F8E4M3)?;
        let w = crate::weights::fp8_codes(&w).map_err(err)?;
        let s = Tensor::rand(0.5f32, 1.5, (n.div_ceil(16), kk / 128), &cpu)?;
        let w_ref = crate::weights::dequant_fp8(&w, &s, DType::F32).map_err(err)?;
        let (wd, sd) = (w.to_device(d)?, s.to_device(d)?);
        (
            w_ref,
            k::fp8_gemv(&x.to_device(d)?, &wd, &sd)?,
            k::fp8_dequant(&wd, &sd, dtype)?,
        )
    };
    let y_ref = x.to_dtype(DType::F32)?.matmul(&w_ref.t()?)?;
    let rel = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
        let a = a.to_device(&cpu)?.to_dtype(DType::F32)?;
        let diff = (&a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(diff / (b.abs()?.max_all()?.to_scalar::<f32>()? + 1e-6))
    };
    let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
    let (ew, ey) = (rel(&w_gpu, &w_ref)?, rel(&y_gpu, &y_ref)?);
    if ew > tol || ey > tol {
        candle_core::bail!("mismatch vs cpu: dequant rel err {ew:.2e}, gemv rel err {ey:.2e}");
    }
    Ok(())
}

/// Compare the one-pass greedy pick with a CPU argmax / softmax (a vocabulary that does not
/// divide into the kernel's parts, a tie resolved to the lower index).
#[cfg(feature = "cuda")]
fn check_logit_pick(d: &Device) -> candle_core::Result<()> {
    let (r, v) = (3usize, 100_003usize);
    let mut x = Tensor::randn(0f32, 3.0, (r, v), &Device::Cpu)?.to_vec2::<f32>()?;
    x[1][777] = 50.0;
    x[1][90_001] = 50.0;
    let flat: Vec<f32> = x.iter().flatten().copied().collect();
    let got = crate::kernels::cuda::logit_pick(&Tensor::from_vec(flat, (r, v), d)?)?;
    for (row, (id, p)) in x.iter().zip(got) {
        let (mut best, mut m) = (0usize, f32::NEG_INFINITY);
        for (i, &val) in row.iter().enumerate() {
            if val > m {
                (best, m) = (i, val);
            }
        }
        let want = 1.0 / row.iter().map(|&val| ((val - m) as f64).exp()).sum::<f64>();
        if id as usize != best || (p as f64 - want).abs() > 1e-4 * want.max(1e-3) {
            candle_core::bail!("pick ({id}, {p}) differs from the cpu's ({best}, {want})");
        }
    }
    Ok(())
}

/// The fused hyper-connection kernels against the tensor expressions they replace
/// (`model::hyper`), computed in f32 on the CPU.
#[cfg(feature = "cuda")]
fn check_hc_kernels(d: &Device, dtype: DType) -> candle_core::Result<()> {
    use crate::kernels::{cuda as k, step as st};
    let cpu = Device::Cpu;
    let (t, g, h) = (3usize, 4usize, 640usize);
    let x = Tensor::randn(0f32, 1.0, (t, g * h), &cpu)?.to_dtype(dtype)?;
    let w = Tensor::rand(0.5f32, 1.5, g * h, &cpu)?;
    let u = Tensor::randn(0f32, 2.0, (t, g * h), &cpu)?.to_dtype(dtype)?;
    let y = Tensor::randn(0f32, 1.0, (t, h), &cpu)?.to_dtype(dtype)?;
    let inj = Tensor::rand(0f32, 2.0, (t, g), &cpu)?.to_dtype(dtype)?;
    let f = |a: &Tensor| a.to_dtype(DType::F32);
    // references
    let xf = f(&x)?.reshape((t, g, h))?;
    let inv = (xf.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-6)?.sqrt()?.recip()?;
    let norm_ref = xf.broadcast_mul(&inv)?.broadcast_mul(&w.reshape((g, h))?)?.reshape((t, g * h))?;
    let sig = (f(&u)?.neg()?.exp()? + 1.0)?.recip()?;
    let mix_ref = (sig * f(&x)?)?.reshape((t, g, h))?.sum(1)?.affine(1.0 / g as f64, 0.0)?;
    let comb_ref = (f(&x)?.reshape((t, g, h))? + f(&y)?.unsqueeze(1)?.broadcast_mul(&f(&inj)?.unsqueeze(2)?)?)?.reshape((t, g * h))?;
    let on = |a: &Tensor| a.to_device(d);
    let got_norm = k::hc_norm(&on(&x)?, &on(&w)?, h, 1e-6)?;
    let got_mix = k::hc_mix(&on(&u)?, &on(&x)?, g)?;
    let got_comb = k::hc_combine(&on(&x)?, &on(&y)?, &on(&inj)?, g)?;
    let rel = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
        let a = a.to_device(&cpu)?.to_dtype(DType::F32)?;
        let diff = (&a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(diff / (b.abs()?.max_all()?.to_scalar::<f32>()? + 1e-6))
    };
    let tol = if dtype == DType::F32 { 1e-5 } else { 1e-2 };
    let (en, em, ec) = (rel(&got_norm, &norm_ref)?, rel(&got_mix, &mix_ref)?, rel(&got_comb, &comb_ref)?);
    if en > tol || em > tol || ec > tol {
        candle_core::bail!("mismatch: norm {en:.2e}, mix {em:.2e}, combine {ec:.2e}");
    }
    if !st::hc_read_enabled(d) {
        return Ok(());
    }
    // the whole read, dense and Q8 weights, one to five tokens: every token as if alone
    let (g, h, r) = (4usize, 512usize, 256usize);
    let c = g * h;
    let nw = Tensor::rand(0.5f32, 1.5, c, &cpu)?;
    for q8 in [false, true] {
        let weight = |rows: usize, cols: usize| -> candle_core::Result<(Tensor, Tensor)> {
            if !q8 {
                let w = Tensor::randn(0f32, 0.05, (rows, cols), &cpu)?.to_dtype(dtype)?;
                return Ok((w.clone(), f(&w)?));
            }
            let kind = crate::gguf::KKind::Q8;
            let mut b = Tensor::rand(0f32, 255.99, rows * cols / 256 * kind.block_bytes(), &cpu)?.to_dtype(DType::U8)?.to_vec1::<u8>()?;
            for (i, blk) in b.chunks_exact_mut(kind.block_bytes()).enumerate() {
                for j in 0..8 {
                    blk[2 * j..2 * j + 2].copy_from_slice(&half::f16::from_f32(0.0002 + 0.00005 * ((i + j) % 7) as f32).to_le_bytes());
                }
            }
            let w = crate::gguf::dequant_kquant(kind, &b, rows, cols);
            let n = b.len() / rows;
            Ok((Tensor::from_vec(b, (rows, n), &cpu)?, Tensor::from_vec(w, (rows, cols), &cpu)?))
        };
        let ((down, df), (up, uf), (ij, jf)) = (weight(r, c)?, weight(c, r)?, weight(g, c)?);
        let (down, up, ij, nwd) = (on(&down)?, on(&up)?, on(&ij)?, on(&nw)?);
        let w = st::HcWeights { norm: &nwd, down: &down, up: &up, inject: Some(&ij), q8, eps: 1e-6 };
        let x = Tensor::randn(0f32, 1.0, (5, c), &cpu)?.to_dtype(dtype)?;
        let (py, pi) = (Tensor::randn(0f32, 1.0, (5, h), &cpu)?.to_dtype(dtype)?, Tensor::rand(0f32, 2.0, (5, g), &cpu)?.to_dtype(dtype)?);
        let xf = (f(&x)?.reshape((5, g, h))? + f(&py)?.unsqueeze(1)?.broadcast_mul(&f(&pi)?.unsqueeze(2)?)?)?;
        let inv = (xf.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-6)?.sqrt()?.recip()?;
        let n = xf.broadcast_mul(&inv)?.broadcast_mul(&nw.reshape((g, h))?)?.reshape((5, c))?;
        let sig = |v: &Tensor| (v.neg()?.exp()? + 1.0)?.recip();
        let a = (n.matmul(&df.t()?)? / g as f64)?;
        let a = (&a * sig(&a)?)?;
        let mixed = (sig(&a.matmul(&uf.t()?)?)? * &n)?.reshape((5, g, h))?.sum(1)?.affine(1.0 / g as f64, 0.0)?;
        let inj = (sig(&(n.matmul(&jf.t()?)? / g as f64)?)? * 2.0)?;
        let all = st::hc_read(&on(&x)?, Some((&on(&py)?, &on(&pi)?)), &w)?;
        let (ex, em, ei) = (rel(&all.x, &xf.reshape((5, c))?)?, rel(&all.mixed, &mixed)?, rel(all.inject.as_ref().unwrap(), &inj)?);
        let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
        if ex > tol || em > tol || ei > tol {
            candle_core::bail!("read mismatch (q8 {q8}): streams {ex:.2e}, mixed {em:.2e}, inject {ei:.2e}");
        }
        // the activations it leaves quantized are kq_prep's
        let prep = st::prepared(&all.mixed).expect("just read");
        // (as bits: the packed codes are arbitrary f32 patterns)
        let bits = |p: &Tensor| -> candle_core::Result<Vec<u32>> { Ok(p.flatten_all()?.to_vec1::<f32>()?.iter().map(|v| v.to_bits()).collect()) };
        if bits(&prep)? != bits(&k::kquant_prep(&all.mixed.copy()?)?)? {
            candle_core::bail!("read leaves other activations than kq_prep (q8 {q8})");
        }
        for i in 0..5 {
            let one = st::hc_read(&on(&x.narrow(0, i, 1)?)?, Some((&on(&py.narrow(0, i, 1)?)?, &on(&pi.narrow(0, i, 1)?)?)), &w)?;
            if rel(&one.mixed, &f(&all.mixed.narrow(0, i, 1)?.to_device(&cpu)?)?)? != 0.0 {
                candle_core::bail!("read of one token differs from the same token in a longer step (q8 {q8})");
            }
        }
    }
    // the coalesced Q8 kernels (channels a multiple of 4096) on 12 tokens in one launch (two
    // groups of the blocks' 8) against two reads of 6, bit for bit
    {
        let (g, h, r, t) = (4usize, 1024usize, 256usize, 12usize);
        let c = g * h;
        let kind = crate::gguf::KKind::Q8;
        let weight = |rows: usize, cols: usize| -> candle_core::Result<Tensor> {
            let mut b = Tensor::rand(0f32, 255.99, rows * cols / 256 * kind.block_bytes(), &cpu)?.to_dtype(DType::U8)?.to_vec1::<u8>()?;
            for (i, blk) in b.chunks_exact_mut(kind.block_bytes()).enumerate() {
                for j in 0..8 {
                    blk[2 * j..2 * j + 2].copy_from_slice(&half::f16::from_f32(0.0002 + 0.00005 * ((i + j) % 7) as f32).to_le_bytes());
                }
            }
            let n = b.len() / rows;
            on(&Tensor::from_vec(b, (rows, n), &cpu)?)
        };
        let (down, up, ij) = (weight(r, c)?, weight(c, r)?, weight(g, c)?);
        let nwd = on(&Tensor::rand(0.5f32, 1.5, c, &cpu)?)?;
        let w = st::HcWeights { norm: &nwd, down: &down, up: &up, inject: Some(&ij), q8: true, eps: 1e-6 };
        let x = on(&Tensor::randn(0f32, 1.0, (t, c), &cpu)?.to_dtype(dtype)?)?;
        let py = on(&Tensor::randn(0f32, 1.0, (t, h), &cpu)?.to_dtype(dtype)?)?;
        let pi = on(&Tensor::rand(0f32, 2.0, (t, g), &cpu)?.to_dtype(dtype)?)?;
        let bits = |p: &Tensor| -> candle_core::Result<Vec<u32>> {
            Ok(p.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?.iter().map(|v| v.to_bits()).collect())
        };
        let all = st::hc_read(&x, Some((&py, &pi)), &w)?;
        let prep_all = bits(&st::prepared(&all.mixed).expect("just read"))?;
        let mut parts = vec![];
        for r0 in [0usize, 6] {
            let o = st::hc_read(&x.narrow(0, r0, 6)?, Some((&py.narrow(0, r0, 6)?, &pi.narrow(0, r0, 6)?)), &w)?;
            let p = bits(&st::prepared(&o.mixed).expect("just read"))?;
            parts.push((o, p));
        }
        let cat = |f: &dyn Fn(&st::HcOut) -> Tensor| Tensor::cat(&[f(&parts[0].0), f(&parts[1].0)], 0);
        if bits(&all.x)? != bits(&cat(&|o| o.x.clone())?)?
            || bits(&all.mixed)? != bits(&cat(&|o| o.mixed.clone())?)?
            || bits(all.inject.as_ref().unwrap())? != bits(&cat(&|o| o.inject.clone().unwrap())?)?
            || prep_all != [parts[0].1.clone(), parts[1].1.clone()].concat()
        {
            candle_core::bail!("q8 read of 12 tokens differs from two reads of 6");
        }
    }
    Ok(())
}

/// Compare the GGUF K-quant kernels (random blocks with finite scales) with the CPU decoder.
#[cfg(feature = "cuda")]
fn check_kquant_kernels(d: &Device, dtype: DType, kind: crate::gguf::KKind) -> candle_core::Result<()> {
    use crate::gguf::{dequant_kquant, KKind, KQuant};
    use crate::kernels::cuda as k;
    let cpu = Device::Cpu;
    // 9 super-blocks per row: 36 units of 64 weights, so lanes take one or two each
    let (n, kk) = (40usize, 9 * 256usize);
    let block = kind.block_bytes();
    let row_bytes = kk / 256 * block;
    let mut bytes = Tensor::rand(0f32, 255.99, n * row_bytes, &cpu)?.to_dtype(DType::U8)?.to_vec1::<u8>()?;
    for (i, b) in bytes.chunks_exact_mut(block).enumerate() {
        let d16 = half::f16::from_f32(0.001 + 0.0001 * (i % 13) as f32).to_le_bytes();
        match kind {
            KKind::Q4K | KKind::Q5K => {
                b[0..2].copy_from_slice(&d16);
                b[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
            KKind::Q6K => b[208..210].copy_from_slice(&d16),
            KKind::Iq4Xs | KKind::Iq3Xxs | KKind::Iq3S => b[0..2].copy_from_slice(&d16),
            KKind::Q8 => {
                for g in 0..8 {
                    b[2 * g..2 * g + 2].copy_from_slice(&half::f16::from_f32(0.001 + 0.0002 * g as f32).to_le_bytes());
                }
            }
        }
    }
    let w_ref = Tensor::from_vec(dequant_kquant(kind, &bytes, n, kk), (n, kk), &cpu)?;
    let q = KQuant { kind, data: Tensor::from_vec(bytes, (n, row_bytes), &cpu)?.to_device(d)?, rows: n, cols: kk };
    let rel = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
        let a = a.to_device(&cpu)?.to_dtype(DType::F32)?;
        let diff = (&a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(diff / (b.abs()?.max_all()?.to_scalar::<f32>()? + 1e-6))
    };
    let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
    let ew = rel(&k::kquant_dequant(&q, dtype)?, &w_ref)?;
    if ew > tol {
        candle_core::bail!("mismatch vs cpu: dequant rel err {ew:.2e}");
    }
    for t in [1usize, 3, 8] {
        let x = Tensor::rand(-1f32, 1.0, (t, kk), &cpu)?.to_dtype(dtype)?;
        let y_ref = x.to_dtype(DType::F32)?.matmul(&w_ref.t()?)?;
        let xd = x.to_device(d)?;
        let ey = rel(&k::kquant_gemv_exact(&xd, &q)?, &y_ref)?;
        if ey > tol {
            candle_core::bail!("mismatch vs cpu: gemv ({t} rows) rel err {ey:.2e}");
        }
        // 8-bit activations: the error is the activations' rounding, not the kernel's
        let ei = rel(&k::kquant_gemv_prepared(&k::kquant_prep(&xd)?, &q, dtype)?, &y_ref)?;
        if ei > 3e-2 {
            candle_core::bail!("mismatch vs cpu: 8-bit gemv ({t} rows) rel err {ei:.2e}");
        }
        // SiLU * up with its activation prep in one launch against the separate kernels
        let f32c = |a: &Tensor| a.to_device(&cpu)?.to_dtype(DType::F32);
        let r = Tensor::rand(-1f32, 1.0, (t, kk), &cpu)?.to_dtype(dtype)?.to_device(d)?;
        let sp = k::kquant_silu_mul_prep(&xd, &r)?;
        let sp_ref = k::kquant_prep(&(candle_nn::ops::silu(&xd)? * &r)?)?;
        let es = rel(&k::kquant_gemv_prepared(&sp, &q, DType::F32)?, &f32c(&k::kquant_gemv_prepared(&sp_ref, &q, DType::F32)?)?)?;
        if es > tol {
            candle_core::bail!("fused silu * up prep ({t} rows): rel err {es:.2e}");
        }
        if k::kquant_tc_enabled() && !kind.is_iq() {
            let prep = k::kquant_prep(&xd)?;
            let a = k::kquant_gemv_prepared(&prep, &q, DType::F32)?.to_device(&cpu)?;
            let et = rel(&k::kquant_gemm_tc(&prep, &q, DType::F32)?, &a)?;
            if et > 1e-4 {
                candle_core::bail!("tensor-core gemm ({t} rows) differs from the dp4a kernel: rel err {et:.2e}");
            }
        }
    }
    // 9 to 16 rows (decode batches past 8): one launch of the wide tensor-core GEMM and the
    // per-row kernels in pieces must give each row exactly what 8-row launches give it
    for t in [12usize, 16] {
        let x = Tensor::rand(-1f32, 1.0, (t, kk), &cpu)?.to_dtype(dtype)?.to_device(d)?;
        let prep = k::kquant_prep(&x)?;
        let bits = |a: &Tensor| -> candle_core::Result<Vec<u32>> {
            Ok(a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f32::to_bits).collect())
        };
        let halves = |f: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>| -> candle_core::Result<Tensor> {
            Tensor::cat(&[f(&prep.narrow(0, 0, 8)?)?, f(&prep.narrow(0, 8, t - 8)?)?], 0)
        };
        let gv = |p: &Tensor| k::kquant_gemv_prepared(p, &q, dtype);
        if bits(&gv(&prep)?)? != bits(&halves(&gv)?)? {
            candle_core::bail!("dp4a gemv ({t} rows) differs from 8-row launches");
        }
        if k::kquant_tc_enabled() && !kind.is_iq() {
            let tc = |p: &Tensor| k::kquant_gemm_tc(p, &q, dtype);
            if bits(&tc(&prep)?)? != bits(&halves(&tc)?)? {
                candle_core::bail!("tensor-core gemm ({t} rows) differs from 8-row launches");
            }
            let ws = [&q, &q];
            let mt = |p: &Tensor| -> candle_core::Result<Tensor> { Tensor::cat(&k::kquant_gemv_multi(p, &ws, dtype)?, 1) };
            if bits(&mt(&prep)?)? != bits(&halves(&mt)?)? {
                candle_core::bail!("multi-weight gemm ({t} rows) differs from 8-row launches");
            }
        }
    }
    Ok(())
}

/// Compare carbon's fused MoE kernels (device routing + expert GEMVs) with a CPU reference.
/// Expert 5 is marked remote (expert parallel) and must contribute nothing.
#[cfg(feature = "cuda")]
fn check_moe_kernels(d: &Device, dtype: DType, fmt: u8) -> candle_core::Result<()> {
    use crate::kernels::cuda::{moe_experts, ExpertProj, MoeTable};
    let cpu = Device::Cpu;
    let err = |e: anyhow::Error| candle_core::Error::Msg(format!("{e:#}"));
    // K-quant rows are whole 256-weight super-blocks
    let (e_n, k, t, h, i) = if fmt >= 3 { (8usize, 3usize, 3usize, 512usize, 256usize) } else { (8, 3, 3, 128, 64) };
    // K-quant experts (fmt 3, 4): gate / up and down in different block formats, as GGUF mixes them
    let kq = |n: usize, kk: usize, kind: crate::gguf::KKind| -> candle_core::Result<(ExpertProj, Tensor)> {
        use crate::gguf::KKind;
        let block = kind.block_bytes();
        let row_bytes = kk / 256 * block;
        let mut bytes = Tensor::rand(0f32, 255.99, n * row_bytes, &cpu)?.to_dtype(DType::U8)?.to_vec1::<u8>()?;
        for (bi, b) in bytes.chunks_exact_mut(block).enumerate() {
            let d16 = half::f16::from_f32(0.001 + 0.0001 * (bi % 7) as f32).to_le_bytes();
            match kind {
                KKind::Q4K | KKind::Q5K => {
                    b[0..2].copy_from_slice(&d16);
                    b[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
                }
                // Q6_K scales are random i8 up to 127: a smaller d keeps f16 outputs finite
                KKind::Q6K => b[208..210].copy_from_slice(&half::f16::from_f32(0.0002).to_le_bytes()),
                KKind::Iq4Xs => b[0..2].copy_from_slice(&half::f16::from_f32(0.0002).to_le_bytes()),
                KKind::Iq3Xxs | KKind::Iq3S => b[0..2].copy_from_slice(&d16),
                KKind::Q8 => {
                    for g in 0..8 {
                        b[2 * g..2 * g + 2].copy_from_slice(&d16);
                    }
                }
            }
        }
        let r = Tensor::from_vec(crate::gguf::dequant_kquant(kind, &bytes, n, kk), (n, kk), &cpu)?;
        let data = Tensor::from_vec(bytes, (n, row_bytes), &cpu)?.to_device(d)?;
        Ok((ExpertProj::KQuant(crate::gguf::KQuant { kind, data, rows: n, cols: kk }), r))
    };
    // returns (device projection, f32 reference weight on the cpu)
    let proj = |n: usize, kk: usize| -> candle_core::Result<(ExpertProj, Tensor)> {
        use crate::gguf::KKind;
        let down = n == h;
        Ok(match fmt {
            3 => kq(n, kk, if down { KKind::Q6K } else { KKind::Q5K })?,
            4 => kq(n, kk, if down { KKind::Q5K } else { KKind::Q4K })?,
            5 => kq(n, kk, if down { KKind::Q8 } else { KKind::Q6K })?,
            6 => kq(n, kk, if down { KKind::Iq3S } else { KKind::Iq3Xxs })?,
            7 => kq(n, kk, if down { KKind::Iq4Xs } else { KKind::Iq3Xxs })?,
            0 => {
                let w = (Tensor::rand(-1f32, 1.0, (n, kk), &cpu)? * 0.2)?.to_dtype(dtype)?;
                (ExpertProj::Dense(w.to_device(d)?), w.to_dtype(DType::F32)?)
            }
            1 => {
                let w = Tensor::rand(-2f32, 2.0, (n, kk), &cpu)?.to_dtype(DType::F8E4M3)?;
                let w = crate::weights::fp8_codes(&w).map_err(err)?;
                let s = Tensor::rand(0.02f32, 0.06, (n.div_ceil(32), kk.div_ceil(32)), &cpu)?;
                let r = crate::weights::dequant_fp8(&w, &s, DType::F32).map_err(err)?;
                let (w, scale) = (w.to_device(d)?, s.to_device(d)?);
                (ExpertProj::Fp8 { w, scale }, r)
            }
            _ => {
                let packed = Tensor::rand(0f32, 255.0, (n, kk / 2), &cpu)?.to_dtype(DType::U8)?;
                let scale =
                    Tensor::rand(0.05f32, 0.2, (n, kk / 16), &cpu)?.to_dtype(DType::F8E4M3)?;
                let scale = crate::weights::fp8_codes(&scale).map_err(err)?;
                let q = crate::weights::Nvfp4 {
                    packed: packed.clone(),
                    scale: scale.clone(),
                    global: 0.5,
                };
                let r = crate::weights::dequant_nvfp4(&q, DType::F32).map_err(err)?;
                let (packed, scale) = (packed.to_device(d)?, scale.to_device(d)?);
                (
                    ExpertProj::Nvfp4 {
                        packed,
                        scale,
                        global: 0.5,
                    },
                    r,
                )
            }
        })
    };
    let mut projs = Vec::new();
    let mut refs = Vec::new();
    for e in 0..e_n {
        let (g, gr) = proj(i, h)?;
        let (u, ur) = proj(i, h)?;
        let (dn, dr) = proj(h, i)?;
        projs.push((e != 5).then_some([g, u, dn]));
        refs.push([gr, ur, dr]);
    }
    let table = MoeTable::build(&projs, d)?;
    let x = Tensor::randn(0f32, 1.0, (t, h), &cpu)?.to_dtype(dtype)?;
    let logits = Tensor::randn(0f32, 2.0, (t, e_n), &cpu)?;
    let got = moe_experts(&table, &x.to_device(d)?, &logits.to_device(d)?, k, true)?
        .to_device(&cpu)?
        .to_dtype(DType::F32)?;
    // K-quant experts in bf16: the grouped tensor-core prefill kernels too (expert 5 is absent:
    // its pairs are left out, as zero rows)
    let grouped = if fmt >= 3 && crate::kernels::cuda::moe_grouped_supported(&table, dtype, d) {
        use crate::kernels::cuda as kc;
        let pairs = t * k;
        let rt: Vec<u32> = kc::moe_route(&logits.to_device(d)?, k, true)?.to_vec1()?;
        let mut order: Vec<u32> = (0..pairs as u32).collect();
        order.sort_by_key(|&p| rt[p as usize]);
        let mut inverse = vec![0u32; pairs];
        for (pos, &p) in order.iter().enumerate() {
            inverse[p as usize] = pos as u32;
        }
        let tokens: Vec<u32> = order.iter().map(|&p| p / k as u32).collect();
        let weights: Vec<f32> = order.iter().map(|&p| f32::from_bits(rt[pairs + p as usize])).collect();
        let mut tl = Vec::new();
        for (r0, &p) in order.iter().enumerate() {
            let e = rt[p as usize];
            let last = tl.len().wrapping_sub(3);
            if e != 5 && r0 > 0 && rt[order[r0 - 1] as usize] == e && tl[last + 2] < kc::moe_tile(d) as u32 {
                tl[last + 2] += 1;
            } else if e != 5 {
                tl.extend([e, r0 as u32, 1]);
            }
        }
        let (xs, act) = kc::moe_grouped_inputs(&table, &x.to_device(d)?, tokens)?;
        let i8 = xs.dtype() == DType::F32;
        let row_weights = weights.clone();
        let ys = Tensor::zeros((pairs, h), DType::BF16, d)?;
        let n = tl.len() / 3;
        kc::moe_grouped(&table, &xs, &Tensor::from_vec(weights, pairs, d)?, &Tensor::from_vec(tl, 3 * n, d)?, n, &act, &ys)?;
        if i8 {
            // 8-bit activations: against the projection kernels with the same arithmetic
            let xd = x.to_device(d)?;
            for (r0, &p) in order.iter().enumerate() {
                let Some([ExpertProj::KQuant(g), ExpertProj::KQuant(u), ExpertProj::KQuant(dn)]) = &projs[rt[p as usize] as usize] else {
                    continue;
                };
                let pr = kc::kquant_prep(&xd.narrow(0, p as usize / k, 1)?.copy()?)?;
                let a = kc::kquant_silu_mul_prep(&kc::kquant_gemv_prepared(&pr, g, DType::F32)?, &kc::kquant_gemv_prepared(&pr, u, DType::F32)?)?;
                let want = (kc::kquant_gemv_prepared(&a, dn, DType::F32)? * row_weights[r0] as f64)?;
                let top = want.abs()?.max_all()?.to_scalar::<f32>()? + 1e-6;
                let e = (ys.narrow(0, r0, 1)?.to_dtype(DType::F32)? - want)?.abs()?.max_all()?.to_scalar::<f32>()? / top;
                if !(e < 1e-2) {
                    candle_core::bail!("grouped 8-bit experts: rel err {e:.2e}");
                }
            }
            None
        } else {
            let out = kc::gather_sum(&ys, &Tensor::from_vec(inverse, pairs, d)?, k)?;
            Some(out.to_device(&cpu)?.to_dtype(DType::F32)?)
        }
    } else {
        None
    };
    // the decode step's kernels: routing from the activations, experts and shared expert together
    if fmt >= 3 {
        use crate::kernels::{cuda as kc, step};
        let gw = Tensor::randn(0f32, 0.1, (e_n, h), &cpu)?.to_dtype(dtype)?.to_device(d)?;
        let sg = Tensor::randn(0f32, 0.05, (1, h), &cpu)?.to_dtype(dtype)?.to_device(d)?;
        let ((g, _), (u, _), (dn, _)) = (proj(i, h)?, proj(i, h)?, proj(h, i)?);
        let kq = |p: &ExpertProj| match p {
            ExpertProj::KQuant(q) => q.clone(),
            _ => unreachable!("fmt >= 3 is K-quants"),
        };
        let sh = [kq(&g), kq(&u), kq(&dn)];
        let run = |x: &Tensor| -> candle_core::Result<(Tensor, Vec<u32>)> {
            let s = step::SharedExpert { proj: [&sh[0], &sh[1], &sh[2]], gate: &sg };
            if !step::moe_step_supported(&table, Some(&s), &gw, dtype, k) {
                candle_core::bail!("the MoE step kernels refuse this block");
            }
            let st = step::MoeStep::route_deferred(&table, Some(s), &gw, x, k, true, true)?;
            Ok((st.compute()?.to_device(&cpu)?.to_dtype(DType::F32)?, st.route.to_vec1()?))
        };
        if !kc::kquant_exact() && step::moe_step_enabled(d) {
            // (small inputs: sums over random weights must stay finite in f16)
            let xd = (x.to_device(d)? * 0.3)?;
            let (y, route) = run(&xd)?;
            let lg = xd.matmul(&gw.t()?)?.to_dtype(DType::F32)?;
            let want_ids: Vec<u32> = kc::moe_route(&lg, k, true)?.to_vec1()?;
            if route[..t * k] != want_ids[..t * k] {
                candle_core::bail!("moe step routes {:?}, want {:?}", &route[..t * k], &want_ids[..t * k]);
            }
            // the same arithmetic (8-bit activations) with the projection kernels, expert by expert
            let one = |w: [&crate::gguf::KQuant; 3], x: &Tensor| -> candle_core::Result<Tensor> {
                let p = kc::kquant_prep(x)?;
                let (g, u) = (kc::kquant_gemv_prepared(&p, w[0], DType::F32)?, kc::kquant_gemv_prepared(&p, w[1], DType::F32)?);
                kc::kquant_gemv_prepared(&kc::kquant_silu_mul_prep(&g, &u)?, w[2], DType::F32)
            };
            let gate = candle_nn::ops::sigmoid(&xd.matmul(&sg.t()?)?.to_dtype(DType::F32)?)?;
            let mut want = one([&sh[0], &sh[1], &sh[2]], &xd)?.broadcast_mul(&gate)?;
            for (p, &e) in route[..t * k].iter().enumerate() {
                if let Some([g, u, dn]) = &projs[e as usize] {
                    let (g, u, dn) = (kq(g), kq(u), kq(dn));
                    let y = (one([&g, &u, &dn], &xd.narrow(0, p / k, 1)?.copy()?)? * f32::from_bits(route[t * k + p]) as f64)?;
                    let row = (want.narrow(0, p / k, 1)? + y)?;
                    want = want.slice_assign(&[p / k..p / k + 1, 0..h], &row)?;
                }
            }
            let want = want.to_device(&cpu)?;
            let e = ((&y - &want)?.abs()?.max_all()?.to_scalar::<f32>()?) / (want.abs()?.max_all()?.to_scalar::<f32>()? + 1e-6);
            if !(e < 1e-2) {
                candle_core::bail!("moe step: rel err {e:.2e}");
            }
            for ti in 0..t {
                let (one, _) = run(&xd.narrow(0, ti, 1)?.copy()?)?;
                if (one.get(0)? - y.get(ti)?)?.abs()?.max_all()?.to_scalar::<f32>()? != 0.0 {
                    candle_core::bail!("moe step: a token alone differs from the same token in a longer step");
                }
            }
            // 9 to 16 rows (two token groups in one launch) against two launches of the halves
            for tw in [10usize, 13] {
                let xw = (Tensor::randn(0f32, 1.0, (tw, h), &cpu)?.to_dtype(dtype)?.to_device(d)? * 0.3)?;
                let (yw, _) = run(&xw)?;
                let n = tw.div_ceil(2);
                let (ya, _) = run(&xw.narrow(0, 0, n)?.copy()?)?;
                let (yb, _) = run(&xw.narrow(0, n, tw - n)?.copy()?)?;
                let halves = Tensor::cat(&[ya, yb], 0)?;
                if (yw - halves)?.abs()?.max_all()?.to_scalar::<f32>()? != 0.0 {
                    candle_core::bail!("moe step: {tw} rows in one launch differ from its halves");
                }
            }
        }
    }
    let x = x.to_dtype(DType::F32)?;
    let lg = logits.to_vec2::<f32>()?;
    let mut worst = 0f32;
    for (ti, row) in lg.iter().enumerate() {
        let mut order: Vec<usize> = (0..e_n).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        let mx = row[order[0]];
        let denom: f32 = order[..k].iter().map(|&e| (row[e] - mx).exp()).sum();
        let xt = x.get(ti)?.unsqueeze(0)?;
        let mut want = Tensor::zeros((1, h), DType::F32, &cpu)?;
        for &e in &order[..k] {
            if e == 5 {
                continue;
            }
            let [gr, ur, dr] = &refs[e];
            let a = (candle_nn::ops::silu(&xt.matmul(&gr.t()?)?)? * xt.matmul(&ur.t()?)?)?;
            let y = a.matmul(&dr.t()?)?;
            want = (want + (y * ((row[e] - mx).exp() / denom) as f64)?)?;
        }
        let want = want.squeeze(0)?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()? + 1e-6;
        let diff = (got.get(ti)? - &want)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let mut rel = diff / scale;
        if let Some(g) = &grouped {
            let dg = (g.get(ti)? - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            rel = rel.max(dg / scale);
        }
        worst = if rel.is_nan() {
            f32::INFINITY
        } else {
            worst.max(rel)
        };
    }
    let tol = if dtype == DType::F32 { 1e-4 } else { 3e-2 };
    if worst > tol {
        candle_core::bail!("mismatch vs cpu: max rel err {worst:.2e}");
    }
    Ok(())
}

/// Compare carbon's tiled prefill attention with a CPU causal softmax (cached prefixes, GQA,
/// ragged tiles, two sequences in one launch).
#[cfg(feature = "cuda")]
fn check_flash_prefill(d: &Device, dtype: DType) -> candle_core::Result<()> {
    use crate::kvcache::KvFormat::{Model, Turbo4, Q8};
    check_flash_prefill_geometry(d, dtype, 128, Model)?;
    let tc = matches!(d, Device::Cuda(c) if crate::kernels::cuda::prefill_on_tensor_cores(c, dtype, 256));
    if dtype != DType::F32 && tc {
        // head dim 256 and the int8 KV pool (tensor-core kernels only)
        check_flash_prefill_geometry(d, dtype, 256, Model)?;
        check_flash_prefill_geometry(d, dtype, 256, Q8)?;
        check_flash_prefill_geometry(d, dtype, 128, Q8)?;
        check_flash_prefill_geometry(d, dtype, 256, Turbo4)?;
        check_flash_prefill_geometry(d, dtype, 128, Turbo4)?;
        // QSA prefill: queries restricted to selected key blocks
        for fmt in [Model, Q8, Turbo4] {
            check_flash_prefill_qsa(d, dtype, fmt)?;
        }
    } else if crate::kernels::cuda::prefill_wide_supported(dtype, 256) {
        check_flash_prefill_geometry(d, dtype, 256, Model)?;
        check_flash_prefill_qsa(d, dtype, Model)?;
    }
    Ok(())
}

/// The tiled prefill kernel under a QSA selection (random per-query block bitmasks, one
/// sequence with a cached prefix) against a CPU softmax over the visible keys.
#[cfg(feature = "cuda")]
fn check_flash_prefill_qsa(d: &Device, dtype: DType, fmt: crate::kvcache::KvFormat) -> candle_core::Result<()> {
    let cpu = Device::Cpu;
    let (h, kvh, hd, r, pre, n) = (8usize, 2usize, 256usize, 4usize, 300usize, 150usize);
    let kv_len = pre + n;
    let pool = kv_len + 7;
    let q = Tensor::randn(0f32, 1.0, (n, h, hd), &cpu)?.to_dtype(dtype)?;
    let k = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    let v = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    let ((k_dev, k), (v_dev, v)) = (packed_pool(&k, kvh, hd, fmt)?, packed_pool(&v, kvh, hd, fmt)?);
    let slots: Vec<u32> = (0..kv_len).map(|j| ((j * 5 + 3) % pool) as u32).collect();
    let seqinfo = [0u32, n as u32, 0, kv_len as u32];
    let tiles: Vec<u32> = (0..n).step_by(crate::kernels::cuda::PREFILL_TILE).flat_map(|q0| [0u32, q0 as u32]).collect();
    // per query: block 0 and ~1/4 of the others, chosen by a hash; whole 32-key runs left
    // unselected by every query of a tile exercise the tile skip
    let nb = kv_len / r;
    let w = nb.div_ceil(32);
    let mut bits = vec![0u32; n * w];
    for i in 0..n {
        for blk in 0..nb {
            let hsh = (blk as u64 * 2654435761 + i as u64 * 40503) % 97;
            let quiet = (blk / 8) % 5 == 2; // keys 32k .. 32k + 31 of every fifth 32-key run
            if blk == 0 || (!quiet && hsh < 24) {
                bits[i * w + blk / 32] |= 1 << (blk % 32);
            }
        }
    }
    let visible = |i: usize, key: usize| -> bool {
        let pos = pre + i;
        if key > pos {
            return false;
        }
        let blk = key / r;
        blk >= (pos + 1) / r || bits[i * w + blk / 32] >> (blk % 32) & 1 == 1
    };
    let scale = 1.0 / (hd as f32).sqrt();
    let got = crate::kernels::cuda::flash_prefill_qsa(
        &q.to_device(d)?,
        &k_dev.to_device(d)?,
        &v_dev.to_device(d)?,
        &Tensor::new(&slots[..], d)?,
        &Tensor::new(&seqinfo[..], d)?,
        &Tensor::new(&tiles[..], d)?,
        kvh,
        scale,
        &Tensor::from_vec(bits.clone(), (n, w), d)?,
        r,
    )?
    .to_device(&cpu)?
    .to_dtype(DType::F32)?
    .to_vec3::<f32>()?;
    let qv = q.to_dtype(DType::F32)?.to_vec3::<f32>()?;
    let kv_rows = |t: &Tensor| -> candle_core::Result<Vec<Vec<f32>>> {
        t.to_dtype(DType::F32)?.index_select(&Tensor::new(&slots[..], &cpu)?, 0)?.to_vec2::<f32>()
    };
    let (kr, vr) = (kv_rows(&k)?, kv_rows(&v)?);
    let mut worst = 0f32;
    for i in 0..n {
        for hh in 0..h {
            let g = hh / (h / kvh);
            let keys: Vec<usize> = (0..kv_len).filter(|&j| visible(i, j)).collect();
            let sc: Vec<f32> = keys
                .iter()
                .map(|&j| (0..hd).map(|e| qv[i][hh][e] * kr[j][g * hd + e]).sum::<f32>() * scale)
                .collect();
            let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
            let p: Vec<f32> = sc.iter().map(|x| (x - mx).exp()).collect();
            let sum: f32 = p.iter().sum();
            for e in 0..hd {
                let want: f32 = keys.iter().zip(&p).map(|(&j, pj)| pj * vr[j][g * hd + e]).sum::<f32>() / sum;
                let diff = (got[i][hh][e] - want).abs();
                worst = if diff.is_nan() { f32::INFINITY } else { worst.max(diff) };
            }
        }
    }
    let tol = if fmt == crate::kvcache::KvFormat::Q8 { 8e-2 } else { 3e-2 };
    if worst > tol {
        candle_core::bail!("mismatch vs cpu (QSA, kv {fmt:?}): max abs err {worst:.2e}");
    }
    Ok(())
}

/// An int8 KV pool holding `x [rows, kvh * hd]` (codes and an inline f32 scale per vector), and
/// the values it decodes to.
#[cfg(feature = "cuda")]
fn q8_pool(x: &Tensor, kvh: usize, hd: usize) -> candle_core::Result<(Tensor, Tensor)> {
    let rows = x.dim(0)?;
    let vals = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let (mut bytes, mut deq) = (Vec::with_capacity(rows * kvh * (hd + 4)), Vec::with_capacity(vals.len()));
    for vec in vals.chunks(hd) {
        let scale = vec.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        for v in vec {
            let c = if scale > 0.0 { (v / scale).round().clamp(-127.0, 127.0) } else { 0.0 };
            bytes.push(c as i8 as u8);
            deq.push(c * scale);
        }
        bytes.extend_from_slice(&scale.to_le_bytes());
    }
    Ok((
        Tensor::from_vec(bytes, (rows, kvh * (hd + 4)), x.device())?,
        Tensor::from_vec(deq, (rows, kvh * hd), x.device())?,
    ))
}

/// A TurboQuant pool holding `x [rows, kvh * hd]` (taken as already rotated: 4-bit codes and an
/// f32 scale per vector), and the values it decodes to.
#[cfg(feature = "cuda")]
fn tq4_pool(x: &Tensor, kvh: usize, hd: usize) -> candle_core::Result<(Tensor, Tensor)> {
    use crate::kvcache::{tq4_centroid, tq4_code};
    let rows = x.dim(0)?;
    let vals = x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let (mut bytes, mut deq) = (Vec::with_capacity(rows * kvh * (hd / 2 + 4)), Vec::with_capacity(vals.len()));
    for vec in vals.chunks(hd) {
        let scale = (vec.iter().map(|v| v * v).sum::<f32>() / hd as f32).sqrt();
        let codes: Vec<u8> = vec.iter().map(|v| tq4_code(if scale > 0.0 { v / scale } else { 0.0 })).collect();
        let scale = scale * crate::kvcache::TQ4_UNBIAS;
        deq.extend(codes.iter().map(|c| tq4_centroid(*c) * scale));
        bytes.extend(codes.chunks(2).map(|p| p[0] | (p[1] << 4)));
        bytes.extend_from_slice(&scale.to_le_bytes());
    }
    Ok((
        Tensor::from_vec(bytes, (rows, kvh * (hd / 2 + 4)), x.device())?,
        Tensor::from_vec(deq, (rows, kvh * hd), x.device())?,
    ))
}

/// `x` as a pool of format `fmt`: (what the kernel reads, the values it stands for).
#[cfg(feature = "cuda")]
fn packed_pool(x: &Tensor, kvh: usize, hd: usize, fmt: crate::kvcache::KvFormat) -> candle_core::Result<(Tensor, Tensor)> {
    match fmt {
        crate::kvcache::KvFormat::Model => Ok((x.clone(), x.clone())),
        crate::kvcache::KvFormat::Q8 => q8_pool(x, kvh, hd),
        _ => tq4_pool(x, kvh, hd),
    }
}

/// The TurboQuant write kernel against the CPU encoder: codes (a value on a cell boundary may
/// fall either side) and scales.
#[cfg(feature = "cuda")]
fn check_tq4_write(d: &Device, dtype: DType) -> candle_core::Result<()> {
    let (t, kvh, hd, slots) = (5usize, 2usize, 256usize, 9usize);
    let x = Tensor::randn(0f32, 1.5, (t, kvh * hd), &Device::Cpu)?.to_dtype(dtype)?;
    let (want, _) = tq4_pool(&x, kvh, hd)?;
    let pool = Tensor::zeros((slots, kvh * (hd / 2 + 4)), DType::U8, d)?;
    let rows: Vec<u32> = (0..t as u32).map(|i| (i * 2) % slots as u32).collect();
    let idx: Vec<u32> = rows.iter().flat_map(|r| std::iter::repeat_n(*r, kvh * hd)).collect();
    let idx = Tensor::from_vec(idx, (t, kvh * hd), d)?;
    crate::kernels::cuda::kv_packed_write(&x.to_device(d)?, &pool, &idx, kvh, crate::kvcache::KvFormat::Turbo4)?;
    let got = pool.to_device(&Device::Cpu)?.to_vec2::<u8>()?;
    let want = want.to_vec2::<u8>()?;
    let per = hd / 2 + 4;
    let (mut off, mut total) = (0usize, 0usize);
    for (i, r) in rows.iter().enumerate() {
        for h in 0..kvh {
            let (g, w) = (&got[*r as usize][h * per..(h + 1) * per], &want[i][h * per..(h + 1) * per]);
            let scale = |b: &[u8]| f32::from_le_bytes([b[hd / 2], b[hd / 2 + 1], b[hd / 2 + 2], b[hd / 2 + 3]]);
            if (scale(g) - scale(w)).abs() > 1e-3 * scale(w) {
                candle_core::bail!("scale {} vs {}", scale(g), scale(w));
            }
            for j in 0..hd / 2 {
                for (a, b) in [(g[j] & 15, w[j] & 15), (g[j] >> 4, w[j] >> 4)] {
                    total += 1;
                    if a != b {
                        off += 1;
                        if a.abs_diff(b) > 1 {
                            candle_core::bail!("code {a} vs {b}");
                        }
                    }
                }
            }
        }
    }
    if off * 100 > total {
        candle_core::bail!("{off} of {total} codes differ from the cpu encoder");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn check_flash_prefill_geometry(d: &Device, dtype: DType, hd: usize, q8: crate::kvcache::KvFormat) -> candle_core::Result<()> {
    let cpu = Device::Cpu;
    let (h, kvh, pool) = (8usize, 2usize, 200usize);
    let seqs = [(5usize, 37usize), (0, 20)]; // (cached prefix, new queries)
    let t: usize = seqs.iter().map(|s| s.1).sum();
    let q = Tensor::randn(0f32, 1.0, (t, h, hd), &cpu)?.to_dtype(dtype)?;
    let k = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    let v = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    // (what the kernel reads, what it stands for)
    let ((k_dev, k), (v_dev, v)) = (packed_pool(&k, kvh, hd, q8)?, packed_pool(&v, kvh, hd, q8)?);
    let (mut slots, mut seqinfo, mut tiles) = (Vec::new(), Vec::new(), Vec::new());
    let mut q_start = 0u32;
    for (i, &(pre, n)) in seqs.iter().enumerate() {
        seqinfo.extend_from_slice(&[q_start, n as u32, slots.len() as u32, (pre + n) as u32]);
        let base = slots.len();
        slots.extend((0..pre + n).map(|j| (pool - 1 - (base + j) * 3 % pool) as u32));
        for q0 in (0..n).step_by(crate::kernels::cuda::PREFILL_TILE) {
            tiles.extend_from_slice(&[i as u32, q0 as u32]);
        }
        q_start += n as u32;
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let got = crate::kernels::cuda::flash_prefill(
        &q.to_device(d)?,
        &k_dev.to_device(d)?,
        &v_dev.to_device(d)?,
        &Tensor::new(&slots[..], d)?,
        &Tensor::new(&seqinfo[..], d)?,
        &Tensor::new(&tiles[..], d)?,
        kvh,
        scale,
    )?
    .to_device(&cpu)?
    .to_dtype(DType::F32)?;
    let (q, k, v) = (
        q.to_dtype(DType::F32)?,
        k.to_dtype(DType::F32)?,
        v.to_dtype(DType::F32)?,
    );
    let mut worst = 0f32;
    for (i, &(pre, n)) in seqs.iter().enumerate() {
        let (qs, ss) = (seqinfo[4 * i] as usize, seqinfo[4 * i + 2] as usize);
        let idx = Tensor::new(&slots[ss..ss + pre + n], &cpu)?;
        let kb = k.index_select(&idx, 0)?.reshape(((), kvh, hd))?;
        let vb = v.index_select(&idx, 0)?.reshape(((), kvh, hd))?;
        for qi in 0..n {
            for hh in 0..h {
                let g = hh / (h / kvh);
                let len = pre + qi + 1;
                let qh = q.get(qs + qi)?.get(hh)?.reshape((1, hd))?;
                let kh = kb.narrow(0, 0, len)?.narrow(1, g, 1)?.squeeze(1)?;
                let vh = vb.narrow(0, 0, len)?.narrow(1, g, 1)?.squeeze(1)?;
                let p = candle_nn::ops::softmax_last_dim(&(qh.matmul(&kh.t()?)? * scale as f64)?)?;
                let want = p.matmul(&vh)?.squeeze(0)?;
                let diff = (got.get(qs + qi)?.get(hh)? - want)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                worst = if diff.is_nan() {
                    f32::INFINITY
                } else {
                    worst.max(diff)
                };
            }
        }
    }
    // the int8 pool runs both products on the integer multiply (queries quantized to int8 per
    // row, probabilities to u8): a few 1e-2 off by design, where a real fault is off by ~1
    let tol = match (dtype, q8) {
        (DType::F32, _) => 1e-4,
        (_, crate::kvcache::KvFormat::Q8) => 8e-2,
        _ => 3e-2,
    };
    if worst > tol {
        candle_core::bail!("mismatch vs cpu (head dim {hd}, kv {q8:?}): max abs err {worst:.2e}");
    }
    Ok(())
}

/// Compare carbon's whole-sequence gated delta rule with the token-by-token CPU reference.
#[cfg(feature = "cuda")]
fn check_gdn_sequence(d: &Device) -> candle_core::Result<()> {
    let cpu = Device::Cpu;
    let err = |e: anyhow::Error| candle_core::Error::Msg(format!("{e:#}"));
    let (b, h, t, dk, dv) = (1usize, 3usize, 45usize, 128usize, 64usize);
    let l2 = |x: Tensor| -> candle_core::Result<Tensor> {
        x.broadcast_div(&x.sqr()?.sum_keepdim(3)?.sqrt()?)
    };
    let q = (l2(Tensor::randn(0f32, 1.0, (b, h, t, dk), &cpu)?)? * (dk as f64).powf(-0.5))?;
    let k = l2(Tensor::randn(0f32, 1.0, (b, h, t, dk), &cpu)?)?;
    let v = Tensor::randn(0f32, 1.0, (b, h, t, dv), &cpu)?;
    let beta = Tensor::rand(0.1f32, 0.9, (b, h, t), &cpu)?;
    let g = Tensor::rand(-0.5f32, -0.01, (b, h, t), &cpu)?;
    let s0 = Tensor::randn(0f32, 0.1, (b, h, dk, dv), &cpu)?;
    let (o_ref, s_ref) =
        crate::model::gdn::recurrent(&q, &k, &v, &beta, &g, s0.clone()).map_err(err)?;
    let on = |x: &Tensor| x.to_device(d);
    let (o, s1) = crate::kernels::cuda::gdn_sequence(
        &on(&q)?,
        &on(&k)?,
        &on(&v)?,
        &on(&beta)?,
        &on(&g)?,
        &on(&s0)?,
    )?;
    let diff = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
        let e = (a.to_device(&cpu)? - b)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        Ok(if e.is_nan() { f32::INFINITY } else { e })
    };
    let (eo, es) = (diff(&o, &o_ref)?, diff(&s1, &s_ref)?);
    if eo > 1e-4 || es > 1e-4 {
        candle_core::bail!("mismatch vs cpu: output err {eo:.2e}, state err {es:.2e}");
    }
    Ok(())
}

/// Compare carbon's fused paged decode attention with a CPU softmax reference (GQA, ragged).
/// attn_prep_tq4 against the tensor ops it replaces: RMSNorm, partial rotary, the pool rotation
/// and kv_packed_write.
#[cfg(feature = "cuda")]
fn check_attn_prep(d: &Device, dtype: DType) -> candle_core::Result<()> {
    use crate::kernels::cuda as kc;
    use crate::kvcache::KvFormat;
    let (t, h, kvh, hd, half, slots) = (3usize, 4usize, 2usize, 256usize, 32usize, 8usize);
    let r = |shape: &[usize], s: f64| -> candle_core::Result<Tensor> { (Tensor::randn(0f32, 1.0, shape, d)? * s)?.to_dtype(dtype) };
    let qp = r(&[t, h * 2 * hd], 1.0)?;
    let (k, v) = (r(&[t, kvh * hd], 1.0)?, r(&[t, kvh * hd], 1.0)?);
    let (qn, kn) = ((r(&[hd], 0.2)? + 1.0)?, (r(&[hd], 0.2)? + 1.0)?);
    let ang = Tensor::rand(0f32, 6.0, (t, half), d)?;
    let (cos, sin) = (ang.cos()?.to_dtype(dtype)?, ang.sin()?.to_dtype(dtype)?);
    // an orthogonal matrix, as the pools' rotations are (the packed scale relies on it)
    let m: Vec<f32> = crate::kvcache::random_rotation(hd, 3).into_iter().map(|x| x as f32).collect();
    let rot = Tensor::from_vec(m, (hd, hd), d)?.to_dtype(dtype)?;
    let row = kvh * (hd / 2 + 4);
    let pools = || -> candle_core::Result<(Tensor, Tensor)> { Ok((Tensor::zeros((slots, row), DType::U8, d)?, Tensor::zeros((slots, row), DType::U8, d)?)) };
    let slot_of = [5u32, 1, 6];
    let idx: Vec<u32> = slot_of.iter().flat_map(|&s| std::iter::repeat_n(s, kvh * hd)).collect();
    let idx = Tensor::from_vec(idx, (t, kvh * hd), d)?;
    let eps = 1e-6f32;
    // the tensor ops
    let q = qp.reshape((t, h, 2 * hd))?.narrow(2, 0, hd)?;
    let q = candle_nn::ops::rms_norm(&q.contiguous()?, &qn, eps)?;
    let kk = candle_nn::ops::rms_norm(&k.reshape((t, kvh, hd))?.contiguous()?, &kn, eps)?;
    let q = crate::model::layers::Rotary::apply(&q, &cos, &sin).map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
    let kk = crate::model::layers::Rotary::apply(&kk, &cos, &sin).map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
    let qr = q.reshape((t * h, hd))?.matmul(&rot)?.reshape((t, h, hd))?;
    let (kp, vp) = pools()?;
    let kr = kk.reshape((t * kvh, hd))?.matmul(&rot)?.reshape((t, kvh * hd))?;
    let vr = v.reshape((t * kvh, hd))?.matmul(&rot)?.reshape((t, kvh * hd))?;
    kc::kv_packed_write(&kr, &kp, &idx, kvh, KvFormat::Turbo4)?;
    kc::kv_packed_write(&vr, &vp, &idx, kvh, KvFormat::Turbo4)?;
    // the fused launch
    let (kp2, vp2) = pools()?;
    let (q2, qr2) = kc::attn_prep_tq4(&qp, 2 * hd, &k, &v, Some((&qn, &kn, eps)), &cos, &sin, &rot, &kp2, &vp2, &idx, h, kvh, hd)?;
    let f = |x: &Tensor| x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
    let rel = |a: &Tensor, b: &Tensor| -> candle_core::Result<f32> {
        let (a, b) = (f(a)?, f(b)?);
        let top = b.iter().fold(0f32, |m, x| m.max(x.abs())) + 1e-6;
        Ok(a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / top)
    };
    let eq = rel(&q2, &q)?;
    if eq > 1e-2 {
        candle_core::bail!("queries: rel err {eq:.2e}");
    }
    let er = rel(&qr2, &qr)?;
    if er > 2e-2 {
        candle_core::bail!("rotated queries: rel err {er:.2e}");
    }
    // packed vectors: nibble codes may differ where a rounding lands on a boundary; scales close
    for (a, b, what) in [(&kp2, &kp, "keys"), (&vp2, &vp, "values")] {
        let (a, b) = (a.to_vec2::<u8>()?, b.to_vec2::<u8>()?);
        let (mut diff, mut n) = (0usize, 0usize);
        for &sl in &slot_of {
            let (ra, rb) = (&a[sl as usize], &b[sl as usize]);
            for g in 0..kvh {
                let o = g * (hd / 2 + 4);
                for i in 0..hd / 2 {
                    diff += usize::from(ra[o + i] & 15 != rb[o + i] & 15) + usize::from(ra[o + i] >> 4 != rb[o + i] >> 4);
                    n += 2;
                }
                let sc = |r: &[u8]| f32::from_le_bytes([r[o + hd / 2], r[o + hd / 2 + 1], r[o + hd / 2 + 2], r[o + hd / 2 + 3]]);
                let (x, y) = (sc(ra), sc(rb));
                if !((x - y).abs() <= 1e-2 * y.abs() && y > 0.0) {
                    candle_core::bail!("{what}: scale {x} vs {y}");
                }
            }
        }
        if diff * 50 > n {
            candle_core::bail!("{what}: {diff} of {n} codes differ");
        }
    }
    // the QSA indexer's prep: queries normed and roped, raw keys into the pool
    let (nh, id) = (4usize, 128usize);
    let qk = r(&[t, (nh + 1) * id], 1.0)?;
    let iqn = (r(&[id], 0.2)? + 1.0)?;
    let iq = candle_nn::ops::rms_norm(&qk.narrow(1, 0, nh * id)?.reshape((t, nh, id))?.contiguous()?, &iqn, eps)?;
    let iq = crate::model::layers::Rotary::apply(&iq, &cos, &sin).map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
    let pool = Tensor::zeros((slots, id), dtype, d)?;
    let iq2 = kc::qsa_prep(&qk, nh, id, &iqn, eps, &cos, &sin, &pool, &idx)?;
    let ei = rel(&iq2, &iq)?;
    if ei > 1e-2 {
        candle_core::bail!("indexer queries: rel err {ei:.2e}");
    }
    let keys = pool.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let want = qk.narrow(1, nh * id, id)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    for (ti, &sl) in slot_of.iter().enumerate() {
        if keys[sl as usize] != want[ti] {
            candle_core::bail!("indexer keys: token {ti} not stored at slot {sl}");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn check_paged_decode(d: &Device, dtype: DType) -> candle_core::Result<()> {
    // short ragged rows; then several chunks of the chunked kernel at Qwen3.5's head geometry
    check_paged_decode_with(d, dtype, (8, 2, 128, 300), &[1, 17, 200])?;
    check_paged_decode_with(d, dtype, (12, 2, 256, 2000), &[3, 600, 1337])?;
    if crate::kernels::cuda::paged_decode_tc_supported(12, 2, 256, dtype) {
        // the row-shared kernel (verify steps on large pools), bf16 / f16 and int8 pools
        use crate::kvcache::KvFormat::{Model, Turbo4, Q8};
        for fmt in [Model, Q8, Turbo4] {
            check_paged_decode_rows(d, dtype, fmt, 12, 1, 530)?;
            check_paged_decode_rows(d, dtype, fmt, 12, 4, 701)?;
            // 8 query heads per KV head (Qwen4): past the row-shared kernel's 48 columns, the
            // per-row kernel for every pool format
            check_paged_decode_rows(d, dtype, fmt, 16, 1, 530)?;
            check_paged_decode_rows(d, dtype, fmt, 16, 4, 701)?;
        }
        check_tq4_write(d, dtype)?;
    }
    Ok(())
}

/// `rows` token rows of one sequence in one step: row j attends to the first `len + j` slots of
/// a shared table (several 256-position chunks, the last one ragged).
#[cfg(feature = "cuda")]
fn check_paged_decode_rows(d: &Device, dtype: DType, q8: crate::kvcache::KvFormat, h: usize, rows: usize, len: usize) -> candle_core::Result<()> {
    let cpu = Device::Cpu;
    let (kvh, hd, pool) = (2usize, 256usize, 2000usize);
    let q = Tensor::randn(0f32, 1.0, (rows, h, hd), &cpu)?.to_dtype(dtype)?;
    let k = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    let v = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    let ((k_dev, k), (v_dev, v)) = (packed_pool(&k, kvh, hd, q8)?, packed_pool(&v, kvh, hd, q8)?);
    let slots: Vec<u32> = (0..len + rows - 1).map(|j| (pool - 1 - j * 3 % pool) as u32).collect();
    let starts: Vec<u32> = if rows == 1 {
        vec![0, len as u32]
    } else {
        (0..rows).flat_map(|j| [0u32, (len + j) as u32]).collect()
    };
    let links: Vec<u32> = (0..rows).map(|j| if j == 0 { ((rows - 1) as u32) << 8 } else { 2 }).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    let got = crate::kernels::cuda::paged_decode_with(
        &q.to_device(d)?,
        &k_dev.to_device(d)?,
        &v_dev.to_device(d)?,
        &Tensor::new(&slots[..], d)?,
        &Tensor::new(&starts[..], d)?,
        kvh,
        scale,
        Some(&Tensor::new(&links[..], d)?),
        rows,
        true,
    )?
    .to_device(&cpu)?
    .to_dtype(DType::F32)?;
    let (q, k, v) = (q.to_dtype(DType::F32)?, k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?);
    let mut worst = 0f32;
    for b in 0..rows {
        let idx = Tensor::new(&slots[..len + b], &cpu)?;
        let kb = k.index_select(&idx, 0)?.reshape(((), kvh, hd))?;
        let vb = v.index_select(&idx, 0)?.reshape(((), kvh, hd))?;
        for hh in 0..h {
            let g = hh / (h / kvh);
            let qh = q.get(b)?.get(hh)?.reshape((1, hd))?;
            let kh = kb.narrow(1, g, 1)?.squeeze(1)?;
            let vh = vb.narrow(1, g, 1)?.squeeze(1)?;
            let p = candle_nn::ops::softmax_last_dim(&(qh.matmul(&kh.t()?)? * scale as f64)?)?;
            let want = p.matmul(&vh)?.squeeze(0)?;
            let diff = (got.get(b)?.get(hh)? - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            worst = if diff.is_nan() { f32::INFINITY } else { worst.max(diff) };
        }
    }
    if worst > 3e-2 {
        candle_core::bail!("row-shared kernel ({rows} rows, kv {q8:?}): max abs err {worst:.2e}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn check_paged_decode_with(
    d: &Device,
    dtype: DType,
    (h, kvh, hd, pool): (usize, usize, usize, usize),
    lens: &[usize],
) -> candle_core::Result<()> {
    let cpu = Device::Cpu;
    let q = Tensor::randn(0f32, 1.0, (lens.len(), h, hd), &cpu)?.to_dtype(dtype)?;
    let k = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    let v = Tensor::randn(0f32, 1.0, (pool, kvh * hd), &cpu)?.to_dtype(dtype)?;
    // Reversed, interleaved slot tables so the gather order matters.
    let mut slots = Vec::new();
    let mut starts = vec![0u32];
    for (i, &l) in lens.iter().enumerate() {
        slots.extend((0..l).map(|j| (pool - 1 - (j * lens.len() + i) % pool) as u32));
        starts.push(slots.len() as u32);
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let got = crate::kernels::cuda::paged_decode(
        &q.to_device(d)?,
        &k.to_device(d)?,
        &v.to_device(d)?,
        &Tensor::new(&slots[..], d)?,
        &Tensor::new(&starts[..], d)?,
        kvh,
        scale,
        None,
        1,
    )?
    .to_device(&cpu)?
    .to_dtype(DType::F32)?;
    let (q, k, v) = (
        q.to_dtype(DType::F32)?,
        k.to_dtype(DType::F32)?,
        v.to_dtype(DType::F32)?,
    );
    let mut worst = 0f32;
    for (b, _) in lens.iter().enumerate() {
        let idx = Tensor::new(&slots[starts[b] as usize..starts[b + 1] as usize], &cpu)?;
        let kb = k.index_select(&idx, 0)?.reshape(((), kvh, hd))?;
        let vb = v.index_select(&idx, 0)?.reshape(((), kvh, hd))?;
        for hh in 0..h {
            let g = hh / (h / kvh);
            let qh = q.get(b)?.get(hh)?.reshape((1, hd))?;
            let kh = kb.narrow(1, g, 1)?.squeeze(1)?;
            let vh = vb.narrow(1, g, 1)?.squeeze(1)?;
            let p = candle_nn::ops::softmax_last_dim(&(qh.matmul(&kh.t()?)? * scale as f64)?)?;
            let want = p.matmul(&vh)?.squeeze(0)?;
            let diff = (got.get(b)?.get(hh)? - want)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            worst = worst.max(diff);
        }
    }
    let tol = if dtype == DType::F32 { 1e-4 } else { 3e-2 };
    if worst > tol {
        candle_core::bail!("mismatch vs cpu: max abs err {worst:.2e}");
    }
    Ok(())
}

pub fn dtype_name(d: DType) -> &'static str {
    match d {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::U32 => "u32",
        DType::U8 => "u8",
        DType::I64 => "i64",
        DType::F64 => "f64",
        _ => "other",
    }
}

pub fn device_name(d: &Device) -> String {
    match d.location() {
        candle_core::DeviceLocation::Cpu => "cpu".into(),
        candle_core::DeviceLocation::Cuda { gpu_id } => format!("cuda:{gpu_id}"),
        candle_core::DeviceLocation::Metal { gpu_id } => format!("metal:{gpu_id}"),
    }
}

/// Free memory in bytes available to this device, if it can be queried.
pub fn free_memory(device: &Device) -> Option<usize> {
    match device.location() {
        candle_core::DeviceLocation::Cpu => host_available_memory(),
        #[cfg(feature = "cuda")]
        candle_core::DeviceLocation::Cuda { .. } => {
            if let Device::Cuda(dev) = device {
                let _ = dev.cuda_stream().context().bind_to_thread();
                candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
                    .ok()
                    .map(|(free, _)| free)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Total memory of a CUDA device (None elsewhere).
pub fn total_memory(device: &Device) -> Option<usize> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => {
            let _ = dev.cuda_stream().context().bind_to_thread();
            candle_core::cuda_backend::cudarc::driver::result::mem_get_info()
                .ok()
                .map(|(_, total)| total)
        }
        _ => None,
    }
}

/// A CUDA memory pool of its own for long-lived allocations of a few fixed sizes (the expert
/// cache). Interleaving thousands of ~1 MB experts with short-lived activations in the default
/// stream-ordered pool fragments it: under offload churn its reserved memory grows by tens of MB
/// per layer while the bytes in use stay flat, until allocations fail. In a pool of their own an
/// evicted expert's blocks are reused by the next upload of the same shape.
pub struct DevicePool {
    #[cfg(feature = "cuda")]
    pool: Option<candle_core::cuda_backend::cudarc::driver::sys::CUmemoryPool>,
}

// SAFETY: a CUmemoryPool handle is a process-wide driver object, usable from any thread.
unsafe impl Send for DevicePool {}
unsafe impl Sync for DevicePool {}

impl DevicePool {
    /// A new pool on `device`; on a CPU device, or if the pool cannot be created,
    /// [`DevicePool::upload`] is a plain `to_device`.
    pub fn new(device: &Device) -> Self {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = device {
            use candle_core::cuda_backend::cudarc::driver::{result, sys};
            let ctx = dev.cuda_stream().context().clone();
            let _ = ctx.bind_to_thread();
            let pool = unsafe {
                let mut props: sys::CUmemPoolProps = std::mem::zeroed();
                props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
                // CUmemLocation is `{ int type; int id; }` in every CUDA version (bindgen wraps
                // `id` in a union from 13.2 on)
                let loc = &mut props.location as *mut _ as *mut [i32; 2];
                (*loc)[0] = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE as i32;
                (*loc)[1] = ctx.ordinal() as i32;
                result::mem_pool::create(&props)
            };
            return match pool {
                Ok(pool) => {
                    // keep freed blocks for the next upload instead of returning them at syncs
                    let mut keep = u64::MAX;
                    let _ = unsafe {
                        result::mem_pool::set_attribute(
                            pool,
                            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                            &mut keep as *mut u64 as *mut _,
                        )
                    };
                    Self { pool: Some(pool) }
                }
                Err(e) => {
                    tracing::warn!("cannot create a CUDA memory pool, using the default one: {e}");
                    Self { pool: None }
                }
            };
        }
        let _ = device;
        Self {
            #[cfg(feature = "cuda")]
            pool: None,
        }
    }

    /// Copy host tensor `t` to `device`, allocating from this pool. The device's current pool
    /// is left alone (it is per device, shared by every thread), and the slice's stream-ordered
    /// free returns the blocks here. Falls back to a plain `to_device` without a pool.
    pub fn upload(&self, t: &Tensor, device: &Device) -> candle_core::Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let (Some(pool), Device::Cuda(dev)) = (self.pool, device) {
            if t.device().is_cpu() && t.elem_count() > 0 {
                use candle_core::cuda_backend::cudarc::driver::result::mem_pool;
                use candle_core::cuda_backend::WrapErr;
                use candle_core::{CpuStorage, CudaStorage, Storage};
                let t = t.contiguous()?;
                let (start, n) = (t.layout().start_offset(), t.elem_count());
                let stream = dev.cuda_stream();
                macro_rules! up {
                    ($v:expr) => {{
                        let host = &$v[start..start + n];
                        let bytes = std::mem::size_of_val(host);
                        // SAFETY: a fresh `bytes`-long allocation of the pool on this stream,
                        // fully overwritten by the copy before any use
                        let mut slice = unsafe {
                            let ptr = mem_pool::alloc_async(pool, bytes, stream.cu_stream()).w()?;
                            stream.upgrade_device_ptr(ptr, n)
                        };
                        stream.memcpy_htod(host, &mut slice).w()?;
                        CudaStorage::wrap_cuda_slice(slice, dev.clone())
                    }};
                }
                let (storage, _) = t.storage_and_layout();
                let cuda = match &*storage {
                    Storage::Cpu(CpuStorage::U8(v)) => up!(v),
                    Storage::Cpu(CpuStorage::U32(v)) => up!(v),
                    Storage::Cpu(CpuStorage::I64(v)) => up!(v),
                    Storage::Cpu(CpuStorage::BF16(v)) => up!(v),
                    Storage::Cpu(CpuStorage::F16(v)) => up!(v),
                    Storage::Cpu(CpuStorage::F32(v)) => up!(v),
                    Storage::Cpu(CpuStorage::F8E4M3(v)) => up!(v),
                    _ => {
                        drop(storage);
                        return t.to_device(device);
                    }
                };
                drop(storage);
                return Ok(Tensor::from_storage(
                    Storage::Cuda(cuda),
                    t.shape().clone(),
                    candle_core::op::BackpropOp::none(),
                    false,
                ));
            }
        }
        t.to_device(device)
    }
}

impl Drop for DevicePool {
    fn drop(&mut self) {
        // outstanding allocations keep the pool alive until they are freed
        #[cfg(feature = "cuda")]
        if let Some(pool) = self.pool.take() {
            let _ = unsafe { candle_core::cuda_backend::cudarc::driver::result::mem_pool::destroy(pool) };
        }
    }
}

static PREFILL_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The default prefill chunk (`--max-prefill-tokens`).
pub const BASE_PREFILL_TOKENS: usize = 4096;

/// Bytes of temporaries a prefill chunk holds per token at its peak: about six MLP-wide
/// activations (measured on Qwen3.8 27B: 0.7 / 1.7 / 2.9 GiB for chunks of 4096 / 8192 / 16384).
pub fn prefill_bytes_per_token(intermediate_size: usize, dtype: candle_core::DType) -> usize {
    6 * intermediate_size * dtype.size_in_bytes()
}

/// Tell [`workspace_reserve`] the prefill chunk size (`--max-prefill-tokens`). Set before
/// pools are sized.
pub fn set_prefill_workspace(chunk_tokens: usize, bytes_per_token: usize) {
    PREFILL_BYTES.store(chunk_tokens * bytes_per_token, std::sync::atomic::Ordering::Relaxed);
}

/// Device memory kept free for activations and allocator slack (prefill chunks, MoE uploads,
/// attention scratch): 1.5 GiB plus 5% of the card, or what the prefill chunk's temporaries
/// need plus 0.75 GiB when that is more (chunks beyond about 16k tokens on a 32 GiB card).
/// CARBON_WORKSPACE_GIB overrides it: on small cards every GiB is room for ~450 offloaded experts.
pub fn workspace_reserve(device: &Device) -> usize {
    if let Some(g) = std::env::var("CARBON_WORKSPACE_GIB").ok().and_then(|v| v.parse::<f64>().ok()) {
        return (g.max(0.0) * (1u64 << 30) as f64) as usize;
    }
    let total = total_memory(device).unwrap_or(0);
    let prefill = PREFILL_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    ((3usize << 29) + total / 20).max((3usize << 28) + prefill)
}

/// Physical cores (hyper-threads collapsed) from /proc/cpuinfo; logical CPUs elsewhere.
pub fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else {
        return logical;
    };
    let mut cores = std::collections::HashSet::new();
    let mut phys = "0".to_string();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            match k.trim() {
                "physical id" => phys = v.trim().to_string(),
                "core id" => {
                    cores.insert((phys.clone(), v.trim().to_string()));
                }
                _ => {}
            }
        }
    }
    if cores.is_empty() {
        logical
    } else {
        cores.len().min(logical)
    }
}

pub fn host_available_memory() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    text.lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<usize>().ok())
        .map(|kb| kb * 1024)
}

/// A human readable summary of the visible compute devices.
pub fn describe_devices() -> Vec<String> {
    let mut out = vec![format!(
        "cpu ({} threads, {:.1} GiB available)",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        host_available_memory().unwrap_or(0) as f64 / (1u64 << 30) as f64
    )];
    for i in 0..cuda_device_count() {
        let name = format!("cuda:{i}");
        let free = parse_device(&name).ok().and_then(|d| free_memory(&d));
        out.push(match free {
            Some(f) => format!("{name} ({:.1} GiB free)", f as f64 / (1u64 << 30) as f64),
            None => name,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cpu() {
        assert!(parse_device("cpu").unwrap().is_cpu());
        assert_eq!(parse_device_list("cpu, cpu").unwrap(), vec!["cpu", "cpu"]);
        assert!(parse_device("tpu:0").is_err());
        assert_eq!(parse_dtype("bf16").unwrap(), Some(DType::BF16));
        assert_eq!(parse_dtype("auto").unwrap(), None);
        assert!(dtype_works(&Device::Cpu, DType::F32));
        assert_eq!(default_dtype(&Device::Cpu), DType::F32);
    }
}
