// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! Decode steps of Qwen3.8 / Qwen4 in few launches (hyper.cu, moe_step.cu). A launch costs several
//! microseconds whatever it does (about 6 on an RX 6600), and such a step used to take some thirty
//! of them per layer.

use super::cuda::{self as k, raw_ptr, MoeTable};
use crate::gguf::{KKind, KQuant};
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use candle_core::cuda_backend::WrapErr;
use candle_core::{DType, Device, Result, Tensor};
use std::cell::RefCell;
use std::sync::OnceLock;

enum A {
    P(u64),
    I(i32),
    F(f32),
}

fn i(x: usize) -> A {
    A::I(x as i32)
}
fn p(t: &Tensor) -> Result<A> {
    Ok(A::P(raw_ptr(t)?))
}
fn opt(t: Option<&Tensor>) -> Result<A> {
    t.map_or(Ok(A::P(0)), p)
}

#[allow(clippy::too_many_arguments)]
fn launch(dev: &Device, module: &'static str, src: &str, name: &str, grid: (usize, usize), smem: usize, args: &[A]) -> Result<()> {
    launch_n(dev, module, src, name, grid, 256, smem, args)
}

#[allow(clippy::too_many_arguments)]
fn launch_n(dev: &Device, module: &'static str, src: &str, name: &str, grid: (usize, usize), threads: u32, smem: usize, args: &[A]) -> Result<()> {
    launch_z(dev, module, src, name, (grid.0, grid.1, 1), threads, smem, args)
}

#[allow(clippy::too_many_arguments)]
fn launch_z(dev: &Device, module: &'static str, src: &str, name: &str, grid: (usize, usize, usize), threads: u32, smem: usize, args: &[A]) -> Result<()> {
    let Device::Cuda(d) = dev else { candle_core::bail!("{name}: cuda only") };
    let f = d.get_or_load_custom_func(name, module, src)?;
    let mut b = f.builder();
    for a in args {
        match a {
            A::P(x) => b.arg(x),
            A::I(x) => b.arg(x),
            A::F(x) => b.arg(x),
        };
    }
    let cfg = LaunchConfig { grid_dim: (grid.0 as u32, grid.1 as u32, grid.2 as u32), block_dim: (threads, 1, 1), shared_mem_bytes: smem as u32 };
    unsafe { b.launch(cfg) }.w()?;
    Ok(())
}

/// A buffer the next launch writes completely.
fn empty<S: Into<candle_core::Shape>>(shape: S, dtype: DType, device: &Device) -> Result<Tensor> {
    // SAFETY: every caller hands the buffer to a kernel that writes all of it before any read
    unsafe { Tensor::empty(shape, dtype, device) }
}

/// Whether the kernels behind the switch `var` run on `dev`: "0" and any other value decide, and
/// without one they run on GPUs without tensor cores. They were written for and measured on an RX
/// 6600, where a launch costs more than on NVIDIA; they have not run on an NVIDIA GPU yet, nor
/// inside captured graphs.
fn on(var: &str, dev: &Device) -> bool {
    match (std::env::var(var), dev) {
        (Ok(v), _) => v != "0",
        (_, Device::Cuda(d)) => !k::has_tensor_cores(d),
        _ => false,
    }
}

/// On unless the variable is `0` (on every CUDA device: the tensor-core GPUs gain as well).
fn on_cuda(var: &str, dev: &Device) -> bool {
    match (std::env::var(var), dev) {
        (Ok(v), _) => v != "0",
        (_, Device::Cuda(_)) => true,
        _ => false,
    }
}

/// `CARBON_HC_READ`: hyper-connection reads in two launches, Q8 weights kept packed for them.
pub fn hc_read_enabled(dev: &Device) -> bool {
    on_cuda("CARBON_HC_READ", dev)
}

/// `CARBON_MOE_RETAIN`: prefill leaves each layer's most-used experts in the slot cache.
pub fn moe_retain_enabled(dev: &Device) -> bool {
    on("CARBON_MOE_RETAIN", dev)
}

thread_local! {
    /// The last activations a kernel also returned quantized, and that copy.
    static PREPARED: RefCell<Option<(Tensor, Tensor)>> = const { RefCell::new(None) };
}

/// Drop the activations [`hc_read`] kept (at the end of every layer pass).
pub fn clear_prepared() {
    PREPARED.with(|c| c.borrow_mut().take());
}

/// Register `p` as `x`'s prepared activations (`kquant_prep`), replacing the previous ones.
pub fn set_prepared(x: &Tensor, p: Tensor) {
    PREPARED.with(|m| *m.borrow_mut() = Some((x.clone(), p)));
}

/// `x`'s prepared activations (`kquant_prep`) if [`hc_read`] already made them.
pub fn prepared(x: &Tensor) -> Option<Tensor> {
    PREPARED.with(|c| c.borrow().as_ref().filter(|(t, _)| t.id() == x.id()).map(|(_, p)| p.clone()))
}

// ---- hyper-connection reads (hyper.cu) ----

/// The weights of one hyper-connection read (`GatedResidual::mix`): dense in the activation type,
/// or all packed Q8 (`q8`), each contiguous on the device.
pub struct HcWeights<'a> {
    /// f32 `[hc * H]`, already `1 + w`.
    pub norm: &'a Tensor,
    /// `[256, hc * H]`
    pub down: &'a Tensor,
    /// `[hc * H, 256]`
    pub up: &'a Tensor,
    /// `[hc, hc * H]`
    pub inject: Option<&'a Tensor>,
    pub q8: bool,
    pub eps: f32,
}

pub struct HcOut {
    /// The streams with the previous block's output added `[T, hc * H]`.
    pub x: Tensor,
    /// The block input `[T, H]`.
    pub mixed: Tensor,
    /// The injection weights `[T, hc]`.
    pub inject: Option<Tensor>,
}

const HC: usize = 4; // HC_G
const HC_RANK: usize = 256; // HC_R
const HC_SLICE: usize = 128; // HC_SL
const HC_PART: usize = 264;

/// [`hc_read`] takes a step of this shape.
pub fn hc_read_supported(t: usize, channels: usize, hc: usize, rank: usize) -> bool {
    (1..=k::MAX_DECODE_ROWS).contains(&t) && hc == HC && rank == HC_RANK && channels % (HC * 256) == 0
}

/// A decode step's hyper-connection read in two launches: the streams `x [T <= 8, hc * H]`, with
/// `prev = (y [T, H], inj [T, hc])` (the previous block's output) injected first when given.
pub fn hc_read(x: &Tensor, prev: Option<(&Tensor, &Tensor)>, w: &HcWeights) -> Result<HcOut> {
    let (t, c) = x.dims2()?;
    let q8_path = w.q8 && c % (HC_QSL * HC) == 0 && c / HC_QSL <= 16 && hc_q8_enabled(x.device());
    if t > k::MAX_GEMV_ROWS && !q8_path {
        // the kernels take 8 rows: pieces of rows, stacked (a row's read is its own)
        let (mut xs, mut ms, mut is, mut ps) = (vec![], vec![], vec![], vec![]);
        for r in (0..t).step_by(k::MAX_GEMV_ROWS) {
            let n = k::MAX_GEMV_ROWS.min(t - r);
            let pv = match prev {
                Some((y, inj)) => Some((y.narrow(0, r, n)?, inj.narrow(0, r, n)?)),
                None => None,
            };
            let o = hc_read(&x.narrow(0, r, n)?, pv.as_ref().map(|(y, i)| (y, i)), w)?;
            let (_, prep) = PREPARED.with(|m| m.borrow_mut().take()).expect("hc_read leaves its prep");
            xs.push(o.x);
            ms.push(o.mixed);
            if let Some(i) = o.inject {
                is.push(i);
            }
            ps.push(prep);
        }
        let mixed = Tensor::cat(&ms, 0)?;
        let prep = Tensor::cat(&ps, 0)?;
        PREPARED.with(|m| *m.borrow_mut() = Some((mixed.clone(), prep)));
        let inject = if is.is_empty() { None } else { Some(Tensor::cat(&is, 0)?) };
        return Ok(HcOut { x: Tensor::cat(&xs, 0)?, mixed, inject });
    }
    let h = c / HC;
    let (dev, dtype) = (x.device(), x.dtype());
    let esz = dtype.size_in_bytes();
    let row_bytes = |cols: usize| if w.q8 { cols / 256 * KKind::Q8.block_bytes() } else { cols * esz };
    let fits = |m: &Tensor, rows: usize, cols: usize| m.elem_count() * m.dtype().size_in_bytes() == rows * row_bytes(cols);
    if !fits(w.down, HC_RANK, c) || !fits(w.up, c, HC_RANK) || w.inject.is_some_and(|m| !fits(m, HC, c)) || w.norm.elem_count() != c {
        candle_core::bail!("hc read: weights do not match {c} channels");
    }
    let x = x.contiguous()?;
    let prev = match prev {
        Some((y, inj)) => {
            let (y, inj) = (y.to_dtype(dtype)?.contiguous()?, inj.to_dtype(dtype)?.contiguous()?);
            if y.dims2()? != (t, h) || inj.dims2()? != (t, HC) {
                candle_core::bail!("hc read: bad block output {:?} / {:?}", y.shape(), inj.shape());
            }
            Some((y, inj, empty((t, c), dtype, dev)?))
        }
        None => None,
    };
    let sfx = k::suffix(dtype)?;
    if w.q8 && c % (HC_QSL * HC) == 0 && c / HC_QSL <= 16 && hc_q8_enabled(dev) {
        return hc_read_q8(x, prev, w, t, c, &sfx);
    }
    let part = empty((t, c / HC_SLICE, HC_PART), DType::F32, dev)?;
    let mixed = empty((t, h), dtype, dev)?;
    let inject = w.inject.map(|_| empty((t, HC), dtype, dev)).transpose()?;
    let prep = empty((t, k::kq_prep_stride(h)), DType::F32, dev)?;
    let q8 = i(usize::from(w.q8));
    let (y, yi, xo) = match &prev {
        Some((y, yi, xo)) => (Some(y), Some(yi), Some(xo)),
        None => (None, None, None),
    };
    launch(
        dev,
        "carbon_hc",
        k::hc_ptx()?,
        &format!("hc_read_down_{sfx}"),
        (c / HC_SLICE, 1),
        0,
        &[p(&x)?, opt(y)?, opt(yi)?, opt(xo)?, p(w.norm)?, p(w.down)?, opt(w.inject)?, p(&part)?, i(c), i(t), q8],
    )?;
    let x = prev.map_or(x, |(_, _, xo)| xo);
    launch(
        dev,
        "carbon_hc",
        k::hc_ptx()?,
        &format!("hc_read_up_{sfx}"),
        (h / 32, 1),
        0,
        &[p(&x)?, p(w.norm)?, p(&part)?, p(w.up)?, p(&mixed)?, opt(inject.as_ref())?, p(&prep)?, i(c), i(t), i(usize::from(w.q8)), A::F(w.eps)],
    )?;
    PREPARED.with(|m| *m.borrow_mut() = Some((mixed.clone(), prep)));
    Ok(HcOut { x, mixed, inject })
}

/// `CARBON_HC_Q8`: [`hc_read`] on the coalesced Q8 kernels (on by default on GPUs with tensor cores,
/// where launches are cheap: the up projection no longer folds every partial again per block).
fn hc_q8_enabled(dev: &Device) -> bool {
    match (std::env::var("CARBON_HC_Q8"), dev) {
        (Ok(v), _) => v != "0",
        (_, Device::Cuda(d)) => k::has_tensor_cores(d),
        _ => false,
    }
}

const HC_RS: usize = 33; // row groups of hc_read_down_q8 (8 rows: one per warp)
const HC_QSL: usize = 1024; // its columns per block

fn hc_read_q8(x: Tensor, prev: Option<(Tensor, Tensor, Tensor)>, w: &HcWeights, t: usize, c: usize, sfx: &str) -> Result<HcOut> {
    let (dev, dtype) = (x.device().clone(), x.dtype());
    let h = c / HC;
    let part = empty((t, c / HC_QSL, HC_PART), DType::F32, &dev)?;
    let mixed = empty((t, h), dtype, &dev)?;
    let inject = w.inject.map(|_| empty((t, HC), dtype, &dev)).transpose()?;
    let prep = empty((t, k::kq_prep_stride(h)), DType::F32, &dev)?;
    let (y, yi, xo) = match &prev {
        Some((y, yi, xo)) => (Some(y), Some(yi), Some(xo)),
        None => (None, None, None),
    };
    // past 8 tokens: blockIdx.z picks a group of 8 (the kernels' register tiles)
    let groups = t.div_ceil(k::MAX_GEMV_ROWS);
    launch_z(
        &dev,
        "carbon_hc",
        k::hc_ptx()?,
        &format!("hc_read_down_q8_{sfx}"),
        (c / HC_QSL, HC_RS, groups),
        256,
        t.min(k::MAX_GEMV_ROWS) * HC_QSL * 4,
        &[p(&x)?, opt(y)?, opt(yi)?, opt(xo)?, p(w.norm)?, p(w.down)?, opt(w.inject)?, p(&part)?, i(c), i(t)],
    )?;
    let x = prev.map_or(x, |(_, _, xo)| xo);
    launch_z(
        &dev,
        "carbon_hc",
        k::hc_ptx()?,
        &format!("hc_read_up_q8_{sfx}"),
        (h / 32, 1, groups),
        512,
        0,
        &[p(&x)?, p(w.norm)?, p(&part)?, p(w.up)?, p(&mixed)?, opt(inject.as_ref())?, p(&prep)?, i(c), i(t), A::F(w.eps)],
    )?;
    PREPARED.with(|m| *m.borrow_mut() = Some((mixed.clone(), prep)));
    Ok(HcOut { x, mixed, inject })
}

// ---- the MoE block (moe_step.cu) ----

pub(crate) fn moe_step_ptx() -> Result<&'static str> {
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    PTX.get_or_init(|| {
        let opts = CompileOptions { arch: Some(super::pdl::arch(70)), ..Default::default() };
        let src = super::pdl::source(&format!("{}\n{}", include_str!("quant.cu"), include_str!("moe_step.cu")));
        compile_ptx_with_opts(src, opts).map(|p| p.to_src()).map_err(|e| format!("{e:?}"))
    })
    .as_ref()
    .map(|s| s.as_str())
    .map_err(|e| candle_core::Error::Msg(format!("NVRTC failed to compile carbon moe step: {e}")))
}

/// The shared expert as the MoE step takes it: gate, up and down (gate and up of one kind) and
/// the gate projection `[1, H]` in the activation type.
pub struct SharedExpert<'a> {
    pub proj: [&'a KQuant; 3],
    pub gate: &'a Tensor,
}

/// Where a [`MoeStep`]'s kernels leave their results between the launches.
pub struct MoeStep<'a> {
    table: &'a MoeTable,
    shared: Option<SharedExpert<'a>>,
    prep: Tensor,
    /// ids `[T * K]`, routing weights `[T * K]`, shared gates `[T]`
    pub route: Tensor,
    t: usize,
    top_k: usize,
    dtype: DType,
    /// the router's arguments when moe_fused routes the step itself ([`Self::route_deferred`])
    router: Option<RouterArgs>,
}

struct RouterArgs {
    x: Tensor,
    gate: u64,
    shgate: u64,
    logits: Tensor,
    count: Tensor,
    experts: usize,
    norm: bool,
}

/// Whether [`MoeStep::compute`] takes the one-launch path (moe_fused).
fn moe_fused_fits(dev: &Device, t: usize, kk: usize, h: usize, n: usize) -> bool {
    // more than 8 rows: two token groups of at most 8 (moe_step.cu), each with at most 64 pairs
    let group = if t > 8 { t.div_ceil(2) } else { t };
    t >= 2 && t <= 16 && group * kk <= 64 && h % 64 == 0 && n % 32 == 0 && h / 64 <= MOE_FUSED_RANGES && moe_fused_enabled(dev)
}

/// Whether [`MoeStep`] takes `t` rows with `top_k` experts in one fused launch (wider steps run
/// in pieces).
pub fn moe_fused_rows(dev: &Device, t: usize, top_k: usize) -> bool {
    let group = if t > 8 { t.div_ceil(2) } else { t };
    t <= 16 && group * top_k <= 64 && moe_fused_enabled(dev)
}

/// `CARBON_MOE_ROUTE_FUSED` (default on): moe_fused runs the router's blocks as its first tickets.
fn moe_route_fused_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CARBON_MOE_ROUTE_FUSED").map_or(true, |v| v != "0"))
}

/// Whether [`MoeStep`] computes this block: K-quant experts whose sides are whole super-blocks.
pub fn moe_step_supported(table: &MoeTable, shared: Option<&SharedExpert>, gate: &Tensor, dtype: DType, top_k: usize) -> bool {
    let (h, n) = (table.hidden, table.inter);
    table.kquant_kinds().is_some()
        && h % 256 == 0
        && n % 256 == 0
        && (1..=16).contains(&top_k)
        && table.num_experts <= 1024
        && gate.dtype() == dtype
        && gate.dims() == [table.num_experts, h]
        && shared.is_none_or(|s| {
            let [g, u, d] = s.proj;
            (g.rows, g.cols, u.rows, u.cols, d.rows, d.cols) == (n, h, n, h, h, n) && g.kind == u.kind && s.gate.dtype() == dtype && s.gate.elem_count() == h
        })
        && !k::kquant_exact()
        && moe_step_enabled(gate.device())
}

/// `CARBON_MOE_GROUPED`: [`MoeStep::compute`] on the kernels grouped by expert (on by default on GPUs
/// with tensor cores): many more loads in flight, and an expert's weights read once per step.
fn moe_grouped_enabled(dev: &Device) -> bool {
    match (std::env::var("CARBON_MOE_GROUPED"), dev) {
        (Ok(v), _) => v != "0",
        (_, Device::Cuda(d)) => k::has_tensor_cores(d),
        _ => false,
    }
}

/// Column ranges (`H / 64`) the fused MoE step's counters cover.
const MOE_FUSED_RANGES: usize = 256;

/// `CARBON_MOE_FUSED`: multi-token MoE steps in one launch ([`MoeStep::compute`]); on by default
/// on GPUs of compute capability 8.0 and later. The ROCm builds report 7.5: on AMD GPUs the
/// launch's blocks do not give a token the same sums alone and in a longer step.
fn moe_fused_enabled(dev: &Device) -> bool {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    static TC: OnceLock<bool> = OnceLock::new();
    match (ENV.get_or_init(|| std::env::var("CARBON_MOE_FUSED").ok().map(|v| v != "0")), dev) {
        (Some(on), _) => *on,
        (None, Device::Cuda(d)) => *TC.get_or_init(|| k::has_tensor_cores(d)),
        _ => false,
    }
}

/// The fused MoE step's ticket and completion counters on `dev`: zero between launches (each
/// launch's last block clears them), so launches on one device must not overlap.
fn moe_fused_counters(dev: &Device) -> Result<Tensor> {
    static CNT: OnceLock<parking_lot::Mutex<Vec<(candle_core::DeviceLocation, Tensor)>>> = OnceLock::new();
    let mut v = CNT.get_or_init(Default::default).lock();
    let loc = dev.location();
    if let Some((_, t)) = v.iter().find(|(l, _)| *l == loc) {
        return Ok(t.clone());
    }
    // moe_step.cu: MF_DOWN0 (2 + 2 * 65 + 1) counters before the column ranges
    let t = Tensor::zeros(133 + MOE_FUSED_RANGES, DType::U32, dev)?;
    v.push((loc, t.clone()));
    Ok(t)
}

/// `CARBON_MOE_STEP`: a step's MoE block in three launches with 8-bit activations, and the same
/// arithmetic in prefill.
pub fn moe_step_enabled(dev: &Device) -> bool {
    on_cuda("CARBON_MOE_STEP", dev)
}

impl<'a> MoeStep<'a> {
    /// Route `x [T, H]`: the caller then makes the routed experts resident and calls [`Self::compute`].
    pub fn route(table: &'a MoeTable, shared: Option<SharedExpert<'a>>, gate: &Tensor, x: &Tensor, top_k: usize, norm: bool) -> Result<Self> {
        Self::route_deferred(table, shared, gate, x, top_k, norm, false)
    }

    /// [`Self::route`]; with `defer`, when [`Self::compute`] will be one launch, the routing runs in
    /// that launch instead (so `route` is filled only after `compute`).
    pub fn route_deferred(
        table: &'a MoeTable,
        shared: Option<SharedExpert<'a>>,
        gate: &Tensor,
        x: &Tensor,
        top_k: usize,
        norm: bool,
        defer: bool,
    ) -> Result<Self> {
        let (t, h) = x.dims2()?;
        let (dev, dtype, e) = (x.device(), x.dtype(), table.num_experts);
        let x = x.contiguous()?;
        let prep = k::kquant_prep(&x)?;
        let route = empty(2 * t * top_k + t, DType::U32, dev)?;
        let logits = empty(t * (e + 1), DType::F32, dev)?;
        let count = table.route_counters(dev, t)?;
        let at = raw_ptr(&route)?;
        if defer && moe_route_fused_enabled() && moe_fused_fits(dev, t, top_k, h, table.inter) && h * 4 <= t.min(8) * k::kq_prep_stride(h) * 4 {
            let router = RouterArgs {
                x,
                gate: raw_ptr(gate)?,
                shgate: shared.as_ref().map_or(Ok(0), |s| raw_ptr(s.gate))?,
                logits,
                count,
                experts: e,
                norm,
            };
            return Ok(Self { table, shared, prep, route, t, top_k, dtype, router: Some(router) });
        }
        launch(
            dev,
            "carbon_moe_step",
            moe_step_ptx()?,
            &format!("moe_router_{}", k::suffix(dtype)?),
            ((e + 1).div_ceil(8), t),
            h * 4,
            &[
                p(&x)?,
                p(gate)?,
                opt(shared.as_ref().map(|s| s.gate))?,
                p(&logits)?,
                p(&count)?,
                A::P(at),
                A::P(at + 4 * (t * top_k) as u64),
                A::P(at + 8 * (t * top_k) as u64),
                i(e),
                i(top_k),
                i(h),
                i(usize::from(norm)),
            ],
        )?;
        Ok(Self { table, shared, prep, route, t, top_k, dtype, router: None })
    }

    /// The routed experts' weighted sum plus the gated shared expert, `[T, H]`.
    pub fn compute(&self) -> Result<Tensor> {
        if self.router.is_some() && !moe_fused_fits(self.route.device(), self.t, self.top_k, self.table.hidden, self.table.inter) {
            candle_core::bail!("moe step: deferred routing without the fused launch");
        }
        let (tb, t, kk) = (self.table, self.t, self.top_k);
        let (h, n) = (tb.hidden, tb.inter);
        let dev = self.route.device();
        let [kind_gu, kind_dn] = tb.kquant_kinds().expect("checked by moe_step_supported");
        let kt = kk + usize::from(self.shared.is_some());
        let w = |j: usize| opt(self.shared.as_ref().map(|s| &s.proj[j].data));
        let skind = |j: usize| A::I(self.shared.as_ref().map_or(0, |s| s.proj[j].kind as i32));
        let stride = k::kq_prep_stride(n);
        let act = empty(t * kt * stride, DType::F32, dev)?;
        let y = empty((t, h), self.dtype, dev)?;
        let ids = raw_ptr(&self.route)?;
        if moe_fused_fits(dev, t, kk, h, n) {
            // one launch: gate/up, down and the sum (moe_fused); same arithmetic as the three below
            let cnt = moe_fused_counters(dev)?;
            let part = empty((t * kk + t) * h, DType::F32, dev)?;
            // blocks loop over the live tickets: about as many as the GPU holds at once (3 a multiprocessor)
            let Device::Cuda(cd) = dev else { candle_core::bail!("moe_fused: cuda only") };
            let sms = cd
                .cuda_stream()
                .context()
                .attribute(candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .unwrap_or(64) as usize;
            let blocks = ((n / 32 + h / 64) * (t * kk + 1)).min(3 * sms);
            let ra = self.router.as_ref();
            let r = |f: &dyn Fn(&RouterArgs) -> Result<u64>| -> Result<A> { Ok(A::P(ra.map_or(Ok(0), f)?)) };
            let sh = |j: usize| A::I(self.shared.as_ref().map_or(0, |s| s.proj[j].kind as i32));
            launch_n(
                dev,
                "carbon_moe_step",
                moe_step_ptx()?,
                &format!("moe_fused{}_{}", if t > 8 { "2" } else { "" }, k::suffix(self.dtype)?),
                (blocks, 1),
                256,
                // gate/up stages the tokens' inputs, down their activations
                t.min(8) * k::kq_prep_stride(h).max(stride) * 4,
                &[
                    p(&tb.tab)?,
                    p(&self.prep)?,
                    A::P(ids),
                    w(0)?,
                    w(1)?,
                    w(2)?,
                    p(&act)?,
                    p(&part)?,
                    p(&y)?,
                    p(&cnt)?,
                    i(t),
                    i(kk),
                    i(kt),
                    i(n),
                    i(h),
                    A::I(kind_gu),
                    A::I(kind_dn),
                    sh(0),
                    sh(2),
                    r(&|a| raw_ptr(&a.x))?,
                    r(&|a| Ok(a.gate))?,
                    r(&|a| Ok(a.shgate))?,
                    r(&|a| raw_ptr(&a.logits))?,
                    r(&|a| raw_ptr(&a.count))?,
                    i(ra.map_or(0, |a| a.experts)),
                    i(ra.map_or(0, |a| usize::from(a.norm))),
                ],
            )?;
            return Ok(y);
        }
        if t <= 8 && t * kk <= 32 && h % 64 == 0 && moe_grouped_enabled(dev) {
            launch_n(
                dev,
                "carbon_moe_step",
                moe_step_ptx()?,
                "moe_gate_up_kqg",
                (n / 32, t * kk + 1),
                512,
                t * k::kq_prep_stride(h) * 4,
                &[p(&tb.tab)?, p(&self.prep)?, A::P(ids), w(0)?, w(1)?, p(&act)?, i(t), i(kk), i(kt), i(n), i(h), A::I(kind_gu), skind(0)],
            )?;
            let part = empty((t * kk + t) * h, DType::F32, dev)?;
            launch(
                dev,
                "carbon_moe_step",
                moe_step_ptx()?,
                "moe_down_kqe",
                (h / 64, t * kk + 1),
                t * stride * 4,
                &[p(&tb.tab)?, p(&act)?, A::P(ids), w(2)?, p(&part)?, i(t), i(kk), i(kt), i(n), i(h), A::I(kind_dn), skind(2)],
            )?;
            launch(
                dev,
                "carbon_moe_step",
                moe_step_ptx()?,
                &format!("moe_combine_kqg_{}", k::suffix(self.dtype)?),
                ((t * h).div_ceil(256), 1),
                0,
                &[
                    p(&part)?,
                    A::P(ids + 4 * (t * kk) as u64),
                    A::P(ids + 8 * (t * kk) as u64),
                    p(&y)?,
                    i(t),
                    i(kk),
                    i(h),
                    i(usize::from(self.shared.is_some())),
                ],
            )?;
            return Ok(y);
        }
        launch(
            dev,
            "carbon_moe_step",
            moe_step_ptx()?,
            "moe_gate_up_kqi",
            (n / 32, t * kt),
            k::kq_prep_stride(h) * 4,
            &[p(&tb.tab)?, p(&self.prep)?, A::P(ids), w(0)?, w(1)?, p(&act)?, i(kk), i(kt), i(n), i(h), A::I(kind_gu), skind(0)],
        )?;
        launch(
            dev,
            "carbon_moe_step",
            moe_step_ptx()?,
            &format!("moe_down_kqi_{}", k::suffix(self.dtype)?),
            (h / 16, t),
            kt * stride * 4,
            &[
                p(&tb.tab)?,
                p(&act)?,
                A::P(ids),
                A::P(ids + 4 * (t * kk) as u64),
                A::P(ids + 8 * (t * kk) as u64),
                w(2)?,
                p(&y)?,
                i(kk),
                i(kt),
                i(n),
                i(h),
                A::I(kind_dn),
                skind(2),
            ],
        )?;
        Ok(y)
    }
}

/// After a prefill chunk: the slots of one layer's experts, each with whether to keep it (`moe_slot_retain`).
pub fn moe_slot_retain(slots: &[(u32, bool)], usage: &Tensor, step: &Tensor) -> Result<()> {
    if slots.is_empty() {
        return Ok(());
    }
    let list: Vec<u32> = slots.iter().map(|&(s, keep)| s | u32::from(keep) << 31).collect();
    let n = list.len();
    let list = Tensor::from_vec(list, n, usage.device())?;
    launch(usage.device(), "carbon_moe", k::moe_ptx()?, "moe_slot_retain", (n.div_ceil(256), 1), 0, &[p(&list)?, i(n), p(usage)?, p(step)?])
}

/// `CARBON_PLE_CONV` (default on): PLE's conv over a multi-token decode step in one launch.
fn ple_conv_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CARBON_PLE_CONV").map_or(true, |v| v != "0"))
}

/// PLE's dilated depthwise conv for a decode step whose sequences' rows are chained (`slots`,
/// `links`: [`super::super::model::attention::DeviceBatch::chain`]): `x [T, C]` -> `[T, C]`, the
/// conv state `[slots, S, C]` advanced row by row. `None` where the kernel does not apply.
pub fn ple_conv_chain(x: &Tensor, slots: &Tensor, links: &Tensor, taps: &Tensor, state: &Tensor, dil: usize) -> Result<Option<Tensor>> {
    let (t, c) = x.dims2()?;
    let (_, sl, sc) = state.dims3()?;
    let (kk, tc) = taps.dims2()?;
    if !ple_conv_enabled()
        || !x.device().is_cuda()
        || sc != c
        || tc != c
        || kk == 0
        || sl != (kk - 1) * dil
        || sl > 16
        || x.dtype() != state.dtype()
        || taps.dtype() != x.dtype()
        || slots.dims1()? != t
        || links.dims1()? != t
        || slots.dtype() != DType::U32
        || links.dtype() != DType::U32
        || !state.is_contiguous()
        || !taps.is_contiguous()
    {
        return Ok(None);
    }
    let x = x.contiguous()?;
    let y = empty((t, c), x.dtype(), x.device())?;
    let total = t * c;
    launch(
        x.device(),
        "carbon_gdn",
        k::gdn_ptx()?,
        &format!("ple_conv_{}", k::suffix(x.dtype())?),
        (total.div_ceil(256).min(4096), 1),
        0,
        &[p(&x)?, p(state)?, p(slots)?, p(links)?, p(taps)?, p(&y)?, i(t), i(c), i(sl), i(kk), i(dil)],
    )?;
    Ok(Some(y))
}
