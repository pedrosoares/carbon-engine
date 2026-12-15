//! Programmatic dependent launch (PDL) for carbon's per-layer decode kernels.
//!
//! A decode step is a chain of about a thousand small kernels. Normally each one starts only
//! after the previous one has finished and drained, so every launch pays its ramp-up (blocks
//! scheduled, first loads in flight) in series. With PDL (compute capability 9.0+), a kernel
//! launched with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` may start while its
//! predecessor is still running; it must then execute `griddepcontrol.wait` before it reads
//! anything the predecessor wrote or writes anything at all (`PDL_ENTRY` in quant.cu).
//!
//! Only kernels whose source has that wait may get the attribute. carbon launches through
//! cudarc, which calls the driver's `cuLaunchKernel`; carbon links the driver directly
//! (cudarc's `dynamic-linking`), so the definition below takes its place for the whole process.
//! It launches the kernels on [`ALLOWED`] with the attribute (`cuLaunchKernelEx`) and passes
//! every other launch on unchanged. Captured CUDA graphs keep the programmatic edges.
//!
//! On when every CUDA device has compute capability 9.0+ (`CARBON_PDL=0` turns it off). The L2
//! prefetch of a kernel's weights before its wait (`pdl_prefetch`) is off unless
//! `CARBON_PDL_PREFETCH=1`: on an RTX 5090 it cost more than the early start saved.

use candle_core::cuda_backend::cudarc::driver::sys;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Kernels compiled with `PDL_ENTRY` at the top (any dtype suffix).
const ALLOWED: &[&str] = &[
    "hc_read_down_q8",
    "hc_read_up_q8",
    "moe_router",
    "moe_gate_up_kqg",
    "moe_down_kqe",
    "moe_combine_kqg",
    "kq_gemm_tc_multi",
    "kq_gemm_tc_multi_cv",
    "kq_gemm_tc",
    "kq_gemm_tc16",
    "kq_gemm_tc_multi16",
    "kq_gemv_i8",
    "kq_gemv_i8_multi",
    "kq_gemv_i8_q8s",
    "kq_prep",
    "gdn_conv",
    "gdn_step_cs",
    "gdn_step_cl",
];

/// Whether PDL is used: every device is sm_90+ and `CARBON_PDL` is not 0.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // on by default (CARBON_PDL=0 turns it off): RTX 5090, Qwen4 MTP decode +1.4% once the
        // L2 prefetch is off (CARBON_PDL_PREFETCH)
        if std::env::var("CARBON_PDL").is_ok_and(|v| v == "0") {
            return false;
        }
        // the ROCm shim (rocm/shim) has neither
        if driver_fn(c"cuLaunchKernelEx").is_none() || driver_fn(c"cuFuncGetName").is_none() {
            return false;
        }
        // SAFETY: plain driver queries; failures leave PDL off
        unsafe {
            if sys::cuInit(0) != sys::CUresult::CUDA_SUCCESS {
                return false;
            }
            let mut n = 0;
            if sys::cuDeviceGetCount(&mut n) != sys::CUresult::CUDA_SUCCESS || n == 0 {
                return false;
            }
            (0..n).all(|i| {
                let mut dev = 0;
                let mut major = 0;
                sys::cuDeviceGet(&mut dev, i) == sys::CUresult::CUDA_SUCCESS
                    && sys::cuDeviceGetAttribute(
                        &mut major,
                        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        dev,
                    ) == sys::CUresult::CUDA_SUCCESS
                    && major >= 9
            })
        }
    })
}

/// NVRTC target for a module with PDL kernels: at least compute_90 when PDL is on.
pub fn arch(min: u32) -> &'static str {
    super::cuda::nvrtc_arch(if enabled() { min.max(90) } else { min })
}

/// `src` with PDL compiled in when it is on.
pub fn source(src: &str) -> String {
    if enabled() {
        // CARBON_PDL_PREFETCH=1: the kernels also start their weights into L2 before the wait
        // (pdl_prefetch); off by default: on an RTX 5090 that cost 2.5% of decode speed
        let pf = if std::env::var("CARBON_PDL_PREFETCH").is_ok_and(|v| v == "1") { "" } else { "#define CARBON_PDL_NOPF 1\n" };
        format!("#define CARBON_PDL 1\n{pf}{src}")
    } else {
        src.to_string()
    }
}

/// The driver's function `name` (the next definition after this executable's), if it has one.
fn driver_fn(name: &std::ffi::CStr) -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a NUL-terminated name
        let p = unsafe { libc::dlsym(libc::RTLD_NEXT, name.as_ptr()) };
        (!p.is_null()).then_some(p as usize)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = name;
        None
    }
}

type FuncGetNameFn = unsafe extern "C" fn(*mut *const std::ffi::c_char, sys::CUfunction) -> sys::CUresult;
type LaunchExFn = unsafe extern "C" fn(
    *const sys::CUlaunchConfig,
    sys::CUfunction,
    *mut *mut std::ffi::c_void,
    *mut *mut std::ffi::c_void,
) -> sys::CUresult;

/// `CARBON_PDL_ONLY=a,b,...`: only these of [`ALLOWED`] get the attribute (for measurements).
fn only() -> &'static Option<Vec<String>> {
    static ONLY: OnceLock<Option<Vec<String>>> = OnceLock::new();
    ONLY.get_or_init(|| {
        std::env::var("CARBON_PDL_ONLY").ok().map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
    })
}

fn allowed(name: &str) -> bool {
    ALLOWED.iter().filter(|b| only().as_ref().is_none_or(|o| o.iter().any(|x| x == *b))).any(|base| {
        name.strip_prefix(base)
            .is_some_and(|rest| rest.is_empty() || matches!(rest, "_f32" | "_bf16" | "_f16"))
    })
}

thread_local! {
    /// Per function handle: launched with PDL.
    static KNOWN: RefCell<HashMap<usize, bool>> = RefCell::new(HashMap::new());
}

fn uses_pdl(f: sys::CUfunction) -> bool {
    if !enabled() {
        return false;
    }
    KNOWN.with(|k| {
        *k.borrow_mut().entry(f as usize).or_insert_with(|| {
            let mut name: *const std::ffi::c_char = std::ptr::null();
            let Some(get) = driver_fn(c"cuFuncGetName") else { return false };
            // SAFETY: the driver's cuFuncGetName on a live function handle (it is being
            // launched); the name is static
            unsafe {
                std::mem::transmute::<usize, FuncGetNameFn>(get)(&mut name, f) == sys::CUresult::CUDA_SUCCESS
                    && !name.is_null()
                    && std::ffi::CStr::from_ptr(name).to_str().is_ok_and(allowed)
            }
        })
    })
}

#[cfg(target_os = "linux")]
type LaunchFn = unsafe extern "C" fn(
    sys::CUfunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    sys::CUstream,
    *mut *mut std::ffi::c_void,
    *mut *mut std::ffi::c_void,
) -> sys::CUresult;

#[cfg(target_os = "linux")]
fn real_launch() -> LaunchFn {
    static F: OnceLock<usize> = OnceLock::new();
    let p = *F.get_or_init(|| driver_fn(c"cuLaunchKernel").expect("the CUDA driver has no cuLaunchKernel"));
    // SAFETY: the driver's cuLaunchKernel
    unsafe { std::mem::transmute::<usize, LaunchFn>(p) }
}

#[cfg(target_os = "linux")]
fn launch_ex() -> LaunchExFn {
    static F: OnceLock<usize> = OnceLock::new();
    // present: `enabled` checked it
    let p = *F.get_or_init(|| driver_fn(c"cuLaunchKernelEx").expect("the CUDA driver has no cuLaunchKernelEx"));
    // SAFETY: the driver's cuLaunchKernelEx
    unsafe { std::mem::transmute::<usize, LaunchExFn>(p) }
}

/// The driver's `cuLaunchKernel`, with PDL for the kernels on [`ALLOWED`].
///
/// # Safety
/// The driver's contract for `cuLaunchKernel`.
#[cfg(target_os = "linux")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cuLaunchKernel(
    f: sys::CUfunction,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    smem: u32,
    stream: sys::CUstream,
    params: *mut *mut std::ffi::c_void,
    extra: *mut *mut std::ffi::c_void,
) -> sys::CUresult {
    if uses_pdl(f) {
        let mut attr: sys::CUlaunchAttribute = std::mem::zeroed();
        attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
        let cfg = sys::CUlaunchConfig {
            gridDimX: gx,
            gridDimY: gy,
            gridDimZ: gz,
            blockDimX: bx,
            blockDimY: by,
            blockDimZ: bz,
            sharedMemBytes: smem,
            hStream: stream,
            attrs: &mut attr,
            numAttrs: 1,
        };
        return launch_ex()(&cfg, f, params, extra);
    }
    real_launch()(f, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
}

#[cfg(test)]
mod tests {
    #[test]
    fn allow_list() {
        assert!(super::allowed("kq_gemv_i8_bf16"));
        assert!(super::allowed("kq_gemv_i8_multi_f16"));
        assert!(super::allowed("moe_gate_up_kqg"));
        assert!(!super::allowed("kq_gemv_bf16"));
        assert!(!super::allowed("kq_gemm_tc_multi_x"));
        assert!(!super::allowed("moe_router_x_bf16"));
    }
}
