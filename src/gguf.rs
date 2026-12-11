// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! GGUF checkpoints (llama.cpp's format): the file's metadata becomes an HF-style config and
//! tokenizer, its tensors are served under the HF names the model loaders ask for.
//!
//! Supported: architectures `qwen35` (dense Qwen3.5 / 3.6 / 3.8) and `lfm2` (LFM2 / LFM2.5),
//! tensors stored F32 / F16 / BF16 / Q8_0 / Q4_K / Q5_K / Q6_K / IQ3_XXS / IQ3_S / IQ4_XS. K-quant projections stay packed
//! (`WeightSource::load_kquant`) and are decoded per GEMM by the kernels; `load_raw` decodes any
//! tensor to f32 on the CPU (Q8_0 projections are served that way, as dense weights).
//!
//! The `qwen35` converter (`conversion/qwen.py` in llama.cpp) rewrites a few tensors; `load_raw`
//! undoes what it can so the loaders see HF values (`lfm2` tensors are stored as in HF):
//!
//! - RMSNorm weights are stored as `1 + w` (all but the Gated DeltaNet norm): 1 is subtracted.
//! - `A_log` is stored as `-exp(A_log)`: the log of its negation is returned.
//! - `conv1d.weight` is stored `[C, K]` instead of `[C, 1, K]` (the loader reshapes either).
//! - Gated DeltaNet value heads are stored tiled (`k0 k1 .. k0 k1 ..`) instead of grouped by key
//!   head. That permutes columns of a quantized projection, so it is not undone: the config
//!   says `linear_v_tiled` and the layer maps value head `h` to key head `h % num_k_heads`.

use crate::weights::WeightSource;
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{Device, Tensor};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Weights per K-quant super-block.
pub const QK_K: usize = 256;
/// Bytes of a Q4_K super-block: f16 `d`, f16 `dmin`, 12 bytes of 6-bit scales / mins, 128 bytes
/// of 4-bit codes.
pub const Q4K_BLOCK: usize = 144;
/// Bytes of a Q6_K super-block in the file: 128 low-nibble bytes, 64 bytes of high bit pairs,
/// 16 i8 scales, f16 `d`.
const Q6K_FILE_BLOCK: usize = 210;
/// Weights per Q8_0 block.
const QK8_0: usize = 32;
/// Bytes of a Q8_0 block: f16 `d`, 32 i8 codes.
const Q8_0_BLOCK: usize = 34;
/// Bytes of a Q6_K super-block in memory: the file's block padded to a multiple of 16, so the
/// kernels read aligned words.
pub const Q6K_BLOCK: usize = 224;
/// Bytes of a Q5_K super-block: f16 `d`, f16 `dmin`, 12 bytes of 6-bit scales / mins (as Q4_K),
/// 32 bytes holding each weight's fifth bit, 128 bytes of low nibbles.
pub const Q5K_BLOCK: usize = 176;
/// Bytes of a repacked Q8_0 super-block (kind Q8): 8 f16 scales, then 256 i8 codes.
pub const Q8B_BLOCK: usize = 272;
/// Weights per IQ4_NL block.
const QK4_NL: usize = 32;
/// Bytes of an IQ4_NL block: f16 `d`, 16 bytes of 4-bit indices.
const IQ4_NL_BLOCK: usize = 18;
/// Bytes of an IQ4_XS super-block: f16 `d`, 16 high scale-bit pairs (u16), 4 bytes of low scale
/// nibbles, 128 bytes of 4-bit indices into IQ4_NL's code book.
pub const IQ4XS_BLOCK: usize = 136;
/// Bytes of an IQ3_XXS super-block in the file: f16 `d`, 64 code book indices (4 weights each),
/// 8 u32 (per 32 weights: 4 x 7 sign bits, 4 scale bits).
const IQ3XXS_FILE_BLOCK: usize = 98;
/// In memory 2 bytes of padding follow `d`, so the kernels read aligned words.
pub const IQ3XXS_BLOCK: usize = 100;
/// Bytes of an IQ3_S super-block in the file: f16 `d`, 64 low index bytes, 8 bytes of ninth index
/// bits, 32 bytes of signs, 4 bytes of scale nibbles.
const IQ3S_FILE_BLOCK: usize = 110;
/// As [`IQ3XXS_BLOCK`], 2 bytes of padding after `d`.
pub const IQ3S_BLOCK: usize = 112;
/// IQ4_NL's code book (llama.cpp `kvalues_iq4nl`).
const IQ4_NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// The magnitudes IQ3_XXS's and IQ3_S's grids choose from.
const IQ3XXS_VALUES: [u8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];
const IQ3S_VALUES: [u8; 8] = [1, 3, 5, 7, 9, 11, 13, 15];
/// llama.cpp's `iq3xxs_grid` and `iq3xs_grid`: four magnitudes per entry, a nibble each (the
/// kernels' copies in quant.cu hold the magnitudes themselves).
#[rustfmt::skip]
const IQ3XXS_GRID: [u16; 256] = [
    0x0000, 0x0002, 0x0004, 0x0011, 0x0013, 0x0017, 0x0020, 0x0022, 0x0031, 0x0042, 0x0073, 0x0075, 0x0101, 0x0103,
    0x0110, 0x0112, 0x0121, 0x0125, 0x0130, 0x0132, 0x0141, 0x0154, 0x0170, 0x0200, 0x0202, 0x0204, 0x0211, 0x0220,
    0x0222, 0x0231, 0x0233, 0x0237, 0x0251, 0x0257, 0x0275, 0x0301, 0x0307, 0x0310, 0x0312, 0x0325, 0x0370, 0x0413,
    0x0437, 0x0444, 0x0457, 0x0473, 0x0475, 0x0501, 0x0507, 0x0532, 0x0552, 0x0635, 0x0664, 0x0710, 0x0714, 0x0716,
    0x0743, 0x0761, 0x1001, 0x1003, 0x1010, 0x1012, 0x1021, 0x1023, 0x1030, 0x1032, 0x1034, 0x1047, 0x1050, 0x1100,
    0x1102, 0x1111, 0x1120, 0x1122, 0x1201, 0x1203, 0x1210, 0x1212, 0x1221, 0x1230, 0x1272, 0x1300, 0x1302, 0x1320,
    0x1331, 0x1346, 0x1366, 0x1401, 0x1405, 0x1450, 0x1520, 0x1524, 0x1546, 0x1571, 0x1605, 0x1722, 0x1740, 0x2000,
    0x2002, 0x2011, 0x2013, 0x2020, 0x2022, 0x2026, 0x2031, 0x2042, 0x2101, 0x2103, 0x2105, 0x2110, 0x2112, 0x2121,
    0x2130, 0x2163, 0x2167, 0x2170, 0x2200, 0x2202, 0x2211, 0x2217, 0x2220, 0x2222, 0x2237, 0x2240, 0x2255, 0x2301,
    0x2310, 0x2314, 0x2370, 0x2374, 0x2435, 0x2453, 0x2503, 0x2527, 0x2541, 0x2574, 0x2701, 0x2703, 0x2716, 0x2745,
    0x3001, 0x3010, 0x3012, 0x3021, 0x3023, 0x3050, 0x3065, 0x3072, 0x3100, 0x3102, 0x3120, 0x3131, 0x3144, 0x3146,
    0x3201, 0x3203, 0x3210, 0x3225, 0x3252, 0x3272, 0x3311, 0x3333, 0x3430, 0x3447, 0x3472, 0x3500, 0x3506, 0x3522,
    0x3555, 0x3614, 0x3636, 0x3663, 0x3733, 0x3760, 0x4004, 0x4017, 0x4035, 0x4037, 0x4053, 0x4057, 0x4174, 0x4220,
    0x4237, 0x4240, 0x4260, 0x4266, 0x4307, 0x4345, 0x4404, 0x4451, 0x4464, 0x4525, 0x4543, 0x4570, 0x4705, 0x4710,
    0x4712, 0x4730, 0x5012, 0x5041, 0x5070, 0x5100, 0x5106, 0x5126, 0x5155, 0x5214, 0x5232, 0x5272, 0x5302, 0x5353,
    0x5410, 0x5423, 0x5427, 0x5472, 0x5502, 0x5531, 0x5650, 0x5724, 0x5742, 0x6024, 0x6044, 0x6046, 0x6064, 0x6121,
    0x6161, 0x6217, 0x6264, 0x6330, 0x6336, 0x6444, 0x6505, 0x6552, 0x6633, 0x6703, 0x6721, 0x7003, 0x7005, 0x7007,
    0x7010, 0x7032, 0x7052, 0x7126, 0x7140, 0x7212, 0x7245, 0x7252, 0x7300, 0x7315, 0x7333, 0x7360, 0x7421, 0x7441,
    0x7500, 0x7502, 0x7524, 0x7630,
];
#[rustfmt::skip]
const IQ3S_GRID: [u16; 512] = [
    0x0000, 0x0001, 0x0002, 0x0005, 0x0007, 0x0010, 0x0011, 0x0012, 0x0014, 0x0016, 0x0020, 0x0021, 0x0025, 0x0033,
    0x0040, 0x0042, 0x0045, 0x0047, 0x0051, 0x0053, 0x0060, 0x0062, 0x0071, 0x0074, 0x0077, 0x0100, 0x0101, 0x0102,
    0x0104, 0x0110, 0x0111, 0x0115, 0x0120, 0x0123, 0x0127, 0x0131, 0x0135, 0x0144, 0x0161, 0x0165, 0x0172, 0x0200,
    0x0201, 0x0205, 0x0207, 0x0210, 0x0213, 0x0216, 0x0221, 0x0225, 0x0230, 0x0234, 0x0242, 0x0245, 0x0247, 0x0251,
    0x0253, 0x0270, 0x0273, 0x0303, 0x0311, 0x0315, 0x0320, 0x0322, 0x0331, 0x0333, 0x0336, 0x0344, 0x0350, 0x0352,
    0x0367, 0x0371, 0x0375, 0x0400, 0x0413, 0x0417, 0x0421, 0x0424, 0x0432, 0x0440, 0x0443, 0x0451, 0x0470, 0x0502,
    0x0504, 0x0520, 0x0522, 0x0526, 0x0533, 0x0541, 0x0545, 0x0547, 0x0566, 0x0573, 0x0606, 0x0611, 0x0613, 0x0631,
    0x0652, 0x0671, 0x0700, 0x0702, 0x0704, 0x0720, 0x0722, 0x0726, 0x0733, 0x0750, 0x0754, 0x1000, 0x1001, 0x1002,
    0x1004, 0x1010, 0x1011, 0x1013, 0x1015, 0x1017, 0x1020, 0x1022, 0x1031, 0x1034, 0x1036, 0x1054, 0x1056, 0x1061,
    0x1072, 0x1100, 0x1101, 0x1103, 0x1106, 0x1110, 0x1114, 0x1121, 0x1130, 0x1133, 0x1141, 0x1150, 0x1152, 0x1170,
    0x1176, 0x1200, 0x1212, 0x1215, 0x1217, 0x1220, 0x1224, 0x1232, 0x1240, 0x1243, 0x1255, 0x1260, 0x1272, 0x1301,
    0x1304, 0x1307, 0x1310, 0x1313, 0x1321, 0x1327, 0x1330, 0x1334, 0x1341, 0x1362, 0x1370, 0x1403, 0x1405, 0x1412,
    0x1414, 0x1431, 0x1433, 0x1442, 0x1446, 0x1450, 0x1454, 0x1501, 0x1510, 0x1513, 0x1521, 0x1530, 0x1532, 0x1551,
    0x1620, 0x1624, 0x1627, 0x1644, 0x1646, 0x1701, 0x1703, 0x1710, 0x1712, 0x1721, 0x1735, 0x1741, 0x1762, 0x1770,
    0x2000, 0x2001, 0x2003, 0x2005, 0x2007, 0x2010, 0x2012, 0x2014, 0x2016, 0x2021, 0x2023, 0x2027, 0x2030, 0x2032,
    0x2041, 0x2043, 0x2045, 0x2050, 0x2052, 0x2067, 0x2070, 0x2073, 0x2075, 0x2100, 0x2102, 0x2110, 0x2113, 0x2117,
    0x2122, 0x2125, 0x2131, 0x2134, 0x2142, 0x2151, 0x2201, 0x2204, 0x2207, 0x2221, 0x2223, 0x2230, 0x2237, 0x2241,
    0x2253, 0x2257, 0x2271, 0x2274, 0x2300, 0x2302, 0x2305, 0x2311, 0x2322, 0x2324, 0x2331, 0x2333, 0x2342, 0x2350,
    0x2366, 0x2401, 0x2407, 0x2420, 0x2423, 0x2432, 0x2435, 0x2441, 0x2472, 0x2475, 0x2504, 0x2511, 0x2522, 0x2537,
    0x2540, 0x2553, 0x2570, 0x2600, 0x2602, 0x2607, 0x2621, 0x2655, 0x2661, 0x2705, 0x2711, 0x2726, 0x2730, 0x2743,
    0x2750, 0x3002, 0x3011, 0x3013, 0x3015, 0x3017, 0x3022, 0x3031, 0x3033, 0x3035, 0x3042, 0x3044, 0x3047, 0x3051,
    0x3063, 0x3071, 0x3101, 0x3103, 0x3105, 0x3114, 0x3121, 0x3123, 0x3140, 0x3160, 0x3172, 0x3176, 0x3200, 0x3212,
    0x3220, 0x3232, 0x3234, 0x3250, 0x3301, 0x3310, 0x3314, 0x3321, 0x3323, 0x3327, 0x3330, 0x3341, 0x3343, 0x3347,
    0x3355, 0x3373, 0x3403, 0x3411, 0x3416, 0x3422, 0x3431, 0x3452, 0x3460, 0x3464, 0x3501, 0x3510, 0x3512, 0x3525,
    0x3532, 0x3544, 0x3556, 0x3573, 0x3616, 0x3641, 0x3701, 0x3703, 0x3720, 0x3722, 0x3735, 0x4000, 0x4004, 0x4012,
    0x4020, 0x4024, 0x4027, 0x4032, 0x4041, 0x4050, 0x4070, 0x4102, 0x4107, 0x4111, 0x4113, 0x4122, 0x4130, 0x4135,
    0x4143, 0x4151, 0x4155, 0x4201, 0x4203, 0x4210, 0x4215, 0x4221, 0x4233, 0x4240, 0x4257, 0x4262, 0x4270, 0x4304,
    0x4311, 0x4313, 0x4320, 0x4322, 0x4331, 0x4335, 0x4400, 0x4402, 0x4424, 0x4437, 0x4440, 0x4471, 0x4505, 0x4507,
    0x4521, 0x4562, 0x4613, 0x4634, 0x4660, 0x4710, 0x4715, 0x4730, 0x4743, 0x4751, 0x5002, 0x5010, 0x5014, 0x5022,
    0x5040, 0x5044, 0x5047, 0x5052, 0x5066, 0x5074, 0x5101, 0x5103, 0x5105, 0x5112, 0x5121, 0x5132, 0x5172, 0x5200,
    0x5211, 0x5223, 0x5230, 0x5236, 0x5253, 0x5302, 0x5307, 0x5310, 0x5327, 0x5344, 0x5351, 0x5365, 0x5373, 0x5401,
    0x5404, 0x5420, 0x5432, 0x5446, 0x5512, 0x5526, 0x5551, 0x5553, 0x5642, 0x5702, 0x5704, 0x5722, 0x6011, 0x6013,
    0x6015, 0x6031, 0x6033, 0x6060, 0x6100, 0x6120, 0x6127, 0x6164, 0x6212, 0x6234, 0x6242, 0x6255, 0x6262, 0x6270,
    0x6300, 0x6314, 0x6321, 0x6340, 0x6425, 0x6443, 0x6462, 0x6500, 0x6503, 0x6534, 0x6560, 0x6605, 0x6640, 0x6711,
    0x6713, 0x7000, 0x7004, 0x7007, 0x7020, 0x7022, 0x7036, 0x7040, 0x7054, 0x7062, 0x7102, 0x7111, 0x7124, 0x7143,
    0x7145, 0x7201, 0x7204, 0x7210, 0x7216, 0x7221, 0x7230, 0x7251, 0x7302, 0x7332, 0x7335, 0x7353, 0x7401, 0x7405,
    0x7413, 0x7420, 0x7450, 0x7522, 0x7542, 0x7602, 0x7631, 0x7700,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// IQ4_NL blocks of 32: f16 `d`, 16 bytes of 4-bit indices into a fixed non-linear table.
    Iq4Nl,
    Iq4Xs,
    Iq3Xxs,
    Iq3S,
    /// NVFP4 blocks of 64: four UE4M3 scales (one per 16 values) then 32 bytes of E2M1 codes
    /// (byte `j` of a 16-value group holds values `j` and `j + 8`).
    Nvfp4,
}

/// Weights per NVFP4 block.
pub const QK_NVFP4: usize = 64;
/// Bytes of an NVFP4 block.
pub const NVFP4_BLOCK: usize = 36;

/// GGUF architectures this loader serves.
const ARCHS: &str = "qwen35, qwen4exp, lfm2, inkling2, inkling2_loop";

fn check_arch(arch: &str) -> Result<()> {
    if !matches!(arch, "qwen35" | "qwen4exp" | "lfm2" | "inkling2" | "inkling2_loop") {
        bail!("GGUF architecture '{arch}' is not supported (supported: {ARCHS})");
    }
    Ok(())
}

impl GgmlType {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            30 => Self::Bf16,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            18 => Self::Iq3Xxs,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            23 => Self::Iq4Xs,
            40 => Self::Nvfp4,
            _ => return None,
        })
    }

    /// Bytes of `n` elements (`n` a multiple of 256 for the K-quants).
    pub fn bytes(self, n: usize) -> usize {
        match self {
            Self::F32 => 4 * n,
            Self::F16 | Self::Bf16 => 2 * n,
            Self::Q8_0 => n / QK8_0 * Q8_0_BLOCK,
            Self::Q4K => n / QK_K * Q4K_BLOCK,
            Self::Q5K => n / QK_K * Q5K_BLOCK,
            Self::Q6K => n / QK_K * Q6K_FILE_BLOCK,
            Self::Iq4Nl => n / QK4_NL * IQ4_NL_BLOCK,
            Self::Iq4Xs => n / QK_K * IQ4XS_BLOCK,
            Self::Iq3Xxs => n / QK_K * IQ3XXS_FILE_BLOCK,
            Self::Iq3S => n / QK_K * IQ3S_FILE_BLOCK,
            Self::Nvfp4 => n / QK_NVFP4 * NVFP4_BLOCK,
        }
    }
}

/// The packed format of a K-quant projection; the discriminant is the kernels' `kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KKind {
    Q4K = 0,
    Q6K = 1,
    Q5K = 2,
    /// GGUF Q8_0, repacked per 256 weights (see [`Q8B_BLOCK`]).
    Q8 = 3,
    Iq4Xs = 4,
    Iq3Xxs = 5,
    Iq3S = 6,
}

impl KKind {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => Q4K_BLOCK,
            Self::Q5K => Q5K_BLOCK,
            Self::Q6K => Q6K_BLOCK,
            Self::Q8 => Q8B_BLOCK,
            Self::Iq4Xs => IQ4XS_BLOCK,
            Self::Iq3Xxs => IQ3XXS_BLOCK,
            Self::Iq3S => IQ3S_BLOCK,
        }
    }

    /// Code book formats (signed codes, one scale per 32 weights).
    pub fn is_iq(self) -> bool {
        matches!(self, Self::Iq4Xs | Self::Iq3Xxs | Self::Iq3S)
    }

    /// Stored bytes per weight.
    pub fn bytes_per_weight(self) -> f64 {
        self.block_bytes() as f64 / QK_K as f64
    }
}

/// A packed K-quant weight `[rows, cols]`: `data` is U8 `[rows, cols / 256 * block_bytes]`
/// (Q4_K blocks as in the file, Q6_K and the IQ3 blocks padded).
#[derive(Clone, Debug)]
pub struct KQuant {
    pub kind: KKind,
    pub data: Tensor,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Clone, Debug)]
pub enum Meta {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    A(Vec<Meta>),
}

impl Meta {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U(x) => Some(*x),
            Self::I(x) if *x >= 0 => Some(*x as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F(x) => Some(*x),
            Self::U(x) => Some(*x as f64),
            Self::I(x) => Some(*x as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::S(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Meta]> {
        match self {
            Self::A(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    /// Dimensions in torch order (GGUF stores them reversed).
    pub shape: Vec<usize>,
    pub ty: GgmlType,
    /// Absolute offset of the data in its file.
    pub offset: usize,
    /// The file of a split checkpoint that holds the data (0 = the first).
    pub file: usize,
}

impl TensorInfo {
    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A parsed GGUF file, memory mapped.
pub struct Gguf {
    pub path: PathBuf,
    /// One mapping per file of a split checkpoint (`-00001-of-0000N.gguf`), in order.
    maps: Vec<Arc<memmap2::Mmap>>,
    pub meta: HashMap<String, Meta>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len()).context("truncated GGUF header")?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Meta> {
        Ok(match ty {
            0 => Meta::U(self.take(1)?[0] as u64),
            1 => Meta::I(self.take(1)?[0] as i8 as i64),
            2 => Meta::U(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Meta::I(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Meta::U(self.u32()? as u64),
            5 => Meta::I(self.u32()? as i32 as i64),
            6 => Meta::F(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Meta::B(self.take(1)?[0] != 0),
            8 => Meta::S(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                if et == 9 {
                    bail!("nested GGUF arrays are not supported");
                }
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Meta::A(v)
            }
            10 => Meta::U(self.u64()?),
            11 => Meta::I(self.u64()? as i64),
            12 => Meta::F(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            other => bail!("unknown GGUF metadata type {other}"),
        })
    }
}

/// The GGUF file `model` names: the file itself, or the one model file of a directory that has
/// no `config.json` (`mmproj-*` projector files are skipped).
pub fn find(model: &Path) -> Option<PathBuf> {
    let is_gguf = |p: &Path| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if model.is_file() {
        return is_gguf(model).then(|| model.to_path_buf());
    }
    if !model.is_dir() || model.join("config.json").exists() {
        return None;
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(model)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| is_gguf(p))
        .filter(|p| !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mmproj")))
        .collect();
    files.sort();
    // a split checkpoint is one model: its first file names it
    if files.len() > 1 {
        let first = files.iter().find(|p| split_part(p).is_some_and(|(i, _)| i == 1))?;
        let (_, n) = split_part(first)?;
        let all = files.iter().all(|p| split_siblings(first, n).contains(p));
        return (all && files.len() == n).then(|| first.clone());
    }
    (files.len() == 1).then(|| files.remove(0))
}

/// `(part, count)` of a split file named `<stem>-0000P-of-0000N.gguf`.
fn split_part(path: &Path) -> Option<(usize, usize)> {
    let stem = path.file_stem()?.to_str()?;
    let (head, count) = stem.rsplit_once("-of-")?;
    let (_, part) = head.rsplit_once('-')?;
    if part.len() != 5 || count.len() != 5 {
        return None;
    }
    Some((part.parse().ok()?, count.parse().ok()?))
}

/// The `n` files of the split checkpoint whose first file is `first`, in order.
fn split_siblings(first: &Path, n: usize) -> Vec<PathBuf> {
    let name = first.file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
    let marker = format!("-00001-of-{n:05}");
    (1..=n)
        .map(|i| first.with_file_name(name.replacen(&marker, &format!("-{i:05}-of-{n:05}"), 1)))
        .collect()
}

/// The projector file (`mmproj*.gguf`: the vision tower and its merger) that goes with model
/// file `model`: the one named by `CARBON_MMPROJ` (`--mmproj`; `none` for no image input), or
/// the only `mmproj*.gguf` next to the model.
pub fn find_mmproj(model: &Path) -> Option<PathBuf> {
    match std::env::var("CARBON_MMPROJ") {
        Ok(p) if p == "none" => return None,
        Ok(p) if !p.is_empty() => return Some(PathBuf::from(p)),
        _ => {}
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(model.parent()?)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mmproj")))
        .collect();
    files.sort();
    (files.len() == 1).then(|| files.remove(0))
}

/// The HF rope scaling entries (`rope_type`, `factor`, ...) of a GGUF's `<arch>.rope.scaling.*`
/// keys (llama.cpp's names), or None when it has no scaling. `key` looks up `<arch>.<k>`.
fn rope_scaling<'a>(key: impl Fn(&str) -> Option<&'a Meta>) -> Option<Value> {
    let f = |k: &str| key(&format!("rope.scaling.{k}")).and_then(Meta::as_f64);
    let kind = key("rope.scaling.type").and_then(Meta::as_str)?;
    let factor = f("factor").filter(|&x| x > 0.0 && x != 1.0)?;
    let mut out = json!({"rope_type": kind, "factor": factor});
    match kind {
        "linear" => {}
        "yarn" => {
            if let Some(n) = key("rope.scaling.original_context_length").and_then(Meta::as_u64) {
                out["original_max_position_embeddings"] = n.into();
            }
            for (gguf, hf) in [("yarn_beta_fast", "beta_fast"), ("yarn_beta_slow", "beta_slow")] {
                if let Some(x) = f(gguf) {
                    out[hf] = x.into();
                }
            }
        }
        other => {
            tracing::warn!("GGUF rope scaling type '{other}' is not supported, using unscaled rope");
            return None;
        }
    }
    Some(out)
}

/// The HF `config.json` of model file `file`, with the `vision_config` of its projector file
/// when there is one.
pub fn model_config(file: &Path) -> Result<Value> {
    let main = Gguf::open(file)?;
    let mut v = main.hf_config()?;
    if let Some(mm) = find_mmproj(file) {
        let proj = Gguf::open(&mm)?;
        let vision = proj.vision_config().with_context(|| format!("projector {}", mm.display()))?;
        let hidden = v["hidden_size"].as_u64();
        if vision["out_hidden_size"].as_u64() != hidden {
            bail!("projector {} outputs {} values per token, the model takes {:?}", mm.display(), vision["out_hidden_size"], hidden);
        }
        // the image placeholder and the tokens around it: Inkling 2's template renders an image
        // as <|content_image|><|unused_200054|><|end_message|>
        let names = if vision["kind"] == "inkling2v" {
            ["<|unused_200054|>", "<|content_image|>", "<|end_message|>"]
        } else {
            ["<|image_pad|>", "<|vision_start|>", "<|vision_end|>"]
        };
        let ids = names.map(|t| main.token_id(t));
        if let [Some(image), Some(start), Some(end)] = ids {
            v["vision_config"] = vision;
            v["image_token_id"] = json!(image);
            v["vision_start_token_id"] = json!(start);
            v["vision_end_token_id"] = json!(end);
        } else {
            tracing::warn!("{} has no image tokens in its vocabulary: projector {} ignored", file.display(), mm.display());
        }
    }
    Ok(v)
}

/// The HF vision-tower name of projector tensor `name` (`qwen3vl_merger` files). The two
/// temporal slices of the patch embedding are joined by [`GgufSource`].
fn hf_vision_name(name: &str) -> Option<String> {
    const V: &str = "model.visual";
    Some(match name {
        "v.patch_embd.weight" => format!("{V}.patch_embed.proj.weight"),
        "v.patch_embd.weight.1" => return None,
        "v.patch_embd.bias" => format!("{V}.patch_embed.proj.bias"),
        "v.position_embd.weight" => format!("{V}.pos_embed.weight"),
        "v.post_ln.weight" => format!("{V}.merger.norm.weight"),
        "v.post_ln.bias" => format!("{V}.merger.norm.bias"),
        "mm.0.weight" => format!("{V}.merger.linear_fc1.weight"),
        "mm.0.bias" => format!("{V}.merger.linear_fc1.bias"),
        "mm.2.weight" => format!("{V}.merger.linear_fc2.weight"),
        "mm.2.bias" => format!("{V}.merger.linear_fc2.bias"),
        _ => {
            let (idx, tail) = name.strip_prefix("v.blk.")?.split_once('.')?;
            let idx: usize = idx.parse().ok()?;
            let (part, kind) = tail.rsplit_once('.')?;
            let sub = match part {
                "ln1" => "norm1",
                "ln2" => "norm2",
                "attn_qkv" => "attn.qkv",
                "attn_out" => "attn.proj",
                "ffn_up" => "mlp.linear_fc1",
                "ffn_down" => "mlp.linear_fc2",
                _ => return None,
            };
            if !matches!(kind, "weight" | "bias") {
                return None;
            }
            format!("{V}.blocks.{idx}.{sub}.{kind}")
        }
    })
}

impl Gguf {
    /// A projector file's tower as an HF `vision_config` (`clip.*` metadata).
    pub fn vision_config(&self) -> Result<Value> {
        let proj = self.projector_type();
        if self.arch() == "clip" && proj == "inkling2v" {
            return self.inkling_vision_config();
        }
        if self.arch() != "clip" || proj != "qwen3vl_merger" {
            bail!("projector type '{proj}' (architecture '{}') is not supported (supported: qwen3vl_merger)", self.arch());
        }
        if self.meta.get("clip.vision.is_deepstack_layers").and_then(Meta::as_array).is_some_and(|a| a.iter().any(|x| matches!(x, Meta::B(true)))) {
            bail!("projectors with deepstack layers are not supported");
        }
        let n = |k: &str| self.usize_key(&format!("vision.{k}"));
        let table = self.tensors.get("v.position_embd.weight").context("no v.position_embd.weight")?;
        Ok(json!({
            "depth": n("block_count")?,
            "hidden_size": n("embedding_length")?,
            "num_heads": n("attention.head_count")?,
            "intermediate_size": n("feed_forward_length")?,
            // ggml's GELU is the tanh form
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": 3,
            "patch_size": n("patch_size")?,
            "temporal_patch_size": if self.tensors.contains_key("v.patch_embd.weight.1") { 2 } else { 1 },
            "spatial_merge_size": n("spatial_merge_size").unwrap_or(2),
            "num_position_embeddings": table.shape[0],
            "out_hidden_size": n("projection_dim")?,
            "image_mean": self.f32_list("clip.vision.image_mean"),
            "image_std": self.f32_list("clip.vision.image_std"),
        }))
    }

    /// A projector file's type (`clip.projector_type`, or `clip.vision.projector_type`).
    pub fn projector_type(&self) -> &str {
        self.meta
            .get("clip.projector_type")
            .or_else(|| self.meta.get("clip.vision.projector_type"))
            .and_then(Meta::as_str)
            .unwrap_or("")
    }

    /// Inkling 2's tower (`inkling2v`): a ViT with a CLS token, learned positions resized to the
    /// image and 2D rope, then a 2x2 merge and a two-layer GELU projector.
    fn inkling_vision_config(&self) -> Result<Value> {
        let n = |k: &str| self.usize_key(&format!("vision.{k}"));
        let table = self.tensors.get("v.position_embd.weight").context("no v.position_embd.weight")?;
        for t in ["v.class_embd", "v.class_position_embd.weight", "v.pre_ln.weight", "mm.1.weight", "mm.2.weight"] {
            if !self.tensors.contains_key(t) {
                bail!("inkling2v projector: tensor '{t}' is missing");
            }
        }
        Ok(json!({
            "kind": "inkling2v",
            "depth": n("block_count")?,
            "hidden_size": n("embedding_length")?,
            "num_heads": n("attention.head_count")?,
            "intermediate_size": n("feed_forward_length")?,
            "hidden_act": "gelu",
            "in_channels": 3,
            "patch_size": n("patch_size")?,
            "temporal_patch_size": 1,
            "spatial_merge_size": n("spatial_merge_size").unwrap_or(2),
            "num_position_embeddings": table.shape[0],
            "out_hidden_size": n("projection_dim")?,
            "layer_norm_eps": self.meta.get("clip.vision.attention.layer_norm_epsilon").and_then(Meta::as_f64).unwrap_or(1e-5),
            "image_mean": self.f32_list("clip.vision.image_mean"),
            "image_std": self.f32_list("clip.vision.image_std"),
        }))
    }

    /// An unquantized tensor as f32 on `device`, in torch dimension order.
    pub fn f32_tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let info = self.tensors.get(name).with_context(|| format!("tensor '{name}' is missing"))?;
        let data = plain_f32(self.bytes(info), info.ty).with_context(|| format!("tensor '{name}'"))?;
        Ok(Tensor::from_vec(data, info.shape.as_slice(), &Device::Cpu)?.to_device(device)?)
    }

    fn f32_list(&self, key: &str) -> Vec<f64> {
        self.meta
            .get(key)
            .and_then(Meta::as_array)
            .map(|a| a.iter().filter_map(Meta::as_f64).map(|x| (x * 1e6).round() / 1e6).collect())
            .unwrap_or_default()
    }

    /// Open a GGUF file; the first file of a split checkpoint brings in the others.
    pub fn open(path: &Path) -> Result<Self> {
        let (map, meta, tensors) = Self::parse(path, 0)?;
        let mut g = Self { path: path.to_path_buf(), maps: vec![map], meta, tensors };
        let count = g.meta.get("split.count").and_then(Meta::as_u64).unwrap_or(1) as usize;
        if count > 1 {
            if g.meta.get("split.no").and_then(Meta::as_u64).unwrap_or(0) != 0 {
                bail!("{} is not the first file of its split checkpoint", path.display());
            }
            if split_part(path) != Some((1, count)) {
                bail!("{}: a split checkpoint's files must be named <name>-00001-of-{count:05}.gguf", path.display());
            }
            for (i, sib) in split_siblings(path, count).iter().enumerate().skip(1) {
                let (map, _, tensors) = Self::parse(sib, i).with_context(|| format!("split file {}", sib.display()))?;
                g.maps.push(map);
                g.tensors.extend(tensors);
            }
            if let Some(n) = g.meta.get("split.tensors.count").and_then(Meta::as_u64) {
                if g.tensors.len() != n as usize {
                    bail!("split checkpoint {}: {} tensors found, {n} expected", path.display(), g.tensors.len());
                }
            }
        }
        Ok(g)
    }

    /// One file's mapping, metadata and tensors (`file`: its index in a split checkpoint).
    #[allow(clippy::type_complexity)]
    fn parse(path: &Path, file_index: usize) -> Result<(Arc<memmap2::Mmap>, HashMap<String, Meta>, HashMap<String, TensorInfo>)> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: mapped read-only; the checkpoint is not modified while serving
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let mut r = Reader { b: &map, p: 0 };
        if r.take(4)? != b"GGUF" {
            bail!("{} is not a GGUF file", path.display());
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("GGUF version {version} is not supported");
        }
        let (nt, nkv) = (r.u64()? as usize, r.u64()? as usize);
        let mut meta = HashMap::with_capacity(nkv);
        for _ in 0..nkv {
            let k = r.string()?;
            let ty = r.u32()?;
            let v = r.value(ty).with_context(|| format!("metadata key '{k}'"))?;
            meta.insert(k, v);
        }
        let mut infos = Vec::with_capacity(nt);
        for _ in 0..nt {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut shape = Vec::with_capacity(nd);
            for _ in 0..nd {
                shape.push(r.u64()? as usize);
            }
            shape.reverse();
            let ty = r.u32()?;
            let off = r.u64()? as usize;
            infos.push((name, shape, ty, off));
        }
        let align = meta.get("general.alignment").and_then(Meta::as_u64).unwrap_or(32) as usize;
        let base = r.p.div_ceil(align) * align;
        let mut tensors = HashMap::with_capacity(nt);
        for (name, shape, ty, off) in infos {
            let ty = GgmlType::from_id(ty).with_context(|| {
                format!("tensor '{name}' has GGML type {ty}: only F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL and NVFP4 are supported")
            })?;
            let info = TensorInfo { shape, ty, offset: base + off, file: file_index };
            if info.offset + ty.bytes(info.elems()) > map.len() {
                bail!("tensor '{name}' lies outside {}", path.display());
            }
            tensors.insert(name, info);
        }
        Ok((Arc::new(map), meta, tensors))
    }

    pub fn arch(&self) -> &str {
        self.meta.get("general.architecture").and_then(Meta::as_str).unwrap_or("")
    }

    fn key(&self, k: &str) -> Option<&Meta> {
        self.meta.get(&format!("{}.{k}", self.arch()))
    }

    fn usize_key(&self, k: &str) -> Result<usize> {
        self.key(k)
            .and_then(Meta::as_u64)
            .map(|x| x as usize)
            .with_context(|| format!("GGUF metadata '{}.{k}' is missing", self.arch()))
    }

    pub fn bytes(&self, info: &TensorInfo) -> &[u8] {
        &self.maps[info.file][info.offset..info.offset + info.ty.bytes(info.elems())]
    }

    /// The mapping of file `i` of the checkpoint (row access to large tables).
    pub fn mapping(&self, i: usize) -> Arc<memmap2::Mmap> {
        self.maps[i].clone()
    }

    /// Give back the page cache of the checkpoint's files that no row reader holds (see
    /// [`Self::mapping`]): their tensors are loaded, and the kernel would otherwise keep them at
    /// the expense of a table that is still read. Reading them again goes to the disk.
    pub fn release_loaded_files(&self) {
        #[cfg(target_os = "linux")]
        for (map, path) in self.maps.iter().zip(split_siblings(&self.path, self.maps.len())) {
            if Arc::strong_count(map) > 1 {
                continue;
            }
            // SAFETY: a read-only file mapping; dropped pages are read from the file again
            let unmapped = unsafe { map.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
            if let (Ok(()), Ok(f)) = (unmapped, std::fs::File::open(&path)) {
                use std::os::fd::AsRawFd;
                // SAFETY: advice on an open descriptor
                unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            }
        }
    }

    /// MTP (NextN) blocks stored after the decoder layers.
    pub fn nextn_layers(&self) -> usize {
        self.key("nextn_predict_layers").and_then(Meta::as_u64).unwrap_or(0) as usize
    }

    /// The model's configuration as an HF `config.json`.
    pub fn hf_config(&self) -> Result<Value> {
        check_arch(self.arch())?;
        if self.arch() == "lfm2" {
            return self.lfm2_config();
        }
        if self.arch().starts_with("inkling2") {
            return self.inkling_config();
        }
        let hidden = self.usize_key("embedding_length")?;
        let heads = self.usize_key("attention.head_count")?;
        let head_dim = self.usize_key("attention.key_length").unwrap_or(hidden / heads);
        let layers = self.usize_key("block_count")? - self.nextn_layers();
        let vocab = self
            .meta
            .get("tokenizer.ggml.tokens")
            .and_then(Meta::as_array)
            .map(|a| a.len())
            .or_else(|| self.tensors.get("token_embd.weight").map(|t| t.shape[0]))
            .context("GGUF has no vocabulary")?;
        let rot = self.usize_key("rope.dimension_count").unwrap_or(head_dim / 4);
        let state = self.usize_key("ssm.state_size")?;
        let v_heads = self.usize_key("ssm.time_step_rank")?;
        let k_heads = self.usize_key("ssm.group_count")?;
        let mut sections: Vec<u64> = self
            .key("rope.dimension_sections")
            .and_then(Meta::as_array)
            .map(|a| a.iter().filter_map(Meta::as_u64).collect())
            .unwrap_or_else(|| vec![11, 11, 10]);
        sections.truncate(3);
        let tok = |k: &str| self.meta.get(&format!("tokenizer.ggml.{k}")).and_then(Meta::as_u64);
        let mut eos: Vec<u64> = tok("eos_token_id").into_iter().collect();
        // ChatML checkpoints also stop on <|endoftext|>
        if let Some(id) = self.token_id("<|endoftext|>") {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        let mut rope = json!({
            "rope_theta": self.key("rope.freq_base").and_then(Meta::as_f64).unwrap_or(1e7),
            "partial_rotary_factor": rot as f64 / head_dim as f64,
            "mrope_section": sections,
        });
        if let Some(Value::Object(scaling)) = rope_scaling(|k| self.key(k)) {
            rope.as_object_mut().unwrap().extend(scaling);
        }
        let q4 = self.arch() == "qwen4exp";
        let mut cfg = json!({
            "model_type": "qwen3_5_text",
            "hidden_size": hidden,
            "intermediate_size": if q4 { 0 } else { self.usize_key("feed_forward_length")? },
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": self.usize_key("attention.head_count_kv").unwrap_or(heads),
            "head_dim": head_dim,
            "vocab_size": vocab,
            "rms_norm_eps": self.key("attention.layer_norm_rms_epsilon").and_then(Meta::as_f64).unwrap_or(1e-6),
            "max_position_embeddings": self.usize_key("context_length")?,
            "full_attention_interval": self.usize_key("full_attention_interval").unwrap_or(4),
            "rope_parameters": rope,
            "linear_num_key_heads": k_heads,
            "linear_num_value_heads": v_heads,
            "linear_key_head_dim": state,
            "linear_value_head_dim": self.usize_key("ssm.inner_size")? / v_heads,
            "linear_conv_kernel_dim": self.usize_key("ssm.conv_kernel")?,
            "linear_v_tiled": k_heads != v_heads,
            "mtp_num_hidden_layers": self.nextn_layers(),
            "tie_word_embeddings": !self.tensors.contains_key("output.weight"),
            "eos_token_id": eos,
            "bos_token_id": tok("bos_token_id"),
        });
        if q4 {
            self.qwen4exp_config(&mut cfg, layers)?;
        }
        Ok(cfg)
    }

    /// Qwen3.8-Flash-Next / Qwen4 (`qwen4exp`): the Qwen3.5 fields plus routed experts,
    /// hyper-connections, the QSA indexer and the PLE n-gram table, whose hash constants the
    /// file stores (the HF checkpoint derives them from a seed).
    fn qwen4exp_config(&self, cfg: &mut Value, layers: usize) -> Result<()> {
        let arr = |k: &str| -> Vec<u64> {
            self.key(k).and_then(Meta::as_array).map(|a| a.iter().filter_map(Meta::as_u64).collect()).unwrap_or_default()
        };
        let recurrent: Vec<bool> = match self.key("attention.recurrent_layers") {
            Some(Meta::A(a)) => a.iter().map(|m| matches!(m, Meta::B(true)) || m.as_u64() == Some(1)).collect(),
            _ => {
                let every = self.usize_key("full_attention_interval").unwrap_or(4).max(1);
                (0..layers).map(|i| (i + 1) % every != 0).collect()
            }
        };
        if recurrent.len() < layers {
            bail!("qwen4exp: {} recurrent-layer flags for {layers} layers", recurrent.len());
        }
        let ratios = arr("attention.compress_ratios");
        let ratio = ratios.iter().copied().find(|&r| r > 0).unwrap_or(0) as usize;
        if ratios.iter().any(|&r| r != 0 && r as usize != ratio) {
            bail!("qwen4exp: QSA layers with different compress ratios are not supported");
        }
        let layer_types: Vec<&str> = recurrent[..layers]
            .iter()
            .enumerate()
            .map(|(l, &r)| match (r, ratios.get(l).copied().unwrap_or(0)) {
                (true, _) => "linear_attention",
                (false, 0) => "full_attention",
                (false, _) => "indexed_attention",
            })
            .collect();
        if layer_types.contains(&"full_attention") {
            bail!("qwen4exp: dense (ratio 0) attention layers next to QSA layers are not supported");
        }
        let o = cfg.as_object_mut().unwrap();
        o.insert("model_type".into(), json!("qwen4_exp_text"));
        o.insert("layer_types".into(), json!(layer_types));
        o.insert("output_gate_type".into(), json!("sigmoid"));
        o.insert("num_experts".into(), json!(self.usize_key("expert_count")?));
        o.insert("num_experts_per_tok".into(), json!(self.usize_key("expert_used_count")?));
        o.insert("moe_intermediate_size".into(), json!(self.usize_key("expert_feed_forward_length")?));
        o.insert(
            "shared_expert_intermediate_size".into(),
            json!(self.usize_key("expert_shared_feed_forward_length").unwrap_or(0)),
        );
        o.insert("norm_topk_prob".into(), json!(true));
        o.insert("hc_count".into(), json!(self.usize_key("hyper_connection.count")?));
        o.insert("hc_lowrank".into(), json!(self.usize_key("hyper_connection.low_rank")?));
        o.insert("indexer_n_heads".into(), json!(self.usize_key("attention.indexer.head_count")?));
        o.insert("indexer_head_dim".into(), json!(self.usize_key("attention.indexer.key_length")?));
        o.insert("indexer_budget".into(), json!(self.usize_key("attention.indexer.top_k")?));
        o.insert("indexer_compress_ratio".into(), json!(ratio.max(1)));
        o.insert("indexer_kv_heads".into(), json!(1));
        let ple = arr("ple.layers");
        if ple.len() > 1 {
            bail!("qwen4exp: {} PLE layers, only one is supported", ple.len());
        }
        o.insert("ple_layer_ids".into(), json!(ple.iter().map(|l| l + 1).collect::<Vec<_>>()));
        if let Some(&layer) = ple.first() {
            let ngram = self.usize_key("ple.ngram_size")?;
            let per = self.usize_key("ple.heads_per_ngram")?;
            let heads = (ngram - 1) * per;
            let dim = self.usize_key("embedding_length_per_layer_input")?;
            let (mult, offsets, sizes) = (arr("ple.layer_multipliers"), arr("ple.head_offsets"), arr("ple.head_vocab_sizes"));
            if mult.len() < ngram || offsets.len() < heads || sizes.len() < heads {
                bail!("qwen4exp: PLE hash constants are incomplete");
            }
            let table = self.tensors.get("per_layer_token_embd.weight").context("qwen4exp: per_layer_token_embd is missing")?;
            if table.shape.get(1) != Some(&dim) {
                bail!("qwen4exp: per_layer_token_embd has shape {:?}, rows of {dim} expected", table.shape);
            }
            o.insert("ple_embed_dim".into(), json!(heads * dim));
            o.insert("ple_conv_kernel_size".into(), json!(self.usize_key("ple.conv_kernel")?));
            o.insert("ngram_size".into(), json!(ngram));
            o.insert("heads_per_ngram".into(), json!(per));
            o.insert("split_ngram_parts".into(), json!(1));
            o.insert(
                "ple_hash".into(),
                json!({
                    "layer": layer,
                    "multipliers": &mult[..ngram],
                    "head_offsets": &offsets[..heads],
                    "head_sizes": &sizes[..heads],
                    "rows": table.shape[0],
                    "boundary": self.usize_key("ple.eos_token_id")?,
                }),
            );
        }
        Ok(())
    }

    /// LFM2: the attention layers are the ones with KV heads (`head_count_kv` per layer).
    fn lfm2_config(&self) -> Result<Value> {
        let layers = self.usize_key("block_count")?;
        let heads = self.usize_key("attention.head_count")?;
        let kv: Vec<u64> = match self.key("attention.head_count_kv") {
            Some(Meta::A(a)) => a.iter().filter_map(Meta::as_u64).collect(),
            Some(m) => vec![m.as_u64().unwrap_or(heads as u64); layers],
            None => vec![heads as u64; layers],
        };
        if kv.len() != layers {
            bail!("GGUF head_count_kv has {} entries for {layers} layers", kv.len());
        }
        let kv_heads = kv.iter().copied().max().unwrap_or(0);
        if kv.iter().any(|&k| k != 0 && k != kv_heads) {
            bail!("lfm2 attention layers with different KV head counts are not supported");
        }
        if self.key("attention.sliding_window").and_then(Meta::as_u64).unwrap_or(0) > 0 {
            bail!("lfm2 with sliding-window attention is not supported");
        }
        if self.key("expert_count").and_then(Meta::as_u64).unwrap_or(0) > 0 {
            bail!("lfm2 with routed experts (lfm2moe) is not supported");
        }
        let types: Vec<&str> = kv.iter().map(|&k| if k == 0 { "conv" } else { "full_attention" }).collect();
        let tok = |k: &str| self.meta.get(&format!("tokenizer.ggml.{k}")).and_then(Meta::as_u64);
        let vocab = self
            .meta
            .get("tokenizer.ggml.tokens")
            .and_then(Meta::as_array)
            .map(|a| a.len())
            .context("GGUF has no vocabulary")?;
        Ok(json!({
            "model_type": "lfm2",
            "hidden_size": self.usize_key("embedding_length")?,
            "intermediate_size": self.usize_key("feed_forward_length")?,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "vocab_size": vocab,
            "norm_eps": self.key("attention.layer_norm_rms_epsilon").and_then(Meta::as_f64).unwrap_or(1e-5),
            "max_position_embeddings": self.usize_key("context_length")?,
            "rope_theta": self.key("rope.freq_base").and_then(Meta::as_f64).unwrap_or(1e6),
            "conv_L_cache": self.usize_key("shortconv.l_cache")?,
            "layer_types": types,
            "tie_word_embeddings": !self.tensors.contains_key("output.weight"),
            "eos_token_id": tok("eos_token_id"),
            "bos_token_id": tok("bos_token_id"),
        }))
    }

    /// Inkling 2 (`inkling2`, `inkling2_loop`): everything but the plain sizes goes in the
    /// `inkling` section (`config::InklingConfig`).
    fn inkling_config(&self) -> Result<Value> {
        let layers = self.usize_key("block_count")?;
        let first = |k: &str| -> Result<usize> {
            match self.key(k) {
                Some(Meta::A(a)) => {
                    let v: Vec<u64> = a.iter().filter_map(Meta::as_u64).collect();
                    if v.iter().any(|&x| x != v[0]) {
                        bail!("inkling2: per-layer '{k}' values that differ are not supported");
                    }
                    v.first().map(|&x| x as usize).context(k.to_string())
                }
                Some(m) => m.as_u64().map(|x| x as usize).context(k.to_string()),
                None => bail!("GGUF metadata '{}.{k}' is missing", self.arch()),
            }
        };
        let f = |k: &str| -> Result<f64> {
            self.key(k).and_then(Meta::as_f64).with_context(|| format!("GGUF metadata '{}.{k}' is missing", self.arch()))
        };
        let swa: Vec<bool> = self
            .key("attention.sliding_window_pattern")
            .and_then(Meta::as_array)
            .context("inkling2: attention.sliding_window_pattern")?
            .iter()
            .map(|m| matches!(m, Meta::B(true)) || m.as_u64().is_some_and(|x| x != 0))
            .collect();
        if swa.len() != layers {
            bail!("inkling2: {} sliding-window flags for {layers} layers", swa.len());
        }
        let heads = first("attention.head_count")?;
        let kv_heads = first("attention.head_count_kv")?;
        let head_dim = self.usize_key("attention.key_length")?;
        if self.usize_key("attention.value_length").unwrap_or(head_dim) != head_dim {
            bail!("inkling2: key and value heads of different sizes are not supported");
        }
        let looped = self.arch() == "inkling2_loop";
        let (start, end, count, rank) = if looped {
            if matches!(self.key("loop.varying"), Some(Meta::B(true))) {
                bail!("inkling2_loop: a varying loop count is not supported");
            }
            (self.usize_key("loop.start")?, self.usize_key("loop.end")?, self.usize_key("loop.count")?, self.usize_key("loop.gate_rank")?)
        } else {
            (0, 0, 1, 0)
        };
        let block = self.usize_key("attn_res.block_size")?;
        if looped && (start == 0 || start >= end || end > layers || start % block != 0 || end % block != 0 || count < 2) {
            bail!("inkling2_loop: invalid loop core {start}..{end} x{count} for {layers} layers, block {block}");
        }
        let vocab_padded = self.usize_key("vocab_size")?;
        let vocab = self.usize_key("vocab_size_unpadded")?;
        let tok = |k: &str| self.meta.get(&format!("tokenizer.ggml.{k}")).and_then(Meta::as_u64);
        let ff = first("expert_feed_forward_length")?;
        Ok(json!({
            "model_type": self.arch(),
            "hidden_size": self.usize_key("embedding_length")?,
            // what one prefill token's MoE step holds per routed expert (gate | up)
            "intermediate_size": 2 * ff,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "rms_norm_eps": self.key("attention.layer_norm_rms_epsilon").and_then(Meta::as_f64).unwrap_or(1e-6),
            "max_position_embeddings": self.usize_key("context_length")?,
            "tie_word_embeddings": false,
            "eos_token_id": tok("eos_token_id"),
            "bos_token_id": null,
            "inkling": {
                "layers": layers,
                "loop_start": start,
                "loop_end": end,
                "loop_count": count,
                "gate_rank": rank,
                "swa": swa,
                "window": self.usize_key("attention.sliding_window")?,
                "n_rel": self.usize_key("attention.relative_length")?,
                "rel_extent": self.usize_key("attention.relative_extent")?,
                "qk_clip": f("attention.qk_clip")?,
                "rel_clip": f("attention.relative_clip")?,
                "log_floor": f("attention.log_scale_floor")?,
                "log_alpha": f("attention.log_scale_alpha")?,
                "block_size": block,
                "num_experts": self.usize_key("expert_count")?,
                "top_k": first("expert_used_count")?,
                "expert_ff": ff,
                "expert_weights_scale": self.key("expert_weights_scale").and_then(Meta::as_f64).unwrap_or(1.0),
                "situ_beta": f("activation.situ_beta")?,
                "situ_linear_beta": f("activation.situ_linear_beta")?,
                "softcap": self.key("final_logit_softcapping").and_then(Meta::as_f64).unwrap_or(0.0),
                "vocab_padded": vocab_padded,
                "conv_kernel": self.usize_key("shortconv.l_cache")?,
            },
        }))
    }

    fn token_id(&self, token: &str) -> Option<u64> {
        self.meta
            .get("tokenizer.ggml.tokens")?
            .as_array()?
            .iter()
            .position(|t| t.as_str() == Some(token))
            .map(|i| i as u64)
    }

    /// Sampling defaults in `generation_config.json` form (`general.sampling.*`).
    pub fn generation_config(&self) -> Value {
        let mut g = serde_json::Map::new();
        for (k, name) in [("temp", "temperature"), ("top_p", "top_p"), ("min_p", "min_p")] {
            if let Some(x) = self.meta.get(&format!("general.sampling.{k}")).and_then(Meta::as_f64) {
                // f32 metadata: 0.95 arrives as 0.949999988
                g.insert(name.into(), json!((x * 1e6).round() / 1e6));
            }
        }
        if let Some(x) = self.meta.get("general.sampling.top_k").and_then(Meta::as_u64) {
            g.insert("top_k".into(), json!(x));
        }
        Value::Object(g)
    }

    pub fn chat_template(&self) -> Option<String> {
        self.meta.get("tokenizer.chat_template").and_then(Meta::as_str).map(String::from)
    }

    /// The BOS / EOS token strings.
    pub fn special_token(&self, which: &str) -> Option<String> {
        let id = self.meta.get(&format!("tokenizer.ggml.{which}_token_id")).and_then(Meta::as_u64)? as usize;
        self.meta.get("tokenizer.ggml.tokens")?.as_array()?.get(id)?.as_str().map(String::from)
    }

    /// The vocabulary as an HF `tokenizer.json` (byte-level BPE with the Qwen pre-tokenizer).
    pub fn tokenizer_json(&self) -> Result<Value> {
        let model = self.meta.get("tokenizer.ggml.model").and_then(Meta::as_str).unwrap_or("");
        let pre = self.meta.get("tokenizer.ggml.pre").and_then(Meta::as_str).unwrap_or("");
        if model != "gpt2" {
            bail!("GGUF tokenizer model '{model}' is not supported (supported: gpt2 byte-level BPE)");
        }
        // llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35 / QWEN2 / LLAMA3, as in the checkpoints'
        // tokenizer.json (LFM2's has no normalizer)
        let (regex, nfc) = match pre {
            "qwen35" | "qwen4" => (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", true),
            "qwen2" => (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", true),
            "lfm2" => (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", false),
            // llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O (o200k), the regex of the HF tokenizer.json
            "inkling2" | "gpt-4o" => (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+", false),
            other => bail!("GGUF pre-tokenizer '{other}' is not supported (supported: qwen35, qwen2, lfm2, inkling2, gpt-4o)"),
        };
        // llama.cpp tokenizes `inkling2` words found whole in the vocabulary without merging
        let ignore_merges = pre == "inkling2";
        let tokens = self
            .meta
            .get("tokenizer.ggml.tokens")
            .and_then(Meta::as_array)
            .context("tokenizer.ggml.tokens")?;
        let tok_id = |t: &Option<String>| t.as_deref().and_then(|t| self.token_id(t));
        let types = self.meta.get("tokenizer.ggml.token_type").and_then(Meta::as_array);
        let mut vocab = serde_json::Map::with_capacity(tokens.len());
        let mut added = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let t = t.as_str().context("token is not a string")?;
            // 1 normal, 3 control, 4 user defined, 5 unused
            let ty = types.and_then(|a| a.get(i)).and_then(Meta::as_u64).unwrap_or(1);
            // added tokens stay in the BPE vocabulary too: merges may produce them (LFM2 marks
            // a few plain words, e.g. `python`, as control tokens)
            vocab.insert(t.to_string(), json!(i));
            if ty != 1 {
                // llama.cpp marks every added token of some vocabularies control (LFM2's
                // `<think>` too): only `<|...|>` markers and unused slots are special, so
                // reasoning tags and words stay in the decoded text
                let special = ty == 5 || ty == 3 && t.starts_with("<|") && t.ends_with("|>");
                added.push(json!({
                    "id": i, "content": t, "single_word": false, "lstrip": false, "rstrip": false,
                    "normalized": false, "special": special,
                }));
            }
        }
        let merges: Vec<Value> = self
            .meta
            .get("tokenizer.ggml.merges")
            .and_then(Meta::as_array)
            .context("tokenizer.ggml.merges")?
            .iter()
            .filter_map(|m| m.as_str().map(|s| json!(s)))
            .collect();
        let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        // `add_bos_token` (LFM2): plain prompts start with BOS, as llama.cpp tokenizes them
        let bos = self
            .meta
            .get("tokenizer.ggml.add_bos_token")
            .is_some_and(|b| matches!(b, Meta::B(true)))
            .then(|| self.special_token("bos"))
            .flatten();
        let post_processor = match (&bos, tok_id(&bos)) {
            (Some(b), Some(id)) => json!({"type": "Sequence", "processors": [
                byte_level,
                {"type": "TemplateProcessing",
                 "single": [{"SpecialToken": {"id": b, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
                 "pair": [{"SpecialToken": {"id": b, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                          {"SpecialToken": {"id": b, "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}],
                 "special_tokens": {b: {"id": b, "ids": [id], "tokens": [b]}}},
            ]}),
            _ => byte_level.clone(),
        };
        Ok(json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": if nfc { json!({"type": "NFC"}) } else { Value::Null },
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false},
                byte_level,
            ]},
            "post_processor": post_processor,
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": ignore_merges,
                "vocab": vocab, "merges": merges,
            },
        }))
    }
}

/// The HF name of LFM2 GGUF tensor `name`.
fn hf_name_lfm2(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "token_embd_norm.weight" => return Some("model.embedding_norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        _ => {}
    }
    let (idx, tail) = name.strip_prefix("blk.")?.split_once('.')?;
    let idx: usize = idx.parse().ok()?;
    let sub = match tail {
        "attn_norm.weight" => "operator_norm.weight",
        "ffn_norm.weight" => "ffn_norm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.out_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_layernorm.weight",
        "attn_k_norm.weight" => "self_attn.k_layernorm.weight",
        "ffn_gate.weight" => "feed_forward.w1.weight",
        "ffn_up.weight" => "feed_forward.w3.weight",
        "ffn_down.weight" => "feed_forward.w2.weight",
        "shortconv.in_proj.weight" => "conv.in_proj.weight",
        "shortconv.conv.weight" => "conv.conv.weight",
        "shortconv.out_proj.weight" => "conv.out_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{idx}.{sub}"))
}

/// The HF name of GGUF tensor `name` (architecture `qwen35`); blocks from `layers` on are the
/// MTP head (`mtp.*`).
fn hf_name(name: &str, layers: usize) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (idx, tail) = rest.split_once('.')?;
    let idx: usize = idx.parse().ok()?;
    let sub = match tail {
        "attn_norm.weight" => "input_layernorm.weight",
        "post_attention_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "attn_qkv.weight" => "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight" => "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight" => "linear_attn.in_proj_a.weight",
        "ssm_beta.weight" => "linear_attn.in_proj_b.weight",
        "ssm_conv1d.weight" => "linear_attn.conv1d.weight",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_a" => "linear_attn.A_log",
        "ssm_norm.weight" => "linear_attn.norm.weight",
        "ssm_out.weight" => "linear_attn.out_proj.weight",
        "nextn.eh_proj.weight" => return Some("mtp.fc.weight".into()),
        "nextn.enorm.weight" => return Some("mtp.pre_fc_norm_embedding.weight".into()),
        "nextn.hnorm.weight" => return Some("mtp.pre_fc_norm_hidden.weight".into()),
        "nextn.shared_head_norm.weight" => return Some("mtp.norm.weight".into()),
        _ => return None,
    };
    Some(if idx >= layers {
        format!("mtp.layers.{}.{sub}", idx - layers)
    } else {
        format!("model.layers.{idx}.{sub}")
    })
}

/// An HF tensor that is a piece of, or is assembled from, GGUF tensors (`qwen4exp`, whose
/// converter merges projections that read the same input and stacks the experts).
#[derive(Clone, Debug)]
enum Derived {
    /// Rows `start..start + len` of a GGUF tensor viewed as `[rows, last dim]` (leading dims
    /// flattened): one expert of a stack, one projection of a merged weight.
    Rows { g: String, start: usize, len: usize },
    /// GGUF tensors joined along the rows (the indexer's q and k projections).
    Concat(Vec<String>),
    /// A GGUF tensor with another shape (the PLE conv taps, the shared-expert gate).
    Reshape { g: String, shape: Vec<usize> },
    /// Columns `start..start + len` of a 2-D GGUF tensor (the MTP head's `eh_proj`, which
    /// joins `fc_embedding` and `fc_hidden` along the input dimension).
    Cols { g: String, start: usize, len: usize },
}

/// The model geometry `qwen4exp` names need: merged-weight split points.
#[derive(Clone)]
struct Q4Geo {
    layers: usize,
    hidden: usize,
    conv_dim: usize,
    v_dim: usize,
    v_heads: usize,
    hc: usize,
    hc_lowrank: usize,
    experts: usize,
    ple_layer: Option<usize>,
}

impl Q4Geo {
    fn new(g: &Gguf) -> Result<Self> {
        let state = g.usize_key("ssm.state_size")?;
        let k_heads = g.usize_key("ssm.group_count")?;
        let v_heads = g.usize_key("ssm.time_step_rank")?;
        let v_dim = g.usize_key("ssm.inner_size")?;
        if v_dim != state * v_heads {
            bail!("qwen4exp: ssm.inner_size {v_dim} is not state_size x time_step_rank");
        }
        Ok(Self {
            layers: g.usize_key("block_count")? - g.nextn_layers(),
            hidden: g.usize_key("embedding_length")?,
            conv_dim: 2 * state * k_heads + v_dim,
            v_dim,
            v_heads,
            hc: g.usize_key("hyper_connection.count")?,
            hc_lowrank: g.usize_key("hyper_connection.low_rank")?,
            experts: g.usize_key("expert_count")?,
            ple_layer: g
                .key("ple.layers")
                .and_then(Meta::as_array)
                .and_then(|a| a.first())
                .and_then(Meta::as_u64)
                .map(|x| x as usize),
        })
    }
}

/// The HF names `qwen4exp` tensor `name` (shape `shape`) serves: whole (`Ok`) or derived.
fn hf_names_qwen4exp(name: &str, shape: &[usize], geo: &Q4Geo) -> Vec<(String, Option<Derived>)> {
    let whole = |hf: String| vec![(hf, None)];
    let rows = |hf: String, start: usize, len: usize| (hf, Some(Derived::Rows { g: name.to_string(), start, len }));
    match name {
        "token_embd.weight" => return whole("model.embed_tokens.weight".into()),
        "output.weight" => return whole("lm_head.weight".into()),
        "output_hc_norm.weight" => return whole("model.hyper_connection_mixer.hc_norm.weight".into()),
        "output_hc_down.weight" => return whole("model.hyper_connection_mixer.input_mix_weight_down.weight".into()),
        "output_hc_up.weight" => return whole("model.hyper_connection_mixer.input_mix_weight_up.weight".into()),
        "per_layer_token_embd.weight" => {
            return match geo.ple_layer {
                Some(l) => whole(format!("model.layers.{l}.ple.ple_embedding.ngram_embedding.weight")),
                None => vec![],
            }
        }
        _ => {}
    }
    let Some((idx, tail)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return vec![];
    };
    let Ok(idx) = idx.parse::<usize>() else {
        return vec![];
    };
    if idx >= geo.layers {
        // the MTP head (NextN block): HF `mtp.*`, its decoder layer `mtp.layers.0`
        if idx > geo.layers {
            return vec![];
        }
        let cols = |hf: &str, start: usize| (hf.to_string(), Some(Derived::Cols { g: name.to_string(), start, len: geo.hidden }));
        let mixer = |part: &str| whole(format!("mtp.hyper_connection_mixer.{part}.weight"));
        return match tail {
            "nextn.eh_proj.weight" => vec![cols("mtp.fc_embedding.weight", 0), cols("mtp.fc_hidden.weight", geo.hidden)],
            "nextn.enorm.weight" => whole("mtp.pre_fc_norm_embedding.weight".into()),
            "nextn.hnorm.weight" => whole("mtp.pre_fc_norm_hidden.weight".into()),
            "nextn.hc_head_norm.weight" => mixer("hc_norm"),
            "nextn.hc_head_down.weight" => mixer("input_mix_weight_down"),
            "nextn.hc_head_up.weight" => mixer("input_mix_weight_up"),
            t if t.starts_with("nextn.") => vec![],
            _ => {
                // the decoder layer: the main layers' mapping under the head's prefix
                let main = Q4Geo { layers: geo.layers + 1, ..geo.clone() };
                let from = format!("model.layers.{idx}.");
                hf_names_qwen4exp(name, shape, &main)
                    .into_iter()
                    .filter_map(|(hf, d)| Some((format!("mtp.layers.0.{}", hf.strip_prefix(&from)?), d)))
                    .collect()
            }
        };
    }
    let p = format!("model.layers.{idx}");
    let hc = |which: &str, part: &str| format!("{p}.{which}_hyper_connection.{part}.weight");
    let lr = geo.hc_lowrank;
    let rows_per = |n: usize| shape.iter().rev().skip(1).product::<usize>() / n.max(1);
    let sub = match tail {
        "hc_attn_norm.weight" => hc("attn", "hc_norm"),
        "hc_ffn_norm.weight" => hc("mlp", "hc_norm"),
        "hc_attn_up.weight" => hc("attn", "input_mix_weight_up"),
        "hc_ffn_up.weight" => hc("mlp", "input_mix_weight_up"),
        "hc_attn_down.weight" => hc("attn", "input_mix_weight_down"),
        "hc_ffn_down.weight" => hc("mlp", "input_mix_weight_down"),
        "hc_attn_inject.weight" => hc("attn", "block_inject_weight"),
        "hc_ffn_inject.weight" => hc("mlp", "block_inject_weight"),
        "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => {
            let which = if tail.starts_with("hc_attn") { "attn" } else { "mlp" };
            return vec![
                rows(hc(which, "input_mix_weight_down"), 0, lr),
                rows(hc(which, "block_inject_weight"), lr, geo.hc),
            ];
        }
        "attn_qkv_gate.weight" => {
            return vec![
                rows(format!("{p}.linear_attn.in_proj_qkv.weight"), 0, geo.conv_dim),
                rows(format!("{p}.linear_attn.in_proj_z.weight"), geo.conv_dim, geo.v_dim),
            ];
        }
        "ssm_beta_alpha.weight" => {
            return vec![
                rows(format!("{p}.linear_attn.in_proj_b.weight"), 0, geo.v_heads),
                rows(format!("{p}.linear_attn.in_proj_a.weight"), geo.v_heads, geo.v_heads),
            ];
        }
        "indexer.q_proj.weight" => {
            let k = format!("blk.{idx}.indexer.k_proj.weight");
            return vec![(
                format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                Some(Derived::Concat(vec![name.to_string(), k])),
            )];
        }
        "indexer.k_proj.weight" => return vec![],
        "indexer.q_norm.weight" => format!("{p}.self_attn.indexer.q_layernorm.weight"),
        "indexer.k_norm.weight" => format!("{p}.self_attn.indexer.k_layernorm.weight"),
        "ple_key.weight" => format!("{p}.ple.key_proj.weight"),
        "ple_value.weight" => format!("{p}.ple.value_proj.weight"),
        "ple_norm_key.weight" => format!("{p}.ple.norm_key.weight"),
        "ple_norm_query.weight" => format!("{p}.ple.norm_query.weight"),
        "ple_norm_conv.weight" => format!("{p}.ple.norm_conv.weight"),
        "ple_conv1d.weight" => {
            let (&k, lead) = shape.split_last().unwrap_or((&0, &[]));
            return vec![(
                format!("{p}.ple.conv1d.weight"),
                Some(Derived::Reshape { g: name.into(), shape: vec![lead.iter().product(), 1, k] }),
            )];
        }
        "ffn_gate_inp.weight" => format!("{p}.mlp.gate.weight"),
        "ffn_gate_inp_shexp.weight" => {
            return vec![(
                format!("{p}.mlp.shared_expert_gate.weight"),
                Some(Derived::Reshape { g: name.into(), shape: vec![1, shape.iter().product()] }),
            )];
        }
        "ffn_gate_shexp.weight" => format!("{p}.mlp.shared_expert.gate_proj.weight"),
        "ffn_up_shexp.weight" => format!("{p}.mlp.shared_expert.up_proj.weight"),
        "ffn_down_shexp.weight" => format!("{p}.mlp.shared_expert.down_proj.weight"),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
            let proj = &tail[4..tail.len() - "_exps.weight".len()];
            let n = rows_per(geo.experts);
            return (0..geo.experts)
                .map(|e| rows(format!("{p}.mlp.experts.{e}.{proj}_proj.weight"), e * n, n))
                .collect();
        }
        "ffn_gate_up_exps.weight" => {
            let n = rows_per(geo.experts) / 2;
            return (0..geo.experts)
                .flat_map(|e| {
                    [
                        rows(format!("{p}.mlp.experts.{e}.gate_proj.weight"), 2 * e * n, n),
                        rows(format!("{p}.mlp.experts.{e}.up_proj.weight"), (2 * e + 1) * n, n),
                    ]
                })
                .collect();
        }
        _ => return hf_name(name, geo.layers).map(whole).unwrap_or_default(),
    };
    whole(sub)
}

/// `qwen4exp` stores these RMSNorm weights as `1 + w` (llama.cpp's converter folds the
/// zero-centred gammas; the Gated DeltaNet norm is stored as is).
fn qwen4exp_offset_norm(gguf_name: &str) -> bool {
    (gguf_name.ends_with("norm.weight") && !gguf_name.ends_with("ssm_norm.weight")) || gguf_name.contains(".ple_norm_")
}

#[inline]
fn f16_at(b: &[u8], i: usize) -> f32 {
    half::f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

/// Scale and min of sub-block `j` (0..8) from a Q4_K block's 12 packed bytes.
#[inline]
pub fn q4k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Decode Q4_K blocks (`src.len() / 144` of them) into `dst`.
pub fn dequant_q4k(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(Q4K_BLOCK).zip(dst.chunks_exact_mut(QK_K)) {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let (scales, qs) = (&blk[4..16], &blk[16..]);
        for pair in 0..4 {
            let (s1, m1) = q4k_scale_min(2 * pair, scales);
            let (s2, m2) = q4k_scale_min(2 * pair + 1, scales);
            let (d1, mm1) = (d * s1 as f32, dmin * m1 as f32);
            let (d2, mm2) = (d * s2 as f32, dmin * m2 as f32);
            let q = &qs[32 * pair..32 * pair + 32];
            let o = &mut out[64 * pair..64 * pair + 64];
            for l in 0..32 {
                o[l] = d1 * (q[l] & 0xF) as f32 - mm1;
                o[l + 32] = d2 * (q[l] >> 4) as f32 - mm2;
            }
        }
    }
}

/// Decode Q5_K blocks (`src.len() / 176` of them) into `dst`: Q4_K's scales, plus bit `2p`
/// (low nibble) or `2p + 1` (high nibble) of `qh[l]` as each code's fifth bit.
pub fn dequant_q5k(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(Q5K_BLOCK).zip(dst.chunks_exact_mut(QK_K)) {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let (scales, qh, qs) = (&blk[4..16], &blk[16..48], &blk[48..]);
        for pair in 0..4 {
            let (s1, m1) = q4k_scale_min(2 * pair, scales);
            let (s2, m2) = q4k_scale_min(2 * pair + 1, scales);
            let (d1, mm1) = (d * s1 as f32, dmin * m1 as f32);
            let (d2, mm2) = (d * s2 as f32, dmin * m2 as f32);
            let q = &qs[32 * pair..32 * pair + 32];
            let o = &mut out[64 * pair..64 * pair + 64];
            for l in 0..32 {
                let h1 = ((qh[l] >> (2 * pair)) & 1) << 4;
                let h2 = ((qh[l] >> (2 * pair + 1)) & 1) << 4;
                o[l] = d1 * ((q[l] & 0xF) | h1) as f32 - mm1;
                o[l + 32] = d2 * ((q[l] >> 4) | h2) as f32 - mm2;
            }
        }
    }
}

/// Decode IQ4_NL blocks (`src.len() / 18` of them) into `dst`.
pub fn dequant_iq4nl(src: &[u8], dst: &mut [f32]) {
    for (blk, out) in src.chunks_exact(IQ4_NL_BLOCK).zip(dst.chunks_exact_mut(QK4_NL)) {
        let d = f16_at(blk, 0);
        for (j, &q) in blk[2..].iter().enumerate() {
            out[j] = d * IQ4_NL_VALUES[(q & 0xF) as usize] as f32;
            out[j + 16] = d * IQ4_NL_VALUES[(q >> 4) as usize] as f32;
        }
    }
}

/// Decode super-blocks of an IQ kind into `dst`: as stored in a file (`file`) or in memory.
fn dequant_iq(kind: KKind, file: bool, src: &[u8], dst: &mut [f32]) {
    let (stride, at) = match kind {
        KKind::Iq4Xs => (IQ4XS_BLOCK, 4),
        KKind::Iq3Xxs if file => (IQ3XXS_FILE_BLOCK, 2),
        KKind::Iq3S if file => (IQ3S_FILE_BLOCK, 2),
        _ => (kind.block_bytes(), 4),
    };
    // weights `4g..4g + 4` of a sub-block: a grid entry and its 4 sign bits
    let put = |o: &mut [f32], s: f32, entry: u16, values: &[u8; 8], signs: u8| {
        for (j, v) in o.iter_mut().enumerate() {
            let m = values[(entry >> (4 * j)) as usize & 7] as f32;
            *v = s * if signs >> j & 1 == 1 { -m } else { m };
        }
    };
    for (blk, out) in src.chunks_exact(stride).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 0);
        let b = &blk[at..];
        for (sb, o) in out.chunks_exact_mut(32).enumerate() {
            let nibble = |bytes: &[u8]| bytes[sb / 2] >> (4 * (sb % 2)) & 15;
            match kind {
                KKind::Iq4Xs => {
                    let high = u16::from_le_bytes([blk[2], blk[3]]) >> (2 * sb) & 3;
                    let s = d * (nibble(b) as i32 + 16 * high as i32 - 32) as f32;
                    for (j, &q) in b[4 + 16 * sb..][..16].iter().enumerate() {
                        o[j] = s * IQ4_NL_VALUES[(q & 15) as usize] as f32;
                        o[j + 16] = s * IQ4_NL_VALUES[(q >> 4) as usize] as f32;
                    }
                }
                KKind::Iq3Xxs => {
                    let aux = u32::from_le_bytes(b[64 + 4 * sb..][..4].try_into().unwrap());
                    let s = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for (g, o) in o.chunks_exact_mut(4).enumerate() {
                        // seven stored signs per 8 weights, the eighth makes their number even
                        let s7 = (aux >> (7 * (g / 2)) & 127) as u8;
                        let signs = s7 | ((s7.count_ones() as u8 & 1) << 7);
                        put(o, s, IQ3XXS_GRID[b[8 * sb + g] as usize], &IQ3XXS_VALUES, signs >> (4 * (g % 2)));
                    }
                }
                _ => {
                    let s = d * (1 + 2 * nibble(&b[104..])) as f32;
                    for (g, o) in o.chunks_exact_mut(4).enumerate() {
                        let i = b[8 * sb + g] as usize | (b[64 + sb] as usize >> g & 1) << 8;
                        put(o, s, IQ3S_GRID[i], &IQ3S_VALUES, b[72 + 4 * sb + g / 2] >> (4 * (g % 2)));
                    }
                }
            }
        }
    }
}

/// IQ3 blocks as stored in a file with 2 bytes of padding after `d`.
fn pad_iq3(file: &[u8], block: usize) -> Vec<u8> {
    let mut out = vec![0u8; file.len() / (block - 2) * block];
    out.par_chunks_mut(block).zip(file.par_chunks(block - 2)).for_each(|(o, s)| {
        o[..2].copy_from_slice(&s[..2]);
        o[4..].copy_from_slice(&s[2..]);
    });
    out
}

/// Decode `n` values of type `ty` stored in `bytes` (one row or a whole tensor) into `dst`.
pub fn decode_into(ty: GgmlType, bytes: &[u8], dst: &mut [f32]) -> Result<()> {
    let n = dst.len();
    let block = match ty {
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs | GgmlType::Iq3Xxs | GgmlType::Iq3S => QK_K,
        GgmlType::Q8_0 | GgmlType::Iq4Nl => 32,
        GgmlType::Nvfp4 => QK_NVFP4,
        _ => 1,
    };
    if n % block != 0 || bytes.len() != ty.bytes(n) {
        bail!("{ty:?}: {} bytes for {n} values", bytes.len());
    }
    match ty {
        GgmlType::F32 => dst.iter_mut().zip(bytes.chunks_exact(4)).for_each(|(d, c)| *d = f32::from_le_bytes(c.try_into().unwrap())),
        GgmlType::F16 => dst.iter_mut().zip(bytes.chunks_exact(2)).for_each(|(d, c)| *d = half::f16::from_le_bytes([c[0], c[1]]).to_f32()),
        GgmlType::Bf16 => dst.iter_mut().zip(bytes.chunks_exact(2)).for_each(|(d, c)| *d = half::bf16::from_le_bytes([c[0], c[1]]).to_f32()),
        GgmlType::Q8_0 => dequant_q8_0(bytes, dst),
        GgmlType::Q4K => dequant_q4k(bytes, dst),
        GgmlType::Q5K => dequant_q5k(bytes, dst),
        GgmlType::Q6K => dequant_q6k(bytes, dst, Q6K_FILE_BLOCK),
        GgmlType::Iq4Nl => dequant_iq4nl(bytes, dst),
        GgmlType::Iq4Xs => dequant_iq(KKind::Iq4Xs, true, bytes, dst),
        GgmlType::Iq3Xxs => dequant_iq(KKind::Iq3Xxs, true, bytes, dst),
        GgmlType::Iq3S => dequant_iq(KKind::Iq3S, true, bytes, dst),
        GgmlType::Nvfp4 => dequant_nvfp4(bytes, dst),
    }
    Ok(())
}

/// Decode Q6_K blocks of `stride` bytes each (210 in a file, 224 in memory) into `dst`.
pub fn dequant_q6k(src: &[u8], dst: &mut [f32], stride: usize) {
    for (blk, out) in src.chunks_exact(stride).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16_at(blk, 208);
        for half in 0..2 {
            let ql = &blk[64 * half..64 * half + 64];
            let qh = &blk[128 + 32 * half..128 + 32 * half + 32];
            let sc = &blk[192 + 8 * half..192 + 8 * half + 8];
            let o = &mut out[128 * half..128 * half + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// Decode packed K-quant rows (the in-memory layout) to f32 `[rows * cols]`.
fn q8_dense() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CARBON_GGUF_Q8_DENSE").is_ok_and(|v| v == "1"))
}

pub fn dequant_kquant(kind: KKind, data: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    dequant_rows(kind, data, rows, cols, kind.block_bytes())
}

fn dequant_rows(kind: KKind, data: &[u8], rows: usize, cols: usize, stride: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    let row_bytes = cols / QK_K * stride;
    out.par_chunks_mut(cols).zip(data.par_chunks(row_bytes)).for_each(|(o, s)| match kind {
        KKind::Q4K => dequant_q4k(s, o),
        KKind::Q5K => dequant_q5k(s, o),
        KKind::Q6K => dequant_q6k(s, o, stride),
        KKind::Q8 => dequant_q8b(s, o),
        KKind::Iq4Xs | KKind::Iq3Xxs | KKind::Iq3S => dequant_iq(kind, false, s, o),
    });
    out
}

/// Repacked Q8 super-blocks -> f32.
fn dequant_q8b(src: &[u8], dst: &mut [f32]) {
    for (b, o) in src.chunks_exact(Q8B_BLOCK).zip(dst.chunks_exact_mut(QK_K)) {
        for (g, og) in o.chunks_exact_mut(QK8_0).enumerate() {
            let d = half::f16::from_le_bytes([b[2 * g], b[2 * g + 1]]).to_f32();
            for (i, v) in og.iter_mut().enumerate() {
                *v = d * b[16 + g * QK8_0 + i] as i8 as f32;
            }
        }
    }
}

/// GGUF Q8_0 rows (34-byte blocks: f16 scale, 32 i8) -> repacked Q8 super-blocks.
fn repack_q8_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let (file_rb, rb) = (cols / QK8_0 * Q8_0_BLOCK, cols / QK_K * Q8B_BLOCK);
    let mut out = vec![0u8; rows * rb];
    out.par_chunks_mut(rb).zip(src.par_chunks(file_rb)).for_each(|(o, s)| {
        for (ob, sb) in o.chunks_exact_mut(Q8B_BLOCK).zip(s.chunks_exact(8 * Q8_0_BLOCK)) {
            for (g, blk) in sb.chunks_exact(Q8_0_BLOCK).enumerate() {
                ob[2 * g..2 * g + 2].copy_from_slice(&blk[..2]);
                ob[16 + g * QK8_0..16 + (g + 1) * QK8_0].copy_from_slice(&blk[2..]);
            }
        }
    });
    out
}

/// f32 rows `[rows, cols]` (cols a multiple of 256) quantized to Q8_0 in the repacked layout
/// (`KKind::Q8`): per 256 weights 8 f16 scales (max |w| / 127 per 32), then the 256 codes.
pub fn quantize_q8_repacked(w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let rb = cols / QK_K * Q8B_BLOCK;
    let mut out = vec![0u8; rows * rb];
    out.par_chunks_mut(rb).zip(w.par_chunks(cols)).for_each(|(o, r)| {
        for (ob, sb) in o.chunks_exact_mut(Q8B_BLOCK).zip(r.chunks_exact(QK_K)) {
            for (g, grp) in sb.chunks_exact(QK8_0).enumerate() {
                let d = half::f16::from_f32(grp.iter().fold(0f32, |m, &x| m.max(x.abs())) / 127.0);
                ob[2 * g..2 * g + 2].copy_from_slice(&d.to_le_bytes());
                let inv = if d.to_f32() > 0.0 { 1.0 / d.to_f32() } else { 0.0 };
                for (i, &x) in grp.iter().enumerate() {
                    ob[16 + g * QK8_0 + i] = ((x * inv).round().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
        }
    });
    out
}

/// Decode Q8_0 blocks (`src.len() / 34` of them) into `dst`.
/// UE4M3 scale byte -> f32 (llama.cpp `ggml_ue4m3_to_fp32` without its 0.5, which goes with the
/// doubled E2M1 table): plain E4M3 with the sign bit clear, 0x7F (NaN) read as 0.
pub fn ue4m3(b: u8) -> f32 {
    if b == 0 || b == 0x7F {
        return 0.0;
    }
    let (e, m) = ((b >> 3) & 15, b & 7);
    if e == 0 {
        m as f32 * (2f32).powi(-9)
    } else {
        (1.0 + m as f32 / 8.0) * (2f32).powi(e as i32 - 7)
    }
}

/// GGUF NVFP4 blocks -> f32 (per-tensor scales are applied by the caller).
pub fn dequant_nvfp4(src: &[u8], dst: &mut [f32]) {
    for (b, out) in src.chunks_exact(NVFP4_BLOCK).zip(dst.chunks_exact_mut(QK_NVFP4)) {
        for s in 0..4 {
            let d = ue4m3(b[s]);
            for j in 0..8 {
                let q = b[4 + s * 8 + j];
                out[s * 16 + j] = crate::weights::E2M1[(q & 15) as usize] * d;
                out[s * 16 + j + 8] = crate::weights::E2M1[(q >> 4) as usize] * d;
            }
        }
    }
}

pub fn dequant_q8_0(src: &[u8], dst: &mut [f32]) {
    dst.par_chunks_mut(QK8_0).zip(src.par_chunks(Q8_0_BLOCK)).for_each(|(out, blk)| {
        let d = f16_at(blk, 0);
        for (o, &q) in out.iter_mut().zip(&blk[2..]) {
            *o = d * (q as i8) as f32;
        }
    });
}

/// Q6_K blocks as stored in a file, padded to the in-memory block size.
fn pad_q6k(file: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; file.len() / Q6K_FILE_BLOCK * Q6K_BLOCK];
    out.par_chunks_mut(Q6K_BLOCK)
        .zip(file.par_chunks(Q6K_FILE_BLOCK))
        .for_each(|(o, s)| o[..Q6K_FILE_BLOCK].copy_from_slice(s));
    out
}

/// A GGUF file's tensors under their HF names.
pub struct GgufSource {
    gguf: Gguf,
    /// `qwen35`: the converter's norm / A_log rewrites are undone on load.
    qwen35: bool,
    /// `qwen4exp`: as `qwen35`, with derived tensors and its own set of offset norms.
    qwen4exp: bool,
    /// HF name -> GGUF name
    names: HashMap<String, String>,
    /// HF names cut out of or assembled from GGUF tensors.
    derived: HashMap<String, Derived>,
    /// The projector file and its HF name -> GGUF name map (`model.visual.*`).
    vision: Option<(Gguf, HashMap<String, String>)>,
}

impl GgufSource {
    pub fn open(path: &Path) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        check_arch(gguf.arch())?;
        let qwen35 = gguf.arch() == "qwen35";
        let qwen4exp = gguf.arch() == "qwen4exp";
        let layers = gguf.usize_key("block_count")? - gguf.nextn_layers();
        let mut names = HashMap::with_capacity(gguf.tensors.len());
        let mut derived = HashMap::new();
        if qwen4exp {
            let geo = Q4Geo::new(&gguf)?;
            let mut skipped_mtp = false;
            for (name, info) in &gguf.tensors {
                let served = hf_names_qwen4exp(name, &info.shape, &geo);
                if served.is_empty() {
                    let mtp = name.strip_prefix("blk.").and_then(|r| r.split_once('.')).and_then(|(i, _)| i.parse::<usize>().ok()).is_some_and(|i| i >= layers);
                    if name.ends_with("indexer.k_proj.weight") {
                        // served joined with its q projection
                    } else if mtp {
                        skipped_mtp = true;
                    } else if !name.starts_with("indexer.") {
                        tracing::warn!("GGUF tensor '{name}' has no known role, ignored");
                    }
                }
                for (hf, d) in served {
                    match d {
                        Some(d) => {
                            derived.insert(hf, d);
                        }
                        None => {
                            names.insert(hf, name.clone());
                        }
                    }
                }
            }
            if skipped_mtp {
                tracing::info!("the GGUF has more NextN blocks than the one MTP head served");
            }
        }
        for name in gguf.tensors.keys().filter(|_| !qwen4exp) {
            // inkling2: the model loads its tensors under their GGUF names
            let hf = if qwen35 {
                hf_name(name, layers)
            } else if gguf.arch().starts_with("inkling2") {
                Some(name.clone())
            } else {
                hf_name_lfm2(name)
            };
            match hf {
                Some(hf) => {
                    names.insert(hf, name.clone());
                }
                None => tracing::warn!("GGUF tensor '{name}' has no known role, ignored"),
            }
        }
        let vision = match find_mmproj(path) {
            Some(mm) => {
                let proj = Gguf::open(&mm)?;
                let mut map = HashMap::with_capacity(proj.tensors.len());
                for name in proj.tensors.keys() {
                    // inkling2v: the tower reads the projector's tensors by their GGUF names
                    if proj.projector_type() == "inkling2v" {
                        continue;
                    }
                    match hf_vision_name(name) {
                        Some(hf) => {
                            map.insert(hf, name.clone());
                        }
                        None if name == "v.patch_embd.weight.1" => {}
                        None => tracing::warn!("projector tensor '{name}' has no known role, ignored"),
                    }
                }
                Some((proj, map))
            }
            None => None,
        };
        Ok(Self { gguf, qwen35, qwen4exp, names, derived, vision })
    }

    /// f32 values of rows `start..start + len` of GGUF tensor `g` (leading dims flattened).
    fn decode_rows(&self, g: &str, start: usize, len: usize) -> Result<(Vec<f32>, usize)> {
        let info = self.gguf.tensors.get(g).with_context(|| format!("GGUF tensor '{g}' is missing"))?;
        let cols = *info.shape.last().context("scalar tensor")?;
        let rows = info.elems() / cols.max(1);
        if start + len > rows {
            bail!("rows {start}..{} of '{g}' ({rows} rows)", start + len);
        }
        let rb = info.ty.bytes(cols);
        let bytes = &self.gguf.bytes(info)[start * rb..(start + len) * rb];
        let mut out = vec![0f32; len * cols];
        out.par_chunks_mut(cols).zip(bytes.par_chunks(rb)).try_for_each(|(o, b)| decode_into(info.ty, b, o))?;
        Ok((out, cols))
    }

    fn load_derived(&self, name: &str, d: &Derived) -> Result<Tensor> {
        Ok(match d {
            Derived::Rows { g, start, len } => {
                let (data, cols) = self.decode_rows(g, *start, *len)?;
                Tensor::from_vec(data, (*len, cols), &Device::Cpu)?
            }
            Derived::Concat(parts) => {
                let mut all = Vec::new();
                let mut cols = None;
                let mut rows = 0;
                for g in parts {
                    let info = self.gguf.tensors.get(g).with_context(|| format!("'{name}': GGUF tensor '{g}' is missing"))?;
                    let c = *info.shape.last().context("scalar tensor")?;
                    let n = info.elems() / c;
                    if cols.is_some_and(|x| x != c) {
                        bail!("'{name}': joined tensors differ in width");
                    }
                    cols = Some(c);
                    all.extend(self.decode_rows(g, 0, n)?.0);
                    rows += n;
                }
                Tensor::from_vec(all, (rows, cols.unwrap_or(0)), &Device::Cpu)?
            }
            Derived::Cols { g, start, len } => {
                let info = self.gguf.tensors.get(g).with_context(|| format!("'{name}': GGUF tensor '{g}' is missing"))?;
                let cols = *info.shape.last().context("scalar tensor")?;
                let rows = info.elems() / cols;
                let all = Tensor::from_vec(self.decode_rows(g, 0, rows)?.0, (rows, cols), &Device::Cpu)?;
                all.narrow(1, *start, *len)?.contiguous()?
            }
            Derived::Reshape { g, shape } => {
                let info = &self.gguf.tensors[g];
                let cols = *info.shape.last().context("scalar tensor")?;
                let mut data = self.decode_rows(g, 0, info.elems() / cols)?.0;
                self.fix_values(g, name, &mut data);
                Tensor::from_vec(data, shape.as_slice(), &Device::Cpu)?
            }
        })
    }

    /// Undo the converter's value rewrites (see the module docs) of GGUF tensor `g`, served as
    /// HF tensor `name`.
    fn fix_values(&self, g: &str, name: &str, data: &mut [f32]) {
        let norm = if self.qwen4exp {
            qwen4exp_offset_norm(g)
        } else {
            self.qwen35 && name.ends_with("norm.weight") && !name.ends_with("linear_attn.norm.weight")
        };
        if norm {
            data.iter_mut().for_each(|x| *x -= 1.0);
        } else if (self.qwen35 || self.qwen4exp) && name.ends_with(".A_log") {
            data.iter_mut().for_each(|x| *x = (-*x).ln());
        }
    }

    /// `(tensor, first row, rows)` of HF tensor `name` when it is a packed K-quant matrix the
    /// kernels read (whole 2-D tensors and row ranges of stacks / merged weights).
    fn kquant_span(&self, name: &str) -> Option<(&TensorInfo, usize, usize)> {
        let (info, start, rows) = match self.derived.get(name) {
            Some(Derived::Rows { g, start, len }) => (&self.gguf.tensors[g], *start, *len),
            Some(_) => return None,
            None => {
                let info = &self.gguf.tensors[self.names.get(name)?];
                if info.shape.len() != 2 {
                    return None;
                }
                (info, 0, info.shape[0])
            }
        };
        let cols = *info.shape.last()?;
        (Self::kkind(info.ty).is_some() && cols % QK_K == 0).then_some((info, start, rows))
    }

    /// The packed K-quant format of GGUF type `ty`, if the kernels read it.
    fn kkind(ty: GgmlType) -> Option<KKind> {
        match ty {
            GgmlType::Q4K => Some(KKind::Q4K),
            GgmlType::Q5K => Some(KKind::Q5K),
            GgmlType::Q6K => Some(KKind::Q6K),
            GgmlType::Iq4Xs => Some(KKind::Iq4Xs),
            GgmlType::Iq3Xxs => Some(KKind::Iq3Xxs),
            GgmlType::Iq3S => Some(KKind::Iq3S),
            // CARBON_GGUF_Q8_DENSE=1: serve Q8_0 projections as dense (bf16) weights
            GgmlType::Q8_0 if !q8_dense() => Some(KKind::Q8),
            _ => None,
        }
    }

    /// A projector tensor (`model.visual.*`) as stored; the patch embedding's temporal slices
    /// `[hidden, C, P, P]` are joined into the Conv3d weight `[hidden, C, T, P, P]`.
    fn load_vision(&self, name: &str) -> Result<Tensor> {
        let (proj, map) = self.vision.as_ref().context("no projector file")?;
        let g = map.get(name).ok_or_else(|| anyhow!("weight '{name}' is not in the projector file"))?;
        let info = &proj.tensors[g];
        let data = plain_f32(proj.bytes(info), info.ty).with_context(|| format!("projector tensor '{g}'"))?;
        if g == "v.patch_embd.weight" {
            if let Some(second) = proj.tensors.get("v.patch_embd.weight.1") {
                let &[h, c, p, q] = info.shape.as_slice() else {
                    bail!("projector patch embedding has shape {:?}", info.shape);
                };
                if second.shape != info.shape {
                    bail!("projector patch embedding slices differ in shape");
                }
                let other = plain_f32(proj.bytes(second), second.ty)?;
                let plane = p * q;
                let mut joined = Vec::with_capacity(2 * data.len());
                for (a, b) in data.chunks_exact(plane).zip(other.chunks_exact(plane)) {
                    joined.extend_from_slice(a);
                    joined.extend_from_slice(b);
                }
                return Ok(Tensor::from_vec(joined, (h, c, 2, p, q), &Device::Cpu)?);
            }
        }
        Ok(Tensor::from_vec(data, info.shape.as_slice(), &Device::Cpu)?)
    }

    fn info(&self, name: &str) -> Result<&TensorInfo> {
        let g = self.names.get(name).ok_or_else(|| anyhow!("weight '{name}' is not in the GGUF file"))?;
        Ok(&self.gguf.tensors[g])
    }
}

/// The values of an unquantized tensor.
fn plain_f32(bytes: &[u8], ty: GgmlType) -> Result<Vec<f32>> {
    Ok(match ty {
        GgmlType::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        GgmlType::F16 => bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        GgmlType::Bf16 => bytes.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        _ => {
            bail!("quantized projector tensors are not supported")
        }
    })
}

impl GgufSource {
    /// The parsed file (models that read GGUF tensors as stored).
    pub fn file(&self) -> &Gguf {
        &self.gguf
    }
}

impl WeightSource for GgufSource {
    fn gguf(&self) -> Option<&Gguf> {
        Some(&self.gguf)
    }

    fn mmproj(&self) -> Option<&Gguf> {
        self.vision.as_ref().map(|(g, _)| g)
    }

    fn load_raw(&self, name: &str) -> Result<Tensor> {
        if name.starts_with("model.visual.") {
            return self.load_vision(name);
        }
        if let Some(d) = self.derived.get(name) {
            return self.load_derived(name, d);
        }
        let info = self.info(name)?;
        let bytes = self.gguf.bytes(info);
        let n = info.elems();
        let mut data: Vec<f32> = match info.ty {
            GgmlType::Q5K | GgmlType::Iq4Nl | GgmlType::Iq4Xs | GgmlType::Iq3Xxs | GgmlType::Iq3S => {
                let g = &self.names[name];
                let cols = *info.shape.last().context("scalar tensor")?;
                let mut v = self.decode_rows(g, 0, n / cols)?.0;
                self.fix_values(g, name, &mut v);
                return Ok(Tensor::from_vec(v, info.shape.as_slice(), &Device::Cpu)?);
            }
            GgmlType::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            GgmlType::F16 => bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            GgmlType::Bf16 => bytes.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            GgmlType::Q8_0 => {
                if n % QK8_0 != 0 {
                    bail!("Q8_0 tensor '{name}' has {n} elements, not a multiple of {QK8_0}");
                }
                let mut out = vec![0f32; n];
                dequant_q8_0(bytes, &mut out);
                out
            }
            GgmlType::Nvfp4 => {
                if n % QK_NVFP4 != 0 {
                    bail!("NVFP4 tensor '{name}' has {n} elements, not a multiple of {QK_NVFP4}");
                }
                let mut out = vec![0f32; n];
                dequant_nvfp4(bytes, &mut out);
                out
            }
            GgmlType::Q4K | GgmlType::Q6K => {
                let cols = *info.shape.last().context("scalar K-quant tensor")?;
                if cols % QK_K != 0 {
                    bail!("K-quant tensor '{name}' has {cols} columns, not a multiple of {QK_K}");
                }
                match info.ty {
                    GgmlType::Q4K => dequant_rows(KKind::Q4K, bytes, n / cols, cols, Q4K_BLOCK),
                    _ => dequant_rows(KKind::Q6K, bytes, n / cols, cols, Q6K_FILE_BLOCK),
                }
            }
        };
        // undo the converter's rewrites (see the module docs)
        let g = self.names[name].clone();
        self.fix_values(&g, name, &mut data);
        Ok(Tensor::from_vec(data, info.shape.as_slice(), &Device::Cpu)?)
    }

    fn load_kquant(&self, name: &str) -> Result<Option<KQuant>> {
        let Some((info, start, rows)) = self.kquant_span(name) else {
            return Ok(None);
        };
        let kind = Self::kkind(info.ty).expect("kquant_span checks the type");
        let cols = *info.shape.last().unwrap();
        let file_rb = info.ty.bytes(cols);
        let bytes = &self.gguf.bytes(info)[start * file_rb..(start + rows) * file_rb];
        let row_bytes = cols / QK_K * kind.block_bytes();
        let data = match kind {
            KKind::Q6K => Tensor::from_vec(pad_q6k(bytes), (rows, row_bytes), &Device::Cpu)?,
            KKind::Iq3Xxs | KKind::Iq3S => Tensor::from_vec(pad_iq3(bytes, kind.block_bytes()), (rows, row_bytes), &Device::Cpu)?,
            KKind::Q8 => Tensor::from_vec(repack_q8_0(bytes, rows, cols), (rows, row_bytes), &Device::Cpu)?,
            _ => Tensor::from_slice(bytes, (rows, row_bytes), &Device::Cpu)?,
        };
        Ok(Some(KQuant { kind, data, rows, cols }))
    }

    fn is_kquant(&self, name: &str) -> bool {
        self.kquant_span(name).is_some()
    }

    fn kquant_bytes_per_weight(&self, name: &str) -> Option<f64> {
        let (info, _, _) = self.kquant_span(name)?;
        Some(Self::kkind(info.ty)?.bytes_per_weight())
    }

    fn contains(&self, name: &str) -> bool {
        self.names.contains_key(name)
            || self.derived.contains_key(name)
            || self.vision.as_ref().is_some_and(|(_, m)| m.contains_key(name))
    }

    fn names(&self) -> Vec<String> {
        self.names
            .keys()
            .chain(self.derived.keys())
            .chain(self.vision.iter().flat_map(|(_, m)| m.keys()))
            .cloned()
            .collect()
    }

    fn row_reader(&self, name: &str) -> Option<Result<crate::weights::RowReader>> {
        let g = self.names.get(name)?;
        let info = &self.gguf.tensors[g];
        if info.shape.len() < 2 {
            return None;
        }
        Some(crate::weights::RowReader::ggml(self.gguf.mapping(info.file), info.offset, info.shape.clone(), info.ty))
    }
}

/// Encode f32 weights as Q4_K blocks (tests and tiny checkpoints; a plain min / max fit per
/// sub-block, not llama.cpp's error-minimising search).
pub fn quantize_q4k(w: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() / QK_K * Q4K_BLOCK);
    for blk in w.chunks_exact(QK_K) {
        let mut scales = [0f32; 8];
        let mut mins = [0f32; 8];
        for (j, sub) in blk.chunks_exact(32).enumerate() {
            let lo = sub.iter().cloned().fold(f32::INFINITY, f32::min).min(0.0);
            let hi = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            scales[j] = (hi - lo) / 15.0;
            mins[j] = -lo;
        }
        let d = scales.iter().cloned().fold(0f32, f32::max) / 63.0;
        let dmin = mins.iter().cloned().fold(0f32, f32::max) / 63.0;
        let (d16, dmin16) = (half::f16::from_f32(d), half::f16::from_f32(dmin));
        let (d, dmin) = (d16.to_f32(), dmin16.to_f32());
        let code = |x: f32, unit: f32| if unit > 0.0 { (x / unit).round().clamp(0.0, 63.0) as u8 } else { 0 };
        let sc: Vec<u8> = scales.iter().map(|&s| code(s, d)).collect();
        let mn: Vec<u8> = mins.iter().map(|&m| code(m, dmin)).collect();
        let mut packed = [0u8; 12];
        for j in 0..8 {
            if j < 4 {
                packed[j] = sc[j];
                packed[j + 4] = mn[j];
            } else {
                packed[j + 4] = (sc[j] & 0xF) | ((mn[j] & 0xF) << 4);
                packed[j - 4] |= (sc[j] >> 4) << 6;
                packed[j] |= (mn[j] >> 4) << 6;
            }
        }
        out.extend_from_slice(&d16.to_le_bytes());
        out.extend_from_slice(&dmin16.to_le_bytes());
        out.extend_from_slice(&packed);
        let mut qs = [0u8; 128];
        for pair in 0..4 {
            for l in 0..32 {
                let q = |j: usize, x: f32| {
                    let (s, m) = (d * sc[j] as f32, dmin * mn[j] as f32);
                    if s > 0.0 { ((x + m) / s).round().clamp(0.0, 15.0) as u8 } else { 0 }
                };
                let lo = q(2 * pair, blk[64 * pair + l]);
                let hi = q(2 * pair + 1, blk[64 * pair + 32 + l]);
                qs[32 * pair + l] = lo | (hi << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Encode f32 weights as Q6_K blocks (tests and tiny checkpoints).
pub fn quantize_q6k(w: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w.len() / QK_K * Q6K_BLOCK);
    for blk in w.chunks_exact(QK_K) {
        let mut scales = [0f32; 16];
        for (j, sub) in blk.chunks_exact(16).enumerate() {
            scales[j] = sub.iter().fold(0f32, |a, x| a.max(x.abs())) / 31.0;
        }
        let d16 = half::f16::from_f32(scales.iter().cloned().fold(0f32, f32::max) / 127.0);
        let d = d16.to_f32();
        let sc: Vec<i8> = scales.iter().map(|&s| if d > 0.0 { (s / d).ceil().clamp(0.0, 127.0) as i8 } else { 0 }).collect();
        let mut codes = [0u8; QK_K];
        for (i, &x) in blk.iter().enumerate() {
            let s = d * sc[i / 16] as f32;
            codes[i] = if s > 0.0 { ((x / s).round().clamp(-32.0, 31.0) as i32 + 32) as u8 } else { 32 };
        }
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for half in 0..2 {
            for l in 0..32 {
                let c = &codes[128 * half..];
                let (q1, q2, q3, q4) = (c[l], c[l + 32], c[l + 64], c[l + 96]);
                ql[64 * half + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                ql[64 * half + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                qh[32 * half + l] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
            }
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        out.extend(sc.iter().map(|&s| s as u8));
        out.extend_from_slice(&d16.to_le_bytes());
        out.extend_from_slice(&[0u8; Q6K_BLOCK - Q6K_FILE_BLOCK]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dumps HF tensors of a real `qwen4exp` file decoded by this loader (raw little-endian f32
    /// per tensor, named in `index.txt`) for comparison with llama.cpp's gguf-py:
    /// `CARBON_TEST_GGUF=<first file> CARBON_TEST_OUT=<dir> cargo test dump_qwen4exp -- --ignored`.
    #[test]
    #[ignore]
    fn dump_qwen4exp() {
        let (Ok(file), Ok(out)) = (std::env::var("CARBON_TEST_GGUF"), std::env::var("CARBON_TEST_OUT")) else {
            return;
        };
        let out = PathBuf::from(out);
        std::fs::create_dir_all(&out).unwrap();
        let src = GgufSource::open(Path::new(&file)).unwrap();
        let mut index = String::new();
        let names = std::env::var("CARBON_TEST_NAMES").unwrap();
        for name in names.split(',') {
            let t = src.load_raw(name).unwrap().to_dtype(candle_core::DType::F32).unwrap();
            let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let fname = name.replace('/', "_");
            std::fs::write(out.join(&fname), bytes).unwrap();
            index += &format!("{name} {:?} kquant={}\n", t.dims(), src.is_kquant(name));
        }
        // a PLE table row through the row reader
        let ple = src.names.keys().find(|n| n.contains("ngram_embedding")).unwrap().clone();
        let r = src.row_reader(&ple).unwrap().unwrap();
        let mut row = vec![0f32; r.shape[1]];
        r.row_into(123_456, &mut row).unwrap();
        std::fs::write(out.join("ple_row_123456"), row.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        index += &format!("ple_row_123456 {:?}\n", r.shape);
        // a packed expert slice against its own decode
        let q = src.load_kquant("model.layers.30.mlp.experts.7.down_proj.weight").unwrap().unwrap();
        let bytes = q.data.flatten_all().unwrap().to_vec1::<u8>().unwrap();
        let w = dequant_kquant(q.kind, &bytes, q.rows, q.cols);
        std::fs::write(out.join("kq_l30_e7_down"), w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        index += &format!("kq_l30_e7_down [{}, {}] {:?}\n", q.rows, q.cols, q.kind);
        let cfg = model_config(Path::new(&file)).unwrap();
        std::fs::write(out.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
        std::fs::write(out.join("index.txt"), index).unwrap();
    }

    #[test]
    fn rope_scaling_from_gguf_keys() {
        let meta: HashMap<String, Meta> = [
            ("rope.scaling.type", Meta::S("yarn".into())),
            ("rope.scaling.factor", Meta::F(4.0)),
            ("rope.scaling.original_context_length", Meta::U(32768)),
            ("rope.scaling.yarn_beta_fast", Meta::F(32.0)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let r = rope_scaling(|k| meta.get(k)).unwrap();
        assert_eq!(r, json!({"rope_type": "yarn", "factor": 4.0,
                             "original_max_position_embeddings": 32768, "beta_fast": 32.0}));
        let none: HashMap<String, Meta> = [("rope.scaling.type".to_string(), Meta::S("none".into()))].into();
        assert!(rope_scaling(|k| none.get(k)).is_none());
    }

    fn weights(n: usize) -> Vec<f32> {
        // deterministic, zero-mean, varying scale per sub-block
        (0..n)
            .map(|i| {
                let x = ((i as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                x * (0.02 + 0.01 * ((i / 32) % 7) as f32)
            })
            .collect()
    }

    #[test]
    fn q4k_round_trips() {
        let w = weights(4 * QK_K);
        let q = quantize_q4k(&w);
        assert_eq!(q.len(), 4 * Q4K_BLOCK);
        let mut back = vec![0f32; w.len()];
        dequant_q4k(&q, &mut back);
        let err = w.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 4e-3, "max error {err}");
    }

    /// Pseudo-random blocks against hashes of what llama.cpp's gguf-py decodes them to, read as
    /// stored in a file and repacked as the kernels read them.
    #[test]
    fn iq_blocks_decode_as_llama_cpp() {
        for (ty, kind, want) in [
            (GgmlType::Iq4Xs, KKind::Iq4Xs, 0x684e92ac7f22be29u64),
            (GgmlType::Iq3Xxs, KKind::Iq3Xxs, 0xadb557970dd838c9),
            (GgmlType::Iq3S, KKind::Iq3S, 0xda18b726b925c265),
        ] {
            let n = 64 * QK_K;
            let mut s = 1u64;
            let mut file: Vec<u8> = (0..ty.bytes(n))
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (s >> 33) as u8
                })
                .collect();
            for b in file.chunks_exact_mut(ty.bytes(QK_K)) {
                b[..2].copy_from_slice(&half::f16::from_f32(0.0078125).to_le_bytes());
            }
            let mut w = vec![0f32; n];
            decode_into(ty, &file, &mut w).unwrap();
            let hash = w.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ (v * 512.0) as i64 as u64).wrapping_mul(0x100000001b3));
            assert_eq!(hash, want, "{ty:?}");
            let packed = if kind == KKind::Iq4Xs { file } else { pad_iq3(&file, kind.block_bytes()) };
            assert_eq!(dequant_kquant(kind, &packed, 64, QK_K), w, "{kind:?} repacked");
        }
    }

    #[test]
    fn q6k_round_trips() {
        let w = weights(4 * QK_K);
        let q = quantize_q6k(&w);
        assert_eq!(q.len(), 4 * Q6K_BLOCK);
        let mut back = vec![0f32; w.len()];
        dequant_q6k(&q, &mut back, Q6K_BLOCK);
        let err = w.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1.5e-3, "max error {err}");
    }

    /// A minimal GGUF v3 file: string / u32 / array metadata and two tensors.
    fn write_gguf(path: &std::path::Path, q4k: &[u8], norm: &[f32]) {
        fn s(out: &mut Vec<u8>, x: &str) {
            out.extend((x.len() as u64).to_le_bytes());
            out.extend(x.as_bytes());
        }
        let mut h = Vec::new();
        h.extend(b"GGUF");
        h.extend(3u32.to_le_bytes());
        h.extend(2u64.to_le_bytes()); // tensors
        h.extend(3u64.to_le_bytes()); // metadata entries
        s(&mut h, "general.architecture");
        h.extend(8u32.to_le_bytes());
        s(&mut h, "qwen35");
        s(&mut h, "qwen35.block_count");
        h.extend(4u32.to_le_bytes());
        h.extend(1u32.to_le_bytes());
        s(&mut h, "tokenizer.ggml.tokens");
        h.extend(9u32.to_le_bytes());
        h.extend(8u32.to_le_bytes());
        h.extend(2u64.to_le_bytes());
        s(&mut h, "a");
        s(&mut h, "b");
        // dims are stored reversed: [2 rows, 256 cols] and [4]
        s(&mut h, "blk.0.ffn_gate.weight");
        h.extend(2u32.to_le_bytes());
        h.extend(256u64.to_le_bytes());
        h.extend(2u64.to_le_bytes());
        h.extend(12u32.to_le_bytes());
        h.extend(0u64.to_le_bytes());
        s(&mut h, "blk.0.attn_norm.weight");
        h.extend(1u32.to_le_bytes());
        h.extend(4u64.to_le_bytes());
        h.extend(0u32.to_le_bytes());
        h.extend(288u64.to_le_bytes()); // after the 2 * 144 bytes above (already 32-aligned)
        h.resize(h.len().div_ceil(32) * 32, 0);
        h.extend(q4k);
        h.resize(h.len().div_ceil(32) * 32, 0);
        for x in norm {
            h.extend(x.to_le_bytes());
        }
        std::fs::write(path, h).unwrap();
    }

    #[test]
    fn reads_a_gguf_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        let w = weights(2 * QK_K);
        let q = quantize_q4k(&w);
        write_gguf(&path, &q, &[1.5, 0.5, 1.0, 2.0]);
        assert_eq!(find(dir.path()).as_deref(), Some(path.as_path()));

        let src = GgufSource::open(&path).unwrap();
        let name = "model.layers.0.mlp.gate_proj.weight";
        assert!(src.contains(name) && src.is_kquant(name));
        // packed blocks as stored, and the same values decoded
        let packed = src.load_kquant(name).unwrap().unwrap();
        assert_eq!((packed.rows, packed.cols, packed.kind), (2, 256, KKind::Q4K));
        assert_eq!(packed.data.flatten_all().unwrap().to_vec1::<u8>().unwrap(), q);
        let mut want = vec![0f32; w.len()];
        dequant_q4k(&q, &mut want);
        let got = src.load_raw(name).unwrap();
        assert_eq!(got.dims(), &[2, 256]);
        assert_eq!(got.flatten_all().unwrap().to_vec1::<f32>().unwrap(), want);
        // norm weights come back as offsets from 1
        let norm = src.load_raw("model.layers.0.input_layernorm.weight").unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(norm, vec![0.5, -0.5, 0.0, 1.0]);
        assert!(src.load_kquant("model.layers.0.input_layernorm.weight").unwrap().is_none());
    }

    #[test]
    fn maps_names() {
        assert_eq!(hf_name("blk.3.attn_q.weight", 64).unwrap(), "model.layers.3.self_attn.q_proj.weight");
        assert_eq!(hf_name("blk.0.ssm_a", 64).unwrap(), "model.layers.0.linear_attn.A_log");
        assert_eq!(hf_name("blk.64.ffn_up.weight", 64).unwrap(), "mtp.layers.0.mlp.up_proj.weight");
        assert_eq!(hf_name("blk.64.nextn.eh_proj.weight", 64).unwrap(), "mtp.fc.weight");
        assert!(hf_name("blk.0.unknown", 64).is_none());
    }

    #[test]
    fn maps_projector_names() {
        let v = |n: &str| hf_vision_name(n);
        assert_eq!(v("v.blk.12.attn_qkv.weight").unwrap(), "model.visual.blocks.12.attn.qkv.weight");
        assert_eq!(v("v.blk.0.ln2.bias").unwrap(), "model.visual.blocks.0.norm2.bias");
        assert_eq!(v("v.blk.3.ffn_up.bias").unwrap(), "model.visual.blocks.3.mlp.linear_fc1.bias");
        assert_eq!(v("mm.2.weight").unwrap(), "model.visual.merger.linear_fc2.weight");
        assert_eq!(v("v.post_ln.weight").unwrap(), "model.visual.merger.norm.weight");
        assert!(v("v.patch_embd.weight.1").is_none());
        assert!(v("v.blk.0.unknown.weight").is_none());
    }
}
