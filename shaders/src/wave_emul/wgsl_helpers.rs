//! Standalone WGSL wave, 64-bit mask, RDNA2 bitmask, compute workgroup wave exchange,
//! native subgroup, and GS_ALLOC_REQ helper libraries.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use super::mesh_compute::{
    D3D_MAX_MESH_OUTPUT_PRIMITIVES, D3D_MAX_MESH_OUTPUT_VERTICES, is_wgsl_identifier,
};
use super::types::{DEFAULT_HELPER_PREFIX, WGSL_SUBGROUPS_ENABLE, WaveEmulMode, WaveSize};
// ---------------------------------------------------------------------------
// 64-bit wave mask helpers (WGSL source)
// ---------------------------------------------------------------------------

/// A `vec2<u32>` (`x` = low word, `y` = high word) 64-bit helper emitted by [`u64_helpers_wgsl`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum U64Helper {
    And,
    Or,
    Xor,
    Not,
    /// Shift left by any `u32` amount; amounts `>= 64` yield zero.
    Shl,
    /// Logical shift right by any `u32` amount; amounts `>= 64` yield zero.
    Shr,
    CountOneBits,
    /// Index of the lowest set bit, `0xffffffff` for zero.
    FirstTrailingBit,
    /// Index of the highest set bit, `0xffffffff` for zero.
    FirstLeadingBit,
    Equal,
    /// Unsigned `a < b`.
    LessThan,
    /// `a + b` modulo 2^64 (carry from the low into the high word).
    Add,
    /// `(1 << n) - 1`; `n >= 64` yields all ones.
    LaneMask,
    /// Bit `i` set; `i >= 64` yields `false`.
    TestBit,
}

impl U64Helper {
    pub const ALL: [Self; 14] = [
        Self::And,
        Self::Or,
        Self::Xor,
        Self::Not,
        Self::Shl,
        Self::Shr,
        Self::CountOneBits,
        Self::FirstTrailingBit,
        Self::FirstLeadingBit,
        Self::Equal,
        Self::LessThan,
        Self::Add,
        Self::LaneMask,
        Self::TestBit,
    ];

    /// Function name without the prefix.
    pub const fn function_suffix(self) -> &'static str {
        match self {
            Self::And => "u64_and",
            Self::Or => "u64_or",
            Self::Xor => "u64_xor",
            Self::Not => "u64_not",
            Self::Shl => "u64_shl",
            Self::Shr => "u64_shr",
            Self::CountOneBits => "u64_count_one_bits",
            Self::FirstTrailingBit => "u64_first_trailing_bit",
            Self::FirstLeadingBit => "u64_first_leading_bit",
            Self::Equal => "u64_equal",
            Self::LessThan => "u64_less_than",
            Self::Add => "u64_add",
            Self::LaneMask => "u64_lane_mask",
            Self::TestBit => "u64_test_bit",
        }
    }

    pub fn function_name(self, prefix: &str) -> String {
        format!("{prefix}{}", self.function_suffix())
    }

    fn source(self, prefix: &str) -> String {
        let name = self.function_name(prefix);
        let body = match self {
            Self::And => "(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n    return a & b;\n}",
            Self::Or => "(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n    return a | b;\n}",
            Self::Xor => "(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n    return a ^ b;\n}",
            Self::Not => "(a: vec2<u32>) -> vec2<u32> {\n    return ~a;\n}",
            Self::Shl => {
                "(a: vec2<u32>, n: u32) -> vec2<u32> {\n    let s = n & 31u;\n    let lo_s = a.x << s;\n    let carry = (a.x >> 1u) >> (31u - s);\n    let small = vec2<u32>(lo_s, (a.y << s) | carry);\n    let large = vec2<u32>(0u, lo_s);\n    return select(select(small, large, n >= 32u), vec2<u32>(0u, 0u), n >= 64u);\n}"
            }
            Self::Shr => {
                "(a: vec2<u32>, n: u32) -> vec2<u32> {\n    let s = n & 31u;\n    let hi_s = a.y >> s;\n    let carry = (a.y << 1u) << (31u - s);\n    let small = vec2<u32>((a.x >> s) | carry, hi_s);\n    let large = vec2<u32>(hi_s, 0u);\n    return select(select(small, large, n >= 32u), vec2<u32>(0u, 0u), n >= 64u);\n}"
            }
            Self::CountOneBits => {
                "(a: vec2<u32>) -> u32 {\n    return countOneBits(a.x) + countOneBits(a.y);\n}"
            }
            Self::FirstTrailingBit => {
                "(a: vec2<u32>) -> u32 {\n    let high = select(0xffffffffu, 32u + firstTrailingBit(a.y), a.y != 0u);\n    return select(high, firstTrailingBit(a.x), a.x != 0u);\n}"
            }
            Self::FirstLeadingBit => {
                "(a: vec2<u32>) -> u32 {\n    let low = select(0xffffffffu, firstLeadingBit(a.x), a.x != 0u);\n    return select(low, 32u + firstLeadingBit(a.y), a.y != 0u);\n}"
            }
            Self::Equal => "(a: vec2<u32>, b: vec2<u32>) -> bool {\n    return all(a == b);\n}",
            Self::LessThan => {
                "(a: vec2<u32>, b: vec2<u32>) -> bool {\n    return (a.y < b.y) || ((a.y == b.y) && (a.x < b.x));\n}"
            }
            Self::Add => {
                "(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {\n    let low = a.x + b.x;\n    let carry = select(0u, 1u, low < a.x);\n    return vec2<u32>(low, a.y + b.y + carry);\n}"
            }
            Self::LaneMask => {
                "(n: u32) -> vec2<u32> {\n    let partial = (1u << (n & 31u)) - 1u;\n    let low = select(partial, 0xffffffffu, n >= 32u);\n    let high = select(select(0u, partial, n >= 32u), 0xffffffffu, n >= 64u);\n    return vec2<u32>(low, high);\n}"
            }
            Self::TestBit => {
                "(a: vec2<u32>, bit: u32) -> bool {\n    let word = select(a.y, a.x, bit < 32u);\n    return (bit < 64u) && (((word >> (bit & 31u)) & 1u) != 0u);\n}"
            }
        };
        format!("fn {name}{body}\n")
    }
}

/// WGSL source of the requested 64-bit mask helpers (deduplicated, canonical order), each named
/// `{prefix}u64_*`. Helpers are independent, so any subset is self-contained.
pub fn u64_helpers_wgsl(prefix: &str, helpers: &[U64Helper]) -> String {
    let selected: BTreeSet<U64Helper> = helpers.iter().copied().collect();
    let mut out = String::new();
    for (index, helper) in selected.into_iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(&helper.source(prefix));
    }
    out
}

/// Standalone RDNA2 Wave32/Wave64 WGSL lane-mask, ballot-bit, `mbcnt`, `swizzle`, and `permute`
/// helpers emitted by [`rdna_wave_helpers_wgsl`].
///
/// Every helper is pure WGSL (no workgroup memory, barriers, or module-scope `let`), masks all
/// shift counts to `0..=31` (`& 31u`) to avoid out-of-range shift UB/validation warnings, and is
/// valid in both compute and fragment shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RdnaWaveHelper {
    /// Wave32 lower-lane mask `(1u << lane) - 1u`; `lane >= 32u` yields `0xffffffffu`.
    Wave32LaneMask,
    /// Wave32 single-lane bit `1u << lane`; `lane >= 32u` yields `0u`.
    Wave32LaneBit,
    /// Wave64 lower-lane mask `(1 << lane) - 1` as `vec2<u32>`; `lane >= 64u` yields all ones.
    Wave64LaneMask,
    /// Wave64 single-lane bit `1 << lane` as `vec2<u32>`; `lane >= 64u` yields `vec2<u32>(0u)`.
    Wave64LaneBit,
    /// Single-lane Wave32 ballot bit contribution for `predicate` at `lane` (`< 32u`).
    Ballot32Bit,
    /// Single-lane Wave64 ballot bit contribution as `vec2<u32>` for `predicate` at `lane` (`< 64u`).
    Ballot64Bit,
    /// RDNA2 `v_mbcnt_lo_u32_b32`: `countOneBits(mask & low_lane_mask(lane)) + acc`.
    MbcntLo,
    /// RDNA2 `v_mbcnt_hi_u32_b32`: `countOneBits(mask & high_lane_mask(lane)) + acc`.
    MbcntHi,
    /// Combined Wave64 `mbcnt`: count set bits in `mask: vec2<u32>` strictly below `lane`.
    Mbcnt64,
    /// RDNA2 `ds_swizzle_b32` source lane (QDMode and 32-lane Bitmode), masked to `0..=63`.
    SwizzleLane,
    /// RDNA2 `ds_bpermute_b32` / `ds_permute_b32` byte address to masked lane (`0..=31` / `0..=63`).
    PermuteLane,
}

impl RdnaWaveHelper {
    pub const ALL: [Self; 11] = [
        Self::Wave32LaneMask,
        Self::Wave32LaneBit,
        Self::Wave64LaneMask,
        Self::Wave64LaneBit,
        Self::Ballot32Bit,
        Self::Ballot64Bit,
        Self::MbcntLo,
        Self::MbcntHi,
        Self::Mbcnt64,
        Self::SwizzleLane,
        Self::PermuteLane,
    ];

    /// Function name without the prefix.
    pub const fn function_suffix(self) -> &'static str {
        match self {
            Self::Wave32LaneMask => "wave32_lane_mask",
            Self::Wave32LaneBit => "wave32_lane_bit",
            Self::Wave64LaneMask => "wave64_lane_mask",
            Self::Wave64LaneBit => "wave64_lane_bit",
            Self::Ballot32Bit => "ballot32_bit",
            Self::Ballot64Bit => "ballot64_bit",
            Self::MbcntLo => "mbcnt_lo",
            Self::MbcntHi => "mbcnt_hi",
            Self::Mbcnt64 => "mbcnt64",
            Self::SwizzleLane => "swizzle_lane",
            Self::PermuteLane => "permute_lane",
        }
    }

    pub fn function_name(self, prefix: &str) -> String {
        format!("{prefix}{}", self.function_suffix())
    }

    fn source(self, prefix: &str) -> String {
        let name = self.function_name(prefix);
        let body = match self {
            Self::Wave32LaneMask => {
                "(lane: u32) -> u32 {\n    let partial = (1u << (lane & 31u)) - 1u;\n    return select(partial, 0xffffffffu, lane >= 32u);\n}"
            }
            Self::Wave32LaneBit => {
                "(lane: u32) -> u32 {\n    return select(0u, 1u << (lane & 31u), lane < 32u);\n}"
            }
            Self::Wave64LaneMask => {
                "(lane: u32) -> vec2<u32> {\n    let partial = (1u << (lane & 31u)) - 1u;\n    let lo = select(partial, 0xffffffffu, lane >= 32u);\n    let hi = select(select(0u, partial, lane >= 32u), 0xffffffffu, lane >= 64u);\n    return vec2<u32>(lo, hi);\n}"
            }
            Self::Wave64LaneBit => {
                "(lane: u32) -> vec2<u32> {\n    let bit = select(0u, 1u << (lane & 31u), lane < 64u);\n    return select(vec2<u32>(0u, bit), vec2<u32>(bit, 0u), lane < 32u);\n}"
            }
            Self::Ballot32Bit => {
                "(predicate: bool, lane: u32) -> u32 {\n    return select(0u, 1u << (lane & 31u), predicate && (lane < 32u));\n}"
            }
            Self::Ballot64Bit => {
                "(predicate: bool, lane: u32) -> vec2<u32> {\n    let bit = select(0u, 1u << (lane & 31u), predicate && (lane < 64u));\n    return select(vec2<u32>(0u, bit), vec2<u32>(bit, 0u), lane < 32u);\n}"
            }
            Self::MbcntLo => {
                "(mask: u32, acc: u32, lane: u32) -> u32 {\n    let partial = (1u << (lane & 31u)) - 1u;\n    let low_mask = select(partial, 0xffffffffu, lane >= 32u);\n    return countOneBits(mask & low_mask) + acc;\n}"
            }
            Self::MbcntHi => {
                "(mask: u32, acc: u32, lane: u32) -> u32 {\n    let partial = (1u << (lane & 31u)) - 1u;\n    let hi_mask = select(select(0u, partial, lane >= 32u), 0xffffffffu, lane >= 64u);\n    return countOneBits(mask & hi_mask) + acc;\n}"
            }
            Self::Mbcnt64 => {
                "(mask: vec2<u32>, lane: u32) -> u32 {\n    let partial = (1u << (lane & 31u)) - 1u;\n    let ge32 = lane >= 32u;\n    let lo_mask = select(partial, 0xffffffffu, ge32);\n    let hi_mask = select(select(0u, partial, ge32), 0xffffffffu, lane >= 64u);\n    return countOneBits(mask.x & lo_mask) + countOneBits(mask.y & hi_mask);\n}"
            }
            Self::SwizzleLane => {
                "(lane: u32, offset: u32) -> u32 {\n    let clamped_lane = lane & 63u;\n    let qd_shift = (clamped_lane & 3u) << 1u;\n    let qd_lane = (clamped_lane & 0x3cu) | ((offset >> qd_shift) & 3u);\n    let and_mask = offset & 31u;\n    let or_mask = (offset >> 5u) & 31u;\n    let xor_mask = (offset >> 10u) & 31u;\n    let bit_lane = (clamped_lane & 32u) | ((((clamped_lane & 31u) & and_mask) | or_mask) ^ xor_mask);\n    return select(bit_lane, qd_lane, (offset & 0x8000u) != 0u);\n}"
            }
            Self::PermuteLane => {
                "(byte_addr: u32, lane_mask: u32) -> u32 {\n    return (byte_addr >> 2u) & (lane_mask & 63u);\n}"
            }
        };
        format!("fn {name}{body}\n")
    }
}

/// WGSL source of the requested RDNA2 wave helpers (deduplicated, canonical order), each named
/// `{prefix}<suffix>`. Helpers are independent, so any subset is self-contained.
pub fn rdna_wave_helpers_wgsl(prefix: &str, helpers: &[RdnaWaveHelper]) -> String {
    let selected: BTreeSet<RdnaWaveHelper> = helpers.iter().copied().collect();
    let mut out = String::new();
    for (index, helper) in selected.into_iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(&helper.source(prefix));
    }
    out
}

// ---------------------------------------------------------------------------
// S69: RDNA2 scalar bitmask, compute workgroup wave exchange, native subgroup,
//      and GS_ALLOC_REQ WGSL helper emitters
// ---------------------------------------------------------------------------

/// Pure WGSL scalar bitmask helpers matching exact AMD RDNA2 (GFX10.3) `SOP1` bitmask semantics
/// (`s_bcnt1_i32_b32/b64`, `s_ff0_i32_b32/b64`, `s_ff1_i32_b32/b64`, `s_flbit_i32_b32/b64`,
/// `s_flbit_i32`, `s_flbit_i32_i64`).
///
/// Every helper is pure WGSL (no workgroup storage, no module-scope `let`, no shadowed builtins),
/// returns `0xffffffffu` (`-1`) on the RDNA2 not-found sentinel cases, and validates in both
/// compute and fragment shaders under baseline WebGPU (`Capabilities::empty()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RdnaBitmaskHelper {
    /// `s_bcnt1_i32_b32`: popcount of a 32-bit mask.
    Bcnt1B32,
    /// `s_bcnt1_i32_b64`: popcount of a 64-bit ballot mask (`vec2<u32>`).
    Bcnt1B64,
    /// `s_ff0_i32_b32`: index of lowest 0-bit (`0..=31`), or `0xffffffffu` if all ones.
    Ff0B32,
    /// `s_ff0_i32_b64`: index of lowest 0-bit (`0..=63`), or `0xffffffffu` if all ones.
    Ff0B64,
    /// `s_ff1_i32_b32`: index of lowest 1-bit (`0..=31`), or `0xffffffffu` if zero.
    Ff1B32,
    /// `s_ff1_i32_b64`: index of lowest 1-bit (`0..=63`), or `0xffffffffu` if zero.
    Ff1B64,
    /// `s_flbit_i32_b32`: count leading zeros (`0..=31`), or `0xffffffffu` if zero.
    FlbitB32,
    /// `s_flbit_i32_b64`: count leading zeros (`0..=63`), or `0xffffffffu` if zero.
    FlbitB64,
    /// `s_flbit_i32`: count leading sign bits of signed 32-bit integer, or `0xffffffffu` if `0`/`-1`.
    FlbitI32,
    /// `s_flbit_i32_i64`: count leading sign bits of signed 64-bit integer, or `0xffffffffu` if `0`/`-1`.
    FlbitI64,
}

impl RdnaBitmaskHelper {
    pub const ALL: [Self; 10] = [
        Self::Bcnt1B32,
        Self::Bcnt1B64,
        Self::Ff0B32,
        Self::Ff0B64,
        Self::Ff1B32,
        Self::Ff1B64,
        Self::FlbitB32,
        Self::FlbitB64,
        Self::FlbitI32,
        Self::FlbitI64,
    ];

    pub const fn function_suffix(self) -> &'static str {
        match self {
            Self::Bcnt1B32 => "s_bcnt1_i32_b32",
            Self::Bcnt1B64 => "s_bcnt1_i32_b64",
            Self::Ff0B32 => "s_ff0_i32_b32",
            Self::Ff0B64 => "s_ff0_i32_b64",
            Self::Ff1B32 => "s_ff1_i32_b32",
            Self::Ff1B64 => "s_ff1_i32_b64",
            Self::FlbitB32 => "s_flbit_i32_b32",
            Self::FlbitB64 => "s_flbit_i32_b64",
            Self::FlbitI32 => "s_flbit_i32",
            Self::FlbitI64 => "s_flbit_i32_i64",
        }
    }

    pub fn function_name(self, prefix: &str) -> String {
        format!("{prefix}{}", self.function_suffix())
    }

    fn source(self, prefix: &str) -> String {
        let name = self.function_name(prefix);
        let body = match self {
            Self::Bcnt1B32 => "(mask: u32) -> u32 {\n    return countOneBits(mask);\n}",
            Self::Bcnt1B64 => {
                "(mask: vec2<u32>) -> u32 {\n    return countOneBits(mask.x) + countOneBits(mask.y);\n}"
            }
            Self::Ff0B32 => {
                "(mask: u32) -> u32 {\n    return firstTrailingBit(~mask);\n}"
            }
            Self::Ff0B64 => {
                "(mask: vec2<u32>) -> u32 {\n    let inv = ~mask;\n    let hi = select(0xffffffffu, 32u + firstTrailingBit(inv.y), inv.y != 0u);\n    return select(hi, firstTrailingBit(inv.x), inv.x != 0u);\n}"
            }
            Self::Ff1B32 => {
                "(mask: u32) -> u32 {\n    return firstTrailingBit(mask);\n}"
            }
            Self::Ff1B64 => {
                "(mask: vec2<u32>) -> u32 {\n    let hi = select(0xffffffffu, 32u + firstTrailingBit(mask.y), mask.y != 0u);\n    return select(hi, firstTrailingBit(mask.x), mask.x != 0u);\n}"
            }
            Self::FlbitB32 => {
                "(mask: u32) -> u32 {\n    return select(countLeadingZeros(mask), 0xffffffffu, mask == 0u);\n}"
            }
            Self::FlbitB64 => {
                "(mask: vec2<u32>) -> u32 {\n    let lo = select(0xffffffffu, 32u + countLeadingZeros(mask.x), mask.x != 0u);\n    return select(lo, countLeadingZeros(mask.y), mask.y != 0u);\n}"
            }
            Self::FlbitI32 => {
                "(val: u32) -> u32 {\n    let norm = select(val, ~val, (val & 0x80000000u) != 0u);\n    return select(countLeadingZeros(norm), 0xffffffffu, norm == 0u);\n}"
            }
            Self::FlbitI64 => {
                "(val: vec2<u32>) -> u32 {\n    let neg = (val.y & 0x80000000u) != 0u;\n    let norm = select(val, ~val, neg);\n    let lo = select(0xffffffffu, 32u + countLeadingZeros(norm.x), norm.x != 0u);\n    return select(lo, countLeadingZeros(norm.y), norm.y != 0u);\n}"
            }
        };
        format!("fn {name}{body}\n")
    }
}

/// Emit standalone WGSL source for the requested [`RdnaBitmaskHelper`] functions (deduplicated,
/// canonical order).
pub fn rdna_bitmask_helpers_wgsl(prefix: &str, helpers: &[RdnaBitmaskHelper]) -> String {
    let selected: BTreeSet<RdnaBitmaskHelper> = helpers.iter().copied().collect();
    let mut out = String::new();
    for (index, helper) in selected.into_iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        out.push_str(&helper.source(prefix));
    }
    out
}

/// Configuration for generating a workgroup-shared WGSL compute wave emulation library via
/// [`rdna_compute_wave_emul_wgsl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdnaComputeWaveEmulConfig {
    pub wave_size: WaveSize,
    /// Total threads per compute workgroup (`1..=1024`).
    pub workgroup_threads: u32,
    pub prefix: String,
}

impl RdnaComputeWaveEmulConfig {
    pub fn new(wave_size: WaveSize, workgroup_threads: u32) -> Self {
        Self {
            wave_size,
            workgroup_threads: workgroup_threads.clamp(1, 1024),
            prefix: DEFAULT_HELPER_PREFIX.to_string(),
        }
    }

    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.prefix = prefix.to_string();
        self
    }
}

/// Individual compute wave helpers emitted by [`rdna_compute_wave_emul_wgsl_selective`],
/// [`rdna_native_subgroup_wave_wgsl_selective`], and [`rdna_wave_emul_wgsl_selective`].
///
/// Emitting only the helpers actually referenced by a shader prunes dead WGSL functions and avoids
/// declaring unused `var<workgroup>` shared-memory arrays (saving up to 2+ KiB per compute shader).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RdnaComputeWaveHelper {
    Bcnt1B32,
    Bcnt1B64,
    Ff0B32,
    Ff0B64,
    Ff1B32,
    Ff1B64,
    FlbitB32,
    FlbitB64,
    FlbitI32,
    FlbitI64,
    WaveLane,
    WaveBase,
    WaveIndex,
    MbcntLo,
    MbcntHi,
    MbcntU64,
    WaveBallot32,
    WaveBallot64,
    ReadFirstLane,
    ReadLane,
    WaveShuffle,
    WaveShuffleXor,
    DsSwizzle,
    DsBpermute,
    DsPermute,
    WaveReduceAdd,
    WaveReduceMin,
    WaveReduceMax,
    WaveReduceAnd,
    WaveReduceOr,
    WaveReduceXor,
    WaveExclusiveAdd,
}

impl RdnaComputeWaveHelper {
    pub const ALL: [Self; 32] = [
        Self::Bcnt1B32,
        Self::Bcnt1B64,
        Self::Ff0B32,
        Self::Ff0B64,
        Self::Ff1B32,
        Self::Ff1B64,
        Self::FlbitB32,
        Self::FlbitB64,
        Self::FlbitI32,
        Self::FlbitI64,
        Self::WaveLane,
        Self::WaveBase,
        Self::WaveIndex,
        Self::MbcntLo,
        Self::MbcntHi,
        Self::MbcntU64,
        Self::WaveBallot32,
        Self::WaveBallot64,
        Self::ReadFirstLane,
        Self::ReadLane,
        Self::WaveShuffle,
        Self::WaveShuffleXor,
        Self::DsSwizzle,
        Self::DsBpermute,
        Self::DsPermute,
        Self::WaveReduceAdd,
        Self::WaveReduceMin,
        Self::WaveReduceMax,
        Self::WaveReduceAnd,
        Self::WaveReduceOr,
        Self::WaveReduceXor,
        Self::WaveExclusiveAdd,
    ];

    /// Function name without prefix.
    pub const fn function_suffix(self) -> &'static str {
        match self {
            Self::Bcnt1B32 => "s_bcnt1_i32_b32",
            Self::Bcnt1B64 => "s_bcnt1_i32_b64",
            Self::Ff0B32 => "s_ff0_i32_b32",
            Self::Ff0B64 => "s_ff0_i32_b64",
            Self::Ff1B32 => "s_ff1_i32_b32",
            Self::Ff1B64 => "s_ff1_i32_b64",
            Self::FlbitB32 => "s_flbit_i32_b32",
            Self::FlbitB64 => "s_flbit_i32_b64",
            Self::FlbitI32 => "s_flbit_i32",
            Self::FlbitI64 => "s_flbit_i32_i64",
            Self::WaveLane => "wave_lane",
            Self::WaveBase => "wave_base",
            Self::WaveIndex => "wave_index",
            Self::MbcntLo => "v_mbcnt_lo_u32_b32",
            Self::MbcntHi => "v_mbcnt_hi_u32_b32",
            Self::MbcntU64 => "v_mbcnt_u64",
            Self::WaveBallot32 => "wave_ballot32",
            Self::WaveBallot64 => "wave_ballot64",
            Self::ReadFirstLane => "v_readfirstlane_b32",
            Self::ReadLane => "v_readlane_b32",
            Self::WaveShuffle => "wave_shuffle_b32",
            Self::WaveShuffleXor => "wave_shuffle_xor_b32",
            Self::DsSwizzle => "ds_swizzle_b32",
            Self::DsBpermute => "ds_bpermute_b32",
            Self::DsPermute => "ds_permute_b32",
            Self::WaveReduceAdd => "wave_reduce_add_u32",
            Self::WaveReduceMin => "wave_reduce_min_u32",
            Self::WaveReduceMax => "wave_reduce_max_u32",
            Self::WaveReduceAnd => "wave_reduce_and_u32",
            Self::WaveReduceOr => "wave_reduce_or_u32",
            Self::WaveReduceXor => "wave_reduce_xor_u32",
            Self::WaveExclusiveAdd => "wave_exclusive_add_u32",
        }
    }

    pub fn function_name(self, prefix: &str) -> String {
        format!("{prefix}{}", self.function_suffix())
    }

    const fn as_bitmask(self) -> Option<RdnaBitmaskHelper> {
        match self {
            Self::Bcnt1B32 => Some(RdnaBitmaskHelper::Bcnt1B32),
            Self::Bcnt1B64 => Some(RdnaBitmaskHelper::Bcnt1B64),
            Self::Ff0B32 => Some(RdnaBitmaskHelper::Ff0B32),
            Self::Ff0B64 => Some(RdnaBitmaskHelper::Ff0B64),
            Self::Ff1B32 => Some(RdnaBitmaskHelper::Ff1B32),
            Self::Ff1B64 => Some(RdnaBitmaskHelper::Ff1B64),
            Self::FlbitB32 => Some(RdnaBitmaskHelper::FlbitB32),
            Self::FlbitB64 => Some(RdnaBitmaskHelper::FlbitB64),
            Self::FlbitI32 => Some(RdnaBitmaskHelper::FlbitI32),
            Self::FlbitI64 => Some(RdnaBitmaskHelper::FlbitI64),
            _ => None,
        }
    }

    /// `true` when this helper emits a WGSL `subgroup*` builtin in [`WaveEmulMode::Subgroups`].
    const fn uses_native_subgroup_builtin(self) -> bool {
        matches!(
            self,
            Self::WaveBallot32
                | Self::WaveBallot64
                | Self::ReadFirstLane
                | Self::ReadLane
                | Self::WaveShuffle
                | Self::WaveShuffleXor
                | Self::DsSwizzle
                | Self::DsBpermute
                | Self::WaveReduceAdd
                | Self::WaveReduceMin
                | Self::WaveReduceMax
                | Self::WaveReduceAnd
                | Self::WaveReduceOr
                | Self::WaveReduceXor
                | Self::WaveExclusiveAdd
        )
    }
}

struct SharedMemPlan {
    need_wave_scratch: bool,
    need_wave_bcast: bool,
    need_wave_dst_lane: bool,
    need_ballot_lo: bool,
    need_ballot_hi: bool,
    num_waves: u32,
    threads: u32,
}

impl SharedMemPlan {
    fn for_helpers(config: &RdnaComputeWaveEmulConfig, selected: &BTreeSet<RdnaComputeWaveHelper>) -> Self {
        let threads = config.workgroup_threads.clamp(1, 1024);
        let lanes = config.wave_size.lane_count();
        let num_waves = threads.div_ceil(lanes).max(1);
        let has = |h: RdnaComputeWaveHelper| selected.contains(&h);

        let need_wave_scratch = has(RdnaComputeWaveHelper::ReadLane)
            || has(RdnaComputeWaveHelper::WaveShuffle)
            || has(RdnaComputeWaveHelper::WaveShuffleXor)
            || has(RdnaComputeWaveHelper::DsSwizzle)
            || has(RdnaComputeWaveHelper::DsBpermute)
            || has(RdnaComputeWaveHelper::DsPermute)
            || has(RdnaComputeWaveHelper::WaveReduceAdd)
            || has(RdnaComputeWaveHelper::WaveReduceMin)
            || has(RdnaComputeWaveHelper::WaveReduceMax)
            || has(RdnaComputeWaveHelper::WaveReduceAnd)
            || has(RdnaComputeWaveHelper::WaveReduceOr)
            || has(RdnaComputeWaveHelper::WaveReduceXor)
            || has(RdnaComputeWaveHelper::WaveExclusiveAdd);
        let need_wave_bcast = has(RdnaComputeWaveHelper::ReadFirstLane) && !need_wave_scratch;
        let need_wave_dst_lane = has(RdnaComputeWaveHelper::DsPermute);
        let need_ballot_lo =
            has(RdnaComputeWaveHelper::WaveBallot32) || has(RdnaComputeWaveHelper::WaveBallot64);
        let need_ballot_hi = has(RdnaComputeWaveHelper::WaveBallot64)
            && config.wave_size == WaveSize::Wave64
            && threads > 32;

        Self {
            need_wave_scratch,
            need_wave_bcast,
            need_wave_dst_lane,
            need_ballot_lo,
            need_ballot_hi,
            num_waves,
            threads,
        }
    }

    fn total_bytes(&self) -> u32 {
        let mut bytes = 0u32;
        if self.need_wave_scratch {
            bytes += self.threads * 4;
        }
        if self.need_wave_bcast {
            bytes += self.num_waves * 4;
        }
        if self.need_wave_dst_lane {
            bytes += self.threads * 4;
        }
        if self.need_ballot_lo {
            bytes += self.num_waves * 4;
        }
        if self.need_ballot_hi {
            bytes += self.num_waves * 4;
        }
        bytes
    }
}

fn expand_lds_dependencies(
    config: &RdnaComputeWaveEmulConfig,
    helpers: &[RdnaComputeWaveHelper],
) -> BTreeSet<RdnaComputeWaveHelper> {
    let mut selected: BTreeSet<RdnaComputeWaveHelper> = helpers.iter().copied().collect();
    let threads = config.workgroup_threads.clamp(1, 1024);
    let ballot64_uses_ballot32 = config.wave_size == WaveSize::Wave32 || threads <= 32;

    if selected.contains(&RdnaComputeWaveHelper::WaveShuffle)
        || selected.contains(&RdnaComputeWaveHelper::WaveShuffleXor)
        || selected.contains(&RdnaComputeWaveHelper::DsSwizzle)
        || selected.contains(&RdnaComputeWaveHelper::DsBpermute)
    {
        selected.insert(RdnaComputeWaveHelper::ReadLane);
    }
    if ballot64_uses_ballot32 && selected.contains(&RdnaComputeWaveHelper::WaveBallot64) {
        selected.insert(RdnaComputeWaveHelper::WaveBallot32);
    }
    selected
}

/// Estimate the exact `var<workgroup>` shared-memory footprint (in bytes) required by
/// [`rdna_compute_wave_emul_wgsl_selective`] for the given configuration and helper subset.
pub fn estimate_workgroup_shared_bytes(
    config: &RdnaComputeWaveEmulConfig,
    helpers: &[RdnaComputeWaveHelper],
) -> u32 {
    let selected = expand_lds_dependencies(config, helpers);
    SharedMemPlan::for_helpers(config, &selected).total_bytes()
}

/// Emit a self-contained, baseline-WebGPU (`Capabilities::empty()`) WGSL helper library for ONLY
/// the requested [`RdnaComputeWaveHelper`] subset (plus transitive dependencies), declaring ONLY
/// the `var<workgroup>` arrays actually required by those helpers.
pub fn rdna_compute_wave_emul_wgsl_selective(
    config: &RdnaComputeWaveEmulConfig,
    helpers: &[RdnaComputeWaveHelper],
) -> String {
    let selected = expand_lds_dependencies(config, helpers);
    if selected.is_empty() {
        return String::new();
    }

    let p = if config.prefix.is_empty() || !is_wgsl_identifier(config.prefix.trim_end_matches('_'))
    {
        DEFAULT_HELPER_PREFIX
    } else {
        config.prefix.as_str()
    };
    let threads = config.workgroup_threads.clamp(1, 1024);
    let lanes = config.wave_size.lane_count();
    let lane_mask = config.wave_size.lane_mask();
    let wave_shift = config.wave_size.wave_shift();
    let wave_base_mask = config.wave_size.wave_base_mask();
    let num_waves = threads.div_ceil(lanes).max(1);
    let full_waves = threads.is_multiple_of(lanes);
    let is_wave32 = config.wave_size == WaveSize::Wave32;
    let smem = SharedMemPlan::for_helpers(config, &selected);
    let has = |h: RdnaComputeWaveHelper| selected.contains(&h);

    let mut out = String::with_capacity(1024);
    let _ = writeln!(
        out,
        "// RDNA2 Wave{lanes} compute workgroup emulation library ({threads} threads, {num_waves} wave(s))"
    );
    let _ = writeln!(out, "const {p}WAVE_LANES: u32 = {lanes}u;");
    let _ = writeln!(out, "const {p}WAVE_LANE_MASK: u32 = {lane_mask}u;");
    let _ = writeln!(out, "const {p}WG_THREADS: u32 = {threads}u;");
    if smem.need_wave_scratch {
        let _ = writeln!(
            out,
            "var<workgroup> {p}wave_scratch: array<u32, {threads}>;"
        );
    }
    if smem.need_wave_bcast {
        let _ = writeln!(
            out,
            "var<workgroup> {p}wave_bcast: array<u32, {num_waves}>;"
        );
    }
    if smem.need_wave_dst_lane {
        let _ = writeln!(
            out,
            "var<workgroup> {p}wave_dst_lane: array<u32, {threads}>;"
        );
    }
    if smem.need_ballot_lo {
        let _ = writeln!(
            out,
            "var<workgroup> {p}wave_ballot_lo: array<atomic<u32>, {num_waves}>;"
        );
    }
    if smem.need_ballot_hi {
        let _ = writeln!(
            out,
            "var<workgroup> {p}wave_ballot_hi: array<atomic<u32>, {num_waves}>;"
        );
    }
    out.push('\n');

    let bitmask_helpers: Vec<RdnaBitmaskHelper> =
        selected.iter().filter_map(|h| h.as_bitmask()).collect();
    if !bitmask_helpers.is_empty() {
        out.push_str(&rdna_bitmask_helpers_wgsl(p, &bitmask_helpers));
        out.push('\n');
    }

    if has(RdnaComputeWaveHelper::WaveLane) {
        let _ = writeln!(
            out,
            "fn {p}wave_lane(local_idx: u32) -> u32 {{
    return local_idx & {lane_mask}u;
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveBase) {
        let _ = writeln!(
            out,
            "fn {p}wave_base(local_idx: u32) -> u32 {{
    return local_idx & {wave_base_mask:#x}u;
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveIndex) {
        let _ = writeln!(
            out,
            "fn {p}wave_index(local_idx: u32) -> u32 {{
    return local_idx >> {wave_shift}u;
}}
"
        );
    }

    if has(RdnaComputeWaveHelper::MbcntLo) {
        if is_wave32 {
            let _ = writeln!(
                out,
                "fn {p}v_mbcnt_lo_u32_b32(mask: u32, acc: u32, local_idx: u32) -> u32 {{
    let low_mask = (1u << (local_idx & 31u)) - 1u;
    return countOneBits(mask & low_mask) + acc;
}}
"
            );
        } else {
            let _ = writeln!(
                out,
                "fn {p}v_mbcnt_lo_u32_b32(mask: u32, acc: u32, local_idx: u32) -> u32 {{
    let lane = local_idx & 63u;
    let partial = (1u << (lane & 31u)) - 1u;
    let low_mask = select(partial, 0xffffffffu, lane >= 32u);
    return countOneBits(mask & low_mask) + acc;
}}
"
            );
        }
    }

    if has(RdnaComputeWaveHelper::MbcntHi) {
        if is_wave32 {
            let _ = writeln!(
                out,
                "fn {p}v_mbcnt_hi_u32_b32(mask: u32, acc: u32, local_idx: u32) -> u32 {{
    _ = mask;
    _ = local_idx;
    return acc;
}}
"
            );
        } else {
            let _ = writeln!(
                out,
                "fn {p}v_mbcnt_hi_u32_b32(mask: u32, acc: u32, local_idx: u32) -> u32 {{
    let lane = local_idx & 63u;
    let partial = (1u << (lane & 31u)) - 1u;
    let hi_mask = select(0u, partial, lane >= 32u);
    return countOneBits(mask & hi_mask) + acc;
}}
"
            );
        }
    }

    if has(RdnaComputeWaveHelper::MbcntU64) {
        if is_wave32 {
            let _ = writeln!(
                out,
                "fn {p}v_mbcnt_u64(mask: vec2<u32>, local_idx: u32) -> u32 {{
    let low_mask = (1u << (local_idx & 31u)) - 1u;
    return countOneBits(mask.x & low_mask);
}}
"
            );
        } else {
            let _ = writeln!(
                out,
                "fn {p}v_mbcnt_u64(mask: vec2<u32>, local_idx: u32) -> u32 {{
    let lane = local_idx & 63u;
    let partial = (1u << (lane & 31u)) - 1u;
    let is_hi = lane >= 32u;
    return countOneBits(mask.x & select(partial, 0xffffffffu, is_hi)) + countOneBits(mask.y & select(0u, partial, is_hi));
}}
"
            );
        }
    }

    let wid_decl = if num_waves == 1 {
        ""
    } else {
        "    let wid = local_idx >> "
    };
    let wid_idx = if num_waves == 1 { "0u" } else { "wid" };

    if has(RdnaComputeWaveHelper::WaveBallot32) {
        let wid_line = if num_waves == 1 {
            String::new()
        } else {
            format!("{wid_decl}{wave_shift}u;\n")
        };
        let pred_cond = if is_wave32 {
            "predicate"
        } else {
            "predicate && (lane < 32u)"
        };
        let _ = writeln!(
            out,
            "fn {p}wave_ballot32(local_idx: u32, predicate: bool) -> u32 {{
    let lane = local_idx & {lane_mask}u;
{wid_line}    if (lane == 0u) {{
        atomicStore(&{p}wave_ballot_lo[{wid_idx}], 0u);
    }}
    workgroupBarrier();
    if ({pred_cond}) {{
        atomicOr(&{p}wave_ballot_lo[{wid_idx}], 1u << (lane & 31u));
    }}
    workgroupBarrier();
    let lo = atomicLoad(&{p}wave_ballot_lo[{wid_idx}]);
    workgroupBarrier();
    return lo;
}}
"
        );
    }

    if has(RdnaComputeWaveHelper::WaveBallot64) {
        if !smem.need_ballot_hi {
            let _ = writeln!(
                out,
                "fn {p}wave_ballot64(local_idx: u32, predicate: bool) -> vec2<u32> {{
    return vec2<u32>({p}wave_ballot32(local_idx, predicate), 0u);
}}
"
            );
        } else {
            let wid_line = if num_waves == 1 {
                String::new()
            } else {
                format!("{wid_decl}{wave_shift}u;\n")
            };
            let _ = writeln!(
                out,
                "fn {p}wave_ballot64(local_idx: u32, predicate: bool) -> vec2<u32> {{
    let lane = local_idx & {lane_mask}u;
{wid_line}    if (lane == 0u) {{
        atomicStore(&{p}wave_ballot_lo[{wid_idx}], 0u);
        atomicStore(&{p}wave_ballot_hi[{wid_idx}], 0u);
    }}
    workgroupBarrier();
    if (predicate) {{
        let bit = 1u << (lane & 31u);
        if (lane < 32u) {{
            atomicOr(&{p}wave_ballot_lo[{wid_idx}], bit);
        }} else {{
            atomicOr(&{p}wave_ballot_hi[{wid_idx}], bit);
        }}
    }}
    workgroupBarrier();
    let lo = atomicLoad(&{p}wave_ballot_lo[{wid_idx}]);
    let hi = atomicLoad(&{p}wave_ballot_hi[{wid_idx}]);
    workgroupBarrier();
    return vec2<u32>(lo, hi);
}}
"
            );
        }
    }

    if has(RdnaComputeWaveHelper::ReadFirstLane) {
        if smem.need_wave_bcast {
            if num_waves == 1 {
                let _ = writeln!(
                    out,
                    "fn {p}v_readfirstlane_b32(local_idx: u32, value: u32) -> u32 {{
    if ((local_idx & {lane_mask}u) == 0u) {{
        {p}wave_bcast[0u] = value;
    }}
    workgroupBarrier();
    let out_val = {p}wave_bcast[0u];
    workgroupBarrier();
    return out_val;
}}
"
                );
            } else {
                let _ = writeln!(
                    out,
                    "fn {p}v_readfirstlane_b32(local_idx: u32, value: u32) -> u32 {{
    let wid = local_idx >> {wave_shift}u;
    if ((local_idx & {lane_mask}u) == 0u) {{
        {p}wave_bcast[wid] = value;
    }}
    workgroupBarrier();
    let out_val = {p}wave_bcast[wid];
    workgroupBarrier();
    return out_val;
}}
"
                );
            }
        } else {
            let _ = writeln!(
                out,
                "fn {p}v_readfirstlane_b32(local_idx: u32, value: u32) -> u32 {{
    let base = local_idx & {wave_base_mask:#x}u;
    if ((local_idx & {lane_mask}u) == 0u) {{
        {p}wave_scratch[base] = value;
    }}
    workgroupBarrier();
    let out_val = {p}wave_scratch[base];
    workgroupBarrier();
    return out_val;
}}
"
            );
        }
    }

    if has(RdnaComputeWaveHelper::ReadLane) {
        if full_waves {
            let _ = writeln!(
                out,
                "fn {p}v_readlane_b32(local_idx: u32, value: u32, src_lane: u32) -> u32 {{
    let base = local_idx & {wave_base_mask:#x}u;
    {p}wave_scratch[local_idx] = value;
    workgroupBarrier();
    let loaded = {p}wave_scratch[base + (src_lane & {lane_mask}u)];
    workgroupBarrier();
    return select(value, loaded, src_lane < {lanes}u);
}}
"
            );
        } else {
            let _ = writeln!(
                out,
                "fn {p}v_readlane_b32(local_idx: u32, value: u32, src_lane: u32) -> u32 {{
    let base = local_idx & {wave_base_mask:#x}u;
    {p}wave_scratch[local_idx] = value;
    workgroupBarrier();
    let slot = base + (src_lane & {lane_mask}u);
    let safe_slot = min(slot, {threads}u - 1u);
    let loaded = {p}wave_scratch[safe_slot];
    workgroupBarrier();
    return select(value, loaded, (src_lane < {lanes}u) && (slot < {threads}u));
}}
"
            );
        }
    }

    if has(RdnaComputeWaveHelper::WaveShuffle) {
        let _ = writeln!(
            out,
            "fn {p}wave_shuffle_b32(local_idx: u32, value: u32, src_lane: u32) -> u32 {{
    return {p}v_readlane_b32(local_idx, value, src_lane);
}}
"
        );
    }

    if has(RdnaComputeWaveHelper::WaveShuffleXor) {
        let _ = writeln!(
            out,
            "fn {p}wave_shuffle_xor_b32(local_idx: u32, value: u32, xor_mask: u32) -> u32 {{
    let lane = local_idx & {lane_mask}u;
    return {p}v_readlane_b32(local_idx, value, lane ^ (xor_mask & {lane_mask}u));
}}
"
        );
    }

    if has(RdnaComputeWaveHelper::DsSwizzle) {
        if is_wave32 {
            let _ = writeln!(
                out,
                "fn {p}ds_swizzle_b32(local_idx: u32, value: u32, offset16: u32) -> u32 {{
    let lane = local_idx & 31u;
    let qd_shift = (lane & 3u) << 1u;
    let qd_lane = (lane & 0x1cu) | ((offset16 >> qd_shift) & 3u);
    let and_mask = offset16 & 31u;
    let or_mask = (offset16 >> 5u) & 31u;
    let xor_mask = (offset16 >> 10u) & 31u;
    let bit_lane = ((lane & and_mask) | or_mask) ^ xor_mask;
    let src_lane = select(bit_lane, qd_lane, (offset16 & 0x8000u) != 0u);
    return {p}v_readlane_b32(local_idx, value, src_lane);
}}
"
            );
        } else {
            let _ = writeln!(
                out,
                "fn {p}ds_swizzle_b32(local_idx: u32, value: u32, offset16: u32) -> u32 {{
    let lane = local_idx & 63u;
    let qd_shift = (lane & 3u) << 1u;
    let qd_lane = (lane & 0x3cu) | ((offset16 >> qd_shift) & 3u);
    let and_mask = offset16 & 31u;
    let or_mask = (offset16 >> 5u) & 31u;
    let xor_mask = (offset16 >> 10u) & 31u;
    let bit_lane = (lane & 32u) | ((((lane & 31u) & and_mask) | or_mask) ^ xor_mask);
    let src_lane = select(bit_lane, qd_lane, (offset16 & 0x8000u) != 0u);
    return {p}v_readlane_b32(local_idx, value, src_lane);
}}
"
            );
        }
    }

    if has(RdnaComputeWaveHelper::DsBpermute) {
        let _ = writeln!(
            out,
            "fn {p}ds_bpermute_b32(local_idx: u32, byte_addr: u32, value: u32) -> u32 {{
    let src_lane = (byte_addr >> 2u) & {lane_mask}u;
    return {p}v_readlane_b32(local_idx, value, src_lane);
}}
"
        );
    }

    let wave_end_expr = if full_waves {
        format!("base + {lanes}u")
    } else {
        format!("min(base + {lanes}u, {threads}u)")
    };

    if has(RdnaComputeWaveHelper::DsPermute) {
        let _ = writeln!(
            out,
            "// Forward permute (push): each lane publishes (dst_lane, value); each lane scans its wave in
// ascending order so collisions resolve with exact RDNA2 highest-lane-wins semantics (0 if none).
fn {p}ds_permute_b32(local_idx: u32, byte_addr: u32, value: u32) -> u32 {{
    let lane = local_idx & {lane_mask}u;
    let base = local_idx & {wave_base_mask:#x}u;
    let dst_lane = (byte_addr >> 2u) & {lane_mask}u;
    {p}wave_scratch[local_idx] = value;
    {p}wave_dst_lane[local_idx] = dst_lane;
    workgroupBarrier();
    let wave_end = {wave_end_expr};
    var result: u32 = 0u;
    for (var s: u32 = base; s < wave_end; s = s + 1u) {{
        if ({p}wave_dst_lane[s] == lane) {{
            result = {p}wave_scratch[s];
        }}
    }}
    workgroupBarrier();
    return result;
}}
"
        );
    }

    let emit_reduce = |out: &mut String, fn_name: &str, combine_rhs: &str| {
        let _ = writeln!(
            out,
            "fn {p}{fn_name}(local_idx: u32, value: u32) -> u32 {{
    let base = local_idx & {wave_base_mask:#x}u;
    {p}wave_scratch[local_idx] = value;
    workgroupBarrier();
    let wave_end = {wave_end_expr};
    var acc: u32 = {p}wave_scratch[base];
    for (var s: u32 = base + 1u; s < wave_end; s = s + 1u) {{
        acc = {combine_rhs};
    }}
    workgroupBarrier();
    return acc;
}}
"
        );
    };

    if has(RdnaComputeWaveHelper::WaveReduceAdd) {
        emit_reduce(&mut out, "wave_reduce_add_u32", &format!("acc + {p}wave_scratch[s]"));
    }
    if has(RdnaComputeWaveHelper::WaveReduceMin) {
        emit_reduce(&mut out, "wave_reduce_min_u32", &format!("min(acc, {p}wave_scratch[s])"));
    }
    if has(RdnaComputeWaveHelper::WaveReduceMax) {
        emit_reduce(&mut out, "wave_reduce_max_u32", &format!("max(acc, {p}wave_scratch[s])"));
    }
    if has(RdnaComputeWaveHelper::WaveReduceAnd) {
        emit_reduce(&mut out, "wave_reduce_and_u32", &format!("acc & {p}wave_scratch[s]"));
    }
    if has(RdnaComputeWaveHelper::WaveReduceOr) {
        emit_reduce(&mut out, "wave_reduce_or_u32", &format!("acc | {p}wave_scratch[s]"));
    }
    if has(RdnaComputeWaveHelper::WaveReduceXor) {
        emit_reduce(&mut out, "wave_reduce_xor_u32", &format!("acc ^ {p}wave_scratch[s]"));
    }

    if has(RdnaComputeWaveHelper::WaveExclusiveAdd) {
        let _ = writeln!(
            out,
            "fn {p}wave_exclusive_add_u32(local_idx: u32, value: u32) -> u32 {{
    let base = local_idx & {wave_base_mask:#x}u;
    {p}wave_scratch[local_idx] = value;
    workgroupBarrier();
    var acc: u32 = 0u;
    for (var s: u32 = base; s < local_idx; s = s + 1u) {{
        acc = acc + {p}wave_scratch[s];
    }}
    workgroupBarrier();
    return acc;
}}"
        );
    }

    out
}

/// Emit a complete, self-contained, baseline-WebGPU (`Capabilities::empty()`) WGSL helper library
/// emulating RDNA2 Wave32/Wave64 operations via `var<workgroup>` scratch arrays and
/// `workgroupBarrier()`:
///
/// - `v_mbcnt_lo_u32_b32`, `v_mbcnt_hi_u32_b32`, `v_mbcnt_u64`
/// - `s_bcnt1_i32_b32/b64`, `s_ff0_i32_b32/b64`, `s_ff1_i32_b32/b64`, `s_flbit_i32_b32/b64`,
///   `s_flbit_i32`, `s_flbit_i32_i64`
/// - `wave_ballot32`, `wave_ballot64` (`v_cmp_*` -> 32/64-bit lane mask)
/// - `v_readfirstlane_b32`, `v_readlane_b32`, `wave_shuffle_b32`, `wave_shuffle_xor_b32`
/// - `ds_swizzle_b32` (quad permute `QDMode`, butterfly/XOR/FFT/mask `Bitmode`)
/// - `ds_bpermute_b32` (pull by `byte_addr >> 2`) and `ds_permute_b32` (scatter/push with exact
///   RDNA2 highest-lane-wins semantics and zero data races)
pub fn rdna_compute_wave_emul_wgsl(config: &RdnaComputeWaveEmulConfig) -> String {
    rdna_compute_wave_emul_wgsl_selective(config, &RdnaComputeWaveHelper::ALL)
}

/// Emit ONLY the requested [`RdnaComputeWaveHelper`] subset as native WebGPU subgroup helpers
/// (omitting `enable subgroups;`; prepend [`WGSL_SUBGROUPS_ENABLE`] for Dawn/Tint).
pub fn rdna_native_subgroup_wave_wgsl_selective(
    prefix: &str,
    helpers: &[RdnaComputeWaveHelper],
) -> String {
    let selected: BTreeSet<RdnaComputeWaveHelper> = helpers.iter().copied().collect();
    if selected.is_empty() {
        return String::new();
    }
    let p = if prefix.is_empty() || !is_wgsl_identifier(prefix.trim_end_matches('_')) {
        DEFAULT_HELPER_PREFIX
    } else {
        prefix
    };
    let has = |h: RdnaComputeWaveHelper| selected.contains(&h);
    let mut out = String::with_capacity(1024);
    out.push_str(
        "// Native WebGPU subgroups RDNA2 wave library (prepend WGSL_SUBGROUPS_ENABLE for Dawn/Tint)\n",
    );

    let bitmask_helpers: Vec<RdnaBitmaskHelper> =
        selected.iter().filter_map(|h| h.as_bitmask()).collect();
    if !bitmask_helpers.is_empty() {
        out.push_str(&rdna_bitmask_helpers_wgsl(p, &bitmask_helpers));
        out.push('\n');
    }

    if has(RdnaComputeWaveHelper::MbcntLo) {
        let _ = writeln!(
            out,
            "fn {p}v_mbcnt_lo_u32_b32(mask: u32, acc: u32, sg_lane: u32) -> u32 {{
    let partial = (1u << (sg_lane & 31u)) - 1u;
    let low_mask = select(partial, 0xffffffffu, sg_lane >= 32u);
    return countOneBits(mask & low_mask) + acc;
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::MbcntHi) {
        let _ = writeln!(
            out,
            "fn {p}v_mbcnt_hi_u32_b32(mask: u32, acc: u32, sg_lane: u32) -> u32 {{
    let partial = (1u << (sg_lane & 31u)) - 1u;
    let hi_mask = select(select(0u, partial, sg_lane >= 32u), 0xffffffffu, sg_lane >= 64u);
    return countOneBits(mask & hi_mask) + acc;
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::MbcntU64) {
        let _ = writeln!(
            out,
            "fn {p}v_mbcnt_u64(mask: vec2<u32>, sg_lane: u32) -> u32 {{
    let partial = (1u << (sg_lane & 31u)) - 1u;
    let ge32 = sg_lane >= 32u;
    let lo_mask = select(partial, 0xffffffffu, ge32);
    let hi_mask = select(select(0u, partial, ge32), 0xffffffffu, sg_lane >= 64u);
    return countOneBits(mask.x & lo_mask) + countOneBits(mask.y & hi_mask);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveBallot64) {
        let _ = writeln!(
            out,
            "fn {p}wave_ballot64(predicate: bool) -> vec2<u32> {{
    return subgroupBallot(predicate).xy;
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveBallot32) {
        let _ = writeln!(
            out,
            "fn {p}wave_ballot32(predicate: bool) -> u32 {{
    return subgroupBallot(predicate).x;
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::ReadFirstLane) {
        let _ = writeln!(
            out,
            "fn {p}v_readfirstlane_b32(value: u32) -> u32 {{
    return subgroupBroadcastFirst(value);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::ReadLane) {
        let _ = writeln!(
            out,
            "fn {p}v_readlane_b32(value: u32, src_lane: u32) -> u32 {{
    return subgroupShuffle(value, src_lane);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveShuffle) {
        let _ = writeln!(
            out,
            "fn {p}wave_shuffle_b32(value: u32, src_lane: u32) -> u32 {{
    return subgroupShuffle(value, src_lane);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveShuffleXor) {
        let _ = writeln!(
            out,
            "fn {p}wave_shuffle_xor_b32(value: u32, xor_mask: u32) -> u32 {{
    return subgroupShuffleXor(value, xor_mask);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::DsSwizzle) {
        let _ = writeln!(
            out,
            "fn {p}ds_swizzle_b32(sg_lane: u32, value: u32, offset16: u32) -> u32 {{
    let clamped = sg_lane & 63u;
    let qd_shift = (clamped & 3u) << 1u;
    let qd_lane = (clamped & 0x3cu) | ((offset16 >> qd_shift) & 3u);
    let and_mask = offset16 & 31u;
    let or_mask = (offset16 >> 5u) & 31u;
    let xor_mask = (offset16 >> 10u) & 31u;
    let bit_lane = (clamped & 32u) | ((((clamped & 31u) & and_mask) | or_mask) ^ xor_mask);
    let src_lane = select(bit_lane, qd_lane, (offset16 & 0x8000u) != 0u);
    return subgroupShuffle(value, src_lane);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::DsBpermute) {
        let _ = writeln!(
            out,
            "fn {p}ds_bpermute_b32(byte_addr: u32, value: u32, lane_mask: u32) -> u32 {{
    let src_lane = (byte_addr >> 2u) & (lane_mask & 63u);
    return subgroupShuffle(value, src_lane);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveReduceAdd) {
        let _ = writeln!(
            out,
            "fn {p}wave_reduce_add_u32(value: u32) -> u32 {{
    return subgroupAdd(value);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveReduceMin) {
        let _ = writeln!(
            out,
            "fn {p}wave_reduce_min_u32(value: u32) -> u32 {{
    return subgroupMin(value);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveReduceMax) {
        let _ = writeln!(
            out,
            "fn {p}wave_reduce_max_u32(value: u32) -> u32 {{
    return subgroupMax(value);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveReduceAnd) {
        let _ = writeln!(
            out,
            "fn {p}wave_reduce_and_u32(value: u32) -> u32 {{
    return subgroupAnd(value);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveReduceOr) {
        let _ = writeln!(
            out,
            "fn {p}wave_reduce_or_u32(value: u32) -> u32 {{
    return subgroupOr(value);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveReduceXor) {
        let _ = writeln!(
            out,
            "fn {p}wave_reduce_xor_u32(value: u32) -> u32 {{
    return subgroupXor(value);
}}
"
        );
    }
    if has(RdnaComputeWaveHelper::WaveExclusiveAdd) {
        let _ = writeln!(
            out,
            "fn {p}wave_exclusive_add_u32(value: u32) -> u32 {{
    return subgroupExclusiveAdd(value);
}}"
        );
    }

    out
}

/// Emit a native WebGPU subgroups WGSL helper library for RDNA2 wave ops
/// (`v_mbcnt_lo/hi_u32_b32`, `s_bcnt1_i32_b64`, `s_ff0`/`s_ff1`/`s_flbit`, `wave_ballot32/64`,
/// `v_readfirstlane_b32`, `v_readlane_b32`, `wave_shuffle_b32`, `wave_shuffle_xor_b32`,
/// `ds_swizzle_b32`, `ds_bpermute_b32`).
///
/// Prepend [`WGSL_SUBGROUPS_ENABLE`] (`enable subgroups;\n`) when submitting to a WebGPU adapter
/// with `subgroups` enabled; it is omitted here so `naga::front::wgsl::parse_str` parses and
/// validates the emitted helpers directly under `Capabilities::SUBGROUP` (matching
/// [`WaveLoweringReport::wgsl_preamble`]).
pub fn rdna_native_subgroup_wave_wgsl(prefix: &str) -> String {
    rdna_native_subgroup_wave_wgsl_selective(prefix, &RdnaComputeWaveHelper::ALL)
}

/// Emit ONLY the requested [`RdnaComputeWaveHelper`] subset for the chosen [`WaveEmulMode`].
pub fn rdna_wave_emul_wgsl_selective(
    mode: WaveEmulMode,
    config: &RdnaComputeWaveEmulConfig,
    helpers: &[RdnaComputeWaveHelper],
) -> String {
    if helpers.is_empty() {
        return String::new();
    }
    match mode {
        WaveEmulMode::WorkgroupLds => rdna_compute_wave_emul_wgsl_selective(config, helpers),
        WaveEmulMode::Subgroups => {
            let body = rdna_native_subgroup_wave_wgsl_selective(&config.prefix, helpers);
            let needs_enable = helpers
                .iter()
                .any(|h| h.uses_native_subgroup_builtin());
            if needs_enable {
                format!("{WGSL_SUBGROUPS_ENABLE}{body}")
            } else {
                body
            }
        }
    }
}

/// Scan `wgsl_body` for `{prefix}<helper>` references and emit ONLY the referenced RDNA2 wave
/// helpers (plus transitive dependencies) and ONLY their required `var<workgroup>` arrays.
pub fn rdna_wave_emul_wgsl_for_source(
    mode: WaveEmulMode,
    config: &RdnaComputeWaveEmulConfig,
    wgsl_body: &str,
) -> String {
    let p = if config.prefix.is_empty() || !is_wgsl_identifier(config.prefix.trim_end_matches('_'))
    {
        DEFAULT_HELPER_PREFIX
    } else {
        config.prefix.as_str()
    };
    let mut used = Vec::new();
    for token in wgsl_body.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        let Some(suffix) = token.strip_prefix(p) else {
            continue;
        };
        if suffix.is_empty() {
            continue;
        }
        for helper in RdnaComputeWaveHelper::ALL {
            if suffix == helper.function_suffix() {
                used.push(helper);
                break;
            }
        }
    }
    rdna_wave_emul_wgsl_selective(mode, config, &used)
}

/// Emit the standalone RDNA2 wave helper WGSL library for the chosen [`WaveEmulMode`].
///
/// * [`WaveEmulMode::WorkgroupLds`]: baseline WebGPU `var<workgroup>` + `workgroupBarrier()`.
/// * [`WaveEmulMode::Subgroups`]: prepends [`WGSL_SUBGROUPS_ENABLE`] (`enable subgroups;`) and
///   emits 1-cycle hardware subgroup helpers with zero workgroup barriers.
pub fn rdna_wave_emul_wgsl(mode: WaveEmulMode, config: &RdnaComputeWaveEmulConfig) -> String {
    rdna_wave_emul_wgsl_selective(mode, config, &RdnaComputeWaveHelper::ALL)
}

/// Emit a standalone WGSL prelude for lowering RDNA2 `s_sendmsg(GS_ALLOC_REQ)` (`m0[10:0]` vertex
/// count, `m0[22:12]` primitive count) into an indexed-indirect draw buffer allocation in a
/// mesh-to-compute shader.
///
/// Validates under baseline WebGPU (`Capabilities::empty()`).
pub fn rdna_gs_alloc_req_wgsl(
    prefix: &str,
    group: u32,
    draw_args_binding: u32,
    max_vertices: u32,
    max_primitives: u32,
    indices_per_primitive: u32,
) -> String {
    let p = if prefix.is_empty() || !is_wgsl_identifier(prefix.trim_end_matches('_')) {
        DEFAULT_HELPER_PREFIX
    } else {
        prefix
    };
    let max_v = max_vertices.clamp(1, D3D_MAX_MESH_OUTPUT_VERTICES);
    let max_p = max_primitives.clamp(1, D3D_MAX_MESH_OUTPUT_PRIMITIVES);
    let ipp = indices_per_primitive.clamp(1, 3);
    let alloc_stmt = match ipp {
        1 => format!("{p}gs_alloc_prim_base = atomicAdd(&{p}gs_draw_args.index_count, counts.y);"),
        2 => format!(
            "{p}gs_alloc_prim_base = atomicAdd(&{p}gs_draw_args.index_count, counts.y << 1u) >> 1u;"
        ),
        _ => format!(
            "{p}gs_alloc_prim_base = atomicAdd(&{p}gs_draw_args.index_count, counts.y * {p}GS_INDICES_PER_PRIM) / {p}GS_INDICES_PER_PRIM;"
        ),
    };

    format!(
        "// RDNA2 s_sendmsg(GS_ALLOC_REQ) meshlet allocation helper
const {p}GS_MAX_VERTICES: u32 = {max_v}u;
const {p}GS_MAX_PRIMITIVES: u32 = {max_p}u;
const {p}GS_INDICES_PER_PRIM: u32 = {ipp}u;

struct {p}GsAllocResult {{
    vertex_count: u32,
    primitive_count: u32,
    primitive_base: u32,
}}

struct {p}GsDrawIndexedIndirectArgs {{
    index_count: atomic<u32>,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}}

@group({group}) @binding({draw_args_binding}) var<storage, read_write> {p}gs_draw_args: {p}GsDrawIndexedIndirectArgs;
var<workgroup> {p}gs_alloc_prim_base: u32;

// Unpack GFX10.3 M0 register for MSG_GS_ALLOC_REQ: m0[10:0] = vertex count, m0[22:12] = primitive count.
fn {p}decode_gs_alloc_m0(m0: u32) -> vec2<u32> {{
    let verts = min(m0 & 0x7ffu, {p}GS_MAX_VERTICES);
    let prims = min((m0 >> 12u) & 0x7ffu, {p}GS_MAX_PRIMITIVES);
    return vec2<u32>(verts, prims);
}}

// Must be called in workgroup-uniform control flow by every lane of the mesh workgroup.
fn {p}gs_alloc_req(local_idx: u32, m0: u32) -> {p}GsAllocResult {{
    let counts = {p}decode_gs_alloc_m0(m0);
    if (local_idx == 0u) {{
        if (counts.y > 0u) {{
            {alloc_stmt}
        }} else {{
            {p}gs_alloc_prim_base = 0u;
        }}
    }}
    let base = workgroupUniformLoad(&{p}gs_alloc_prim_base);
    return {p}GsAllocResult(counts.x, counts.y, base);
}}
"
    )
}
