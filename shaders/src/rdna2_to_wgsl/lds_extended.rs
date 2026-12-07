//! Extended RDNA2 (GFX10.3) compute LDS operations and dynamic workgroup storage sizing:
//!
//! - `ds_cmpst_b32` (`0x10`) and `ds_cmpst_rtn_b32` (`0x30`): 32-bit LDS atomic compare-and-swap
//!   (`atomicCompareExchangeWeak(&lds[idx], data0, data1)`), returning `old_value` into `vdst`
//!   when `returns_value` is true (safe when `vdst` aliases `addr`, `data0`, or `data1`).
//! - `ds_append` (`0x3E`): `M0`-addressed wave-wide active-lane append into LDS
//!   (`atomicAdd(&lds[(M0 & 0xFFFF) + imm16 >> 2], popcount(EXEC))`) returning the wave-uniform
//!   pre-increment base into `vdst`. Uses `subgroupAdd`/`subgroupMin` in subgroup mode so every
//!   hardware subgroup (32-wide NVIDIA/Apple/Intel or 64-wide AMD) claims a disjoint slice in
//!   uniform control flow, with an exact per-active-lane fallback in LDS emulation mode.
//! - Exact-fit dynamic LDS array sizing (`compute_lds_dwords` & `compute_wave_lds_dwords`):
//!   - `pg6_wave_lds` is sized to the exact workgroup wave footprint (`64`, `128`, `192`, `256`
//!     dwords; falling back to `256` when unknown or > 256).
//!   - `lds` shrinks to the exact power-of-2 size (`64`..=`2048` dwords) ONLY when a sound static
//!     bound analysis proves every LDS access is strictly in-bounds; whenever any dynamic or
//!     unproven LDS address exists it retains the full `4096` dwords (16 KiB), upgrading to
//!     `8192` dwords (32 KiB) when offsets exceed 16 KiB (and `wave_lds` is absent).

use std::collections::HashSet;

use naga::{
    AtomicFunction, BinaryOperator, Block, CollectiveOperation, Expression, Handle,
    PredeclaredType, Scalar, Statement, SubgroupOperation,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::wave_emul::emit_subgroup_collective;

use super::ir_state::IrEmitter;
use super::types::LDS_WORKGROUP_DWORDS;

/// Minimum power-of-2 LDS capacity (64 dwords = 256 B) when all LDS accesses are provably bounded.
pub(super) const MIN_LDS_WORKGROUP_DWORDS: u32 = 64;

/// GFX10.3 `COMPUTE_PGM_RSRC2.LDS_SIZE` (bits `[23:15]`) granularity: 128 dwords = 512 bytes.
pub(crate) const RSRC2_LDS_GRANULARITY_BYTES: u32 = 512;

/// Extract hardware LDS allocation size in bytes from GFX10.3 `COMPUTE_PGM_RSRC2.LDS_SIZE`
/// (bits `[23:15]`, 9-bit granulated count in 512-byte blocks). Returns `None` when `LDS_SIZE == 0`.
#[inline]
pub(crate) fn rsrc2_lds_size_bytes(compute_pgm_rsrc2: u32) -> Option<u32> {
    let blocks = (compute_pgm_rsrc2 >> 15) & 0x1FF;
    if blocks == 0 {
        None
    } else {
        blocks.checked_mul(RSRC2_LDS_GRANULARITY_BYTES)
    }
}

/// Extended LDS capacity (32 KiB = 8192 u32 dwords) used when a compute shader addresses
/// LDS offsets >= 16 KiB (`0x4000`) and does not also allocate `wave_lds`.
pub(super) const EXTENDED_LDS_WORKGROUP_DWORDS: u32 = 8192;

/// Maximum `pg6_wave_lds` capacity (256 u32 dwords = 1 KiB, matching `local_idx & 255u`).
pub(super) const MAX_WAVE_LDS_DWORDS: u32 = 256;

/// Wave-lane alignment granularity (64 lanes) for `pg6_wave_lds` indexing
/// (`(slot & !63u) | (lane & 63u)`).
const WAVE_LDS_LANE_GRANULARITY: u32 = 64;

/// Compute the exact lossless `pg6_wave_lds` element count for `workgroup_size`.
///
/// Never allocates fewer than `wg_x * wg_y * wg_z` elements (rounded up to the 64-lane wave
/// granularity required by `wave_base | (lane & 63u)`), and falls back to `256` whenever the
/// workgroup size is unknown/zero, overflows, or exceeds `256` threads.
pub(super) fn compute_wave_lds_dwords(workgroup_size: [u32; 3]) -> u32 {
    let [wx, wy, wz] = workgroup_size;
    if wx == 0 || wy == 0 || wz == 0 {
        return MAX_WAVE_LDS_DWORDS;
    }
    let Some(threads) = wx.checked_mul(wy).and_then(|xy| xy.checked_mul(wz)) else {
        return MAX_WAVE_LDS_DWORDS;
    };
    if threads > MAX_WAVE_LDS_DWORDS {
        return MAX_WAVE_LDS_DWORDS;
    }
    threads
        .next_multiple_of(WAVE_LDS_LANE_GRANULARITY)
        .clamp(WAVE_LDS_LANE_GRANULARITY, MAX_WAVE_LDS_DWORDS)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum U32Bound {
    Unknown,
    Const(u32),
    Max(u32),
}

impl U32Bound {
    #[inline]
    fn upper(self) -> Option<u32> {
        match self {
            Self::Const(v) | Self::Max(v) => Some(v),
            Self::Unknown => None,
        }
    }

    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            (Self::Const(a) | Self::Max(a), Self::Const(b) | Self::Max(b)) => Self::Max(a.max(b)),
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn bit_and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => Self::Const(a & b),
            (Self::Const(a) | Self::Max(a), Self::Const(b) | Self::Max(b)) => Self::Max(a.min(b)),
            (Self::Const(a) | Self::Max(a), Self::Unknown)
            | (Self::Unknown, Self::Const(a) | Self::Max(a)) => Self::Max(a),
            (Self::Unknown, Self::Unknown) => Self::Unknown,
        }
    }

    #[inline]
    fn min_u32(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => Self::Const(a.min(b)),
            (Self::Const(a) | Self::Max(a), Self::Const(b) | Self::Max(b)) => Self::Max(a.min(b)),
            (Self::Const(a) | Self::Max(a), Self::Unknown)
            | (Self::Unknown, Self::Const(a) | Self::Max(a)) => Self::Max(a),
            (Self::Unknown, Self::Unknown) => Self::Unknown,
        }
    }

    #[inline]
    fn bit_or(self, other: Self) -> Self {
        let ceil_mask = |v: u32| if v == 0 { 0 } else { u32::MAX >> v.leading_zeros() };
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => Self::Const(a | b),
            (Self::Const(a) | Self::Max(a), Self::Const(b) | Self::Max(b)) => {
                Self::Max(ceil_mask(a) | ceil_mask(b))
            }
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn add_nc(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => Self::Const(a.wrapping_add(b)),
            (Self::Const(a) | Self::Max(a), Self::Const(b) | Self::Max(b)) => {
                a.checked_add(b).map_or(Self::Unknown, Self::Max)
            }
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn mul_u32(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => Self::Const(a.wrapping_mul(b)),
            (Self::Const(a) | Self::Max(a), Self::Const(b) | Self::Max(b)) => {
                a.checked_mul(b).map_or(Self::Unknown, Self::Max)
            }
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn shl(self, shift: Self) -> Self {
        let Self::Const(s) = shift else {
            return Self::Unknown;
        };
        let k = s & 31;
        match self {
            Self::Const(v) => Self::Const(v.wrapping_shl(k)),
            Self::Max(hi) => {
                if (u64::from(hi) << k) <= u64::from(u32::MAX) {
                    Self::Max(hi << k)
                } else {
                    Self::Unknown
                }
            }
            Self::Unknown => Self::Unknown,
        }
    }

    #[inline]
    fn lshr(self, shift: Self) -> Self {
        let Self::Const(s) = shift else {
            return Self::Unknown;
        };
        let k = s & 31;
        match self {
            Self::Const(v) => Self::Const(v >> k),
            Self::Max(hi) => Self::Max(hi >> k),
            Self::Unknown => {
                if k == 0 {
                    Self::Unknown
                } else {
                    Self::Max(u32::MAX >> k)
                }
            }
        }
    }

    #[inline]
    fn bfe_u32(self, offset: Self, width: Self) -> Self {
        let Self::Const(w_raw) = width else {
            return Self::Unknown;
        };
        let w = w_raw & 31;
        if w == 0 {
            return Self::Const(0);
        }
        let mask = (1u32 << w) - 1;
        match (self, offset) {
            (Self::Const(v), Self::Const(off)) => Self::Const((v >> (off & 31)) & mask),
            _ => Self::Max(mask),
        }
    }
}

fn eval_src_operand(
    src: u16,
    literal: Option<u32>,
    vgprs: &[U32Bound; 256],
    sgprs: &[U32Bound; 106],
    m0: U32Bound,
) -> U32Bound {
    match src {
        0..=105 => sgprs[src as usize],
        124 => m0,
        128..=192 => U32Bound::Const(u32::from(src - 128)),
        193..=208 => U32Bound::Const((-((src - 192) as i32)) as u32),
        240 => U32Bound::Const(0.5f32.to_bits()),
        241 => U32Bound::Const((-0.5f32).to_bits()),
        242 => U32Bound::Const(1.0f32.to_bits()),
        243 => U32Bound::Const((-1.0f32).to_bits()),
        244 => U32Bound::Const(2.0f32.to_bits()),
        245 => U32Bound::Const((-2.0f32).to_bits()),
        246 => U32Bound::Const(4.0f32.to_bits()),
        247 => U32Bound::Const((-4.0f32).to_bits()),
        248 => U32Bound::Const((1.0f32 / (2.0f32 * std::f32::consts::PI)).to_bits()),
        255 => literal.map_or(U32Bound::Unknown, U32Bound::Const),
        256..=511 => vgprs[(src - 256) as usize],
        _ => U32Bound::Unknown,
    }
}

fn inst_modifies_exec(inst: &Rdna2Instruction) -> bool {
    match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, .. } => {
            *sdst == 126
                || *sdst == 127
                || matches!(*op, 0x22..=0x39 | 0x3C..=0x47)
                || inst.mnemonic.contains("exec")
        }
        Rdna2Detail::Sop2 { sdst, .. } | Rdna2Detail::Sopk { sdst, .. } => {
            *sdst == 126 || *sdst == 127 || inst.mnemonic.contains("exec")
        }
        Rdna2Detail::Vopc { .. } => inst.mnemonic.starts_with("v_cmpx"),
        Rdna2Detail::Vop3 { op, sdst, .. } => {
            inst.mnemonic.starts_with("v_cmpx")
                || matches!(*sdst, Some(126 | 127))
                || (*op >= 0x10 && *op < 0x100 && inst.mnemonic.contains("cmpx"))
        }
        _ => false,
    }
}

/// Number of consecutive VGPRs starting at `vdst` written by a DS instruction (0 for pure stores /
/// non-returning atomics). Conservative upper bound (4) for any unrecognized DS opcode.
fn ds_vdst_write_count(op: u8) -> u8 {
    match op {
        // Pure writes and non-returning 32-bit/64-bit atomics do not write `vdst`.
        0x00..=0x1F | 0x40..=0x5F | 0xA0 | 0xA1 | 0xDE | 0xDF => 0,
        // 1-dword reads, returning 32-bit atomics, append/consume, and wave-exchange ops.
        0x20..=0x36 | 0x39..=0x3F | 0xA2..=0xA7 | 0xB2 | 0xB3 | 0xB5 | 0xB6 => 1,
        // 2-dword reads and returning 64-bit atomics.
        0x37 | 0x38 | 0x60..=0x76 => 2,
        // 3-dword read (`ds_read_b96`).
        0xFE => 3,
        // 4-dword reads (`ds_read2_b64`, `ds_read2st64_b64`, `ds_read_b128`) or unknown DS ops.
        _ => 4,
    }
}

fn mark_written_regs(
    inst: &Rdna2Instruction,
    vgprs: &mut [bool; 256],
    sgprs: &mut [bool; 106],
    m0: &mut bool,
) {
    let mut mark_v = |base: u8, count: u8| {
        for k in 0..count {
            if let Some(r) = base.checked_add(k) {
                vgprs[r as usize] = true;
            }
        }
    };
    let mut mark_s = |base: u8, count: u8| {
        for k in 0..count {
            if let Some(r) = base.checked_add(k) {
                if (r as usize) < sgprs.len() {
                    sgprs[r as usize] = true;
                } else if r == 124 {
                    *m0 = true;
                }
            }
        }
    };
    match &inst.detail {
        Rdna2Detail::Sop1 { sdst, .. }
        | Rdna2Detail::Sop2 { sdst, .. }
        | Rdna2Detail::Sopk { sdst, .. } => mark_s(*sdst, 2),
        Rdna2Detail::Smem { sdata, .. } => mark_s(*sdata, 16),
        Rdna2Detail::Vop1 { vdst, .. } => mark_v(*vdst, 2),
        Rdna2Detail::Vop2 { vdst, .. }
        | Rdna2Detail::Vop3P { vdst, .. }
        | Rdna2Detail::Vintrp { vdst, .. } => mark_v(*vdst, 1),
        Rdna2Detail::Vop3 { vdst, sdst, .. } => {
            mark_v(*vdst, 2);
            if let Some(sd) = sdst {
                mark_s(*sd, 2);
            }
        }
        Rdna2Detail::Mubuf { vdata, .. } | Rdna2Detail::Mtbuf { vdata, .. } => mark_v(*vdata, 5),
        Rdna2Detail::Mimg { vdata, .. } => mark_v(*vdata, 5),
        Rdna2Detail::Flat { vdst, .. } => mark_v(*vdst, 4),
        Rdna2Detail::Ds { op, vdst, .. } => mark_v(*vdst, ds_vdst_write_count(*op)),
        Rdna2Detail::Sopp { .. }
        | Rdna2Detail::Sopc { .. }
        | Rdna2Detail::Vopc { .. }
        | Rdna2Detail::Exp { .. }
        | Rdna2Detail::Unknown { .. } => {}
    }
}

/// Returns `(max_byte_offset_addend, access_width_bytes, uses_m0_addr)` for a non-wave DS op,
/// or `None` for wave-exchange DS ops that do not touch `var<workgroup> lds`.
fn ds_lds_offset_and_width(op: u8, offset0: u8, offset1: u8) -> Option<(u32, u32, bool)> {
    match op {
        // Wave-exchange ops do not index workgroup LDS memory.
        0x35 | 0x3D | 0xB2 | 0xB3 | 0xB5 | 0xB6 => None,
        // Dual-offset 32-bit (stride 4B) and 64-bit (stride 8B) ops.
        0x0E | 0x37 => Some((u32::from(offset0.max(offset1)) * 4, 4, false)),
        0x4E | 0x77 => Some((u32::from(offset0.max(offset1)) * 8 + 4, 4, false)),
        // Dual-offset stride-64 ops (256B for b32, 512B for b64).
        0x0F | 0x38 => Some((u32::from(offset0.max(offset1)) * 256, 4, false)),
        0x4F | 0x78 => Some((u32::from(offset0.max(offset1)) * 512 + 4, 4, false)),
        // M0-addressed wave-wide append/consume ops.
        0x3E | 0x3F => {
            let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
            Some((imm16, 4, true))
        }
        // Single 16-bit immediate byte offset ops.
        _ => {
            let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
            let extra_bytes = match op {
                0x4D | 0x76 => 4,  // 64-bit (2 dwords: +0, +4)
                0xDE | 0xFE => 8,  // 96-bit (3 dwords: +0, +4, +8)
                0xDF | 0xFF => 12, // 128-bit (4 dwords: +0, +4, +8, +12)
                _ => 0,            // 32-bit or sub-dword (1 dword)
            };
            Some((imm16.saturating_add(extra_bytes), 4, false))
        }
    }
}

/// Determine the power-of-2 LDS dword count required by `instructions` for a compute stage:
/// - Shrinks to `64`, `128`, `256`, `512`, `1024`, or `2048` dwords when a sound static
///   analysis proves every LDS access stays strictly within that size.
/// - Otherwise keeps the full `4096` dwords (16 KiB) whenever any dynamic/unproven LDS address
///   exists and no hardware LDS metadata is supplied.
/// - Upgrades to `8192` dwords (32 KiB) when LDS offsets exceed 16 KiB and `uses_wave_lds` is false.
pub(super) fn compute_lds_dwords(
    instructions: &[Rdna2Instruction],
    uses_lds: bool,
    uses_wave_lds: bool,
) -> u32 {
    compute_lds_dwords_with_hw_hint(instructions, uses_lds, uses_wave_lds, None)
}

/// Exact-fit compute LDS dword sizing with optional hardware `lds_size_bytes` metadata
/// (e.g. from GFX10.3 `COMPUTE_PGM_RSRC2.LDS_SIZE` via [`rsrc2_lds_size_bytes`]).
///
/// When static analysis cannot bound every dynamic LDS address and `lds_size_bytes` is nonzero,
/// sizes `var<workgroup> lds` to `lds_size_bytes.div_ceil(4)` rounded up to a power-of-2 dword
/// count and clamped to `[min_static_dwords, LDS_WORKGROUP_DWORDS]` (`16384 / 4`).
pub(crate) fn compute_lds_dwords_with_hw_hint(
    instructions: &[Rdna2Instruction],
    uses_lds: bool,
    uses_wave_lds: bool,
    lds_size_bytes: Option<u32>,
) -> u32 {
    if !uses_lds {
        return LDS_WORKGROUP_DWORDS;
    }
    let default_bytes = LDS_WORKGROUP_DWORDS * 4;

    // Collect branch targets and detect indirect PC transfers / EXEC mutations for sound
    // basic-block invalidation.
    let mut branch_targets: HashSet<usize> = HashSet::new();
    let mut has_indirect_jump = false;
    let mut any_exec_write = false;
    for inst in instructions {
        if inst_modifies_exec(inst) {
            any_exec_write = true;
        }
        match &inst.detail {
            Rdna2Detail::Sopp {
                branch_target: Some(t),
                ..
            }
            | Rdna2Detail::Sopk {
                branch_target: Some(t),
                ..
            } => {
                if let Ok(u) = usize::try_from(*t) {
                    branch_targets.insert(u);
                }
            }
            Rdna2Detail::Sop1 { op: 0x20 | 0x21 | 0x24, .. } => {
                has_indirect_jump = true;
            }
            _ => {}
        }
    }

    // Entry prologue block (`0..block0_end`) executes strictly straight-line unless offset 0 itself
    // is targeted by a backward branch.
    let mut block0_end = instructions.len();
    if let Some(first) = instructions.first()
        && branch_targets.contains(&first.offset)
    {
        block0_end = 0;
    } else {
        for (idx, inst) in instructions.iter().enumerate() {
            if idx > 0 && branch_targets.contains(&inst.offset) {
                block0_end = idx;
                break;
            }
            if matches!(
                inst.detail,
                Rdna2Detail::Sopp {
                    branch_target: Some(_),
                    ..
                } | Rdna2Detail::Sopk {
                    branch_target: Some(_),
                    ..
                } | Rdna2Detail::Sopp { op: 0x01, .. }
            ) {
                block0_end = idx + 1;
                break;
            }
        }
    }

    let mut written_after_block0_v = [false; 256];
    let mut written_after_block0_s = [false; 106];
    let mut written_after_block0_m0 = false;
    for inst in &instructions[block0_end..] {
        mark_written_regs(
            inst,
            &mut written_after_block0_v,
            &mut written_after_block0_s,
            &mut written_after_block0_m0,
        );
    }

    let mut vgprs = [U32Bound::Unknown; 256];
    let mut sgprs = [U32Bound::Unknown; 106];
    let mut m0 = U32Bound::Unknown;
    let mut exec_may_be_masked = false;

    let mut needs_extended = false;
    let mut all_bounded = !has_indirect_jump;
    let mut saw_lds_access = false;
    let mut max_dword_needed: u32 = 0;
    let mut min_static_dwords: u32 = MIN_LDS_WORKGROUP_DWORDS;

    let mut prev_ended_block = false;
    for (idx, inst) in instructions.iter().enumerate() {
        let starts_new_block = idx >= block0_end
            && (prev_ended_block || branch_targets.contains(&inst.offset));
        if starts_new_block {
            for r in 0..256 {
                if written_after_block0_v[r] {
                    vgprs[r] = U32Bound::Unknown;
                }
            }
            for r in 0..106 {
                if written_after_block0_s[r] {
                    sgprs[r] = U32Bound::Unknown;
                }
            }
            if written_after_block0_m0 {
                m0 = U32Bound::Unknown;
            }
            if any_exec_write {
                exec_may_be_masked = true;
            }
        }
        prev_ended_block = matches!(
            inst.detail,
            Rdna2Detail::Sopp {
                branch_target: Some(_),
                ..
            } | Rdna2Detail::Sopk {
                branch_target: Some(_),
                ..
            } | Rdna2Detail::Sopp { op: 0x01, .. }
        );

        let write_vgpr = |vgprs: &mut [U32Bound; 256], dst: u8, val: U32Bound, masked: bool| {
            let slot = &mut vgprs[dst as usize];
            *slot = if masked { slot.join(val) } else { val };
        };
        let write_sgpr_or_m0 = |sgprs: &mut [U32Bound; 106], m0: &mut U32Bound, dst: u8, val: U32Bound| {
            if (dst as usize) < sgprs.len() {
                sgprs[dst as usize] = val;
            } else if dst == 124 {
                *m0 = val;
            }
        };

        match &inst.detail {
            Rdna2Detail::Ds {
                op,
                offset0,
                offset1,
                addr,
                vdst,
                ..
            } => {
                if let Some((max_off, width, uses_m0)) = ds_lds_offset_and_width(*op, *offset0, *offset1) {
                    saw_lds_access = true;
                    let static_end_byte = max_off.saturating_add(width);
                    min_static_dwords = min_static_dwords.max(static_end_byte.div_ceil(4));
                    if static_end_byte > default_bytes {
                        needs_extended = true;
                    }
                    let base_bound = if uses_m0 {
                        m0.bit_and(U32Bound::Const(0xFFFF))
                    } else {
                        vgprs[*addr as usize]
                    };
                    if let Some(max_base) = base_bound.upper()
                        && let Some(max_eff_byte) = max_base.checked_add(max_off)
                    {
                        let needed = (max_eff_byte >> 2).saturating_add(1);
                        max_dword_needed = max_dword_needed.max(needed);
                        min_static_dwords = min_static_dwords.max(needed);
                    } else {
                        all_bounded = false;
                    }
                }
                for k in 0..ds_vdst_write_count(*op) {
                    if let Some(r) = vdst.checked_add(k) {
                        vgprs[r as usize] = U32Bound::Unknown;
                    }
                }
            }
            Rdna2Detail::Mubuf { lds, vdata, .. } => {
                if *lds {
                    all_bounded = false;
                }
                for k in 0..5u8 {
                    if let Some(r) = vdata.checked_add(k) {
                        vgprs[r as usize] = U32Bound::Unknown;
                    }
                }
            }
            Rdna2Detail::Mtbuf { vdata, .. } => {
                for k in 0..5u8 {
                    if let Some(r) = vdata.checked_add(k) {
                        vgprs[r as usize] = U32Bound::Unknown;
                    }
                }
            }
            Rdna2Detail::Flat { lds, vdst, .. } => {
                if *lds {
                    all_bounded = false;
                }
                for k in 0..4u8 {
                    if let Some(r) = vdst.checked_add(k) {
                        vgprs[r as usize] = U32Bound::Unknown;
                    }
                }
            }
            Rdna2Detail::Mimg { vdata, .. } => {
                for k in 0..5u8 {
                    if let Some(r) = vdata.checked_add(k) {
                        vgprs[r as usize] = U32Bound::Unknown;
                    }
                }
            }
            Rdna2Detail::Smem { sdata, .. } => {
                for k in 0..16u8 {
                    if let Some(r) = sdata.checked_add(k)
                        && (r as usize) < sgprs.len()
                    {
                        sgprs[r as usize] = U32Bound::Unknown;
                    }
                }
            }
            Rdna2Detail::Sop1 {
                op,
                sdst,
                ssrc0,
                literal,
            } => {
                if *op == 0x03 {
                    let val = eval_src_operand(u16::from(*ssrc0), *literal, &vgprs, &sgprs, m0);
                    write_sgpr_or_m0(&mut sgprs, &mut m0, *sdst, val);
                } else {
                    write_sgpr_or_m0(&mut sgprs, &mut m0, *sdst, U32Bound::Unknown);
                    if let Some(hi) = sdst.checked_add(1) {
                        write_sgpr_or_m0(&mut sgprs, &mut m0, hi, U32Bound::Unknown);
                    }
                }
            }
            Rdna2Detail::Sopk { op, sdst, simm16, .. } => {
                if *op == 0x00 {
                    let val = U32Bound::Const((*simm16 as i16 as i32) as u32);
                    write_sgpr_or_m0(&mut sgprs, &mut m0, *sdst, val);
                } else {
                    write_sgpr_or_m0(&mut sgprs, &mut m0, *sdst, U32Bound::Unknown);
                    if let Some(hi) = sdst.checked_add(1) {
                        write_sgpr_or_m0(&mut sgprs, &mut m0, hi, U32Bound::Unknown);
                    }
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                literal,
            } => {
                let a = eval_src_operand(u16::from(*ssrc0), *literal, &vgprs, &sgprs, m0);
                let b = eval_src_operand(u16::from(*ssrc1), *literal, &vgprs, &sgprs, m0);
                let res = match *op {
                    0x00 => Some(a.add_nc(b)),
                    0x0E => Some(a.bit_and(b)),
                    0x10 => Some(a.bit_or(b)),
                    0x1E => Some(a.shl(b)),
                    0x20 => Some(a.lshr(b)),
                    _ => None,
                };
                if let Some(val) = res {
                    write_sgpr_or_m0(&mut sgprs, &mut m0, *sdst, val);
                } else {
                    write_sgpr_or_m0(&mut sgprs, &mut m0, *sdst, U32Bound::Unknown);
                    if let Some(hi) = sdst.checked_add(1) {
                        write_sgpr_or_m0(&mut sgprs, &mut m0, hi, U32Bound::Unknown);
                    }
                }
            }
            Rdna2Detail::Vop1 {
                op,
                vdst,
                src0,
                literal,
            } => {
                if *op == 0x01 {
                    let val = eval_src_operand(*src0, *literal, &vgprs, &sgprs, m0);
                    write_vgpr(&mut vgprs, *vdst, val, exec_may_be_masked);
                } else {
                    vgprs[*vdst as usize] = U32Bound::Unknown;
                    if let Some(hi) = vdst.checked_add(1) {
                        vgprs[hi as usize] = U32Bound::Unknown;
                    }
                }
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                literal,
            } => {
                let s0 = eval_src_operand(*src0, *literal, &vgprs, &sgprs, m0);
                let s1 = vgprs[*vsrc1 as usize];
                let val = match *op {
                    0x0B => s0.bit_and(U32Bound::Const(0x00FF_FFFF))
                        .mul_u32(s1.bit_and(U32Bound::Const(0x00FF_FFFF))),
                    0x13 => s0.min_u32(s1),
                    0x16 => s1.lshr(s0),
                    0x1A => s1.shl(s0),
                    0x1B => s0.bit_and(s1),
                    0x1C => s0.bit_or(s1),
                    0x25 => s0.add_nc(s1),
                    _ => U32Bound::Unknown,
                };
                write_vgpr(&mut vgprs, *vdst, val, exec_may_be_masked);
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                sdst,
                src0,
                src1,
                src2,
                clamp,
                omod,
                abs,
                neg,
                op_sel,
                literal,
            } => {
                let clean = *abs == 0 && *neg == 0 && !*clamp && *omod == 0 && *op_sel == 0;
                let s0 = eval_src_operand(*src0, *literal, &vgprs, &sgprs, m0);
                let s1 = eval_src_operand(*src1, *literal, &vgprs, &sgprs, m0);
                let s2 = eval_src_operand(*src2, *literal, &vgprs, &sgprs, m0);
                let res = if clean {
                    match *op {
                        0x181 => Some(s0),
                        0x10B => Some(
                            s0.bit_and(U32Bound::Const(0x00FF_FFFF))
                                .mul_u32(s1.bit_and(U32Bound::Const(0x00FF_FFFF))),
                        ),
                        0x113 => Some(s0.min_u32(s1)),
                        0x116 => Some(s1.lshr(s0)),
                        0x11A => Some(s1.shl(s0)),
                        0x11B => Some(s0.bit_and(s1)),
                        0x11C => Some(s0.bit_or(s1)),
                        0x125 => Some(s0.add_nc(s1)),
                        0x143 => Some(
                            s0.bit_and(U32Bound::Const(0x00FF_FFFF))
                                .mul_u32(s1.bit_and(U32Bound::Const(0x00FF_FFFF)))
                                .add_nc(s2),
                        ),
                        0x148 => Some(s0.bfe_u32(s1, s2)),
                        0x169 => Some(s0.mul_u32(s1)),
                        0x346 => Some(s0.shl(s1).add_nc(s2)),
                        0x36E | 0x36F => Some(s0.shl(s1).bit_or(s2)),
                        0x371 => Some(s0.bit_and(s1).bit_or(s2)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(val) = res {
                    write_vgpr(&mut vgprs, *vdst, val, exec_may_be_masked);
                } else {
                    vgprs[*vdst as usize] = U32Bound::Unknown;
                    if let Some(hi) = vdst.checked_add(1) {
                        vgprs[hi as usize] = U32Bound::Unknown;
                    }
                }
                if let Some(sd) = sdst {
                    write_sgpr_or_m0(&mut sgprs, &mut m0, *sd, U32Bound::Unknown);
                    if let Some(hi) = sd.checked_add(1) {
                        write_sgpr_or_m0(&mut sgprs, &mut m0, hi, U32Bound::Unknown);
                    }
                }
            }
            Rdna2Detail::Vop3P { vdst, .. } | Rdna2Detail::Vintrp { vdst, .. } => {
                vgprs[*vdst as usize] = U32Bound::Unknown;
            }
            Rdna2Detail::Unknown { .. } => {
                all_bounded = false;
            }
            Rdna2Detail::Sopp { .. }
            | Rdna2Detail::Sopc { .. }
            | Rdna2Detail::Vopc { .. }
            | Rdna2Detail::Exp { .. } => {}
        }

        if inst_modifies_exec(inst) {
            exec_may_be_masked = true;
        }
    }

    if needs_extended {
        return if uses_wave_lds {
            LDS_WORKGROUP_DWORDS
        } else {
            EXTENDED_LDS_WORKGROUP_DWORDS
        };
    }

    if all_bounded && saw_lds_access {
        if max_dword_needed > LDS_WORKGROUP_DWORDS {
            return if !uses_wave_lds && max_dword_needed <= EXTENDED_LDS_WORKGROUP_DWORDS {
                EXTENDED_LDS_WORKGROUP_DWORDS
            } else {
                LDS_WORKGROUP_DWORDS
            };
        }
        return max_dword_needed
            .max(MIN_LDS_WORKGROUP_DWORDS)
            .next_power_of_two()
            .min(LDS_WORKGROUP_DWORDS);
    }

    if let Some(hw_bytes) = lds_size_bytes.filter(|&b| b > 0) {
        let hw_dwords = hw_bytes.div_ceil(4);
        let clamped = hw_dwords
            .max(min_static_dwords)
            .min(LDS_WORKGROUP_DWORDS);
        return clamped.next_power_of_two().min(LDS_WORKGROUP_DWORDS);
    }

    LDS_WORKGROUP_DWORDS
}

impl IrEmitter {
    /// Compute the LDS dword index masked/clamped strictly to the exact declared `self.lds_dwords`.
    fn lds_exact_dword_index(
        &mut self,
        base_addr_u32: Handle<Expression>,
        byte_offset: u32,
    ) -> Handle<Expression> {
        let eff_addr = if byte_offset == 0 {
            base_addr_u32
        } else {
            let off_lit = self.lit_u32(byte_offset);
            self.emit_bin(BinaryOperator::Add, base_addr_u32, off_lit)
        };
        let two = self.lit_u32(2);
        let dword_idx = self.emit_bin(BinaryOperator::ShiftRight, eff_addr, two);
        let lds_len = self.lds_dwords.max(1);
        if lds_len.is_power_of_two() {
            let mask = self.lit_u32(lds_len - 1);
            self.emit_bin(BinaryOperator::And, dword_idx, mask)
        } else {
            let len_lit = self.lit_u32(lds_len);
            self.emit_bin(BinaryOperator::Modulo, dword_idx, len_lit)
        }
    }

    /// Lower GFX10.3 `ds_cmpst_b32` (`0x10`) and `ds_cmpst_rtn_b32` (`0x30`).
    ///
    /// Semantics:
    /// ```text
    /// old = lds[idx];
    /// if (old == data0) { lds[idx] = data1; }
    /// if (returns_value) { vdst = old; }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_ds_cmpst(
        &mut self,
        offset0: u8,
        offset1: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        vdst: u8,
        returns_value: bool,
    ) -> bool {
        if self.stage != ShaderStage::Compute {
            return false;
        }
        let Some(lds_global) = self.lds_global else {
            return false;
        };
        let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
        // Load all input operands before any potential write to `vdst` (handles `vdst == data1`).
        let addr_u = self.load_vgpr_u32_with_compute_id_fallback(addr);
        let cmp_val = self.load_vgpr_u32_with_compute_id_fallback(data0);
        let new_val = self.load_vgpr_u32_with_compute_id_fallback(data1);
        let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
        let idx = self.lds_exact_dword_index(addr_u, imm16);
        let elem_ptr = self.emit_expr(Expression::Access {
            base: lds_ptr,
            index: idx,
        });
        let cmp_ty = self
            .module
            .generate_predeclared_type(PredeclaredType::AtomicCompareExchangeWeakResult(
                Scalar::U32,
            ));
        let res = self.raw_expr(Expression::AtomicResult {
            ty: cmp_ty,
            comparison: true,
        });
        self.push_stmt(Statement::Atomic {
            pointer: elem_ptr,
            fun: AtomicFunction::Exchange {
                compare: Some(cmp_val),
            },
            value: new_val,
            result: Some(res),
        });
        if returns_value {
            let old_val = self.emit_expr(Expression::AccessIndex {
                base: res,
                index: 0,
            });
            self.store_vgpr_u32(vdst, old_val);
        }
        true
    }

    /// Lower GFX10.3 `ds_append` (`0x3E`): `M0`-addressed wave-wide active-lane LDS counter append.
    ///
    /// Executes subgroup collectives outside per-lane `EXEC` branches so all lanes in the hardware
    /// subgroup participate uniformly; only the lowest active lane performs the single `atomicAdd`
    /// of `sg_count`, and the resulting wave-uniform pre-increment base is broadcast via
    /// `subgroupAdd` (zeros on non-elected lanes) and written to `vdst` under `EXEC` predication.
    pub(super) fn translate_ds_append(&mut self, offset0: u8, offset1: u8, vdst: u8) -> bool {
        if self.stage != ShaderStage::Compute {
            return false;
        }
        let Some(lds_global) = self.lds_global else {
            return false;
        };
        let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
        let m0 = self.load_m0();
        let m0_mask = self.lit_u32(0xFFFF);
        let m0_lo = self.emit_bin(BinaryOperator::And, m0, m0_mask);
        let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
        let idx = self.lds_exact_dword_index(m0_lo, imm16);

        let zero = self.lit_u32(0);
        let one = self.lit_u32(1);

        if self.subgroups_active() {
            let active = if self.exec_may_be_zero() {
                let exec_u = self.load_exec();
                self.emit_bin(BinaryOperator::NotEqual, exec_u, zero)
            } else {
                self.lit_bool(true)
            };
            let one_if_active = self.emit_select(active, one, zero);
            self.emitted_subgroup_ops = true;
            let sg_count = emit_subgroup_collective(
                &mut self.func,
                SubgroupOperation::Add,
                CollectiveOperation::Reduce,
                one_if_active,
                self.types.u32_ty,
            );
            let sg_lane = self.emit_subgroup_invocation_id();
            let sentinel = self.lit_u32(u32::MAX);
            let active_lane = self.emit_select(active, sg_lane, sentinel);
            let first_active = emit_subgroup_collective(
                &mut self.func,
                SubgroupOperation::Min,
                CollectiveOperation::Reduce,
                active_lane,
                self.types.u32_ty,
            );
            let is_elected = self.emit_bin(BinaryOperator::Equal, sg_lane, first_active);
            let has_active = self.emit_bin(BinaryOperator::NotEqual, sg_count, zero);
            let do_add = self.emit_bin(BinaryOperator::LogicalAnd, is_elected, has_active);

            let elected_local = self.new_cf_local("ds_app_base_");
            self.store_local(elected_local, zero);
            let add_block = self.lower_nested(|s| {
                let elem_ptr = s.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx,
                });
                let res = s.raw_expr(Expression::AtomicResult {
                    ty: s.types.u32_ty,
                    comparison: false,
                });
                s.push_stmt(Statement::Atomic {
                    pointer: elem_ptr,
                    fun: AtomicFunction::Add,
                    value: sg_count,
                    result: Some(res),
                });
                s.store_local(elected_local, res);
            });
            self.push_stmt(Statement::If {
                condition: do_add,
                accept: add_block,
                reject: Block::new(),
            });
            let elected_val = self.load_local(elected_local);
            let wave_base = emit_subgroup_collective(
                &mut self.func,
                SubgroupOperation::Add,
                CollectiveOperation::Reduce,
                elected_val,
                self.types.u32_ty,
            );
            self.store_vgpr_u32(vdst, wave_base);
            return true;
        }

        // Non-subgroup fallback: each active lane atomically claims 1 slot (pairs with `v_mbcnt == 0`).
        let base_local = self.new_cf_local("ds_app_base_");
        self.store_local(base_local, zero);
        if self.exec_may_be_zero() {
            let exec_u = self.load_exec();
            let active = self.emit_bin(BinaryOperator::NotEqual, exec_u, zero);
            let body = self.lower_nested(|s| {
                let elem_ptr = s.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx,
                });
                let res = s.raw_expr(Expression::AtomicResult {
                    ty: s.types.u32_ty,
                    comparison: false,
                });
                s.push_stmt(Statement::Atomic {
                    pointer: elem_ptr,
                    fun: AtomicFunction::Add,
                    value: one,
                    result: Some(res),
                });
                s.store_local(base_local, res);
            });
            self.push_stmt(Statement::If {
                condition: active,
                accept: body,
                reject: Block::new(),
            });
        } else {
            let elem_ptr = self.emit_expr(Expression::Access {
                base: lds_ptr,
                index: idx,
            });
            let res = self.raw_expr(Expression::AtomicResult {
                ty: self.types.u32_ty,
                comparison: false,
            });
            self.push_stmt(Statement::Atomic {
                pointer: elem_ptr,
                fun: AtomicFunction::Add,
                value: one,
                result: Some(res),
            });
            self.store_local(base_local, res);
        }
        let val = self.load_local(base_local);
        self.store_vgpr_u32(vdst, val);
        true
    }
}
