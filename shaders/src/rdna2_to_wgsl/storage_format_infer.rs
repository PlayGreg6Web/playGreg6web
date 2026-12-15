//! Static RDNA2 ISA `StorageFormat` inference for storage-texture UAVs.
//!
//! Infers exact core-WebGPU [`naga::StorageFormat`] values statically from `image_store` /
//! `image_store_mip` (`dmask`, `d16`, and CFG-sensitive VGPR/SGPR scalar-class dataflow),
//! with an optional same-slot `image_load` consumer fallback when store data has no direct
//! scalar-type evidence (e.g. direct copies from untyped loads).
//!
//! Priority order per storage-texture slot:
//! 1. Explicit `--storage-format-hints` override (`options.storage_tex_formats`) — always wins.
//! 2. Static RDNA2 ISA inference (sound & conservative — zero false positives).
//! 3. Fallback `StorageFormat::Rgba8Unorm` (for ambiguous 4-ch `d16=false` float stores,
//!    untyped copies, literal-zero-only stores, or tied Float/Int conflicts).

use std::collections::{BTreeMap, BTreeSet};

use naga::StorageFormat;

use crate::binding_pack::canonicalize_source_hint_key;
use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction, mimg_addr_vgpr, vop2_is_madk};
use crate::rdna2_cfg::{BlockId, ControlFlowGraph};

use super::isa_helpers::{
    ResourceKey, StorageDispatch, TexDim, checked_vgpr_reg, mimg_addr_layout,
    mimg_effective_addr_vgpr_count, mtbuf_storage_op, mubuf_storage_op, smem_load_dword_count,
    vop3p_is_ternary,
};
use super::sdwa::{decode_sdwa, sdwa_src0_operand, sdwa_src1_operand};
use super::types::WgslBindingSource;

pub(super) const MAX_VGPRS: usize = 256;
const MAX_SGPRS: usize = 106;
const MAX_BLOCK_VISITS: u8 = 8;

/// Monotonic join-semilattice tracking scalar type evidence for a 32-bit register value:
///
/// ```text
///          Conflict (Float + any Int)
///          /      \
///       Float    MixedInt (both explicit Uint and explicit Sint)
///         |       /    \
///         |    Uint    Sint
///         |       \    /
///         |        Int (signless int: +, -, *, &, |, ^, <<, inline 1..=64)
///         \       /
///           Zero (0x0000_0000 — compatible with Float, Uint, Sint)
///             |
///          Unknown (untyped load / entry register / ambiguous literal)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScalarClass {
    Unknown,
    Zero,
    Float,
    Int,
    Uint,
    Sint,
    MixedInt,
    Conflict,
}

impl ScalarClass {
    /// Commutative, associative, idempotent lattice join (finite height <= 5).
    #[inline]
    const fn join(self, other: Self) -> Self {
        use ScalarClass::*;
        match (self, other) {
            (Unknown, x) | (x, Unknown) => x,
            (Zero, x) | (x, Zero) => x,
            (Conflict, _) | (_, Conflict) => Conflict,
            (Float, Float) => Float,
            (Float, _) | (_, Float) => Conflict,
            (Int, Int) => Int,
            (Int, Uint) | (Uint, Int) | (Uint, Uint) => Uint,
            (Int, Sint) | (Sint, Int) | (Sint, Sint) => Sint,
            (MixedInt, _) | (_, MixedInt) | (Uint, Sint) | (Sint, Uint) => MixedInt,
        }
    }

    #[inline]
    const fn is_known_int(self) -> bool {
        matches!(
            self,
            Self::Int | Self::Uint | Self::Sint | Self::MixedInt
        )
    }

    #[inline]
    const fn has_float_or_conflict(self) -> bool {
        matches!(self, Self::Float | Self::Conflict)
    }
}

#[derive(Clone, PartialEq, Eq)]
struct RegClassState {
    vgpr: [ScalarClass; MAX_VGPRS],
    sgpr: [ScalarClass; MAX_SGPRS],
}

impl RegClassState {
    fn new(stage: ShaderStage) -> Self {
        let mut state = Self {
            vgpr: [ScalarClass::Unknown; MAX_VGPRS],
            sgpr: [ScalarClass::Unknown; MAX_SGPRS],
        };
        // In compute shaders, entry `v0..=v2` carry `@builtin(local_invocation_id)` (`u32`).
        if stage == ShaderStage::Compute {
            state.vgpr[0] = ScalarClass::Uint;
            state.vgpr[1] = ScalarClass::Uint;
            state.vgpr[2] = ScalarClass::Uint;
        }
        state
    }

    fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.vgpr.iter_mut().zip(other.vgpr.iter()) {
            let joined = dst.join(src);
            if joined != *dst {
                *dst = joined;
                changed = true;
            }
        }
        for (dst, &src) in self.sgpr.iter_mut().zip(other.sgpr.iter()) {
            let joined = dst.join(src);
            if joined != *dst {
                *dst = joined;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    fn get_vgpr(&self, reg: u8) -> ScalarClass { self.vgpr[usize::from(reg)] }
    #[inline]
    fn set_vgpr(&mut self, reg: u8, cls: ScalarClass) { self.vgpr[usize::from(reg)] = cls; }
    #[inline]
    fn get_sgpr(&self, reg: u8) -> ScalarClass {
        if usize::from(reg) < MAX_SGPRS { self.sgpr[usize::from(reg)] } else { ScalarClass::Unknown }
    }
    #[inline]
    fn set_sgpr(&mut self, reg: u8, cls: ScalarClass) {
        if usize::from(reg) < MAX_SGPRS { self.sgpr[usize::from(reg)] = cls; }
    }

    fn classify_src(&self, src: u16, literal: Option<u32>) -> ScalarClass {
        match src {
            0..=105 => self.sgpr[usize::from(src as u8)],
            128 => ScalarClass::Zero,
            // Inline `1..=64` (129..=192) are signless `Int`; `-1` (193, `0xFFFF_FFFF` — also a
            // bitmask / packed unorm white) is `Unknown`; `-2..=-16` (194..=208) are `Sint`;
            // `240..=248` are inline float constants.
            129..=192 => ScalarClass::Int,
            193 => ScalarClass::Unknown,
            194..=208 => ScalarClass::Sint,
            240..=248 => ScalarClass::Float,
            0xFF => literal.map_or(ScalarClass::Unknown, classify_literal_u32),
            256..=511 => self.vgpr[usize::from((src - 256) as u8)],
            _ => ScalarClass::Unknown,
        }
    }
}

/// Classify a 32-bit immediate literal moved directly into a register.
///
/// Zero (`0x0000_0000`) is strictly `Zero` (ambiguous across f32/u32/i32). Normal IEEE-754 `f32`
/// values in `[~3.7e-9, ~2.7e8]` plus canonical inf/max/`-0.0` patterns are `Float`. Everything
/// else (including `0xFFFF_FFFF`, f16 constants such as `0x0400`/`0x3C00`, and arbitrary bitmasks)
/// is `Unknown`.
fn classify_literal_u32(lit: u32) -> ScalarClass {
    if lit == 0 {
        return ScalarClass::Zero;
    }
    if matches!(
        lit,
        0x8000_0000 | 0x3F80_0000 | 0xBF80_0000 | 0x3F00_0000 | 0xBF00_0000
            | 0x7F80_0000 | 0xFF80_0000 | 0x7F7F_FFFF | 0xFF7F_FFFF
    ) {
        return ScalarClass::Float;
    }
    let exp = (lit >> 23) & 0xFF;
    let mant = lit & 0x007F_FFFF;
    if (100..=155).contains(&exp) && !(mant == 0 && (lit & 0x8000_0000) == 0 && exp >= 150) {
        return ScalarClass::Float;
    }
    ScalarClass::Unknown
}

#[inline]
const fn is_non_float_imm_src(src: u16, cls: ScalarClass) -> bool {
    src == 193 || (src == 0xFF && !cls.has_float_or_conflict())
}

#[inline]
pub(super) const fn is_float_sign_mask_lit(src: u16, literal: Option<u32>) -> bool {
    matches!((src, literal), (0xFF, Some(0x7FFF_FFFF | 0x8000_0000)))
}

#[inline]
const fn is_float_const_src(src: u16, literal: Option<u32>) -> bool {
    match src {
        240..=248 => true,
        0xFF => matches!(literal, Some(0x3F80_0000 | 0xBF80_0000 | 0x3F00_0000 | 0xBF00_0000)),
        _ => false,
    }
}

/// Preserve `Sint` / `Uint` through signless 2's-complement integer arithmetic (`+`, `-`, `*`),
/// while propagating `Conflict` whenever a `Float` or `Conflict` operand enters integer math.
#[inline]
fn classify_signless_int_result(a: ScalarClass, b: ScalarClass) -> ScalarClass {
    use ScalarClass::*;
    if a.has_float_or_conflict() || b.has_float_or_conflict() {
        return Conflict;
    }
    match (a, b) {
        (Sint, Sint | Int | Zero | Unknown) | (Int | Zero | Unknown, Sint) => Sint,
        (Uint, Uint | Int | Zero | Unknown) | (Int | Zero | Unknown, Uint) => Uint,
        (MixedInt, _) | (_, MixedInt) | (Uint, Sint) | (Sint, Uint) => MixedInt,
        _ => Int,
    }
}

/// Conservative select/cmov join (`v_cndmask_b32`, `s_cselect_b32`, `s_cmov_b32`): never promotes
/// an `Unknown` operand (which could be a loaded float) into `Int`/`Uint`/`Sint`.
#[inline]
const fn classify_select_result(a: ScalarClass, b: ScalarClass) -> ScalarClass {
    if (matches!(a, ScalarClass::Unknown) && b.is_known_int())
        || (matches!(b, ScalarClass::Unknown) && a.is_known_int())
    {
        ScalarClass::Unknown
    } else {
        a.join(b)
    }
}

/// Strict integer combiner for untyped bitwise / bitfield / unsigned-minmax ops:
/// - Any `Float` or `Conflict` operand yields `Conflict` (never `Int`/`Uint`).
/// - Any `Unknown` register operand yields `Unknown` (never promotes untyped loads to `Int`).
/// - Non-float immediate masks (`0xFF` literal or `-1`) are permitted alongside known-int inputs.
/// - Yields `default_cls` (or preserves `Uint`/`Sint` when `default_cls == Int`) only if at least
///   one operand already carries known integer provenance.
fn classify_strict_int_combiner(
    operands: &[(u16, ScalarClass)],
    default_cls: ScalarClass,
) -> ScalarClass {
    let mut has_known_int = false;
    let mut folded = ScalarClass::Zero;
    for &(src, cls) in operands {
        if cls.has_float_or_conflict() {
            return ScalarClass::Conflict;
        }
        if matches!(cls, ScalarClass::Unknown) {
            if !is_non_float_imm_src(src, cls) {
                return ScalarClass::Unknown;
            }
            continue;
        }
        if cls.is_known_int() {
            has_known_int = true;
            folded = folded.join(cls);
        }
    }
    if !has_known_int {
        return ScalarClass::Unknown;
    }
    if matches!(default_cls, ScalarClass::Int) {
        folded
    } else {
        default_cls
    }
}

/// Classify a shift (`v_lshlrev_b32`, `v_lshrrev_b32`, `s_lshl_b32`, `s_lshr_b32`) strictly from
/// the value operand being shifted (ignoring shift-count immediates so shifting a `Float`/`Unknown`
/// pixel never classifies as `Int`/`Uint`).
#[inline]
fn classify_shift_result(val_cls: ScalarClass, amt_cls: ScalarClass, is_lshr: bool) -> ScalarClass {
    if val_cls.has_float_or_conflict() || amt_cls.has_float_or_conflict() {
        return ScalarClass::Conflict;
    }
    if !val_cls.is_known_int() {
        return ScalarClass::Unknown;
    }
    if is_lshr {
        ScalarClass::Uint
    } else {
        classify_signless_int_result(val_cls, ScalarClass::Int)
    }
}

/// Guard IEEE-754 float sign-bit idioms (`fabs` via `& 0x7FFF_FFFF`, `-f` via `^ 0x8000_0000`,
/// `-fabs` via `| 0x8000_0000`, `mask & 1.0f`) so bitwise ops on floats stay `Float`, and reject
/// any non-sign-bit bitwise op involving `Float`/`Conflict` or `Unknown` register operands.
fn classify_bitwise_result(
    op_kind: u8, // 0 = and, 1 = or, 2 = xor/xnor
    s0: u16,
    s1: u16,
    literal: Option<u32>,
    c0: ScalarClass,
    c1: ScalarClass,
) -> ScalarClass {
    let s0_mask = is_float_sign_mask_lit(s0, literal);
    let s1_mask = is_float_sign_mask_lit(s1, literal);
    if s0_mask || s1_mask {
        let other = if s0_mask { c1 } else { c0 };
        let lit = literal.unwrap_or(0);
        let float_idiom = match op_kind {
            0 => (lit == 0x7FFF_FFFF && matches!(other, ScalarClass::Float | ScalarClass::Unknown))
                || (lit == 0x8000_0000 && other == ScalarClass::Float),
            1 => lit == 0x8000_0000 && other == ScalarClass::Float,
            _ => lit == 0x8000_0000 && matches!(other, ScalarClass::Float | ScalarClass::Unknown),
        };
        if float_idiom {
            return ScalarClass::Float;
        }
    }
    if op_kind == 0 && (is_float_const_src(s0, literal) || is_float_const_src(s1, literal)) {
        return ScalarClass::Float;
    }
    classify_strict_int_combiner(&[(s0, c0), (s1, c1)], ScalarClass::Int)
}

#[inline]
const fn sop1_is_64_dst(op: u8) -> bool {
    matches!(
        op,
        0x04 | 0x06 | 0x08 | 0x0A | 0x0C | 0x1C | 0x1E | 0x1F | 0x21 | 0x24..=0x2B
            | 0x2D | 0x2F | 0x31 | 0x37..=0x3B
    )
}

#[inline]
const fn sop2_is_64_dst(op: u8) -> bool {
    matches!(
        op,
        0x0B | 0x0F | 0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D | 0x1F | 0x21
            | 0x23 | 0x25 | 0x29 | 0x2A
    )
}

#[inline]
pub(super) const fn vop1_is_64_dst(op: u8) -> bool {
    matches!(op, 0x04 | 0x10 | 0x16..=0x1A | 0x2F | 0x31 | 0x34 | 0x3D | 0x3E)
}

#[inline]
const fn classify_vop1_result(op: u8) -> ScalarClass {
    match op {
        0x03 | 0x08 | 0x0C | 0x0D | 0x3B | 0x3C | 0x3F | 0x53 | 0x5A => ScalarClass::Sint,
        0x07 | 0x15 | 0x39 | 0x3A | 0x52 | 0x62 => ScalarClass::Uint,
        // v_cvt_norm_{i,u}16_f16 produce packed norm16 (ambiguous float/unorm vs uint).
        0x63 | 0x64 => ScalarClass::Conflict,
        0x04..=0x06 | 0x0A..=0x0B | 0x0E..=0x14 | 0x16..=0x1A | 0x20..=0x36 | 0x3D..=0x3E
        | 0x40 | 0x50..=0x51 | 0x54..=0x59 | 0x5B..=0x61 => ScalarClass::Float,
        _ => ScalarClass::Unknown,
    }
}

#[inline]
pub(super) const fn classify_vop1_input(op: u8) -> ScalarClass {
    match op {
        0x04 | 0x05 | 0x3B | 0x51 | 0x62 => ScalarClass::Sint,
        0x06 | 0x11..=0x14 | 0x16 | 0x39 | 0x3A | 0x50 => ScalarClass::Uint,
        0x03 | 0x07..=0x10 | 0x15 | 0x17..=0x1A | 0x20..=0x36 | 0x3C..=0x40 | 0x52..=0x61
        | 0x63..=0x64 => ScalarClass::Float,
        _ => ScalarClass::Unknown,
    }
}

#[inline]
pub(super) const fn classify_vop2_fixed(op: u8) -> ScalarClass {
    match op {
        0x02..=0x08 | 0x0F..=0x10 | 0x1F..=0x21 | 0x2B..=0x2D | 0x2F | 0x32..=0x3C => {
            ScalarClass::Float
        }
        0x09..=0x0A | 0x0D..=0x0E | 0x11..=0x12 | 0x18 => ScalarClass::Sint,
        0x0B..=0x0C | 0x28..=0x2A => ScalarClass::Uint,
        0x25..=0x27 => ScalarClass::Int,
        _ => ScalarClass::Unknown,
    }
}

#[inline]
pub(super) const fn classify_vop3_fixed(op: u16, for_input: bool) -> ScalarClass {
    match op {
        0x140..=0x141 | 0x144..=0x147 | 0x14B..=0x14C | 0x150..=0x151 | 0x154 | 0x157
        | 0x15F..=0x160 | 0x163..=0x164 | 0x16D..=0x16E | 0x280 | 0x311 | 0x342..=0x343 | 0x34B
        | 0x357 | 0x35A | 0x362 | 0x367 => ScalarClass::Float,
        // v_cvt_pk_u8_f32 / v_cvt_pknorm_{i,u}16_f32 read float and output packed unorm/snorm:
        // NEVER classify their output as Uint/Sint or f32 (Conflict forces conservative fallback).
        0x15E | 0x368 | 0x369 => {
            if for_input { ScalarClass::Float } else { ScalarClass::Conflict }
        }
        0x142 | 0x152 | 0x155 | 0x158 | 0x16C | 0x171 | 0x301 | 0x35E => ScalarClass::Sint,
        0x143 | 0x14D | 0x15A..=0x15D | 0x165 | 0x16A | 0x170 | 0x2FF..=0x300
        | 0x30F..=0x310 | 0x319 | 0x340 | 0x345..=0x347 | 0x363..=0x366 | 0x373 => {
            ScalarClass::Uint
        }
        0x169 | 0x36D => ScalarClass::Int,
        _ => ScalarClass::Unknown,
    }
}

#[inline]
pub(super) const fn classify_vop3p_class(op: u8) -> ScalarClass {
    match op {
        0x00 | 0x02 | 0x03 | 0x06..=0x08 | 0x14 | 0x16 | 0x18 => ScalarClass::Sint,
        0x01 | 0x09..=0x0D | 0x15 | 0x17 | 0x19 => ScalarClass::Uint,
        0x0E..=0x13 | 0x20..=0x22 => ScalarClass::Float,
        _ => ScalarClass::Unknown,
    }
}

#[inline]
const fn classify_atomic_rtn(op: u8) -> (ScalarClass, u8) {
    let cnt = if op >= 0x50 { 2 } else { 1 };
    let cls = match op {
        0x3E..=0x40 | 0x5E..=0x60 => ScalarClass::Float,
        0x35 | 0x37 | 0x55 | 0x57 => ScalarClass::Sint,
        0x32..=0x34 | 0x36 | 0x38 | 0x3C..=0x3D | 0x52..=0x54 | 0x56 | 0x58 | 0x5C..=0x5D => {
            ScalarClass::Uint
        }
        _ => ScalarClass::Unknown,
    };
    (cls, cnt)
}

fn step_vop1_op(
    state: &mut RegClassState,
    op: u8,
    vdst: u8,
    src0: u16,
    literal: Option<u32>,
    float_mods: bool,
) {
    if matches!(op, 0x00 | 0x1B | 0x41) {
        return;
    }
    if op == 0x02 {
        state.set_sgpr(vdst, state.classify_src(src0, None));
        return;
    }
    if op == 0x65 {
        let eff_src0 = if src0 == 0xF9 && let Some(w1) = literal {
            sdwa_src0_operand(w1)
        } else {
            src0
        };
        let a = state.get_vgpr(vdst);
        let b = state.classify_src(eff_src0, None);
        state.set_vgpr(vdst, b);
        if (256..=511).contains(&eff_src0) {
            state.set_vgpr((eff_src0 - 256) as u8, a);
        }
        return;
    }
    if op == 0x01 {
        let cls = if src0 == 0xF9 && let Some(w1) = literal {
            let sdwa = decode_sdwa(w1, 0);
            if sdwa.src0.neg || sdwa.src0.abs || sdwa.clamp || sdwa.omod != 0 {
                ScalarClass::Float
            } else if sdwa.src0.sext {
                ScalarClass::Sint
            } else {
                state.classify_src(sdwa.src0.src, None)
            }
        } else if matches!(src0, 0xFA | 0xE9 | 0xEA) && let Some(w1) = literal {
            state.get_vgpr((w1 & 0xFF) as u8)
        } else if float_mods {
            ScalarClass::Float
        } else {
            state.classify_src(src0, literal)
        };
        state.set_vgpr(vdst, cls);
        return;
    }
    if matches!(op, 0x37 | 0x38) {
        // v_not_b32 / v_bfrev_b32: untyped bit ops never promote Float/Unknown to Int.
        let c0 = state.classify_src(src0, literal);
        let cls = classify_strict_int_combiner(&[(src0, c0)], ScalarClass::Int);
        state.set_vgpr(vdst, cls);
        return;
    }
    let cls = classify_vop1_result(op);
    state.set_vgpr(vdst, cls);
    if vop1_is_64_dst(op) && let Some(hi) = checked_vgpr_reg(vdst, 1) {
        state.set_vgpr(hi, cls);
    }
}

fn step_vop2_op(
    state: &mut RegClassState,
    op: u8,
    vdst: u8,
    s0: u16,
    s1: u16,
    literal: Option<u32>,
    float_mods: bool,
) {
    let (c0, c1) = (state.classify_src(s0, literal), state.classify_src(s1, literal));
    let cls = match op {
        0x00 | 0x01 => {
            if float_mods {
                ScalarClass::Float
            } else {
                classify_select_result(c0, c1)
            }
        }
        0x13 | 0x14 => classify_strict_int_combiner(&[(s0, c0), (s1, c1)], ScalarClass::Uint),
        0x16 => classify_shift_result(c1, c0, true),
        0x18 => if c1.has_float_or_conflict() { ScalarClass::Conflict } else { ScalarClass::Sint },
        0x1A => classify_shift_result(c1, c0, false),
        0x25..=0x27 => classify_signless_int_result(c0, c1),
        0x1B..=0x1E => {
            let kind = match op { 0x1B => 0, 0x1C => 1, _ => 2 };
            classify_bitwise_result(kind, s0, s1, literal, c0, c1)
        }
        _ => classify_vop2_fixed(op),
    };
    state.set_vgpr(vdst, cls);
}

fn step_instruction(state: &mut RegClassState, inst: &Rdna2Instruction) {
    if inst.truncated {
        return;
    }
    match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, ssrc0, literal } => {
            let s0 = u16::from(*ssrc0);
            let c0 = state.classify_src(s0, *literal);
            let cls = match *op {
                0x03 => c0,
                0x05 => classify_select_result(state.get_sgpr(*sdst), c0),
                0x07 | 0x0B | 0x1B | 0x1D => {
                    classify_strict_int_combiner(&[(s0, c0)], ScalarClass::Int)
                }
                0x19 | 0x1A | 0x34 => ScalarClass::Sint,
                0x0D..=0x18 | 0x2C => ScalarClass::Int,
                _ => ScalarClass::Unknown,
            };
            state.set_sgpr(*sdst, cls);
            if sop1_is_64_dst(*op) {
                state.set_sgpr(sdst.saturating_add(1), ScalarClass::Unknown);
            }
        }
        Rdna2Detail::Sopk { op, sdst, simm16, .. } => {
            // 16-bit immediates can carry f16 bit patterns (`0x3C00` = 1.0h, `0x3800` = 0.5h),
            // so `s_movk_i32` / `s_cmovk_i32` only treat `0` as `Zero` and non-zero as `Unknown`.
            let mov_cls = if *simm16 == 0 { ScalarClass::Zero } else { ScalarClass::Unknown };
            match *op {
                0x00 => state.set_sgpr(*sdst, mov_cls),
                0x02 => state.set_sgpr(*sdst, classify_select_result(state.get_sgpr(*sdst), mov_cls)),
                0x0F | 0x10 => {
                    let arith_cls = match *simm16 as i16 {
                        0 => ScalarClass::Zero,
                        -1 | 1.. => ScalarClass::Int,
                        _ => ScalarClass::Sint,
                    };
                    let cls = classify_signless_int_result(state.get_sgpr(*sdst), arith_cls);
                    state.set_sgpr(*sdst, cls);
                }
                0x11 => state.set_sgpr(*sdst, ScalarClass::Uint),
                _ => {}
            }
        }
        Rdna2Detail::Sop2 { op, sdst, ssrc0, ssrc1, literal } => {
            let (s0, s1) = (u16::from(*ssrc0), u16::from(*ssrc1));
            let (c0, c1) = (state.classify_src(s0, *literal), state.classify_src(s1, *literal));
            let cls = match *op {
                0x0A => classify_select_result(c0, c1),
                0x06 | 0x08 | 0x28 | 0x2C | 0x36 => ScalarClass::Sint,
                0x22 => if c0.has_float_or_conflict() { ScalarClass::Conflict } else { ScalarClass::Sint },
                0x04 | 0x05 | 0x24 | 0x2E..=0x31 | 0x35 => ScalarClass::Uint,
                0x07 | 0x09 | 0x27 | 0x32..=0x34 => {
                    classify_strict_int_combiner(&[(s0, c0), (s1, c1)], ScalarClass::Uint)
                }
                0x1E => classify_shift_result(c0, c1, false),
                0x20 => classify_shift_result(c0, c1, true),
                0x00..=0x03 => classify_signless_int_result(c0, c1),
                0x26 => {
                    // DXC lowers branchless `scc ? val : 0` (including on floats) as `s_mul_i32 dst, val, src_scc`.
                    if *ssrc0 == 0xFD { classify_select_result(ScalarClass::Zero, c1) }
                    else if *ssrc1 == 0xFD { classify_select_result(c0, ScalarClass::Zero) }
                    else { classify_signless_int_result(c0, c1) }
                }
                0x0E | 0x10 | 0x12 | 0x14 | 0x16 | 0x18 | 0x1A | 0x1C => {
                    let kind = match *op {
                        0x0E | 0x14 | 0x18 => 0,
                        0x10 | 0x16 | 0x1A => 1,
                        _ => 2,
                    };
                    classify_bitwise_result(kind, s0, s1, *literal, c0, c1)
                }
                _ => ScalarClass::Unknown,
            };
            state.set_sgpr(*sdst, cls);
            if sop2_is_64_dst(*op) {
                state.set_sgpr(sdst.saturating_add(1), ScalarClass::Unknown);
            }
        }
        Rdna2Detail::Smem { op, sdata, .. } => {
            if *op == 0x28 {
                state.set_sgpr(*sdata, ScalarClass::Uint);
            } else if let Some(cnt) = smem_load_dword_count(*op) {
                for d in 0..cnt {
                    state.set_sgpr(sdata.saturating_add(d), ScalarClass::Unknown);
                }
            }
        }
        Rdna2Detail::Vop1 { op, vdst, src0, literal } => {
            step_vop1_op(state, *op, *vdst, *src0, *literal, false);
        }
        Rdna2Detail::Vop2 { op, vdst, vsrc1, src0, literal } => {
            let (eff_s0, eff_s1, eff_lit) =
                if *src0 == 0xF9 && !vop2_is_madk(*op) && let Some(w1) = *literal {
                    (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1), None)
                } else if *src0 == 0xFA && !vop2_is_madk(*op) && let Some(w1) = *literal {
                    (256 + u16::from((w1 & 0xFF) as u8), 256 + u16::from(*vsrc1), None)
                } else if matches!(*src0, 0xFA | 0xE9 | 0xEA) || vop2_is_madk(*op) {
                    (*src0, 256 + u16::from(*vsrc1), None)
                } else {
                    (*src0, 256 + u16::from(*vsrc1), *literal)
                };
            step_vop2_op(state, *op, *vdst, eff_s0, eff_s1, eff_lit, false);
        }
        Rdna2Detail::Vop3 {
            op, vdst, src0, src1, src2, clamp, omod, abs, neg, literal, ..
        } => {
            let float_mods = *abs != 0 || *neg != 0 || *clamp || *omod != 0;
            match *op {
                0x000..=0x0FF => state.set_sgpr(*vdst, ScalarClass::Unknown),
                0x100..=0x13F => {
                    step_vop2_op(state, (*op - 0x100) as u8, *vdst, *src0, *src1, *literal, float_mods);
                }
                0x180..=0x1FF => {
                    step_vop1_op(state, (*op - 0x180) as u8, *vdst, *src0, *literal, float_mods);
                }
                0x360 => state.set_sgpr(*vdst, state.classify_src(*src0, None)),
                0x361 => {
                    let joined = classify_select_result(
                        state.get_vgpr(*vdst),
                        state.classify_src(*src0, *literal),
                    );
                    state.set_vgpr(*vdst, joined);
                }
                0x377 | 0x378 => state.set_vgpr(*vdst, state.classify_src(*src0, None)),
                0x14A => {
                    // v_bfi_b32: guard IEEE-754 copysign; otherwise require strict int provenance.
                    let (c0, c1, c2) = (
                        state.classify_src(*src0, *literal),
                        state.classify_src(*src1, None),
                        state.classify_src(*src2, None),
                    );
                    let cls = if is_float_sign_mask_lit(*src0, *literal)
                        && (c1 == ScalarClass::Float || c2 == ScalarClass::Float)
                    {
                        ScalarClass::Float
                    } else if c0.has_float_or_conflict() {
                        ScalarClass::Conflict
                    } else {
                        classify_strict_int_combiner(&[(*src1, c1), (*src2, c2)], ScalarClass::Uint)
                    };
                    state.set_vgpr(*vdst, cls);
                }
                0x148 | 0x149 => {
                    // v_bfe_{u,i}32: guard bitfield extraction on Float/Unknown values.
                    let c0 = state.classify_src(*src0, *literal);
                    let def = if *op == 0x149 { ScalarClass::Sint } else { ScalarClass::Uint };
                    let cls = classify_strict_int_combiner(&[(*src0, c0)], def);
                    state.set_vgpr(*vdst, cls);
                }
                0x14E | 0x14F | 0x344 | 0x36A | 0x36B => {
                    // v_alignbit/v_alignbyte/v_perm_b32/v_cvt_pk_{u,i}16: guard data operands.
                    let (c0, c1) = (
                        state.classify_src(*src0, *literal),
                        state.classify_src(*src1, *literal),
                    );
                    let def = if *op == 0x36B { ScalarClass::Sint } else { ScalarClass::Uint };
                    let cls = classify_strict_int_combiner(&[(*src0, c0), (*src1, c1)], def);
                    state.set_vgpr(*vdst, cls);
                }
                0x153 | 0x156 | 0x159 | 0x178 | 0x370 | 0x371 | 0x372 => {
                    // v_{min,max,med}3_u32 / v_xor3 / v_or3 / v_and_or_b32: strict int provenance.
                    let (c0, c1, c2) = (
                        state.classify_src(*src0, *literal),
                        state.classify_src(*src1, *literal),
                        state.classify_src(*src2, *literal),
                    );
                    let def = if matches!(*op, 0x153 | 0x156 | 0x159) {
                        ScalarClass::Uint
                    } else {
                        ScalarClass::Int
                    };
                    let cls = classify_strict_int_combiner(
                        &[(*src0, c0), (*src1, c1), (*src2, c2)],
                        def,
                    );
                    state.set_vgpr(*vdst, cls);
                }
                0x169 | 0x36D => {
                    let (c0, c1) = (state.classify_src(*src0, *literal), state.classify_src(*src1, *literal));
                    let mut res = if *op == 0x169 && *src0 == 0xFD {
                        classify_select_result(ScalarClass::Zero, c1)
                    } else if *op == 0x169 && *src1 == 0xFD {
                        classify_select_result(c0, ScalarClass::Zero)
                    } else {
                        classify_signless_int_result(c0, c1)
                    };
                    if *op == 0x36D {
                        res = classify_signless_int_result(res, state.classify_src(*src2, *literal));
                    }
                    state.set_vgpr(*vdst, res);
                }
                0x36E | 0x36F => {
                    // v_lshl_or_b32: guard manual f16x2 pack; otherwise require strict int provenance.
                    let (c0, c1, c2) = (
                        state.classify_src(*src0, *literal),
                        state.classify_src(*src1, *literal),
                        state.classify_src(*src2, *literal),
                    );
                    let cls = if *src1 == 128 + 16
                        && c0 == ScalarClass::Float
                        && c2 == ScalarClass::Float
                    {
                        ScalarClass::Float
                    } else if c1.has_float_or_conflict() {
                        ScalarClass::Conflict
                    } else {
                        classify_strict_int_combiner(&[(*src0, c0), (*src2, c2)], ScalarClass::Uint)
                    };
                    state.set_vgpr(*vdst, cls);
                }
                0x2FF | 0x300 if *src0 == 128 && literal.is_none() => {
                    // DXC emits `v_lshrrev_b64`/`v_lshlrev_b64 v, 0, src1` to clear pairs
                    // (`src1 == 128`) or as a 64-bit bit-preserving move of two registers.
                    let (lo, hi) = match *src1 {
                        128 => (ScalarClass::Zero, ScalarClass::Zero),
                        256..=511 => {
                            let r = (*src1 - 256) as u8;
                            (state.get_vgpr(r), checked_vgpr_reg(r, 1).map_or(ScalarClass::Unknown, |r1| state.get_vgpr(r1)))
                        }
                        0..=105 => (state.get_sgpr(*src1 as u8), state.get_sgpr((*src1 as u8).saturating_add(1))),
                        _ => (state.classify_src(*src1, None), ScalarClass::Unknown),
                    };
                    state.set_vgpr(*vdst, lo);
                    if let Some(hi_dst) = checked_vgpr_reg(*vdst, 1) { state.set_vgpr(hi_dst, hi); }
                }
                _ => {
                    let cls = classify_vop3_fixed(*op, false);
                    state.set_vgpr(*vdst, cls);
                    if matches!(
                        *op,
                        0x14C | 0x160 | 0x164 | 0x16E | 0x170 | 0x171 | 0x280 | 0x2FF..=0x301
                            | 0x367
                    ) && let Some(hi) = checked_vgpr_reg(*vdst, 1)
                    {
                        state.set_vgpr(hi, cls);
                    }
                }
            }
        }
        Rdna2Detail::Vop3P { op, vdst, .. } => {
            state.set_vgpr(*vdst, classify_vop3p_class(*op));
        }
        Rdna2Detail::Vintrp { op, vdst, .. } => {
            let cls = if matches!(*op, 0 | 1) { ScalarClass::Float } else { ScalarClass::Unknown };
            state.set_vgpr(*vdst, cls);
        }
        Rdna2Detail::Mubuf { op, glc, vdata, .. } => {
            if let Some(buf_op) = mubuf_storage_op(*op) {
                if !buf_op.is_store() {
                    // Sub-dword buffer loads (`ubyte`/`ushort`) are untyped raw memory reads
                    // (frequently used for `f16` / `unorm8` / `unorm16` payloads).
                    for d in 0..buf_op.vdata_count() {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            state.set_vgpr(reg, ScalarClass::Unknown);
                        }
                    }
                }
            } else if *glc && matches!(*op, 0x30..=0x60) {
                let (cls, cnt) = classify_atomic_rtn(*op);
                for d in 0..cnt {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        state.set_vgpr(reg, cls);
                    }
                }
            }
        }
        Rdna2Detail::Mtbuf { op, vdata, .. } => {
            if let Some(buf_op) = mtbuf_storage_op(*op) && !buf_op.is_store() {
                for d in 0..buf_op.vdata_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        state.set_vgpr(reg, ScalarClass::Unknown);
                    }
                }
            }
        }
        Rdna2Detail::Mimg { op, dmask, d16, glc, vdata, .. } => {
            let eff_mask = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
            if *op == 0x0E {
                for d in 0..(eff_mask.count_ones() as u8) {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        state.set_vgpr(reg, ScalarClass::Uint);
                    }
                }
            } else if matches!(*op, 0x0F..=0x1F) {
                if *glc {
                    let cls = match *op {
                        0x1D..=0x1F => ScalarClass::Float,
                        0x14 | 0x16 => ScalarClass::Sint,
                        _ => ScalarClass::Uint,
                    };
                    for d in 0..(eff_mask.count_ones().max(1) as u8) {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            state.set_vgpr(reg, cls);
                        }
                    }
                }
            } else if matches!(*op, 0xE6 | 0xE7) {
                for d in 0..4u8 {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        state.set_vgpr(reg, ScalarClass::Unknown);
                    }
                }
            } else if let Some(layout) = mimg_addr_layout(*op) && !layout.is_store {
                let comps = if layout.is_gather4 { 4 } else { eff_mask.count_ones() };
                let cnt = if *d16 { comps.div_ceil(2) } else { comps } as u8;
                let cls = if !layout.is_load && !layout.is_gather4 && !layout.is_get_lod {
                    ScalarClass::Float
                } else {
                    ScalarClass::Unknown
                };
                for d in 0..cnt {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        state.set_vgpr(reg, cls);
                    }
                }
            }
        }
        Rdna2Detail::Flat { op, glc, vdst, .. } => {
            if matches!(*op, 0x08..=0x0F) {
                let cnt = match *op { 0x0D => 2u8, 0x0F => 3, 0x0E => 4, _ => 1 };
                for d in 0..cnt {
                    if let Some(reg) = checked_vgpr_reg(*vdst, d) {
                        state.set_vgpr(reg, ScalarClass::Unknown);
                    }
                }
            } else if *glc && matches!(*op, 0x30..=0x60) {
                let (cls, cnt) = classify_atomic_rtn(*op);
                for d in 0..cnt {
                    if let Some(reg) = checked_vgpr_reg(*vdst, d) {
                        state.set_vgpr(reg, cls);
                    }
                }
            }
        }
        Rdna2Detail::Ds { op, addr, data0, vdst, .. } => match *op {
            0x35 | 0x3D => state.set_vgpr(*vdst, state.get_vgpr(*addr)),
            0xB2 | 0xB3 | 0xB5 | 0xB6 => state.set_vgpr(*vdst, state.get_vgpr(*data0)),
            0x25 | 0x26 => state.set_vgpr(*vdst, ScalarClass::Sint),
            0x55 => state.set_vgpr(*vdst, ScalarClass::Float),
            0x20..=0x24 | 0x27..=0x28 | 0x3E | 0x3F => state.set_vgpr(*vdst, ScalarClass::Uint),
            // Untyped 8/16/32-bit LDS reads (`ds_read_u16`/`d16` carry `f16`!) & bitwise atomics.
            0x29..=0x2B | 0x2D | 0x30 | 0x36 | 0x39..=0x3C | 0xA2..=0xA7 | 0xB1 => {
                state.set_vgpr(*vdst, ScalarClass::Unknown);
            }
            0x37 | 0x38 | 0x76 => {
                for d in 0..2u8 {
                    if let Some(reg) = checked_vgpr_reg(*vdst, d) {
                        state.set_vgpr(reg, ScalarClass::Unknown);
                    }
                }
            }
            0xFE | 0x77 | 0x78 | 0xFF => {
                let cnt = if *op == 0xFE { 3u8 } else { 4 };
                for d in 0..cnt {
                    if let Some(reg) = checked_vgpr_reg(*vdst, d) {
                        state.set_vgpr(reg, ScalarClass::Unknown);
                    }
                }
            }
            _ => {}
        },
        Rdna2Detail::Sopp { .. }
        | Rdna2Detail::Sopc { .. }
        | Rdna2Detail::Vopc { .. }
        | Rdna2Detail::Exp { .. }
        | Rdna2Detail::Unknown { .. } => {}
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct SlotEvidence {
    union_dmask: u8,
    store_count: u32,
    d16_count: u32,
    d16_wide_count: u32,
    splatted_1ch_count: u32,
    sw_rgb9e5_splat: bool,
    float_votes: u32,
    uint_votes: u32,
    sint_votes: u32,
    int_votes: u32,
    conflict_votes: u32,
}

impl SlotEvidence {
    fn record_scalar(&mut self, cls: ScalarClass) {
        match cls {
            ScalarClass::Float => self.float_votes = self.float_votes.saturating_add(1),
            ScalarClass::Uint | ScalarClass::MixedInt => {
                self.uint_votes = self.uint_votes.saturating_add(1);
            }
            ScalarClass::Sint => self.sint_votes = self.sint_votes.saturating_add(1),
            ScalarClass::Int => self.int_votes = self.int_votes.saturating_add(1),
            ScalarClass::Conflict => self.conflict_votes = self.conflict_votes.saturating_add(1),
            ScalarClass::Unknown | ScalarClass::Zero => {}
        }
    }

    fn total_int_votes(&self) -> u32 {
        self.uint_votes
            .saturating_add(self.sint_votes)
            .saturating_add(self.int_votes)
    }

    fn has_any_scalar_evidence(&self) -> bool {
        self.float_votes > 0 || self.total_int_votes() > 0 || self.conflict_votes > 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedScalar {
    Float,
    Uint,
    Sint,
}

fn resolve_slot_format(ev: &SlotEvidence, dim: TexDim) -> Option<StorageFormat> {
    if ev.store_count == 0 || ev.union_dmask == 0 { return None; }
    let (all_d16, any_d16) = (ev.d16_count == ev.store_count, ev.d16_count > 0);
    let total_int = ev.total_int_votes();

    // 3/4-channel stores (`dmask & 0xC != 0`): infer `Rgba16Float` for `d16` float stores, 3-ch
    // RGB float stores (`dmask == 0x7`, e.g. HDR `rg11b10ufloat` bloom/sky/lighting), or 3D float
    // volumes (`TexDim::D3`, e.g. 3D tonemap LUT / volumetric clouds); infer `R32Uint`/`R32Sint`
    // for provable 32-bit 4-ch integer splats (AMD DXC `RWTexture2D<uint>`).
    if (ev.union_dmask & 0xC) != 0 {
        if ev.conflict_votes == 0 && ev.float_votes > 0 && total_int == 0
            && (ev.d16_wide_count > 0 || ev.union_dmask == 0x7 || dim == TexDim::D3)
        {
            return Some(StorageFormat::Rgba16Float);
        }
        if !any_d16 && ev.sw_rgb9e5_splat && ev.union_dmask == 0xF {
            return Some(StorageFormat::R32Uint);
        }
        if !any_d16 && ev.splatted_1ch_count == ev.store_count && ev.conflict_votes == 0 && ev.float_votes == 0 && total_int > 0 {
            return Some(if ev.sint_votes > 0 && ev.uint_votes == 0 { StorageFormat::R32Sint } else { StorageFormat::R32Uint });
        }
        return None;
    }

    // 1/2-ch stores (`0x1`/`0x3`): allow mixed `d16`+`f32` pure-float 1-ch (`R32Float`), else reject `d16`.
    if !matches!(ev.union_dmask, 0x1 | 0x3) { return None; }
    if any_d16 {
        return (!all_d16 && ev.union_dmask == 0x1 && ev.conflict_votes == 0 && ev.float_votes > 0 && total_int == 0)
            .then_some(StorageFormat::R32Float);
    }
    let resolved = if ev.conflict_votes == 0 && ev.float_votes == 0 && total_int > 0 {
        if ev.sint_votes > 0 && ev.uint_votes == 0 { ResolvedScalar::Sint } else { ResolvedScalar::Uint }
    } else if ev.float_votes > total_int.saturating_add(ev.conflict_votes) {
        ResolvedScalar::Float
    } else {
        return None;
    };
    Some(match (ev.union_dmask == 0x1, resolved) {
        (true, ResolvedScalar::Uint) => StorageFormat::R32Uint,
        (true, ResolvedScalar::Sint) => StorageFormat::R32Sint,
        (true, ResolvedScalar::Float) => StorageFormat::R32Float,
        (false, ResolvedScalar::Uint) => StorageFormat::Rg32Uint,
        (false, ResolvedScalar::Sint) => StorageFormat::Rg32Sint,
        (false, ResolvedScalar::Float) => StorageFormat::Rg32Float,
    })
}

use super::tsharp_dims::is_splatted_1ch_store;

/// Detect DXC's software RGB9E5 bit-packer (`v_lshl_or_b32(_, 18, _) -> v_lshl_or_b32(_, 9, _) ->
/// v_and_or_b32(_, _, _)` feeding a 4-ch `dmask=0xf` splat store to an `r32uint` UAV).
fn is_sw_rgb9e5_pack_splat(active: &[Rdna2Instruction], block_start: usize, inst_idx: usize, vdata: u8) -> bool {
    let (mut reg, mut stage) = (vdata, 0u8);
    for i in (block_start.max(inst_idx.saturating_sub(24))..inst_idx).rev() {
        let Some(inst) = active.get(i) else { continue };
        match &inst.detail {
            Rdna2Detail::Vop1 { op: 0x01, vdst, src0, literal: None } if *vdst == reg => {
                if (256..=511).contains(src0) { reg = (*src0 - 256) as u8; } else { return false; }
            }
            Rdna2Detail::Vop3 { op: 0x371, vdst, src2, .. } if stage == 0 && *vdst == reg => {
                if (256..=511).contains(src2) { reg = (*src2 - 256) as u8; stage = 1; } else { return false; }
            }
            Rdna2Detail::Vop3 { op: 0x36E | 0x36F, vdst, src1, src2, .. } if stage == 1 && *vdst == reg && *src1 == 128 + 9 => {
                if (256..=511).contains(src2) { reg = (*src2 - 256) as u8; stage = 2; } else { return false; }
            }
            Rdna2Detail::Vop3 { op: 0x36E | 0x36F, vdst, src1, .. } if stage == 2 && *vdst == reg && *src1 == 128 + 18 => return true,
            Rdna2Detail::Vop1 { vdst, .. } | Rdna2Detail::Vop2 { vdst, .. } | Rdna2Detail::Vop3P { vdst, .. } if *vdst == reg => return false,
            Rdna2Detail::Vop3 { op, vdst, .. } if *op > 0xFF && !matches!(*op, 0x182 | 0x360) && *vdst == reg => return false,
            _ => {}
        }
    }
    false
}

#[inline]
fn slot_table_key(key: ResourceKey) -> Option<(u32, u32)> {
    match key {
        ResourceKey::Table { user_sgpr, table_byte_offset } => Some((user_sgpr, table_byte_offset)),
        ResourceKey::RootDescriptor { user_sgpr, table_byte_offset } => {
            Some((user_sgpr, table_byte_offset.unwrap_or(0)))
        }
        _ => None,
    }
}

pub(super) fn for_each_rsrc_target(
    inst_idx: usize,
    srsrc: u8,
    inst_keys: &BTreeMap<usize, ResourceKey>,
    inst_dispatches: &BTreeMap<usize, StorageDispatch>,
    mut f: impl FnMut(ResourceKey),
) {
    if let Some(disp) = inst_dispatches.get(&inst_idx) {
        match disp {
            StorageDispatch::TwoWayChoice { keys, .. } => {
                f(keys[0]);
                f(keys[1]);
            }
            StorageDispatch::BoundedIndexed { keys, .. } => {
                for &k in keys {
                    f(k);
                }
            }
        }
    } else {
        f(inst_keys.get(&inst_idx).copied().unwrap_or(ResourceKey::RawSlot(srsrc)));
    }
}

/// Scan forward inside the basic block after a same-slot `image_load` to infer whether the loaded
/// VGPRs are consumed as `Float`, `Uint`, `Sint`, or signless `Int` before being overwritten.
fn scan_image_load_consumers_in_block(
    active: &[Rdna2Instruction],
    load_inst_idx: usize,
    block_end: usize,
    vdata: u8,
    data_vgprs: u8,
    ev: &mut SlotEvidence,
) {
    let mut tracked = [false; MAX_VGPRS];
    let mut tracked_count = 0usize;
    for d in 0..data_vgprs {
        if let Some(reg) = checked_vgpr_reg(vdata, d) && !tracked[usize::from(reg)] {
            tracked[usize::from(reg)] = true;
            tracked_count += 1;
        }
    }
    if tracked_count == 0 {
        return;
    }

    let is_tracked = |t: &[bool; MAX_VGPRS], src: u16| {
        (256..=511).contains(&src) && t[usize::from((src - 256) as u8)]
    };
    let kill = |t: &mut [bool; MAX_VGPRS], cnt: &mut usize, reg: u8| {
        if t[usize::from(reg)] {
            t[usize::from(reg)] = false;
            *cnt -= 1;
        }
    };
    let add = |t: &mut [bool; MAX_VGPRS], cnt: &mut usize, reg: u8| {
        if !t[usize::from(reg)] {
            t[usize::from(reg)] = true;
            *cnt += 1;
        }
    };

    for inst in active
        .iter()
        .take(block_end.min(active.len()))
        .skip(load_inst_idx.saturating_add(1))
    {
        if tracked_count == 0 {
            break;
        }
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Vop1 { op, vdst, src0, literal } => {
                if matches!(*op, 0x00 | 0x1B | 0x41) {
                    continue;
                }
                let eff_s0 = if *src0 == 0xF9 && let Some(w1) = *literal {
                    sdwa_src0_operand(w1)
                } else {
                    *src0
                };
                if is_tracked(&tracked, eff_s0) {
                    if *op == 0x01 {
                        add(&mut tracked, &mut tracked_count, *vdst);
                        continue;
                    }
                    ev.record_scalar(classify_vop1_input(*op));
                }
                if *op != 0x02 {
                    kill(&mut tracked, &mut tracked_count, *vdst);
                    if vop1_is_64_dst(*op) && let Some(hi) = checked_vgpr_reg(*vdst, 1) {
                        kill(&mut tracked, &mut tracked_count, hi);
                    }
                }
            }
            Rdna2Detail::Vopc { op, vsrc1, src0, literal } => {
                let (eff_s0, eff_s1) = if *src0 == 0xF9 && let Some(w1) = *literal {
                    (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1))
                } else {
                    (*src0, 256 + u16::from(*vsrc1))
                };
                if is_tracked(&tracked, eff_s0) || is_tracked(&tracked, eff_s1) {
                    let cls = match *op {
                        0x00..=0x5F | 0x88 | 0x8F | 0x98 | 0x9F | 0xA8 | 0xB8 | 0xC8..=0xCF
                        | 0xD8..=0xDF | 0xE8..=0xEF | 0xF8..=0xFF => ScalarClass::Float,
                        0x60..=0x67 | 0x70..=0x77 | 0x80..=0x87 | 0x90..=0x97 | 0xA0..=0xA7
                        | 0xB0..=0xB7 => ScalarClass::Sint,
                        0x68..=0x6F | 0x78..=0x7F | 0xC0..=0xC7 | 0xD0..=0xD7 | 0xE0..=0xE7
                        | 0xF0..=0xF7 => ScalarClass::Uint,
                        _ => ScalarClass::Unknown,
                    };
                    ev.record_scalar(cls);
                }
            }
            Rdna2Detail::Vop2 { op, vdst, vsrc1, src0, literal } => {
                let (eff_s0, eff_s1, eff_lit) =
                    if *src0 == 0xF9 && !vop2_is_madk(*op) && let Some(w1) = *literal {
                        (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1), None)
                    } else {
                        (*src0, 256 + u16::from(*vsrc1), *literal)
                    };
                if is_tracked(&tracked, eff_s0) || is_tracked(&tracked, eff_s1) {
                    match *op {
                        0x00 | 0x01 => {
                            add(&mut tracked, &mut tracked_count, *vdst);
                            continue;
                        }
                        0x1B..=0x1E => {
                            // Only float sign-bit idioms vote here; untyped bitwise ops on loaded
                            // pixels are ambiguous (used for float masks and packed HDR pixels).
                            if is_float_sign_mask_lit(eff_s0, eff_lit)
                                || is_float_sign_mask_lit(eff_s1, eff_lit)
                            {
                                ev.record_scalar(ScalarClass::Float);
                            }
                        }
                        _ => ev.record_scalar(classify_vop2_fixed(*op)),
                    }
                }
                kill(&mut tracked, &mut tracked_count, *vdst);
            }
            Rdna2Detail::Vop3 { op, vdst, src0, src1, src2, literal, .. } => {
                let reads = is_tracked(&tracked, *src0)
                    || (!(0x180..=0x1FF).contains(op) && is_tracked(&tracked, *src1))
                    || is_tracked(&tracked, *src2);
                if reads {
                    match *op {
                        0x100..=0x101 | 0x181 => {
                            add(&mut tracked, &mut tracked_count, *vdst);
                            continue;
                        }
                        0x102..=0x13F => {
                            let v2 = (*op - 0x100) as u8;
                            if matches!(v2, 0x1B..=0x1E) {
                                if is_float_sign_mask_lit(*src0, *literal)
                                    || is_float_sign_mask_lit(*src1, *literal)
                                {
                                    ev.record_scalar(ScalarClass::Float);
                                }
                            } else {
                                ev.record_scalar(classify_vop2_fixed(v2));
                            }
                        }
                        0x180..=0x1FF => ev.record_scalar(classify_vop1_input((*op - 0x180) as u8)),
                        0x14A => {
                            if is_float_sign_mask_lit(*src0, *literal) {
                                ev.record_scalar(ScalarClass::Float);
                            }
                        }
                        _ => ev.record_scalar(classify_vop3_fixed(*op, true)),
                    }
                }
                if *op > 0xFF && !matches!(*op, 0x182 | 0x360) {
                    kill(&mut tracked, &mut tracked_count, *vdst);
                }
            }
            Rdna2Detail::Vop3P { op, vdst, src0, src1, src2, .. } => {
                let reads = is_tracked(&tracked, *src0)
                    || is_tracked(&tracked, *src1)
                    || (vop3p_is_ternary(*op) && is_tracked(&tracked, *src2));
                if reads {
                    ev.record_scalar(classify_vop3p_class(*op));
                }
                kill(&mut tracked, &mut tracked_count, *vdst);
            }
            Rdna2Detail::Mubuf { op, offen, idxen, vaddr, vdata, .. } => {
                if (*offen || *idxen) && tracked[usize::from(*vaddr)] {
                    ev.record_scalar(ScalarClass::Uint);
                }
                if *offen
                    && *idxen
                    && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
                    && tracked[usize::from(v1)]
                {
                    ev.record_scalar(ScalarClass::Uint);
                }
                if let Some(buf_op) = mubuf_storage_op(*op) && !buf_op.is_store() {
                    for d in 0..buf_op.vdata_count() {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            kill(&mut tracked, &mut tracked_count, reg);
                        }
                    }
                }
            }
            Rdna2Detail::Mtbuf { op, offen, idxen, vaddr, vdata, .. } => {
                if (*offen || *idxen) && tracked[usize::from(*vaddr)] {
                    ev.record_scalar(ScalarClass::Uint);
                }
                if let Some(buf_op) = mtbuf_storage_op(*op) && !buf_op.is_store() {
                    for d in 0..buf_op.vdata_count() {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            kill(&mut tracked, &mut tracked_count, reg);
                        }
                    }
                }
            }
            Rdna2Detail::Mimg { op, dmask, dim, a16, d16, nsize, vaddr, nsa_vaddrs, vdata, .. } => {
                if let Some(layout) = mimg_addr_layout(*op) {
                    let tex_dim = if layout.is_store || layout.is_load {
                        TexDim::from_storage_mimg_dim(*dim)
                    } else {
                        TexDim::from_mimg_dim(*dim)
                    };
                    let addr_cnt = mimg_effective_addr_vgpr_count(layout, *dim, tex_dim, *a16);
                    let addr_cls = if layout.is_load || layout.is_store {
                        ScalarClass::Uint
                    } else {
                        ScalarClass::Float
                    };
                    for a in 0..addr_cnt {
                        if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a)
                            && tracked[usize::from(reg)]
                        {
                            ev.record_scalar(addr_cls);
                        }
                    }
                    if !layout.is_store {
                        let eff = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
                        let comps = if layout.is_gather4 { 4 } else { eff.count_ones() };
                        let cnt = if *d16 { comps.div_ceil(2) } else { comps } as u8;
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                kill(&mut tracked, &mut tracked_count, reg);
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Flat { op, vdst, .. } if matches!(*op, 0x08..=0x0F) => {
                let cnt = match *op {
                    0x0D => 2u8,
                    0x0F => 3,
                    0x0E => 4,
                    _ => 1,
                };
                for d in 0..cnt {
                    if let Some(reg) = checked_vgpr_reg(*vdst, d) {
                        kill(&mut tracked, &mut tracked_count, reg);
                    }
                }
            }
            Rdna2Detail::Ds { op, vdst, .. }
                if matches!(
                    *op,
                    0x20..=0x30 | 0x35..=0x3F | 0x55 | 0x76..=0x78 | 0xA2..=0xA7
                        | 0xB1..=0xB6 | 0xFE..=0xFF
                ) =>
            {
                kill(&mut tracked, &mut tracked_count, *vdst);
            }
            _ => {}
        }
    }
}

/// Resolve the [`StorageFormat`] for every storage-texture slot in `storage_tex_dims`:
///
/// 1. Explicit `--storage-format-hints` (`explicit_hints`) always wins.
/// 2. Static RDNA2 ISA inference from all `image_store` / `image_store_mip` instructions
///    targeting each slot (with same-slot `image_load` consumer tiebreaker if store data is
///    untyped).
/// 3. Keys absent from the returned map fall back to `StorageFormat::Rgba8Unorm`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_storage_tex_formats(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    reachable_inst: &[bool],
    storage_tex_dims: &BTreeMap<ResourceKey, TexDim>,
    inst_storage_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    explicit_hints: &BTreeMap<(u32, u32), StorageFormat>,
    explicit_source_hints: &BTreeMap<WgslBindingSource, StorageFormat>,
) -> BTreeMap<ResourceKey, StorageFormat> {
    if storage_tex_dims.is_empty() || stage == ShaderStage::Vertex {
        return BTreeMap::new();
    }

    let mut result: BTreeMap<ResourceKey, StorageFormat> = BTreeMap::new();
    let mut unresolved: BTreeSet<ResourceKey> = BTreeSet::new();
    let canonical_source_hints: BTreeMap<WgslBindingSource, StorageFormat> = explicit_source_hints
        .iter()
        .filter_map(|(&src, &fmt)| canonicalize_source_hint_key(src).map(|c| (c, fmt)))
        .collect();

    // Priority 1: Explicit `--storage-format-hints` override ALWAYS wins (table or heap source).
    for &key in storage_tex_dims.keys() {
        let explicit = if let Some(table_key) = slot_table_key(key) {
            explicit_hints.get(&table_key).copied()
        } else {
            key.to_source()
                .and_then(canonicalize_source_hint_key)
                .and_then(|src| canonical_source_hints.get(&src).copied())
        };
        if let Some(fmt) = explicit {
            result.insert(key, fmt);
        } else {
            unresolved.insert(key);
        }
    }

    if unresolved.is_empty() || active.is_empty() {
        return result;
    }

    // Priority 2: Forward CFG dataflow over VGPR/SGPR scalar classes.
    let cfg = ControlFlowGraph::from_instructions(active);
    let Some(entry) = cfg.entry() else {
        return result;
    };
    let num_blocks = cfg.blocks.len();
    let mut block_in: Vec<Option<RegClassState>> = vec![None; num_blocks];
    let mut visits: Vec<u8> = vec![0; num_blocks];
    let mut worklist: BTreeSet<BlockId> = BTreeSet::new();

    block_in[entry] = Some(RegClassState::new(stage));
    worklist.insert(entry);

    while let Some(bid) = worklist.pop_first() {
        if visits[bid] >= MAX_BLOCK_VISITS {
            continue;
        }
        visits[bid] += 1;
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                step_instruction(&mut state, inst);
            }
        }
        for succ in block.terminator.successors() {
            if succ >= num_blocks || cfg.blocks[succ].synthetic_exit {
                continue;
            }
            let changed = match &mut block_in[succ] {
                Some(existing) => existing.join_from(&state),
                slot @ None => {
                    *slot = Some(state.clone());
                    true
                }
            };
            if changed && visits[succ] < MAX_BLOCK_VISITS {
                worklist.insert(succ);
            }
        }
    }

    // Collect `image_store*` evidence at every reachable basic block using the converged state.
    let mut evidence: BTreeMap<ResourceKey, SlotEvidence> = BTreeMap::new();
    let mut load_sites: Vec<(usize, usize, u8, u8, u8)> = Vec::new();

    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit { continue; }
        let Some(mut state) = block_in[bid].clone() else { continue };
        let block_end = block.instr_range.end;
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else { continue };
            if inst.truncated || !reachable_inst.get(inst_idx).copied().unwrap_or(false) { continue; }
            if let Rdna2Detail::Mimg { op, dmask, d16, vdata, srsrc, .. } = &inst.detail
                && let Some(layout) = mimg_addr_layout(*op)
            {
                let eff_mask = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
                let comp_cnt = eff_mask.count_ones();
                let data_vgprs = if *d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
                if layout.is_store {
                    let splatted_1ch = eff_mask == 0xF
                        && !*d16
                        && is_splatted_1ch_store(active, block.instr_range.start, inst_idx, *vdata);
                    let sw_rgb9e5_splat = splatted_1ch
                        && is_sw_rgb9e5_pack_splat(active, block.instr_range.start, inst_idx, *vdata);
                    for_each_rsrc_target(inst_idx, *srsrc, inst_storage_tex_keys, inst_storage_tex_dispatches, |key| {
                        if !unresolved.contains(&key) { return; }
                        let ev = evidence.entry(key).or_default();
                        ev.union_dmask |= eff_mask;
                        ev.store_count = ev.store_count.saturating_add(1);
                        if *d16 {
                            ev.d16_count = ev.d16_count.saturating_add(1);
                            if (eff_mask & 0xC) != 0 { ev.d16_wide_count = ev.d16_wide_count.saturating_add(1); }
                        }
                        if splatted_1ch { ev.splatted_1ch_count = ev.splatted_1ch_count.saturating_add(1); }
                        if sw_rgb9e5_splat {
                            ev.sw_rgb9e5_splat = true;
                            ev.record_scalar(ScalarClass::Uint);
                        } else {
                            for d in 0..data_vgprs {
                                if let Some(reg) = checked_vgpr_reg(*vdata, d) { ev.record_scalar(state.get_vgpr(reg)); }
                            }
                        }
                    });
                } else if layout.is_load && !*d16 {
                    load_sites.push((inst_idx, block_end, *srsrc, *vdata, data_vgprs));
                }
            }
            step_instruction(&mut state, inst);
        }
    }

    // Fallback for slots whose `image_store*` vdata had zero scalar-class evidence: inspect
    // forward ALU consumers of any `image_load*` targeting the exact same storage-texture slot.
    let needs_load_fallback: BTreeSet<ResourceKey> = unresolved
        .iter()
        .copied()
        .filter(|k| {
            evidence
                .get(k)
                .is_some_and(|ev| ev.store_count > 0 && !ev.has_any_scalar_evidence())
        })
        .collect();
    if !needs_load_fallback.is_empty() && !load_sites.is_empty() {
        let fallback_by_table: BTreeMap<(u32, u32), ResourceKey> = needs_load_fallback
            .iter()
            .filter_map(|&k| slot_table_key(k).map(|tk| (tk, k)))
            .collect();
        for (inst_idx, block_end, srsrc, vdata, data_vgprs) in load_sites {
            for_each_rsrc_target(inst_idx, srsrc, inst_tex_keys, inst_tex_dispatches, |load_key| {
                let matched = if needs_load_fallback.contains(&load_key) {
                    Some(load_key)
                } else {
                    slot_table_key(load_key).and_then(|tk| fallback_by_table.get(&tk).copied())
                };
                if let Some(stex_key) = matched && let Some(ev) = evidence.get_mut(&stex_key) {
                    scan_image_load_consumers_in_block(
                        active, inst_idx, block_end, vdata, data_vgprs, ev,
                    );
                }
            });
        }
    }

    for (&key, ev) in &evidence {
        let dim = storage_tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
        if let Some(fmt) = resolve_slot_format(ev, dim) && fmt != StorageFormat::Rgba8Unorm {
            result.insert(key, fmt);
        }
    }

    result
}
