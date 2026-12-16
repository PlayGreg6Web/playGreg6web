//! Embedded PC-relative `.rodata` constant pool helpers for RDNA2 `s_getpc_b64` (`#663`).
//!
//! AMD RDNA2 (GFX10.3) shaders embed read-only lookup tables and constant pools after
//! `s_endpgm` in their own binary slice, addressing them via:
//!   `s_getpc_b64 s[lo:hi]` -> `s_add_u32 s_lo, s_lo, rel_off` -> `s_addc_u32 s_hi, s_hi, 0`
//! and consuming them either via `s_load_dword*` / `s_buffer_load_*` (including dynamic
//! base-pointer arithmetic such as `(s_lshl_b64 dyn_idx, 2)` + `s_add_u32`/`s_addc_u32`) or by
//! assembling a 4-dword hardware V# descriptor (`s_movk_i32 num_records`, `s_mov_b32 flags`) for
//! `buffer_load_*` / `tbuffer_load_*`.
//!
//! Resolving these pools from the shader's own byte slice lets SMEM constant loads fold
//! directly to immediate `u32` values (including inline descriptors/samplers), lets dynamic
//! PC-relative SMEM LUT reads lower to self-contained module-scope WGSL `const` `array<u32, N>`
//! tables with zero `@group/@binding` slots and zero `dynamic_offset_unbounded` bindings, and
//! lets dynamic MUBUF/MTBUF reads lower to `var<private>` `array<u32, N>` pools.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::NonZeroU32;

use naga::{
    Arena, ArraySize, BinaryOperator, Block, Constant, Expression, Function, GlobalVariable,
    Handle, LocalVariable, MathFunction, Module, Range, Span, Statement, Type, TypeInner,
};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction, sop2_src_pair_widths};
use crate::rdna2_cfg::{BlockId, ControlFlowGraph};

use super::ir_state::IrEmitter;
use super::isa_helpers::{CbvKey, ProgramPlan, checked_sgpr_reg, smem_load_dword_count};
use super::origin_lattice::{decode_const_lane_index, decode_inline_u32_src, sop1_writes_pair};

/// Upper bound on bytes extracted into a single inline WGSL `.rodata` pool (`64 KiB` =
/// `16_384` `u32` words), preventing malformed V# `num_records` or degenerate shader tails from
/// bloating emitted WGSL.
pub(super) const MAX_RODATA_POOL_BYTES: usize = 65_536;

/// Number of general-purpose SGPRs tracked (`s0..=s105`).
const TRACKED_SGPR_COUNT: usize = 106;
const MAX_SGPR: u8 = 105;
const MAX_SGPR_PAIR: u8 = 104;

/// Deduplication key identifying an embedded `.rodata` slice within a shader binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RodataPoolSpec {
    pub(super) byte_offset: u32,
    pub(super) byte_len: u32,
}

/// Extracted little-endian `u32` words for one module-scope `var<private>` `.rodata` pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RodataPoolPlan {
    pub(super) byte_offset: u32,
    pub(super) dwords: Vec<u32>,
}

/// Read `count` little-endian `u32` dwords from `shader_bytes` starting at `byte_offset`,
/// enforcing optional `byte_limit` (from a V# `num_records`) with exact RDNA2 OOB-zero
/// semantics for tail bytes past the pool end.
///
/// Returns `None` if `byte_offset` is negative, `count == 0`, or `byte_offset` lies
/// completely outside `shader_bytes` (or past `byte_limit`).
pub(super) fn read_rodata_dwords(
    shader_bytes: &[u8],
    byte_offset: i32,
    count: u8,
    byte_limit: Option<u32>,
) -> Option<Vec<u32>> {
    if byte_offset < 0 || count == 0 {
        return None;
    }
    let start = byte_offset as usize;
    if start >= shader_bytes.len() {
        return None;
    }
    let end_limit = match byte_limit {
        Some(lim) if lim > 0 => start.saturating_add(lim as usize).min(shader_bytes.len()),
        Some(_) => return None,
        None => shader_bytes.len(),
    };
    if start >= end_limit {
        return None;
    }
    let n = usize::from(count);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let base = start.saturating_add(k * 4);
        let mut raw = [0u8; 4];
        for (b_idx, slot) in raw.iter_mut().enumerate() {
            let pos = base.saturating_add(b_idx);
            if pos < end_limit {
                *slot = shader_bytes[pos];
            }
        }
        out.push(u32::from_le_bytes(raw));
    }
    Some(out)
}

/// Resolve an in-bounds [`RodataPoolSpec`] for a PC-relative pointer at `byte_offset`
/// within `shader_bytes`, bounded by `num_records` (when non-zero and `!idxen`) and
/// [`MAX_RODATA_POOL_BYTES`].
pub(super) fn resolve_pc_relative_pool(
    shader_bytes: &[u8],
    byte_offset: i32,
    num_records: Option<u32>,
    idxen: bool,
) -> Option<RodataPoolSpec> {
    if byte_offset < 0 {
        return None;
    }
    let base = byte_offset as usize;
    if base >= shader_bytes.len() {
        return None;
    }
    let avail = shader_bytes.len() - base;
    let raw_len = match num_records {
        Some(nr) if nr > 0 && !idxen => (nr as usize).min(avail),
        _ => avail,
    };
    let byte_len = raw_len.min(MAX_RODATA_POOL_BYTES);
    if byte_len == 0 {
        return None;
    }
    Some(RodataPoolSpec {
        byte_offset: base as u32,
        byte_len: byte_len as u32,
    })
}

/// Materialize all `ceil(spec.byte_len / 4)` little-endian `u32` dwords from `shader_bytes`
/// for `spec`, zero-padding any trailing partial dword.
pub(super) fn extract_rodata_pool_dwords(
    shader_bytes: &[u8],
    spec: RodataPoolSpec,
) -> Option<Vec<u32>> {
    let base = spec.byte_offset as usize;
    let len = (spec.byte_len as usize).min(MAX_RODATA_POOL_BYTES);
    if len == 0 || base >= shader_bytes.len() {
        return None;
    }
    let end = base.saturating_add(len).min(shader_bytes.len());
    let actual_len = end.saturating_sub(base);
    if actual_len == 0 {
        return None;
    }
    let word_count = actual_len.div_ceil(4);
    let mut dwords = Vec::with_capacity(word_count);
    for w in 0..word_count {
        let pos = base + w * 4;
        let mut raw = [0u8; 4];
        for (i, slot) in raw.iter_mut().enumerate() {
            if pos + i < end {
                *slot = shader_bytes[pos + i];
            }
        }
        dwords.push(u32::from_le_bytes(raw));
    }
    Some(dwords)
}

// ---------------------------------------------------------------------------
// Dynamic PC-relative `.rodata` LUT lowering to WGSL `const` arrays (#663, #2419)
// ---------------------------------------------------------------------------

/// Abstract value tracked per SGPR during CFG-aware PC-relative pointer analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PcRelVal {
    Unknown,
    Const(u32),
    /// Low 32-bit half of a PC-relative `.rodata` byte pointer (`s_getpc_b64` + constant offsets
    /// + optional runtime-dynamic byte offset such as `(s_lshl_b64 dyn_idx, 2)`).
    PcRelLo {
        const_base: i64,
        has_dynamic: bool,
        widened: bool,
    },
    /// High 32-bit half of a PC-relative `.rodata` pointer (`s_getpc_b64` hi + `s_addc_u32`
    /// carry propagation).
    PcRelHi {
        const_base: i64,
        has_dynamic: bool,
        widened: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PcRelState {
    regs: [PcRelVal; TRACKED_SGPR_COUNT],
    /// `(sdst_lo, const_base, has_dynamic)` of the most recent PC-relative low-word add that
    /// updated SCC, used to propagate `const_base`/`has_dynamic` into the matching `s_addc_u32`.
    last_carry_lo: Option<(u8, i64, bool)>,
    /// Per-`(vgpr, lane)` constant-lane SGPR spills (`v_writelane_b32` / `v_readlane_b32`),
    /// sparse so only non-`Unknown` PC-relative / constant spilled lanes are stored.
    spill_lanes: BTreeMap<(u8, u8), PcRelVal>,
}

impl PcRelState {
    fn entry_unknown() -> Self {
        Self {
            regs: [PcRelVal::Unknown; TRACKED_SGPR_COUNT],
            last_carry_lo: None,
            spill_lanes: BTreeMap::new(),
        }
    }

    #[inline]
    fn kill_vgpr(&mut self, vgpr: u8) {
        if !self.spill_lanes.is_empty() {
            self.spill_lanes.retain(|&(v, _), _| v != vgpr);
        }
    }

    #[inline]
    fn kill_vgpr_range(&mut self, base: u8, count: u8) {
        if !self.spill_lanes.is_empty() {
            let end = base.saturating_add(count);
            self.spill_lanes.retain(|&(v, _), _| v < base || v >= end);
        }
    }

    #[inline]
    fn get(&self, reg: u8) -> PcRelVal {
        if reg <= MAX_SGPR {
            self.regs[usize::from(reg)]
        } else {
            PcRelVal::Unknown
        }
    }

    #[inline]
    fn set(&mut self, reg: u8, val: PcRelVal) {
        if reg <= MAX_SGPR {
            self.regs[usize::from(reg)] = val;
        }
    }

    fn resolve_src(&self, src: u8, literal: Option<u32>) -> PcRelVal {
        if src <= MAX_SGPR {
            self.regs[usize::from(src)]
        } else if let Some(v) = decode_inline_u32_src(u16::from(src), literal) {
            PcRelVal::Const(v as u32)
        } else {
            PcRelVal::Unknown
        }
    }

    fn resolve_const(&self, src: u8, literal: Option<u32>) -> Option<u32> {
        match self.resolve_src(src, literal) {
            PcRelVal::Const(v) => Some(v),
            _ => None,
        }
    }
}

/// Monotone lattice join with finite height (at most 4 transitions per register) so CFG dataflow
/// always terminates rapidly while preserving exact `.rodata` base pointers across branches and
/// forward pointer-increment loops.
fn join_pc_rel_val(a: PcRelVal, b: PcRelVal, code_end: i64) -> PcRelVal {
    if a == b {
        return a;
    }
    match (a, b) {
        (
            PcRelVal::PcRelLo {
                const_base: b0,
                widened: w0,
                ..
            },
            PcRelVal::PcRelLo {
                const_base: b1,
                widened: w1,
                ..
            },
        ) => {
            if b0 == b1 {
                PcRelVal::PcRelLo {
                    const_base: b0,
                    has_dynamic: true,
                    widened: w0 || w1,
                }
            } else if b0 >= code_end && b1 >= code_end {
                let min_base = b0.min(b1);
                if min_base == b0 {
                    // Forward stride (`b1 > b0`): base unchanged, converges immediately.
                    PcRelVal::PcRelLo {
                        const_base: b0,
                        has_dynamic: true,
                        widened: w0 || w1,
                    }
                } else if !w0 {
                    PcRelVal::PcRelLo {
                        const_base: min_base,
                        has_dynamic: true,
                        widened: true,
                    }
                } else {
                    PcRelVal::PcRelLo {
                        const_base: code_end,
                        has_dynamic: true,
                        widened: true,
                    }
                }
            } else {
                PcRelVal::Unknown
            }
        }
        (
            PcRelVal::PcRelHi {
                const_base: b0,
                widened: w0,
                ..
            },
            PcRelVal::PcRelHi {
                const_base: b1,
                widened: w1,
                ..
            },
        ) => {
            if b0 == b1 {
                PcRelVal::PcRelHi {
                    const_base: b0,
                    has_dynamic: true,
                    widened: w0 || w1,
                }
            } else if b0 >= code_end && b1 >= code_end {
                let min_base = b0.min(b1);
                if min_base == b0 {
                    PcRelVal::PcRelHi {
                        const_base: b0,
                        has_dynamic: true,
                        widened: w0 || w1,
                    }
                } else if !w0 {
                    PcRelVal::PcRelHi {
                        const_base: min_base,
                        has_dynamic: true,
                        widened: true,
                    }
                } else {
                    PcRelVal::PcRelHi {
                        const_base: code_end,
                        has_dynamic: true,
                        widened: true,
                    }
                }
            } else {
                PcRelVal::Unknown
            }
        }
        _ => PcRelVal::Unknown,
    }
}

fn join_states(dst: &mut PcRelState, incoming: &PcRelState, code_end: i64) -> bool {
    let mut changed = false;
    for i in 0..TRACKED_SGPR_COUNT {
        let joined = join_pc_rel_val(dst.regs[i], incoming.regs[i], code_end);
        if joined != dst.regs[i] {
            dst.regs[i] = joined;
            changed = true;
        }
    }
    if dst.last_carry_lo != incoming.last_carry_lo && dst.last_carry_lo.is_some() {
        dst.last_carry_lo = None;
        changed = true;
    }
    if !dst.spill_lanes.is_empty() {
        let mut to_remove = Vec::new();
        for (&key, cur) in dst.spill_lanes.iter_mut() {
            let inc = incoming
                .spill_lanes
                .get(&key)
                .copied()
                .unwrap_or(PcRelVal::Unknown);
            let joined = join_pc_rel_val(*cur, inc, code_end);
            if joined == PcRelVal::Unknown {
                to_remove.push(key);
                changed = true;
            } else if joined != *cur {
                *cur = joined;
                changed = true;
            }
        }
        for key in to_remove {
            dst.spill_lanes.remove(&key);
        }
    }
    changed
}

/// One SMEM instruction proven to read a dynamic PC-relative `.rodata` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DynamicRodataSmemLoad {
    pub(super) inst_idx: usize,
    pub(super) sbase_lo_sgpr: u8,
    pub(super) sbase_hi_sgpr: u8,
    pub(super) is_buffer_load: bool,
    pub(super) dword_count: u8,
    pub(super) soffset: u8,
    pub(super) imm_offset: i32,
    pub(super) spec: RodataPoolSpec,
    pub(super) sentinel_pool_id: usize,
}

/// Plan produced before [`IrEmitter::new`] for dynamic PC-relative `.rodata` `const` LUT lowering.
#[derive(Debug, Clone)]
pub(super) struct DynamicRodataPlan {
    loads: Vec<DynamicRodataSmemLoad>,
}

/// Emitter-bound context used after [`IrEmitter::finish`] to rewrite sentinel SMEM pool loads
/// into WGSL `const` `array<u32, N>` lookups and prune sentinel `var<private>` globals.
pub(super) struct DynamicRodataContext {
    sentinel_loads: BTreeMap<Handle<GlobalVariable>, DynamicRodataSmemLoad>,
    sgpr_locals: BTreeMap<u8, Handle<LocalVariable>>,
    m0_local: Option<Handle<LocalVariable>>,
    u32_ty: Handle<Type>,
}

#[allow(clippy::too_many_arguments)]
fn step_pc_rel_inst(
    inst_idx: usize,
    inst: &Rdna2Instruction,
    state: &mut PcRelState,
    shader_bytes: &[u8],
    code_end: i64,
    plan: &ProgramPlan,
    collected: Option<&mut BTreeMap<usize, DynamicRodataSmemLoad>>,
) {
    match &inst.detail {
        Rdna2Detail::Sop1 {
            op,
            sdst,
            ssrc0,
            literal,
        } => {
            if !matches!(*op, 0x03..=0x06 | 0x1F..=0x22 | 0x2E..=0x31 | 0x49) {
                state.last_carry_lo = None;
            }
            match *op {
                // s_getpc_b64: 64-bit byte address of next instruction (`pc + inst.size`)
                0x1F => {
                    let pc_next = inst.offset.saturating_add(inst.size) as i64;
                    state.set(
                        *sdst,
                        PcRelVal::PcRelLo {
                            const_base: pc_next,
                            has_dynamic: false,
                            widened: false,
                        },
                    );
                    if *sdst <= MAX_SGPR_PAIR {
                        state.set(
                            *sdst + 1,
                            PcRelVal::PcRelHi {
                                const_base: pc_next,
                                has_dynamic: false,
                                widened: false,
                            },
                        );
                    }
                }
                // s_mov_b32
                0x03 => {
                    let v = state.resolve_src(*ssrc0, *literal);
                    state.set(*sdst, v);
                }
                // s_mov_b64
                0x04 => {
                    let lo = state.resolve_src(*ssrc0, *literal);
                    let hi = if *ssrc0 <= MAX_SGPR_PAIR {
                        state.get(*ssrc0 + 1)
                    } else if let Some(v) = decode_inline_u32_src(u16::from(*ssrc0), *literal) {
                        PcRelVal::Const(if v < 0 { u32::MAX } else { 0 })
                    } else {
                        PcRelVal::Unknown
                    };
                    state.set(*sdst, lo);
                    if *sdst <= MAX_SGPR_PAIR {
                        state.set(*sdst + 1, hi);
                    }
                }
                // s_cmov_b32
                0x05 => {
                    let src = state.resolve_src(*ssrc0, *literal);
                    let prev = state.get(*sdst);
                    state.set(*sdst, join_pc_rel_val(prev, src, code_end));
                }
                // s_cmov_b64
                0x06 => {
                    let src_lo = state.resolve_src(*ssrc0, *literal);
                    let src_hi = if *ssrc0 <= MAX_SGPR_PAIR {
                        state.get(*ssrc0 + 1)
                    } else {
                        PcRelVal::Unknown
                    };
                    let prev_lo = state.get(*sdst);
                    let prev_hi = if *sdst <= MAX_SGPR_PAIR {
                        state.get(*sdst + 1)
                    } else {
                        PcRelVal::Unknown
                    };
                    state.set(*sdst, join_pc_rel_val(prev_lo, src_lo, code_end));
                    if *sdst <= MAX_SGPR_PAIR {
                        state.set(*sdst + 1, join_pc_rel_val(prev_hi, src_hi, code_end));
                    }
                }
                _ => {
                    state.set(*sdst, PcRelVal::Unknown);
                    if sop1_writes_pair(*op) && *sdst <= MAX_SGPR_PAIR {
                        state.set(*sdst + 1, PcRelVal::Unknown);
                    }
                }
            }
        }
        Rdna2Detail::Sopk {
            op, sdst, simm16, ..
        } => {
            let imm_i32 = i32::from(*simm16 as i16);
            let imm_u32 = imm_i32 as u32;
            match *op {
                // s_movk_i32
                0x00 => {
                    state.set(*sdst, PcRelVal::Const(imm_u32));
                }
                // s_cmovk_i32
                0x01 => {
                    let prev = state.get(*sdst);
                    state.set(
                        *sdst,
                        join_pc_rel_val(prev, PcRelVal::Const(imm_u32), code_end),
                    );
                }
                // s_cmpk_* (writes SCC only, no SGPR write)
                0x02..=0x0E => {
                    state.last_carry_lo = None;
                }
                // s_addk_i32
                0x0F => {
                    let next = match state.get(*sdst) {
                        PcRelVal::Const(v) => {
                            state.last_carry_lo = None;
                            PcRelVal::Const(v.wrapping_add(imm_u32))
                        }
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic,
                            widened,
                        } => {
                            let new_base = const_base.saturating_add(i64::from(imm_i32));
                            state.last_carry_lo = Some((*sdst, new_base, has_dynamic));
                            PcRelVal::PcRelLo {
                                const_base: new_base,
                                has_dynamic,
                                widened,
                            }
                        }
                        _ => {
                            state.last_carry_lo = None;
                            PcRelVal::Unknown
                        }
                    };
                    state.set(*sdst, next);
                }
                // s_mulk_i32
                0x10 => {
                    let next = match state.get(*sdst) {
                        PcRelVal::Const(v) => PcRelVal::Const(v.wrapping_mul(imm_u32)),
                        _ => PcRelVal::Unknown,
                    };
                    state.set(*sdst, next);
                }
                // s_setreg_* / s_waitcnt_* (no SGPR write)
                0x12 | 0x15 | 0x17..=0x1A => {}
                // s_call_b64 (writes 64-bit return PC pair)
                0x16 => {
                    state.last_carry_lo = None;
                    state.set(*sdst, PcRelVal::Unknown);
                    if *sdst <= MAX_SGPR_PAIR {
                        state.set(*sdst + 1, PcRelVal::Unknown);
                    }
                }
                _ => {
                    state.last_carry_lo = None;
                    state.set(*sdst, PcRelVal::Unknown);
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
            let (pair0, pair1) = sop2_src_pair_widths(*op);
            let prev_carry_lo = state.last_carry_lo;
            if *op == 0x0B {
                // s_cselect_b64
                let s0_lo = state.resolve_src(*ssrc0, *literal);
                let s1_lo = state.resolve_src(*ssrc1, *literal);
                let s0_hi = if *ssrc0 <= MAX_SGPR_PAIR {
                    state.get(*ssrc0 + 1)
                } else {
                    PcRelVal::Unknown
                };
                let s1_hi = if *ssrc1 <= MAX_SGPR_PAIR {
                    state.get(*ssrc1 + 1)
                } else {
                    PcRelVal::Unknown
                };
                state.set(*sdst, join_pc_rel_val(s0_lo, s1_lo, code_end));
                if *sdst <= MAX_SGPR_PAIR {
                    state.set(*sdst + 1, join_pc_rel_val(s0_hi, s1_hi, code_end));
                }
                return;
            }
            if pair0 || *op == 0x25 {
                // All other 64-bit SOP2 ops (including `s_lshl_b64` 0x1F) overwrite `sdst..sdst+1`.
                let _ = pair1;
                state.last_carry_lo = None;
                state.set(*sdst, PcRelVal::Unknown);
                if *sdst <= MAX_SGPR_PAIR {
                    state.set(*sdst + 1, PcRelVal::Unknown);
                }
                return;
            }

            let v0 = state.resolve_src(*ssrc0, *literal);
            let v1 = state.resolve_src(*ssrc1, *literal);
            let c0 = state.resolve_const(*ssrc0, *literal);
            let c1 = state.resolve_const(*ssrc1, *literal);
            let mut next_carry_lo = match *op {
                0x0A | 0x26 | 0x32..=0x36 => prev_carry_lo,
                _ => None,
            };

            let next = match *op {
                // s_add_u32 / s_add_i32
                0x00 | 0x02 => {
                    if let (Some(a), Some(b)) = (c0, c1) {
                        PcRelVal::Const(a.wrapping_add(b))
                    } else if let (
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic,
                            widened,
                        },
                        Some(imm),
                    ) = (v0, c1)
                    {
                        let new_base = const_base.saturating_add(i64::from(imm as i32));
                        next_carry_lo = Some((*sdst, new_base, has_dynamic));
                        PcRelVal::PcRelLo {
                            const_base: new_base,
                            has_dynamic,
                            widened,
                        }
                    } else if let (
                        Some(imm),
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic,
                            widened,
                        },
                    ) = (c0, v1)
                    {
                        let new_base = const_base.saturating_add(i64::from(imm as i32));
                        next_carry_lo = Some((*sdst, new_base, has_dynamic));
                        PcRelVal::PcRelLo {
                            const_base: new_base,
                            has_dynamic,
                            widened,
                        }
                    } else if *ssrc1 == 253
                        && matches!(v0, PcRelVal::PcRelHi { .. })
                    {
                        v0
                    } else if *ssrc0 == 253
                        && matches!(v1, PcRelVal::PcRelHi { .. })
                    {
                        v1
                    } else if let PcRelVal::PcRelLo {
                        const_base,
                        widened,
                        ..
                    } = v0
                        && !matches!(v1, PcRelVal::PcRelLo { .. } | PcRelVal::PcRelHi { .. })
                    {
                        next_carry_lo = Some((*sdst, const_base, true));
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic: true,
                            widened,
                        }
                    } else if let PcRelVal::PcRelLo {
                        const_base,
                        widened,
                        ..
                    } = v1
                        && !matches!(v0, PcRelVal::PcRelLo { .. } | PcRelVal::PcRelHi { .. })
                    {
                        next_carry_lo = Some((*sdst, const_base, true));
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic: true,
                            widened,
                        }
                    } else {
                        PcRelVal::Unknown
                    }
                }
                // s_sub_u32 / s_sub_i32
                0x01 | 0x03 => {
                    if let (Some(a), Some(b)) = (c0, c1) {
                        PcRelVal::Const(a.wrapping_sub(b))
                    } else if let (
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic,
                            widened,
                        },
                        Some(imm),
                    ) = (v0, c1)
                    {
                        let new_base = const_base.saturating_sub(i64::from(imm as i32));
                        next_carry_lo = Some((*sdst, new_base, has_dynamic));
                        PcRelVal::PcRelLo {
                            const_base: new_base,
                            has_dynamic,
                            widened,
                        }
                    } else {
                        PcRelVal::Unknown
                    }
                }
                // s_addc_u32: 64-bit high-word carry propagation (`s_hi + 0/-1/dyn_hi + SCC`)
                0x04 => {
                    let matching_carry = prev_carry_lo
                        .filter(|&(lo_reg, _, _)| lo_reg.checked_add(1) == Some(*sdst));
                    let propagate_hi =
                        |const_base: i64, has_dynamic: bool, widened: bool, other_dyn: bool| {
                            let (eff_base, eff_dyn) = match matching_carry {
                                Some((_, cb, cd)) => (cb, has_dynamic || cd || other_dyn),
                                None => (const_base, has_dynamic || other_dyn),
                            };
                            PcRelVal::PcRelHi {
                                const_base: eff_base,
                                has_dynamic: eff_dyn,
                                widened,
                            }
                        };
                    if let (
                        PcRelVal::PcRelHi {
                            const_base,
                            has_dynamic,
                            widened,
                        },
                        other,
                    ) = (v0, v1)
                        && !matches!(other, PcRelVal::PcRelLo { .. } | PcRelVal::PcRelHi { .. })
                    {
                        let other_dyn = !matches!(c1, Some(0) | Some(u32::MAX));
                        propagate_hi(const_base, has_dynamic, widened, other_dyn)
                    } else if let (
                        other,
                        PcRelVal::PcRelHi {
                            const_base,
                            has_dynamic,
                            widened,
                        },
                    ) = (v0, v1)
                        && !matches!(other, PcRelVal::PcRelLo { .. } | PcRelVal::PcRelHi { .. })
                    {
                        let other_dyn = !matches!(c0, Some(0) | Some(u32::MAX));
                        propagate_hi(const_base, has_dynamic, widened, other_dyn)
                    } else {
                        PcRelVal::Unknown
                    }
                }
                // s_subb_u32
                0x05 => {
                    if let PcRelVal::PcRelHi { .. } = v0
                        && matches!(c1, Some(0) | Some(u32::MAX))
                    {
                        v0
                    } else {
                        PcRelVal::Unknown
                    }
                }
                // s_cselect_b32
                0x0A => join_pc_rel_val(v0, v1, code_end),
                // s_or_b32: disjoint offset OR or V# word-1 flags OR
                0x10 => {
                    if let (Some(a), Some(b)) = (c0, c1) {
                        PcRelVal::Const(a | b)
                    } else if let (
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic: false,
                            widened,
                        },
                        Some(imm),
                    ) = (v0, c1)
                        && imm < 0x0010_0000
                        && const_base >= 0
                        && ((const_base as u64) & u64::from(imm)) == 0
                    {
                        PcRelVal::PcRelLo {
                            const_base: const_base.saturating_add(i64::from(imm)),
                            has_dynamic: false,
                            widened,
                        }
                    } else if let (
                        Some(imm),
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic: false,
                            widened,
                        },
                    ) = (c0, v1)
                        && imm < 0x0010_0000
                        && const_base >= 0
                        && ((const_base as u64) & u64::from(imm)) == 0
                    {
                        PcRelVal::PcRelLo {
                            const_base: const_base.saturating_add(i64::from(imm)),
                            has_dynamic: false,
                            widened,
                        }
                    } else if matches!(v0, PcRelVal::PcRelHi { .. }) {
                        v0
                    } else if matches!(v1, PcRelVal::PcRelHi { .. }) {
                        v1
                    } else {
                        PcRelVal::Unknown
                    }
                }
                // s_lshl_b32
                0x1E => match (c0, c1) {
                    (Some(a), Some(b)) => PcRelVal::Const(a.wrapping_shl(b & 31)),
                    _ => PcRelVal::Unknown,
                },
                // s_lshl{1,2,3,4}_add_u32: `(ssrc0 << shift) + ssrc1`
                0x2E..=0x31 => {
                    let shift = u32::from(*op - 0x2D);
                    if let (Some(a), Some(b)) = (c0, c1) {
                        PcRelVal::Const(a.wrapping_shl(shift).wrapping_add(b))
                    } else if let (
                        Some(a),
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic,
                            widened,
                        },
                    ) = (c0, v1)
                    {
                        let delta = a.wrapping_shl(shift) as i32;
                        let new_base = const_base.saturating_add(i64::from(delta));
                        next_carry_lo = Some((*sdst, new_base, has_dynamic));
                        PcRelVal::PcRelLo {
                            const_base: new_base,
                            has_dynamic,
                            widened,
                        }
                    } else if let PcRelVal::PcRelLo {
                        const_base,
                        widened,
                        ..
                    } = v1
                        && !matches!(v0, PcRelVal::PcRelLo { .. } | PcRelVal::PcRelHi { .. })
                    {
                        next_carry_lo = Some((*sdst, const_base, true));
                        PcRelVal::PcRelLo {
                            const_base,
                            has_dynamic: true,
                            widened,
                        }
                    } else {
                        PcRelVal::Unknown
                    }
                }
                // s_pack_ll_b32_b16 / s_pack_lh_b32_b16: V# word-1 stride/flag pack
                0x32 | 0x33 if matches!(v0, PcRelVal::PcRelHi { .. }) => v0,
                _ => PcRelVal::Unknown,
            };

            state.last_carry_lo = next_carry_lo;
            state.set(*sdst, next);
        }
        Rdna2Detail::Sopc { .. } => {
            state.last_carry_lo = None;
        }
        Rdna2Detail::Smem {
            op,
            sdata,
            sbase,
            soffset,
            offset,
            ..
        } => {
            let Some(count) = smem_load_dword_count(*op) else {
                return;
            };
            if let Some(out) = collected
                && !plan.vsharp_fetch_insts.contains(&inst_idx)
                && !plan.rodata_smem_const_loads.contains_key(&inst_idx)
                && !plan.rodata_smem_pool_loads.contains_key(&inst_idx)
                && let Some(sbase_lo) = sbase.checked_mul(2)
                && sbase_lo <= MAX_SGPR_PAIR
            {
                let sbase_hi = sbase_lo + 1;
                if let (
                    PcRelVal::PcRelLo { const_base, .. },
                    PcRelVal::PcRelHi { .. },
                ) = (state.get(sbase_lo), state.get(sbase_hi))
                {
                    let is_buffer_load = matches!(*op, 0x08..=0x0C);
                    let num_records = if is_buffer_load {
                        checked_sgpr_reg(sbase_lo, 2).and_then(|r| match state.get(r) {
                            PcRelVal::Const(nr) => Some(nr),
                            _ => None,
                        })
                    } else {
                        None
                    };
                    let raw_base = if const_base >= code_end && *offset >= 0 {
                        const_base
                    } else {
                        const_base.saturating_add(i64::from(*offset))
                    };
                    let aligned_base = raw_base & !3;
                    if aligned_base >= 0
                        && aligned_base <= i64::from(i32::MAX)
                        && let Some(spec) = resolve_pc_relative_pool(
                            shader_bytes,
                            aligned_base as i32,
                            num_records,
                            false,
                        )
                    {
                        out.insert(
                            inst_idx,
                            DynamicRodataSmemLoad {
                                inst_idx,
                                sbase_lo_sgpr: sbase_lo,
                                sbase_hi_sgpr: sbase_hi,
                                is_buffer_load,
                                dword_count: count,
                                soffset: *soffset,
                                imm_offset: *offset,
                                spec,
                                sentinel_pool_id: 0,
                            },
                        );
                    }
                }
            }
            for k in 0..count {
                if let Some(dst_reg) = checked_sgpr_reg(*sdata, k) {
                    state.set(dst_reg, PcRelVal::Unknown);
                }
            }
        }
        Rdna2Detail::Vop1 { op, vdst, .. } => {
            if *op == 0x02 { state.set(*vdst, PcRelVal::Unknown); } else { state.kill_vgpr(*vdst); }
        }
        Rdna2Detail::Vop2 { vdst, .. } | Rdna2Detail::Vintrp { vdst, .. } | Rdna2Detail::Vop3P { vdst, .. } => state.kill_vgpr(*vdst),
        // VOP3 scalar-dest (`sdst`, `v_readfirstlane_b32_e64` 0x182, `v_readlane_b32` 0x360) and `v_writelane_b32` (0x361) spill tracking.
        Rdna2Detail::Vop3 { op, vdst, sdst, src0, src1, literal, .. } => {
            if let Some(sd) = *sdst {
                state.set(sd, PcRelVal::Unknown);
                if sd <= MAX_SGPR_PAIR { state.set(sd + 1, PcRelVal::Unknown); }
            }
            if *op == 0x361 {
                if let Some(lane) = decode_const_lane_index(*src1, *literal) {
                    let src_val = if *src0 <= u16::from(MAX_SGPR) {
                        state.get(*src0 as u8)
                    } else if let Some(v) = decode_inline_u32_src(*src0, *literal) {
                        PcRelVal::Const(v as u32)
                    } else {
                        PcRelVal::Unknown
                    };
                    if src_val == PcRelVal::Unknown { state.spill_lanes.remove(&(*vdst, lane)); }
                    else { state.spill_lanes.insert((*vdst, lane), src_val); }
                } else {
                    state.kill_vgpr(*vdst);
                }
            } else if *op == 0x360 {
                let restored = if (256..=511).contains(src0)
                    && let Some(lane) = decode_const_lane_index(*src1, *literal)
                {
                    state.spill_lanes.get(&((*src0 - 256) as u8, lane)).copied().unwrap_or(PcRelVal::Unknown)
                } else {
                    PcRelVal::Unknown
                };
                state.set(*vdst, restored);
            } else if *op == 0x182 {
                state.set(*vdst, PcRelVal::Unknown);
            } else if *op > 0xFF {
                state.kill_vgpr(*vdst);
            }
        }
        Rdna2Detail::Mimg { vdata, dmask, .. } => state.kill_vgpr_range(*vdata, dmask.count_ones().max(1) as u8),
        Rdna2Detail::Mubuf { vdata, .. } | Rdna2Detail::Mtbuf { vdata, .. } => state.kill_vgpr_range(*vdata, 4),
        Rdna2Detail::Flat { vdst, .. } | Rdna2Detail::Ds { vdst, .. } => state.kill_vgpr_range(*vdst, 4),
        _ => {}
    }
}

fn analyze_dynamic_pc_relative_smem_loads(
    shader_bytes: &[u8],
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    plan: &ProgramPlan,
) -> Vec<DynamicRodataSmemLoad> {
    if cfg.blocks.is_empty() || active.is_empty() {
        return Vec::new();
    }
    let code_end = active
        .last()
        .map_or(0i64, |i| i.offset.saturating_add(i.size) as i64);

    // Phase 1: bounded forward CFG fixpoint to prove PC-relative provenance across all paths.
    let mut block_in: Vec<Option<PcRelState>> = vec![None; cfg.blocks.len()];
    let mut worklist: VecDeque<BlockId> = VecDeque::new();
    let mut in_queue: Vec<bool> = vec![false; cfg.blocks.len()];

    block_in[0] = Some(PcRelState::entry_unknown());
    worklist.push_back(0);
    in_queue[0] = true;

    let max_visits = cfg.blocks.len().saturating_mul(8).max(16);
    let mut visits = 0usize;

    while let Some(bid) = worklist.pop_front() {
        in_queue[bid] = false;
        visits += 1;
        if visits > max_visits {
            // Conservative bailout on pathological non-converging CFG.
            return Vec::new();
        }
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                step_pc_rel_inst(
                    inst_idx,
                    inst,
                    &mut state,
                    shader_bytes,
                    code_end,
                    plan,
                    None,
                );
            }
        }
        for succ in block.terminator.successors() {
            if succ >= cfg.blocks.len() || cfg.blocks[succ].synthetic_exit {
                continue;
            }
            let changed = match &mut block_in[succ] {
                None => {
                    block_in[succ] = Some(state.clone());
                    true
                }
                Some(existing) => join_states(existing, &state, code_end),
            };
            if changed && !in_queue[succ] {
                in_queue[succ] = true;
                worklist.push_back(succ);
            }
        }
    }

    // Phase 2: single collection pass over all converged reachable blocks.
    let mut collected: BTreeMap<usize, DynamicRodataSmemLoad> = BTreeMap::new();
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                step_pc_rel_inst(
                    inst_idx,
                    inst,
                    &mut state,
                    shader_bytes,
                    code_end,
                    plan,
                    Some(&mut collected),
                );
            }
        }
    }

    collected.into_values().collect()
}

/// Inspect `active` for dynamic PC-relative `.rodata` SMEM LUT reads (`s_getpc_b64` + dynamic
/// offset -> `s_load_dword*` / `s_buffer_load_dword*`), register unique sentinel slots in `plan`
/// so [`IrEmitter`] skips bogus external uniform CBV bindings, and prune now-dead CBV slots.
pub(super) fn prepare_dynamic_rodata_const_luts(
    shader_bytes: &[u8],
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    plan: &mut ProgramPlan,
) -> Option<DynamicRodataPlan> {
    let has_getpc = active
        .iter()
        .any(|inst| matches!(inst.detail, Rdna2Detail::Sop1 { op: 0x1F, .. }));
    if !has_getpc {
        return None;
    }

    let mut loads = analyze_dynamic_pc_relative_smem_loads(shader_bytes, active, cfg, plan);
    if loads.is_empty() {
        return None;
    }

    // Track which fallback `CbvKey`s belonged to the newly resolved `.rodata` SMEM loads so we
    // can prune any that have zero remaining SMEM users before `IrEmitter::new` allocates bindings.
    let mut candidate_dead_cbv_keys: BTreeSet<CbvKey> = BTreeSet::new();
    for load in &mut loads {
        if let Some(Rdna2Detail::Smem { sbase, sdata, .. }) =
            active.get(load.inst_idx).map(|i| &i.detail)
        {
            let key = plan
                .indirect_smem_cbv_keys
                .get(&load.inst_idx)
                .copied()
                .unwrap_or(CbvKey::raw(*sbase));
            candidate_dead_cbv_keys.insert(key);
            for k in 0..load.dword_count {
                if let Some(dst_reg) = checked_sgpr_reg(*sdata, k) {
                    plan.sgprs.insert(dst_reg);
                }
            }
        }

        let sentinel_pool_id = plan.rodata_pools.len();
        plan.rodata_pools.push(RodataPoolPlan {
            byte_offset: load.spec.byte_offset,
            dwords: vec![0],
        });
        plan.rodata_smem_pool_loads
            .insert(load.inst_idx, sentinel_pool_id);
        load.sentinel_pool_id = sentinel_pool_id;

        plan.sgprs.insert(load.sbase_lo_sgpr);
        plan.sgprs.insert(load.sbase_hi_sgpr);
        if load.soffset <= MAX_SGPR {
            plan.sgprs.insert(load.soffset);
        } else if load.soffset == 124 {
            plan.needs_m0 = true;
        }
    }

    // Retain any `CbvKey` still referenced by a non-`.rodata` SMEM load.
    if !candidate_dead_cbv_keys.is_empty() {
        for (inst_idx, inst) in active.iter().enumerate() {
            if plan.vsharp_fetch_insts.contains(&inst_idx)
                || plan.rodata_smem_const_loads.contains_key(&inst_idx)
                || plan.rodata_smem_pool_loads.contains_key(&inst_idx)
            {
                continue;
            }
            if let Rdna2Detail::Smem { op, sbase, .. } = &inst.detail
                && smem_load_dword_count(*op).is_some()
            {
                let key = plan
                    .indirect_smem_cbv_keys
                    .get(&inst_idx)
                    .copied()
                    .unwrap_or(CbvKey::raw(*sbase));
                candidate_dead_cbv_keys.remove(&key);
            }
        }
        if !candidate_dead_cbv_keys.is_empty() {
            plan.cbv_slots
                .retain(|slot| !candidate_dead_cbv_keys.contains(&slot.key));
            for key in &candidate_dead_cbv_keys {
                plan.cbv_sources.remove(key);
                plan.cbv_unresolved_reasons.remove(key);
            }
        }
    }

    Some(DynamicRodataPlan { loads })
}

impl DynamicRodataPlan {
    /// Capture sentinel `GlobalVariable` handles and SGPR `LocalVariable` handles from `emitter`
    /// right after [`IrEmitter::new`].
    ///
    /// Sets each sentinel's logical `pool_len` in `emitter.rodata_pool_globals` to `u32::MAX` so
    /// [`IrEmitter::emit_expr`] never constant-folds `idx_k < pool_len` to `false` (dropping the
    /// sentinel load for `k >= 1` on `s_load_dwordx2/x4/x8/x16` or non-zero `imm_offset`) before
    /// [`DynamicRodataContext::rewrite_module`] replaces every dword store with the real `const`
    /// LUT lookup.
    pub(super) fn bind_emitter(self, emitter: &mut IrEmitter) -> DynamicRodataContext {
        let mut sentinel_loads = BTreeMap::new();
        for load in self.loads {
            if let Some(entry) = emitter.rodata_pool_globals.get_mut(load.sentinel_pool_id) {
                entry.1 = u32::MAX;
                sentinel_loads.insert(entry.0, load);
            }
        }
        DynamicRodataContext {
            sentinel_loads,
            sgpr_locals: emitter.sgpr_locals.clone(),
            m0_local: emitter.m0_local,
            u32_ty: emitter.types.u32_ty,
        }
    }
}

/// One deduplicated module-scope `const pg6_rodata_lut_<N>: array<u32, LEN>` table.
#[derive(Debug, Clone, Copy)]
struct ConstLutHandle {
    constant: Handle<Constant>,
    word_count: u32,
}

fn find_expr_sentinel(
    expr: &Expression,
    expr_sentinel: &[Option<Handle<GlobalVariable>>],
    sentinel_loads: &BTreeMap<Handle<GlobalVariable>, DynamicRodataSmemLoad>,
) -> Option<Handle<GlobalVariable>> {
    match *expr {
        Expression::GlobalVariable(g) if sentinel_loads.contains_key(&g) => Some(g),
        Expression::Access { base, index } => expr_sentinel
            .get(base.index())
            .copied()
            .flatten()
            .or_else(|| expr_sentinel.get(index.index()).copied().flatten()),
        Expression::AccessIndex { base, .. }
        | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. } => {
            expr_sentinel.get(base.index()).copied().flatten()
        }
        Expression::Binary { left, right, .. } => expr_sentinel
            .get(left.index())
            .copied()
            .flatten()
            .or_else(|| expr_sentinel.get(right.index()).copied().flatten()),
        Expression::Select {
            condition,
            accept,
            reject,
        } => expr_sentinel
            .get(condition.index())
            .copied()
            .flatten()
            .or_else(|| expr_sentinel.get(accept.index()).copied().flatten())
            .or_else(|| expr_sentinel.get(reject.index()).copied().flatten()),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => expr_sentinel
            .get(arg.index())
            .copied()
            .flatten()
            .or_else(|| arg1.and_then(|h| expr_sentinel.get(h.index()).copied().flatten()))
            .or_else(|| arg2.and_then(|h| expr_sentinel.get(h.index()).copied().flatten()))
            .or_else(|| arg3.and_then(|h| expr_sentinel.get(h.index()).copied().flatten())),
        Expression::Compose { ref components, .. } => components
            .iter()
            .find_map(|h| expr_sentinel.get(h.index()).copied().flatten()),
        _ => None,
    }
}

struct LutRewriter<'a> {
    func: &'a mut Function,
    sentinel_loads: &'a BTreeMap<Handle<GlobalVariable>, DynamicRodataSmemLoad>,
    const_luts: &'a BTreeMap<RodataPoolSpec, ConstLutHandle>,
    sgpr_locals: &'a BTreeMap<u8, Handle<LocalVariable>>,
    m0_local: Option<Handle<LocalVariable>>,
    expr_sentinel: &'a [Option<Handle<GlobalVariable>>],
}

#[derive(Clone, Copy)]
struct ActiveLutGroup {
    sentinel: Handle<GlobalVariable>,
    base_word: Handle<Expression>,
    base_ok: Handle<Expression>,
    next_k: u8,
}

impl LutRewriter<'_> {
    #[inline]
    fn raw_expr(&mut self, expr: Expression) -> Handle<Expression> {
        self.func.expressions.append(expr, Span::UNDEFINED)
    }

    #[inline]
    fn emit_expr(&mut self, out: &mut Block, expr: Expression) -> Handle<Expression> {
        let h = self.func.expressions.append(expr, Span::UNDEFINED);
        out.push(
            Statement::Emit(Range::new_from_bounds(h, h)),
            Span::UNDEFINED,
        );
        h
    }

    #[inline]
    fn lit_u32(&mut self, v: u32) -> Handle<Expression> {
        self.raw_expr(Expression::Literal(naga::Literal::U32(v)))
    }

    #[inline]
    fn emit_bin(
        &mut self,
        out: &mut Block,
        op: BinaryOperator,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emit_expr(out, Expression::Binary { op, left, right })
    }

    fn load_sgpr(&mut self, out: &mut Block, reg: u8) -> Handle<Expression> {
        if let Some(&local) = self.sgpr_locals.get(&reg) {
            let ptr = self.raw_expr(Expression::LocalVariable(local));
            self.emit_expr(out, Expression::Load { pointer: ptr })
        } else {
            self.lit_u32(0)
        }
    }

    fn load_m0(&mut self, out: &mut Block) -> Handle<Expression> {
        if let Some(local) = self.m0_local {
            let ptr = self.raw_expr(Expression::LocalVariable(local));
            self.emit_expr(out, Expression::Load { pointer: ptr })
        } else {
            self.lit_u32(0)
        }
    }

    /// Emit the alias-safe base word index and validity predicate once per `s_load_dword*`
    /// instruction (before any destination SGPR `sdata + k` is overwritten).
    fn emit_base_word_and_ok(
        &mut self,
        out: &mut Block,
        load: &DynamicRodataSmemLoad,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let zero = self.lit_u32(0);
        let s_lo = self.load_sgpr(out, load.sbase_lo_sgpr);
        let s_hi = self.load_sgpr(out, load.sbase_hi_sgpr);

        let hi_val = if load.is_buffer_load {
            let mask = self.lit_u32(0x0000_FFFF);
            self.emit_bin(out, BinaryOperator::And, s_hi, mask)
        } else {
            s_hi
        };
        let mut base_ok = self.emit_bin(out, BinaryOperator::Equal, hi_val, zero);

        // Optional dynamic `soffset` (unsigned 32-bit byte offset in RDNA2 SMEM).
        let addr_after_soff = if load.soffset <= MAX_SGPR || load.soffset == 124 {
            let s_off = if load.soffset == 124 {
                self.load_m0(out)
            } else {
                self.load_sgpr(out, load.soffset)
            };
            let sum = self.emit_bin(out, BinaryOperator::Add, s_lo, s_off);
            let no_ovf = self.emit_bin(out, BinaryOperator::GreaterEqual, sum, s_lo);
            base_ok = self.emit_bin(out, BinaryOperator::LogicalAnd, base_ok, no_ovf);
            sum
        } else {
            s_lo
        };

        // Optional signed 21-bit immediate `offset`.
        let eff_lo = if load.imm_offset > 0 {
            let imm = self.lit_u32(load.imm_offset as u32);
            let sum = self.emit_bin(out, BinaryOperator::Add, addr_after_soff, imm);
            let no_ovf = self.emit_bin(out, BinaryOperator::GreaterEqual, sum, addr_after_soff);
            base_ok = self.emit_bin(out, BinaryOperator::LogicalAnd, base_ok, no_ovf);
            sum
        } else if load.imm_offset < 0 {
            let abs_imm = self.lit_u32(load.imm_offset.unsigned_abs());
            let no_udf =
                self.emit_bin(out, BinaryOperator::GreaterEqual, addr_after_soff, abs_imm);
            let diff = self.emit_bin(out, BinaryOperator::Subtract, addr_after_soff, abs_imm);
            base_ok = self.emit_bin(out, BinaryOperator::LogicalAnd, base_ok, no_udf);
            diff
        } else {
            addr_after_soff
        };

        // Relative byte offset from `load.spec.byte_offset` -> dword index.
        let pool_base = self.lit_u32(load.spec.byte_offset);
        let ge_base = self.emit_bin(out, BinaryOperator::GreaterEqual, eff_lo, pool_base);
        base_ok = self.emit_bin(out, BinaryOperator::LogicalAnd, base_ok, ge_base);
        let rel_byte = self.emit_bin(out, BinaryOperator::Subtract, eff_lo, pool_base);
        let two = self.lit_u32(2);
        let base_word = self.emit_bin(out, BinaryOperator::ShiftRight, rel_byte, two);

        (base_word, base_ok)
    }

    fn emit_lut_word(
        &mut self,
        out: &mut Block,
        lut: ConstLutHandle,
        base_word: Handle<Expression>,
        base_ok: Handle<Expression>,
        k: u8,
    ) -> Handle<Expression> {
        let idx_k = if k == 0 {
            base_word
        } else {
            let k_lit = self.lit_u32(u32::from(k));
            self.emit_bin(out, BinaryOperator::Add, base_word, k_lit)
        };
        let len_lit = self.lit_u32(lut.word_count);
        let lt_len = self.emit_bin(out, BinaryOperator::Less, idx_k, len_lit);
        let in_bounds = self.emit_bin(out, BinaryOperator::LogicalAnd, base_ok, lt_len);

        let max_lit = self.lit_u32(lut.word_count.saturating_sub(1));
        let safe_idx = self.emit_expr(
            out,
            Expression::Math {
                fun: MathFunction::Min,
                arg: idx_k,
                arg1: Some(max_lit),
                arg2: None,
                arg3: None,
            },
        );
        let const_ref = self.raw_expr(Expression::Constant(lut.constant));
        let loaded = self.emit_expr(
            out,
            Expression::Access {
                base: const_ref,
                index: safe_idx,
            },
        );
        let zero = self.lit_u32(0);
        self.emit_expr(
            out,
            Expression::Select {
                condition: in_bounds,
                accept: loaded,
                reject: zero,
            },
        )
    }

    fn rewrite_block(&mut self, block: Block) -> Block {
        let mut out = Block::new();
        let mut active_group: Option<ActiveLutGroup> = None;

        for (stmt, span) in block.span_into_iter() {
            match stmt {
                Statement::Emit(range) => {
                    // Preserve only untainted expression sub-ranges so dead sentinel loads are
                    // completely detached from `Statement::Emit` before sentinel pruning.
                    let mut run_start: Option<Handle<Expression>> = None;
                    let mut run_end: Option<Handle<Expression>> = None;
                    for h in range {
                        let is_tainted = self
                            .expr_sentinel
                            .get(h.index())
                            .is_some_and(Option::is_some);
                        if is_tainted {
                            if let (Some(s), Some(e)) = (run_start.take(), run_end.take()) {
                                out.push(
                                    Statement::Emit(Range::new_from_bounds(s, e)),
                                    span,
                                );
                            }
                        } else {
                            if run_start.is_none() {
                                run_start = Some(h);
                            }
                            run_end = Some(h);
                        }
                    }
                    if let (Some(s), Some(e)) = (run_start, run_end) {
                        out.push(
                            Statement::Emit(Range::new_from_bounds(s, e)),
                            span,
                        );
                    }
                }
                Statement::Store { pointer, value } => {
                    if let Some(sentinel_g) =
                        self.expr_sentinel.get(value.index()).copied().flatten()
                        && let Some(&load) = self.sentinel_loads.get(&sentinel_g)
                        && let Some(&lut) = self.const_luts.get(&load.spec)
                    {
                        let (base_word, base_ok, k) = match active_group {
                            Some(group)
                                if group.sentinel == sentinel_g
                                    && group.next_k < load.dword_count =>
                            {
                                (group.base_word, group.base_ok, group.next_k)
                            }
                            _ => {
                                let (bw, ok) = self.emit_base_word_and_ok(&mut out, &load);
                                (bw, ok, 0)
                            }
                        };
                        let val = self.emit_lut_word(&mut out, lut, base_word, base_ok, k);
                        out.push(Statement::Store { pointer, value: val }, span);
                        let next_k = k.saturating_add(1);
                        active_group = if next_k < load.dword_count {
                            Some(ActiveLutGroup {
                                sentinel: sentinel_g,
                                base_word,
                                base_ok,
                                next_k,
                            })
                        } else {
                            None
                        };
                    } else {
                        active_group = None;
                        out.push(Statement::Store { pointer, value }, span);
                    }
                }
                Statement::Block(inner) => {
                    active_group = None;
                    let rewritten = self.rewrite_block(inner);
                    out.push(Statement::Block(rewritten), span);
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    active_group = None;
                    let accept = self.rewrite_block(accept);
                    let reject = self.rewrite_block(reject);
                    out.push(
                        Statement::If {
                            condition,
                            accept,
                            reject,
                        },
                        span,
                    );
                }
                Statement::Switch { selector, cases } => {
                    active_group = None;
                    let cases = cases
                        .into_iter()
                        .map(|mut c| {
                            c.body = self.rewrite_block(c.body);
                            c
                        })
                        .collect();
                    out.push(Statement::Switch { selector, cases }, span);
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    active_group = None;
                    let body = self.rewrite_block(body);
                    let continuing = self.rewrite_block(continuing);
                    out.push(
                        Statement::Loop {
                            body,
                            continuing,
                            break_if,
                        },
                        span,
                    );
                }
                other => {
                    active_group = None;
                    out.push(other, span);
                }
            }
        }

        out
    }
}

impl DynamicRodataContext {
    /// Materialize deduplicated module-scope `const pg6_rodata_lut_<N>: array<u32, LEN>` tables,
    /// rewrite every sentinel SMEM load into bounds-checked `const` array lookups, and prune the
    /// temporary sentinel `var<private>` globals cleanly.
    pub(super) fn rewrite_module(self, shader_bytes: &[u8], module: &mut Module) {
        if self.sentinel_loads.is_empty() || module.entry_points.is_empty() {
            return;
        }

        // 1. Intern deduplicated module-scope WGSL `const` arrays by `RodataPoolSpec`.
        let mut const_luts: BTreeMap<RodataPoolSpec, ConstLutHandle> = BTreeMap::new();
        for load in self.sentinel_loads.values() {
            if const_luts.contains_key(&load.spec) {
                continue;
            }
            let Some(dwords) = extract_rodata_pool_dwords(shader_bytes, load.spec) else {
                continue;
            };
            let word_count = (dwords.len() as u32).max(1);
            let arr_ty = module.types.insert(
                Type {
                    name: None,
                    inner: TypeInner::Array {
                        base: self.u32_ty,
                        size: ArraySize::Constant(
                            NonZeroU32::new(word_count).unwrap_or(NonZeroU32::MIN),
                        ),
                        stride: 4,
                    },
                },
                Span::UNDEFINED,
            );
            let mut components = Vec::with_capacity(dwords.len().max(1));
            for word in dwords {
                let lit = module
                    .global_expressions
                    .append(Expression::Literal(naga::Literal::U32(word)), Span::UNDEFINED);
                components.push(lit);
            }
            if components.is_empty() {
                components.push(
                    module
                        .global_expressions
                        .append(Expression::Literal(naga::Literal::U32(0)), Span::UNDEFINED),
                );
            }
            let init_expr = module.global_expressions.append(
                Expression::Compose {
                    ty: arr_ty,
                    components,
                },
                Span::UNDEFINED,
            );
            let lut_idx = const_luts.len();
            let constant = module.constants.append(
                Constant {
                    name: Some(format!("pg6_rodata_lut_{lut_idx}")),
                    ty: arr_ty,
                    init: init_expr,
                },
                Span::UNDEFINED,
            );
            const_luts.insert(
                load.spec,
                ConstLutHandle {
                    constant,
                    word_count,
                },
            );
        }

        if const_luts.is_empty() {
            return;
        }

        // 2. Rewrite sentinel loads in the entry-point function body and neutralize dead sentinel
        //    expressions in the arena.
        {
            let func = &mut module.entry_points[0].function;
            let orig_expr_len = func.expressions.len();
            let mut expr_sentinel: Vec<Option<Handle<GlobalVariable>>> = vec![None; orig_expr_len];
            for (h, expr) in func.expressions.iter() {
                expr_sentinel[h.index()] =
                    find_expr_sentinel(expr, &expr_sentinel, &self.sentinel_loads);
            }

            let old_body = std::mem::take(&mut func.body);
            let new_body = {
                let mut rewriter = LutRewriter {
                    func,
                    sentinel_loads: &self.sentinel_loads,
                    const_luts: &const_luts,
                    sgpr_locals: &self.sgpr_locals,
                    m0_local: self.m0_local,
                    expr_sentinel: &expr_sentinel,
                };
                rewriter.rewrite_block(old_body)
            };
            func.body = new_body;

            // Neutralize every dead expression that depended on a sentinel global so Naga's
            // expression-arena validator never sees an invalid Access/Load or dangling global.
            for (h, expr) in func.expressions.iter_mut() {
                if expr_sentinel.get(h.index()).is_some_and(Option::is_some) {
                    *expr = Expression::Literal(naga::Literal::U32(0));
                }
            }
            func.named_expressions
                .retain(|h, _| !expr_sentinel.get(h.index()).is_some_and(Option::is_some));
        }

        // 3. Prune the temporary sentinel `var<private>` globals and remap remaining handles.
        let mut new_globals: Arena<GlobalVariable> = Arena::new();
        let mut remap: Vec<Option<Handle<GlobalVariable>>> =
            vec![None; module.global_variables.len()];
        for (old_h, var) in module.global_variables.iter() {
            if self.sentinel_loads.contains_key(&old_h) {
                continue;
            }
            let new_h = new_globals.append(var.clone(), Span::UNDEFINED);
            remap[old_h.index()] = Some(new_h);
        }
        module.global_variables = new_globals;

        let remap_exprs = |exprs: &mut Arena<Expression>| {
            for (_, expr) in exprs.iter_mut() {
                if let Expression::GlobalVariable(ref mut h) = *expr {
                    if let Some(&Some(mapped)) = remap.get(h.index()) {
                        *h = mapped;
                    } else {
                        *expr = Expression::Literal(naga::Literal::U32(0));
                    }
                }
            }
        };
        for ep in &mut module.entry_points {
            remap_exprs(&mut ep.function.expressions);
        }
        for (_, func) in module.functions.iter_mut() {
            remap_exprs(&mut func.expressions);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_extracts_aligned_and_tail_padded_rodata_safely() {
        let mut bytes = vec![0u8; 16];
        bytes.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        bytes.extend_from_slice(&0x5566_7788u32.to_le_bytes());
        bytes.extend_from_slice(&[0xAA, 0xBB]); // 2-byte partial tail

        assert_eq!(
            read_rodata_dwords(&bytes, 16, 3, None),
            Some(vec![0x1122_3344, 0x5566_7788, 0x0000_BBAA])
        );
        assert_eq!(read_rodata_dwords(&bytes, -4, 1, None), None);
        assert_eq!(read_rodata_dwords(&bytes, 26, 1, None), None);

        let spec = resolve_pc_relative_pool(&bytes, 16, Some(512), false)
            .expect("in-bounds pool must resolve");
        assert_eq!(
            spec,
            RodataPoolSpec {
                byte_offset: 16,
                byte_len: 10,
            }
        );
        assert_eq!(
            extract_rodata_pool_dwords(&bytes, spec),
            Some(vec![0x1122_3344, 0x5566_7788, 0x0000_BBAA])
        );
    }

    #[test]
    fn respects_num_records_and_max_pool_cap() {
        let bytes = vec![0xCDu8; MAX_RODATA_POOL_BYTES + 256];
        let spec_small = resolve_pc_relative_pool(&bytes, 64, Some(16), false).unwrap();
        assert_eq!(spec_small.byte_len, 16);
        let dwords = extract_rodata_pool_dwords(&bytes, spec_small).unwrap();
        assert_eq!(dwords, vec![0xCDCD_CDCD; 4]);

        let spec_capped = resolve_pc_relative_pool(&bytes, 0, Some(u32::MAX), false).unwrap();
        assert_eq!(spec_capped.byte_len as usize, MAX_RODATA_POOL_BYTES);
    }
}
