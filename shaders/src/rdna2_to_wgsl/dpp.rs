//! AMD RDNA2 (GFX10.3) `VOP_DPP` (`src0 == 0xFA`) and `VOP_DPP8` / `VOP_DPP8FI`
//! (`src0 == 0xE9 | 0xEA`) cross-lane data-parallel primitive decoding and WGSL/Naga IR
//! lowering for `VOP1`, `VOP2`, and `VOPC`.
//!
//! - Under `WaveEmulMode::Subgroups` (compute and fragment stages), lane remapping lowers to
//!   hardware `subgroupShuffle` (via [`IrEmitter::emit_wave_shuffle`]) with bounds clamping via
//!   [`IrEmitter::mask_subgroup_shuffle_lane`], honoring `bound_ctrl`, `row_mask`, `bank_mask`,
//!   and float `abs`/`neg` input modifiers.
//! - Under `WaveEmulMode::WorkgroupLds` in compute/mesh stages at workgroup-uniform control flow,
//!   lane remapping lowers losslessly through `var<workgroup> pg6_wave_lds: array<u32, 256>` with
//!   paired `workgroupBarrier()` synchronization (`store -> barrier -> load -> barrier`), honoring
//!   exact `in_bounds`, `bound_ctrl`, `fetch_inactive`, `row_mask`, `bank_mask`, and Wave32/Wave64
//!   lane widths without requiring WebGPU `subgroups`.
//! - In vertex/fragment stages without `subgroups` (where `var<workgroup>` is illegal in WGSL),
//!   inside non-uniform control flow (where `workgroupBarrier()` would violate WGSL uniformity),
//!   or when an extended 32 KiB `lds` allocation leaves no room for `pg6_wave_lds`, reads fall
//!   back cleanly to the lane's own `vsrc0` so output remains deterministic and Naga/Tint-valid.

use std::num::NonZeroU32;

use naga::{
    AddressSpace, ArraySize, BinaryOperator, Expression, GlobalVariable, Handle, MemoryDecorations,
    Span, Statement, TypeInner,
};

use crate::convert::ShaderStage;
use crate::rdna2::vop2_is_madk;
use crate::wave_emul::WaveEmulMode;

use super::ir_state::{IrEmitter, insert_type};
use super::isa_helpers::vopc_sdwab_sdst;
use super::types::LDS_WORKGROUP_DWORDS;

/// Reserved operand sentinel routed through [`IrEmitter::active_dpp_src0_u32`] during DPP lowering.
pub(super) const DPP_SRC0_SENTINEL: u16 = 0xFF02;

/// True when a 9-bit `src0` operand selects an RDNA2 DPP extension dword (`DPP16`, `DPP8`, `DPP8FI`).
#[inline]
pub(super) const fn is_dpp_src0(src0: u16) -> bool {
    matches!(src0, 0xFA | 0xE9 | 0xEA)
}

/// Decode the true 9-bit `src0` VGPR operand (`256 + w1[7:0]`) from a DPP extension word `w1`.
#[inline]
pub(super) const fn dpp_src0_operand(w1: u32) -> u16 {
    256 + (w1 & 0xFF) as u16
}

/// Decoded RDNA2 DPP16 (`src0 == 0xFA`) extension dword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Dpp16Info {
    pub(super) vsrc0: u8,
    pub(super) dpp_ctrl: u16,
    pub(super) fetch_inactive: bool,
    pub(super) bound_ctrl: bool,
    pub(super) src0_neg: bool,
    pub(super) src0_abs: bool,
    pub(super) src1_neg: bool,
    pub(super) src1_abs: bool,
    pub(super) bank_mask: u8,
    pub(super) row_mask: u8,
}

/// Decode all GFX10.3 `VOP_DPP` (`src0 == 0xFA`) fields from extension dword `w1`.
#[inline]
pub(super) const fn decode_dpp16(w1: u32) -> Dpp16Info {
    Dpp16Info {
        vsrc0: (w1 & 0xFF) as u8,
        dpp_ctrl: ((w1 >> 8) & 0x1FF) as u16,
        fetch_inactive: ((w1 >> 18) & 1) != 0,
        bound_ctrl: ((w1 >> 19) & 1) != 0,
        src0_neg: ((w1 >> 20) & 1) != 0,
        src0_abs: ((w1 >> 21) & 1) != 0,
        src1_neg: ((w1 >> 22) & 1) != 0,
        src1_abs: ((w1 >> 23) & 1) != 0,
        bank_mask: ((w1 >> 24) & 0xF) as u8,
        row_mask: ((w1 >> 28) & 0xF) as u8,
    }
}

/// Decoded RDNA2 DPP8 / DPP8FI (`src0 == 0xE9 | 0xEA`) extension dword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Dpp8Info {
    pub(super) vsrc0: u8,
    /// Per-lane selectors within each 8-lane group (`sel[lane & 7]` in `0..=7`).
    pub(super) sel: [u8; 8],
    pub(super) fetch_inactive: bool,
}

/// Decode GFX10.3 `VOP_DPP8` / `VOP_DPP8FI` fields from extension dword `w1`.
#[inline]
pub(super) const fn decode_dpp8(src0: u16, w1: u32) -> Dpp8Info {
    Dpp8Info {
        vsrc0: (w1 & 0xFF) as u8,
        sel: [
            ((w1 >> 8) & 7) as u8,
            ((w1 >> 11) & 7) as u8,
            ((w1 >> 14) & 7) as u8,
            ((w1 >> 17) & 7) as u8,
            ((w1 >> 20) & 7) as u8,
            ((w1 >> 23) & 7) as u8,
            ((w1 >> 26) & 7) as u8,
            ((w1 >> 29) & 7) as u8,
        ],
        fetch_inactive: src0 == 0xEA,
    }
}

/// Decode a DPP16 `dpp_ctrl` code as a strictly intra-quad 4-lane permutation `[l0, l1, l2, l3]`
/// whenever every lane stays inside its 2x2 fragment pixel quad:
/// - `QUAD_PERM` (`0x000..=0x0FF`): direct 4x2-bit quad lane selectors.
/// - `ROW_XMASK(0..=3)` (`0x160..=0x163`): intra-quad XOR (`lane ^ k` with `k in 0..=3`).
#[inline]
pub(super) const fn decode_dpp16_fragment_quad(ctrl: u16) -> Option<[u8; 4]> {
    match ctrl {
        0x000..=0x0FF => Some([
            (ctrl & 3) as u8,
            ((ctrl >> 2) & 3) as u8,
            ((ctrl >> 4) & 3) as u8,
            ((ctrl >> 6) & 3) as u8,
        ]),
        0x160..=0x163 => {
            let k = (ctrl - 0x160) as u8;
            Some([k, 1 ^ k, 2 ^ k, 3 ^ k])
        }
        _ => None,
    }
}

/// Decode a DPP8/DPP8FI selector table as a strictly intra-quad 4-lane permutation when both
/// 4-lane quads of the 8-lane group apply the same intra-quad remapping (`sel[i] < 4` and
/// `sel[i + 4] == sel[i] + 4` for `i in 0..4`).
#[inline]
pub(super) const fn decode_dpp8_fragment_quad(sel: [u8; 8]) -> Option<[u8; 4]> {
    if sel[0] < 4
        && sel[1] < 4
        && sel[2] < 4
        && sel[3] < 4
        && sel[4] == sel[0] + 4
        && sel[5] == sel[1] + 4
        && sel[6] == sel[2] + 4
        && sel[7] == sel[3] + 4
    {
        Some([sel[0], sel[1], sel[2], sel[3]])
    } else {
        None
    }
}

/// Active cross-lane shuffle backend for a DPP16/DPP8 operation.
#[derive(Clone, Copy)]
enum DppShuffleBackend {
    /// Hardware WebGPU `subgroups` (`@builtin(subgroup_invocation_id)` + `subgroupShuffle`).
    Subgroups { lane: Handle<Expression> },
    /// Baseline WebGPU compute `var<workgroup> pg6_wave_lds` + `workgroupBarrier()`.
    WorkgroupLds {
        wave_lds: Handle<GlobalVariable>,
        slot: Handle<Expression>,
        wave_base: Handle<Expression>,
        lane: Handle<Expression>,
        wave_size: u32,
        wg_threads: u32,
    },
}

impl DppShuffleBackend {
    #[inline]
    fn lane(self) -> Handle<Expression> {
        match self {
            Self::Subgroups { lane } | Self::WorkgroupLds { lane, .. } => lane,
        }
    }
}

/// Result of lowering a DPP source lane lookup: the fetched `u32` value, an optional
/// boolean indicating whether this lane's source was valid (only `Some` when out-of-bounds
/// or inactive source lanes exist and `bound_ctrl == false`, meaning those lanes must preserve
/// destination), and the wave lane index expression when cross-lane emulation is active.
struct DppSrcValue {
    val_u32: Handle<Expression>,
    in_bounds: Option<Handle<Expression>>,
    lane: Option<Handle<Expression>>,
}

impl IrEmitter {
    /// Return `self.wave_lds_global`, lazily declaring `var<workgroup> pg6_wave_lds: array<u32, 256>`
    /// for compute/mesh shaders unless an extended (>16 KiB) `lds` array is already active.
    pub(super) fn ensure_dpp_wave_lds(&mut self) -> Option<Handle<GlobalVariable>> {
        if let Some(g) = self.wave_lds_global {
            return Some(g);
        }
        if self.stage != ShaderStage::Compute {
            return None;
        }
        // Keep total workgroup storage <= 32 KiB desktop limit: if an extended 32 KiB `lds`
        // buffer is already allocated, do not append an extra 1 KiB `pg6_wave_lds`.
        if self.lds_global.is_some() && self.lds_dwords > LDS_WORKGROUP_DWORDS {
            return None;
        }
        let wave_arr_ty = insert_type(
            &mut self.module,
            None,
            TypeInner::Array {
                base: self.types.u32_ty,
                size: ArraySize::Constant(NonZeroU32::new(256).unwrap_or(NonZeroU32::MIN)),
                stride: 4,
            },
        );
        let global = self.module.global_variables.append(
            GlobalVariable {
                name: Some("pg6_wave_lds".to_string()),
                space: AddressSpace::WorkGroup,
                binding: None,
                ty: wave_arr_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        self.wave_lds_global = Some(global);
        Some(global)
    }

    /// Select the cross-lane shuffle backend for a DPP16/DPP8 operation.
    ///
    /// - `WaveEmulMode::Subgroups` (Compute/Fragment): hardware `subgroupShuffle`.
    /// - `WaveEmulMode::WorkgroupLds` (Compute/Mesh at workgroup-uniform CF): `pg6_wave_lds`
    ///   with `workgroupBarrier()`.
    /// - Vertex/Fragment without subgroups, non-uniform CF (where `workgroupBarrier()` is
    ///   illegal under WGSL §16.4 uniformity), or extended 32 KiB `lds`: `None` (self-lane).
    fn begin_dpp_backend(&mut self) -> Option<DppShuffleBackend> {
        if self.subgroups_active() {
            let lane = self.emit_subgroup_invocation_id();
            return Some(DppShuffleBackend::Subgroups { lane });
        }
        if self.stage != ShaderStage::Compute
            || self.wave_emul_mode != WaveEmulMode::WorkgroupLds
            || self.in_nonuniform_cf()
        {
            return None;
        }
        let wave_lds = self.ensure_dpp_wave_lds()?;
        let wave_size = if self.is_wave32 { 32u32 } else { 64u32 };
        let wg_threads = self.workgroup_size[0]
            .max(1)
            .saturating_mul(self.workgroup_size[1].max(1))
            .saturating_mul(self.workgroup_size[2].max(1));
        let lane_mask = wave_size - 1;
        let wave_base_mask = !lane_mask;
        let local_idx = self.emit_compute_local_index();
        let mask255 = self.lit_u32(255);
        let lane_mask_lit = self.lit_u32(lane_mask);
        let wave_base_mask_lit = self.lit_u32(wave_base_mask);
        let slot = self.emit_bin(BinaryOperator::And, local_idx, mask255);
        let wave_base = self.emit_bin(BinaryOperator::And, slot, wave_base_mask_lit);
        let lane = self.emit_bin(BinaryOperator::And, slot, lane_mask_lit);
        Some(DppShuffleBackend::WorkgroupLds {
            wave_lds,
            slot,
            wave_base,
            lane,
            wave_size,
            wg_threads,
        })
    }

    /// Emit wave-width expression (`@builtin(subgroup_size)` in `Subgroups` mode, or constant
    /// `32u`/`64u` in `WorkgroupLds` mode).
    fn emit_dpp_wave_size(&mut self, backend: DppShuffleBackend) -> Handle<Expression> {
        match backend {
            DppShuffleBackend::Subgroups { .. } => self.emit_subgroup_size(),
            DppShuffleBackend::WorkgroupLds { wave_size, .. } => self.lit_u32(wave_size),
        }
    }

    /// Exchange one `u32` per lane through `pg6_wave_lds` using two workgroup barriers
    /// (`store -> barrier -> load -> barrier`) so back-to-back DPP/wave ops are race-free.
    fn emit_dpp_wave_lds_exchange(
        &mut self,
        wave_lds: Handle<GlobalVariable>,
        slot: Handle<Expression>,
        wave_base: Handle<Expression>,
        src_lane: Handle<Expression>,
        wave_size: u32,
        value: Handle<Expression>,
    ) -> Handle<Expression> {
        let wave_ptr = self.raw_expr(Expression::GlobalVariable(wave_lds));
        let my_ptr = self.emit_expr(Expression::Access {
            base: wave_ptr,
            index: slot,
        });
        self.push_stmt(Statement::Store {
            pointer: my_ptr,
            value,
        });
        self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
        let lane_mask = self.lit_u32(wave_size - 1);
        let clamped_lane = self.emit_bin(BinaryOperator::And, src_lane, lane_mask);
        // `wave_base = slot & !(wave_size - 1)` with `slot in 0..=255` and
        // `clamped_lane in 0..wave_size`, so `wave_base | clamped_lane` is always in `0..=255`.
        let target_slot = self.emit_bin(BinaryOperator::InclusiveOr, wave_base, clamped_lane);
        let src_ptr = self.emit_expr(Expression::Access {
            base: wave_ptr,
            index: target_slot,
        });
        let loaded = self.emit_expr(Expression::Load { pointer: src_ptr });
        self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
        loaded
    }

    /// Cross-lane `v_readlane_b32` exchange via `pg6_wave_lds` when in Compute `WorkgroupLds`
    /// mode at workgroup-uniform control flow. Returns `None` outside uniform Compute LDS mode.
    pub(super) fn emit_wave_lds_readlane(
        &mut self,
        src_val: Handle<Expression>,
        src_lane: Handle<Expression>,
    ) -> Option<Handle<Expression>> {
        let Some(DppShuffleBackend::WorkgroupLds {
            wave_lds,
            slot,
            wave_base,
            wave_size,
            ..
        }) = self.begin_dpp_backend()
        else {
            return None;
        };
        Some(self.emit_dpp_wave_lds_exchange(
            wave_lds, slot, wave_base, src_lane, wave_size, src_val,
        ))
    }

    /// Cross-lane `v_readfirstlane_b32` broadcast via `pg6_wave_lds` when in Compute
    /// `WorkgroupLds` mode at workgroup-uniform control flow (`wg_threads <= 256`).
    /// Broadcasts lane 0 (when `exec` is full) or `ctz(exec)` (when `exec` may be narrowed)
    /// to every lane of its Wave32/Wave64, matching RDNA2 hardware semantics when prior
    /// `s_mov_b64 exec, 1` masked VGPR writes to lane 0 only.
    pub(super) fn emit_wave_lds_readfirstlane(
        &mut self,
        src_val: Handle<Expression>,
    ) -> Option<Handle<Expression>> {
        let Some(DppShuffleBackend::WorkgroupLds {
            wave_lds,
            slot,
            wave_base,
            wave_size,
            wg_threads,
            ..
        }) = self.begin_dpp_backend()
        else {
            return None;
        };
        if wg_threads > 256 {
            return None;
        }
        let first_lane = if self.exec_local.is_none() || self.exec_known_one {
            self.lit_u32(0)
        } else {
            let (lo, hi) = self.read_exec_pair();
            let zero = self.lit_u32(0);
            let lo_nz = self.emit_bin(BinaryOperator::NotEqual, lo, zero);
            let lo_tz = self.emit_expr(Expression::Math {
                fun: naga::MathFunction::CountTrailingZeros,
                arg: lo,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            if self.is_wave32 {
                self.emit_select(lo_nz, lo_tz, zero)
            } else {
                let hi_nz = self.emit_bin(BinaryOperator::NotEqual, hi, zero);
                let hi_tz = self.emit_expr(Expression::Math {
                    fun: naga::MathFunction::CountTrailingZeros,
                    arg: hi,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c32 = self.lit_u32(32);
                let hi_lane = self.emit_bin(BinaryOperator::Add, c32, hi_tz);
                let hi_or_zero = self.emit_select(hi_nz, hi_lane, zero);
                self.emit_select(lo_nz, lo_tz, hi_or_zero)
            }
        };
        Some(self.emit_dpp_wave_lds_exchange(
            wave_lds, slot, wave_base, first_lane, wave_size, src_val,
        ))
    }

    /// Perform the cross-lane `u32` shuffle via either hardware `subgroupShuffle` or
    /// `pg6_wave_lds`, returning `(shuffled_u32, optional_extra_validity_cond)`.
    fn emit_dpp_shuffle_u32(
        &mut self,
        backend: DppShuffleBackend,
        src_lane: Handle<Expression>,
        raw_u: Handle<Expression>,
        fetch_inactive: bool,
    ) -> (Handle<Expression>, Option<Handle<Expression>>) {
        match backend {
            DppShuffleBackend::Subgroups { .. } => {
                let safe_lane = self.mask_subgroup_shuffle_lane(src_lane);
                let shuffled = self.emit_wave_shuffle(raw_u, safe_lane);
                (shuffled, None)
            }
            DppShuffleBackend::WorkgroupLds {
                wave_lds,
                slot,
                wave_base,
                wave_size,
                wg_threads,
                ..
            } => {
                let shuffled = self.emit_dpp_wave_lds_exchange(
                    wave_lds, slot, wave_base, src_lane, wave_size, raw_u,
                );
                let mut valid: Option<Handle<Expression>> = None;
                // Partial-wave workgroups (`wg_threads < wave_size`): lanes `>= wg_threads`
                // are non-existent/inactive, matching RDNA2 partial-wave `EXEC = 0` semantics.
                if wg_threads < wave_size {
                    let wg_lit = self.lit_u32(wg_threads);
                    let within_wg = self.emit_bin(BinaryOperator::Less, src_lane, wg_lit);
                    valid = Some(within_wg);
                }
                // When `fi == 0` and per-lane `exec_mask` may have inactive lanes, fetch the
                // source lane's `exec_mask` through `pg6_wave_lds` so inactive source lanes are
                // treated as OOB (`bound_ctrl=1` -> `0u`, `bound_ctrl=0` -> preserve dst).
                if !fetch_inactive && self.exec_local.is_some() && !self.exec_known_one {
                    let exec_u = self.load_exec();
                    let target_exec = self.emit_dpp_wave_lds_exchange(
                        wave_lds, slot, wave_base, src_lane, wave_size, exec_u,
                    );
                    let zero = self.lit_u32(0);
                    let target_active =
                        self.emit_bin(BinaryOperator::NotEqual, target_exec, zero);
                    valid = Some(match valid {
                        Some(prev) => {
                            self.emit_bin(BinaryOperator::LogicalAnd, prev, target_active)
                        }
                        None => target_active,
                    });
                }
                (shuffled, valid)
            }
        }
    }

    /// Emit a DPP16 (`0xFA`) cross-lane `u32` fetch for `dpp.vsrc0`.
    fn emit_dpp16_src_u32(&mut self, dpp: Dpp16Info) -> DppSrcValue {
        let raw_u = self.read_src_u32(256 + u16::from(dpp.vsrc0), None);
        let Some(backend) = self.begin_dpp_backend() else {
            if self.stage == ShaderStage::Fragment
                && let Some(lanes) = decode_dpp16_fragment_quad(dpp.dpp_ctrl)
                && let Some(permuted) = self.emit_fragment_quad_perm_u32(raw_u, lanes)
            {
                return DppSrcValue {
                    val_u32: permuted,
                    in_bounds: None,
                    lane: None,
                };
            }
            self.fallback_stats.dpp_self_lane_fallbacks += 1;
            return DppSrcValue {
                val_u32: raw_u,
                in_bounds: None,
                lane: None,
            };
        };

        let lane = backend.lane();
        let ctrl = dpp.dpp_ctrl;

        // Compute `(src_lane, optional_in_bounds_cond)`.
        let (src_lane, mut in_bounds): (Handle<Expression>, Option<Handle<Expression>>) = match ctrl
        {
            // QUAD_PERM: 4x2-bit selectors within each 4-lane quad.
            0x000..=0x0FF => {
                let p0 = (ctrl & 3) as u32;
                let p1 = ((ctrl >> 2) & 3) as u32;
                let p2 = ((ctrl >> 4) & 3) as u32;
                let p3 = ((ctrl >> 6) & 3) as u32;
                // Fast paths for XOR swaps (e.g. 0xB1 = ^1, 0x4E = ^2, 0x1B = ^3) & broadcasts.
                if p0 == 1 && p1 == 0 && p2 == 3 && p3 == 2 {
                    let c1 = self.lit_u32(1);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c1), None)
                } else if p0 == 2 && p1 == 3 && p2 == 0 && p3 == 1 {
                    let c2 = self.lit_u32(2);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c2), None)
                } else if p0 == 3 && p1 == 2 && p2 == 1 && p3 == 0 {
                    let c3 = self.lit_u32(3);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c3), None)
                } else if p0 == p1 && p1 == p2 && p2 == p3 {
                    let base_mask = self.lit_u32(!3u32);
                    let qbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                    if p0 == 0 {
                        (qbase, None)
                    } else {
                        let c = self.lit_u32(p0);
                        (self.emit_bin(BinaryOperator::InclusiveOr, qbase, c), None)
                    }
                } else {
                    let mask3 = self.lit_u32(3);
                    let q = self.emit_bin(BinaryOperator::And, lane, mask3);
                    let base_mask = self.lit_u32(!3u32);
                    let qbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                    let c0 = self.lit_u32(0);
                    let c1 = self.lit_u32(1);
                    let c2 = self.lit_u32(2);
                    let l0 = self.lit_u32(p0);
                    let l1 = self.lit_u32(p1);
                    let l2 = self.lit_u32(p2);
                    let l3 = self.lit_u32(p3);
                    let is0 = self.emit_bin(BinaryOperator::Equal, q, c0);
                    let is1 = self.emit_bin(BinaryOperator::Equal, q, c1);
                    let is2 = self.emit_bin(BinaryOperator::Equal, q, c2);
                    let s23 = self.emit_select(is2, l2, l3);
                    let s123 = self.emit_select(is1, l1, s23);
                    let sel = self.emit_select(is0, l0, s123);
                    (self.emit_bin(BinaryOperator::InclusiveOr, qbase, sel), None)
                }
            }
            // ROW_SHL(1..=15): lane reads `row_lane + shift` within its 16-lane row.
            0x101..=0x10F => {
                let shift = u32::from(ctrl - 0x100);
                let m15 = self.lit_u32(15);
                let row_lane = self.emit_bin(BinaryOperator::And, lane, m15);
                let limit = self.lit_u32(16 - shift);
                let ok = self.emit_bin(BinaryOperator::Less, row_lane, limit);
                let sh_lit = self.lit_u32(shift);
                let target = self.emit_bin(BinaryOperator::Add, lane, sh_lit);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // ROW_SHR(1..=15): lane reads `row_lane - shift` within its 16-lane row.
            0x111..=0x11F => {
                let shift = u32::from(ctrl - 0x110);
                let m15 = self.lit_u32(15);
                let row_lane = self.emit_bin(BinaryOperator::And, lane, m15);
                let sh_lit = self.lit_u32(shift);
                let ok = self.emit_bin(BinaryOperator::GreaterEqual, row_lane, sh_lit);
                let target = self.emit_bin(BinaryOperator::Subtract, lane, sh_lit);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // ROW_ROR(1..=15): lane reads `(row_lane - shift) & 15` within its 16-lane row.
            0x121..=0x12F => {
                let shift = u32::from(ctrl - 0x120);
                let base_mask = self.lit_u32(!15u32);
                let rbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                let add = self.lit_u32(16 - shift);
                let m15 = self.lit_u32(15);
                let sum = self.emit_bin(BinaryOperator::Add, lane, add);
                let rot = self.emit_bin(BinaryOperator::And, sum, m15);
                (self.emit_bin(BinaryOperator::InclusiveOr, rbase, rot), None)
            }
            // WAVE_SHL1: lane reads `lane + 1` (OOB on last lane).
            0x130 => {
                let wave_size = self.emit_dpp_wave_size(backend);
                let c1 = self.lit_u32(1);
                let last = self.emit_bin(BinaryOperator::Subtract, wave_size, c1);
                let ok = self.emit_bin(BinaryOperator::Less, lane, last);
                let target = self.emit_bin(BinaryOperator::Add, lane, c1);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // WAVE_ROL1: lane reads `(lane + 1) & (wave_size - 1)`.
            0x134 => {
                let wave_size = self.emit_dpp_wave_size(backend);
                let c1 = self.lit_u32(1);
                let mask = self.emit_bin(BinaryOperator::Subtract, wave_size, c1);
                let next = self.emit_bin(BinaryOperator::Add, lane, c1);
                (self.emit_bin(BinaryOperator::And, next, mask), None)
            }
            // WAVE_SHR1: lane reads `lane - 1` (OOB on lane 0).
            0x138 => {
                let c0 = self.lit_u32(0);
                let c1 = self.lit_u32(1);
                let ok = self.emit_bin(BinaryOperator::Greater, lane, c0);
                let target = self.emit_bin(BinaryOperator::Subtract, lane, c1);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // WAVE_ROR1: lane reads `(lane - 1) & (wave_size - 1)`.
            0x13C => {
                let wave_size = self.emit_dpp_wave_size(backend);
                let c1 = self.lit_u32(1);
                let mask = self.emit_bin(BinaryOperator::Subtract, wave_size, c1);
                let prev = self.emit_bin(BinaryOperator::Add, lane, mask);
                (self.emit_bin(BinaryOperator::And, prev, mask), None)
            }
            // ROW_MIRROR: reverse lanes within each 16-lane row (`lane ^ 15`).
            0x140 => {
                let c15 = self.lit_u32(15);
                (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c15), None)
            }
            // ROW_HALF_MIRROR: reverse lanes within each 8-lane half-row (`lane ^ 7`).
            0x141 => {
                let c7 = self.lit_u32(7);
                (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c7), None)
            }
            // ROW_BCAST15: row 1 reads lane 15, row 3 reads lane 47; rows 0 & 2 are OOB.
            0x142 => {
                let c16 = self.lit_u32(16);
                let bit4 = self.emit_bin(BinaryOperator::And, lane, c16);
                let c0 = self.lit_u32(0);
                let ok = self.emit_bin(BinaryOperator::NotEqual, bit4, c0);
                let base_mask = self.lit_u32(!15u32);
                let rbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                let c1 = self.lit_u32(1);
                let target = self.emit_bin(BinaryOperator::Subtract, rbase, c1);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // ROW_BCAST31: rows 2 & 3 (`lane >= 32`) read lane 31; rows 0 & 1 are OOB.
            0x143 => {
                let c32 = self.lit_u32(32);
                let ok = self.emit_bin(BinaryOperator::GreaterEqual, lane, c32);
                let c31 = self.lit_u32(31);
                let safe_target = self.emit_select(ok, c31, lane);
                (safe_target, Some(ok))
            }
            // ROW_SHARE(0..=15): broadcast lane `k` within each 16-lane row.
            0x150..=0x15F => {
                let k = u32::from(ctrl - 0x150);
                let base_mask = self.lit_u32(!15u32);
                let rbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                if k == 0 {
                    (rbase, None)
                } else {
                    let ck = self.lit_u32(k);
                    (self.emit_bin(BinaryOperator::InclusiveOr, rbase, ck), None)
                }
            }
            // ROW_XMASK(0..=15): XOR lane index with `k` within each 16-lane row.
            0x160..=0x16F => {
                let k = u32::from(ctrl - 0x160);
                if k == 0 {
                    (lane, None)
                } else {
                    let ck = self.lit_u32(k);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, ck), None)
                }
            }
            // Unknown/reserved DPP control: pass self-lane through safely.
            _ => (lane, None),
        };

        let (shuffled, extra_valid) =
            self.emit_dpp_shuffle_u32(backend, src_lane, raw_u, dpp.fetch_inactive);
        if let Some(ev) = extra_valid {
            in_bounds = Some(match in_bounds {
                Some(prev) => self.emit_bin(BinaryOperator::LogicalAnd, prev, ev),
                None => ev,
            });
        }

        if let Some(ok) = in_bounds {
            if dpp.bound_ctrl {
                // bound_ctrl=1: out-of-bounds lanes receive 0u as source operand (and still write dst).
                let zero = self.lit_u32(0);
                let val_u32 = self.emit_select(ok, shuffled, zero);
                DppSrcValue {
                    val_u32,
                    in_bounds: None,
                    lane: Some(lane),
                }
            } else {
                // bound_ctrl=0: out-of-bounds lanes do not modify destination.
                DppSrcValue {
                    val_u32: shuffled,
                    in_bounds: Some(ok),
                    lane: Some(lane),
                }
            }
        } else {
            DppSrcValue {
                val_u32: shuffled,
                in_bounds: None,
                lane: Some(lane),
            }
        }
    }

    /// Emit a DPP8 / DPP8FI (`0xE9 | 0xEA`) cross-lane `u32` fetch for `dpp.vsrc0`.
    fn emit_dpp8_src_u32(&mut self, dpp: Dpp8Info) -> DppSrcValue {
        let raw_u = self.read_src_u32(256 + u16::from(dpp.vsrc0), None);
        let Some(backend) = self.begin_dpp_backend() else {
            if self.stage == ShaderStage::Fragment
                && let Some(lanes) = decode_dpp8_fragment_quad(dpp.sel)
                && let Some(permuted) = self.emit_fragment_quad_perm_u32(raw_u, lanes)
            {
                return DppSrcValue {
                    val_u32: permuted,
                    in_bounds: None,
                    lane: None,
                };
            }
            self.fallback_stats.dpp_self_lane_fallbacks += 1;
            return DppSrcValue {
                val_u32: raw_u,
                in_bounds: None,
                lane: None,
            };
        };
        let lane = backend.lane();
        let mask7 = self.lit_u32(7);
        let g = self.emit_bin(BinaryOperator::And, lane, mask7);
        let base_mask = self.lit_u32(!7u32);
        let gbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
        let mut sel = self.lit_u32(u32::from(dpp.sel[7]));
        for i in (0..7).rev() {
            let idx = self.lit_u32(i as u32);
            let is_i = self.emit_bin(BinaryOperator::Equal, g, idx);
            let target = self.lit_u32(u32::from(dpp.sel[i]));
            sel = self.emit_select(is_i, target, sel);
        }
        let src_lane = self.emit_bin(BinaryOperator::InclusiveOr, gbase, sel);
        let (shuffled, extra_valid) =
            self.emit_dpp_shuffle_u32(backend, src_lane, raw_u, dpp.fetch_inactive);
        let val_u32 = if let Some(valid) = extra_valid {
            // GFX10.3 VOP_DPP8 (`0xE9`, `fi=0`): inactive source lanes return `0u`.
            let zero = self.lit_u32(0);
            self.emit_select(valid, shuffled, zero)
        } else {
            shuffled
        };
        DppSrcValue {
            val_u32,
            in_bounds: None,
            lane: Some(lane),
        }
    }

    /// Compute the destination write-enable condition for DPP16 `row_mask`, `bank_mask`,
    /// and optional `in_bounds`. Returns `None` when all lanes unconditionally write.
    fn emit_dpp_write_cond(
        &mut self,
        row_mask: u8,
        bank_mask: u8,
        in_bounds: Option<Handle<Expression>>,
        lane: Option<Handle<Expression>>,
    ) -> Option<Handle<Expression>> {
        let mut cond = in_bounds;
        if let Some(lane) = lane
            && (row_mask != 0xF || bank_mask != 0xF)
        {
            let one = self.lit_u32(1);
            let zero = self.lit_u32(0);
            if bank_mask != 0xF {
                let sh2 = self.lit_u32(2);
                let m3 = self.lit_u32(3);
                let bank_shifted = self.emit_bin(BinaryOperator::ShiftRight, lane, sh2);
                let bank_idx = self.emit_bin(BinaryOperator::And, bank_shifted, m3);
                let bank_bit = self.emit_bin(BinaryOperator::ShiftLeft, one, bank_idx);
                let bm = self.lit_u32(u32::from(bank_mask));
                let bm_hit = self.emit_bin(BinaryOperator::And, bank_bit, bm);
                let bm_ok = self.emit_bin(BinaryOperator::NotEqual, bm_hit, zero);
                cond = Some(match cond {
                    Some(prev) => self.emit_bin(BinaryOperator::LogicalAnd, prev, bm_ok),
                    None => bm_ok,
                });
            }
            if row_mask != 0xF {
                let sh4 = self.lit_u32(4);
                let m3 = self.lit_u32(3);
                let row_shifted = self.emit_bin(BinaryOperator::ShiftRight, lane, sh4);
                let row_idx = self.emit_bin(BinaryOperator::And, row_shifted, m3);
                let row_bit = self.emit_bin(BinaryOperator::ShiftLeft, one, row_idx);
                let rm = self.lit_u32(u32::from(row_mask));
                let rm_hit = self.emit_bin(BinaryOperator::And, row_bit, rm);
                let rm_ok = self.emit_bin(BinaryOperator::NotEqual, rm_hit, zero);
                cond = Some(match cond {
                    Some(prev) => self.emit_bin(BinaryOperator::LogicalAnd, prev, rm_ok),
                    None => rm_ok,
                });
            }
        }
        cond
    }

    /// Lower a `VOP1` instruction with DPP16 (`0xFA`) or DPP8/DPP8FI (`0xE9 | 0xEA`).
    pub(super) fn translate_vop1_dpp(&mut self, op: u8, vdst: u8, src0: u16, w1: u32) -> bool {
        let (dpp_val, abs0, neg0, row_mask, bank_mask) = if src0 == 0xFA {
            let dpp = decode_dpp16(w1);
            (
                self.emit_dpp16_src_u32(dpp),
                dpp.src0_abs,
                dpp.src0_neg,
                dpp.row_mask,
                dpp.bank_mask,
            )
        } else {
            let dpp = decode_dpp8(src0, w1);
            (self.emit_dpp8_src_u32(dpp), false, false, 0xF, 0xF)
        };

        let write_cond =
            self.emit_dpp_write_cond(row_mask, bank_mask, dpp_val.in_bounds, dpp_val.lane);
        let preserves_vgpr = write_cond.is_some() && !matches!(op, 0x00 | 0x02 | 0x1B | 0x41 | 0x65);
        let old_dst_f = if preserves_vgpr {
            Some(self.load_vgpr_f32(vdst))
        } else {
            None
        };

        self.active_dpp_src0_u32 = Some(dpp_val.val_u32);
        let handled = self.translate_vop1(op, vdst, DPP_SRC0_SENTINEL, None, 0, false, abs0, neg0);
        self.active_dpp_src0_u32 = None;

        if handled
            && let (Some(cond), Some(old_f)) = (write_cond, old_dst_f)
        {
            let new_f = self.load_vgpr_f32(vdst);
            let merged = self.emit_select(cond, new_f, old_f);
            self.store_vgpr_f32(vdst, merged);
        }
        handled
    }

    /// Lower a `VOP2` instruction with DPP16 (`0xFA`) or DPP8/DPP8FI (`0xE9 | 0xEA`).
    pub(super) fn translate_vop2_dpp(
        &mut self,
        op: u8,
        vdst: u8,
        vsrc1: u8,
        src0: u16,
        w1: u32,
    ) -> bool {
        if vop2_is_madk(op) {
            return false;
        }
        let (dpp_val, abs, neg, row_mask, bank_mask) = if src0 == 0xFA {
            let dpp = decode_dpp16(w1);
            let abs = u8::from(dpp.src0_abs) | (u8::from(dpp.src1_abs) << 1);
            let neg = u8::from(dpp.src0_neg) | (u8::from(dpp.src1_neg) << 1);
            (
                self.emit_dpp16_src_u32(dpp),
                abs,
                neg,
                dpp.row_mask,
                dpp.bank_mask,
            )
        } else {
            let dpp = decode_dpp8(src0, w1);
            (self.emit_dpp8_src_u32(dpp), 0, 0, 0xF, 0xF)
        };

        let write_cond =
            self.emit_dpp_write_cond(row_mask, bank_mask, dpp_val.in_bounds, dpp_val.lane);
        let old_dst_f = if write_cond.is_some() {
            Some(self.load_vgpr_f32(vdst))
        } else {
            None
        };

        self.active_dpp_src0_u32 = Some(dpp_val.val_u32);
        let handled = self.translate_vop2(
            op,
            vdst,
            DPP_SRC0_SENTINEL,
            256 + u16::from(vsrc1),
            None,
            None,
            0,
            false,
            abs,
            neg,
            None,
        );
        self.active_dpp_src0_u32 = None;

        if handled
            && let (Some(cond), Some(old_f)) = (write_cond, old_dst_f)
        {
            let new_f = self.load_vgpr_f32(vdst);
            let merged = self.emit_select(cond, new_f, old_f);
            self.store_vgpr_f32(vdst, merged);
        }
        handled
    }

    /// Lower a `VOPC` instruction with DPP16 (`0xFA`) or DPP8/DPP8FI (`0xE9 | 0xEA`).
    pub(super) fn translate_vopc_dpp(&mut self, op: u8, vsrc1: u8, src0: u16, w1: u32) -> bool {
        let (dpp_val, abs, neg, row_mask, bank_mask) = if src0 == 0xFA {
            let dpp = decode_dpp16(w1);
            let abs = u8::from(dpp.src0_abs) | (u8::from(dpp.src1_abs) << 1);
            let neg = u8::from(dpp.src0_neg) | (u8::from(dpp.src1_neg) << 1);
            (
                self.emit_dpp16_src_u32(dpp),
                abs,
                neg,
                dpp.row_mask,
                dpp.bank_mask,
            )
        } else {
            let dpp = decode_dpp8(src0, w1);
            (self.emit_dpp8_src_u32(dpp), 0, 0, 0xF, 0xF)
        };

        let write_cond =
            self.emit_dpp_write_cond(row_mask, bank_mask, dpp_val.in_bounds, dpp_val.lane);
        let is_cmpx = (op & 0x10) != 0;
        let old_exec = if write_cond.is_some() && is_cmpx {
            self.exec_local.map(|l| self.load_local(l))
        } else {
            None
        };
        let old_vcc_bool = if write_cond.is_some() && !is_cmpx && !self.vcc_is_u32 {
            self.vcc_local.map(|_| self.load_vcc())
        } else {
            None
        };
        let old_vcc_u32 = if write_cond.is_some() && !is_cmpx && self.vcc_is_u32 {
            let lo = self.vcc_local.map(|l| self.load_local(l));
            let hi = if !self.is_wave32 {
                self.vcc_hi_local.map(|l| self.load_local(l))
            } else {
                None
            };
            lo.map(|l| (l, hi))
        } else {
            None
        };

        self.active_dpp_src0_u32 = Some(dpp_val.val_u32);
        let handled = self.translate_vopc(
            op,
            DPP_SRC0_SENTINEL,
            256 + u16::from(vsrc1),
            None,
            abs,
            neg,
            0,
            vopc_sdwab_sdst(op, src0, Some(w1)),
        );
        self.active_dpp_src0_u32 = None;

        if handled && let Some(cond) = write_cond {
            if is_cmpx {
                if let (Some(exec_local), Some(old_e)) = (self.exec_local, old_exec) {
                    let new_e = self.load_local(exec_local);
                    let merged = self.emit_select(cond, new_e, old_e);
                    self.store_local(exec_local, merged);
                }
            } else if let Some(old_v) = old_vcc_bool {
                let new_v = self.load_vcc();
                let merged = self.emit_select(cond, new_v, old_v);
                self.store_vcc(merged);
            } else if let (Some(vcc_local), Some((old_lo, old_hi))) = (self.vcc_local, old_vcc_u32)
            {
                if self.subgroups_active() {
                    let cond_ballot = self.emit_wave_ballot(cond);
                    let cond_lo = self.emit_expr(Expression::AccessIndex {
                        base: cond_ballot,
                        index: 0,
                    });
                    let not_cond_lo = self.emit_bit_not(cond_lo);
                    let new_lo = self.load_local(vcc_local);
                    let keep_old_lo = self.emit_bin(BinaryOperator::And, old_lo, not_cond_lo);
                    let take_new_lo = self.emit_bin(BinaryOperator::And, new_lo, cond_lo);
                    let merged_lo =
                        self.emit_bin(BinaryOperator::InclusiveOr, take_new_lo, keep_old_lo);
                    self.store_local(vcc_local, merged_lo);
                    if let (Some(hi_local), Some(old_hi_val)) = (self.vcc_hi_local, old_hi) {
                        let cond_hi = self.emit_expr(Expression::AccessIndex {
                            base: cond_ballot,
                            index: 1,
                        });
                        let not_cond_hi = self.emit_bit_not(cond_hi);
                        let new_hi = self.load_local(hi_local);
                        let keep_old_hi =
                            self.emit_bin(BinaryOperator::And, old_hi_val, not_cond_hi);
                        let take_new_hi = self.emit_bin(BinaryOperator::And, new_hi, cond_hi);
                        let merged_hi =
                            self.emit_bin(BinaryOperator::InclusiveOr, take_new_hi, keep_old_hi);
                        self.store_local(hi_local, merged_hi);
                    }
                } else {
                    let new_lo = self.load_local(vcc_local);
                    let merged_lo = self.emit_select(cond, new_lo, old_lo);
                    self.store_local(vcc_local, merged_lo);
                }
            }
        }
        handled
    }
}
