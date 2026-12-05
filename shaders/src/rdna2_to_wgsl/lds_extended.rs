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
//! - Dynamic LDS array sizing (`compute_lds_dwords`): keeps the WebGPU-minimum 16 KiB (`4096`
//!   dwords) by default, and upgrades to 32 KiB (`8192` dwords, mask `0x1FFF`) when a compute
//!   shader's DS instructions address immediate byte offsets >= 16 KiB (preventing wrap-around
//!   corruption on >16 KiB LDS workqueues while staying within universal 32 KiB desktop limits).

use naga::{
    AtomicFunction, BinaryOperator, Block, CollectiveOperation, Expression, PredeclaredType,
    Scalar, Statement, SubgroupOperation,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::wave_emul::emit_subgroup_collective;

use super::ir_state::IrEmitter;
use super::types::LDS_WORKGROUP_DWORDS;

/// Extended LDS capacity (32 KiB = 8192 u32 dwords) used when a compute shader addresses
/// immediate LDS offsets >= 16 KiB (`0x4000`) and does not also allocate `wave_lds`.
pub(super) const EXTENDED_LDS_WORKGROUP_DWORDS: u32 = 8192;

/// Determine the power-of-2 LDS dword count (`4096` = 16 KiB default, `8192` = 32 KiB extended)
/// required by `instructions` for a compute stage.
pub(super) fn compute_lds_dwords(
    instructions: &[Rdna2Instruction],
    uses_lds: bool,
    uses_wave_lds: bool,
) -> u32 {
    if !uses_lds || uses_wave_lds {
        return LDS_WORKGROUP_DWORDS;
    }
    let default_bytes = LDS_WORKGROUP_DWORDS * 4;
    for inst in instructions {
        let Rdna2Detail::Ds {
            op,
            offset0,
            offset1,
            ..
        } = &inst.detail
        else {
            continue;
        };
        let end_byte = match *op {
            // Dual-offset 32-bit (stride 4B) and 64-bit (stride 8B) ops
            0x0E | 0x37 => u32::from((*offset0).max(*offset1)) * 4 + 4,
            0x4E | 0x77 => u32::from((*offset0).max(*offset1)) * 8 + 8,
            // Dual-offset stride-64 ops (256B for b32, 512B for b64)
            0x0F | 0x38 => u32::from((*offset0).max(*offset1)) * 256 + 4,
            0x4F | 0x78 => u32::from((*offset0).max(*offset1)) * 512 + 8,
            // Wave-exchange ops do not index workgroup LDS memory
            0x35 | 0x3D | 0xB2 | 0xB3 | 0xB5 | 0xB6 => 0,
            // Single 16-bit immediate byte offset ops
            _ => {
                let imm16 = u32::from(*offset0) | (u32::from(*offset1) << 8);
                let width = match *op {
                    0x4D | 0x76 => 8,
                    0xDE | 0xFE => 12,
                    0xDF | 0xFF => 16,
                    _ => 4,
                };
                imm16.saturating_add(width)
            }
        };
        if end_byte > default_bytes {
            return EXTENDED_LDS_WORKGROUP_DWORDS;
        }
    }
    LDS_WORKGROUP_DWORDS
}

impl IrEmitter {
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
        let idx = self.lds_masked_dword_index(addr_u, imm16);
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
        let idx = self.lds_masked_dword_index(m0_lo, imm16);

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
