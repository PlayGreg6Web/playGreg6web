
use std::collections::BTreeSet;

use naga::{
    BinaryOperator, EntryPoint, Expression, Handle, LocalVariable, Module,
    ShaderStage as NagaStage, Span, Statement, SwitchCase, SwitchValue, UnaryOperator,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::{
    BlockId, BranchKind, ControlFlowGraph, DISPATCH_EXIT_PC, ExecMaskOp, ExecMaskWrite,
    STRUCTURED_LOOP_MAX_ITERATIONS, StructuredNode, Terminator, classify_exec_mask_op,
};

use super::breakable_lds::{
    MAX_FLAG_BREAKABLE_SITES, can_flatten_uniform_exec_nz, classify_lds_hazard_access,
    count_local_breaks, find_ngg_alloc_handshake_barriers, node_has_lds_access,
};
use super::dpp::is_dpp_src0;
use super::exec_dataflow::{
    ExecCfgAnalysis, ExecFlowState, refine_branch_edge, summarize_blocks_exec_effects,
    summarize_structured_exec_effects, transfer_exec_inst,
};
use super::exec_predication::{
    dispatch_block_entry_exec_known_one, is_exec_masked_side_effect_inst,
    is_exec_run_gateable_inst, is_exec_run_memory_or_image_inst, is_exec_run_noop_bridge_inst,
};
use super::ir_state::{IrEmitter, LdsAccessKind, LdsHazard, insert_type};
use super::isa_helpers::vopc_sdwab_sdst;
use super::lds_extended::{
    can_flatten_pure_wave_if, is_expr_workgroup_uniform_at_body, structured_has_early_exit,
    structured_has_wave_op,
};
use super::subgroup_exec::emit_dispatch_switch_body;
use super::types::{LDS_WORKGROUP_DWORDS, WgslBindingInfo};

impl IrEmitter {
    // -- Instruction dispatch --

    #[inline]
    pub(super) fn sync_exec_state(&mut self, state: ExecFlowState) {
        self.exec_known_one = state.exec_known_one;
        self.sgpr_const_mask = state.sgpr_const_mask;
    }

    pub(super) fn translate_instruction(&mut self, inst_idx: usize, inst: &Rdna2Instruction) {
        if inst.truncated {
            self.record_unsupported(inst);
            return;
        }
        let lds_access = if self.stage == ShaderStage::Compute && self.lds_global.is_some() {
            match inst.detail {
                Rdna2Detail::Ds { op, .. } => classify_lds_hazard_access(op),
                _ => None,
            }
        } else {
            None
        };
        if let Some(access) = lds_access
            && !self.in_nonuniform_cf()
            && self.lds_pending_hazard.conflicts_with(access)
        {
            self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
        }
        if self.exec_may_be_zero() && is_exec_masked_side_effect_inst(inst) {
            self.emit_exec_guarded_side_effect(|s| {
                s.translate_instruction_inner(inst_idx, inst);
            });
        } else {
            self.translate_instruction_inner(inst_idx, inst);
        }
        if let Some(access) = lds_access {
            match access {
                LdsAccessKind::Write => self.lds_pending_hazard = LdsHazard::Write,
                LdsAccessKind::Atomic => self.lds_pending_hazard = LdsHazard::Atomic,
                LdsAccessKind::Read => {}
            }
        }
    }

    fn translate_instruction_inner(&mut self, inst_idx: usize, inst: &Rdna2Instruction) {
        self.tsharp_dims.cur_inst_idx = inst_idx;
        let exec_write = classify_exec_mask_op(inst);
        let handled = match &inst.detail {
            Rdna2Detail::Sop1 {
                sdst,
                ssrc0,
                literal,
                ..
            } if exec_write.is_some() => match exec_write {
                Some(write) => self.translate_exec_mask_write(write, *sdst, *ssrc0, *literal),
                None => false,
            },
            Rdna2Detail::Sopp { op, simm16, .. } => self.translate_sopp(*op, *simm16, inst.offset),
            Rdna2Detail::Sopc {
                op,
                ssrc0,
                ssrc1,
                literal,
            } => self.translate_sopc(*op, *ssrc0, *ssrc1, *literal),
            Rdna2Detail::Sop1 {
                op,
                sdst,
                ssrc0,
                literal,
            } => {
                // In single-lane mode, `s_mov_b32/b64 sdst, exec_lo` when `exec_known_one == true`
                // directly saves literal `1u` (preserving `(1u, 0u)` for `_b64`) so downstream
                // restores and `ir_opt` local forwarding see the exact constant without a load.
                let eff_ssrc0 = if self.exec_local.is_some()
                    && !self.subgroups_active()
                    && self.exec_known_one
                    && *ssrc0 == 126
                    && matches!(*op, 0x03 | 0x04)
                    && !(self.wave_lane_exec_active()
                        && !self.in_nonuniform_cf()
                        && self.tsharp_dims.wave_ballot_exec.contains(&inst_idx))
                {
                    129
                } else {
                    *ssrc0
                };
                self.translate_sop1(
                    *op,
                    *sdst,
                    eff_ssrc0,
                    *literal,
                    inst.offset.saturating_add(inst.size) as u32,
                )
            }
            Rdna2Detail::Sopk {
                op, sdst, simm16, ..
            } => self.translate_sopk(*op, *sdst, *simm16),
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                literal,
            } => {
                self.emit_choice_def_writes(inst_idx);
                self.translate_sop2(*op, *sdst, *ssrc0, *ssrc1, *literal)
            }
            Rdna2Detail::Smem {
                op,
                sdata,
                sbase,
                soffset,
                offset,
                ..
            } => {
                self.record_cube_array_tsharp_fetch(inst_idx, *op, *sdata, *soffset, *offset);
                self.record_tex_bank_desc_fetch(inst_idx, *op, *sdata, *soffset, *offset);
                self.translate_smem(inst_idx, *op, *sdata, *sbase, *soffset, *offset)
            }
            Rdna2Detail::Vop1 {
                op,
                vdst,
                src0,
                literal,
            } => {
                if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    self.translate_vop1_sdwa(*op, *vdst, w1)
                } else if is_dpp_src0(*src0)
                    && let Some(w1) = *literal
                {
                    self.translate_vop1_dpp(*op, *vdst, *src0, w1)
                } else {
                    self.translate_vop1(*op, *vdst, *src0, *literal, 0, false, false, false)
                }
            }
            Rdna2Detail::Vopc {
                op,
                vsrc1,
                src0,
                literal,
            } => {
                if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    self.translate_vopc_sdwa(*op, *vsrc1, w1)
                } else if is_dpp_src0(*src0)
                    && let Some(w1) = *literal
                {
                    self.translate_vopc_dpp(*op, *vsrc1, *src0, w1)
                } else {
                    self.translate_vopc(
                        *op,
                        *src0,
                        256 + u16::from(*vsrc1),
                        *literal,
                        0,
                        0,
                        0,
                        vopc_sdwab_sdst(*op, *src0, *literal),
                    )
                }
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                literal,
            } => {
                self.emit_choice_def_writes(inst_idx);
                if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    self.translate_vop2_sdwa(*op, *vdst, *vsrc1, w1)
                } else if is_dpp_src0(*src0)
                    && let Some(w1) = *literal
                {
                    self.translate_vop2_dpp(*op, *vdst, *vsrc1, *src0, w1)
                } else {
                    self.translate_vop2(
                        *op,
                        *vdst,
                        *src0,
                        256 + u16::from(*vsrc1),
                        None,
                        *literal,
                        0,
                        false,
                        0,
                        0,
                        None,
                    )
                }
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
                self.emit_choice_def_writes(inst_idx);
                self.translate_vop3(
                    *op, *vdst, *sdst, *src0, *src1, *src2, *clamp, *omod, *abs, *neg, *op_sel,
                    *literal,
                )
            }
            Rdna2Detail::Vop3P {
                op,
                vdst,
                src0,
                src1,
                src2,
                clamp,
                op_sel,
                op_sel_hi,
                neg_lo,
                neg_hi,
                literal,
            } => self.translate_vop3p(
                *op,
                *vdst,
                *src0,
                *src1,
                *src2,
                *clamp,
                *op_sel,
                *op_sel_hi,
                *neg_lo,
                *neg_hi,
                *literal,
            ),
            Rdna2Detail::Vintrp {
                op,
                vdst,
                attr,
                attrchan,
                ..
            } => self.translate_vintrp(*op, *vdst, *attr, *attrchan),
            Rdna2Detail::Mimg {
                op,
                dmask,
                dim,
                a16,
                d16,
                glc,
                nsize,
                vaddr,
                nsa_vaddrs,
                vdata,
                srsrc,
                ssamp,
                ..
            } => {
                if matches!(*op, 0xE6 | 0xE7) {
                    self.translate_bvh_intersect(
                        *op, *a16, *nsize, *vaddr, nsa_vaddrs, *vdata, *srsrc,
                    )
                } else if super::mimg_atomic::decode_mimg_atomic_op(*op).is_some() {
                    self.translate_mimg_atomic(
                        inst_idx, *op, *dim, *a16, *glc, *nsize, *vaddr, nsa_vaddrs, *vdata,
                        *srsrc,
                    )
                } else if let Some(handled) = self.try_translate_cube_array_heap_mimg(
                    inst_idx, *op, *dmask, *dim, *a16, *d16, *nsize, *vaddr, nsa_vaddrs, *vdata,
                    *srsrc, *ssamp,
                ) {
                    handled
                } else if let Some(handled) = self.try_translate_tex_bank_heap_mimg(
                    inst_idx, *op, *dmask, *dim, *a16, *d16, *nsize, *vaddr, nsa_vaddrs, *vdata,
                    *srsrc, *ssamp,
                ) {
                    handled
                } else {
                    self.translate_mimg(
                        inst_idx, *op, *dmask, *dim, *a16, *d16, *nsize, *vaddr, nsa_vaddrs, *vdata,
                        *srsrc, *ssamp,
                    )
                }
            }
            Rdna2Detail::Mubuf {
                op,
                offset,
                offen,
                idxen,
                glc,
                vaddr,
                vdata,
                srsrc,
                soffset,
                ..
            } => {
                self.emit_choice_def_writes(inst_idx);
                self.translate_mubuf_or_mtbuf(
                    inst_idx, false, *op, 0, *offset, *offen, *idxen, *glc, *vaddr, *vdata, *srsrc,
                    *soffset,
                )
            }
            Rdna2Detail::Mtbuf {
                op,
                format,
                offset,
                offen,
                idxen,
                vaddr,
                vdata,
                srsrc,
                soffset,
                ..
            } => self.translate_mubuf_or_mtbuf(
                inst_idx, true, *op, *format, *offset, *offen, *idxen, false, *vaddr, *vdata,
                *srsrc, *soffset,
            ),
            Rdna2Detail::Ds {
                op,
                offset0,
                offset1,
                addr,
                data0,
                data1,
                vdst,
                ..
            } => self.translate_ds(*op, *offset0, *offset1, *addr, *data0, *data1, *vdst),
            Rdna2Detail::Exp {
                target,
                en,
                compr,
                done,
                vm,
                vsrc,
            } => self.translate_exp(inst_idx, *target, *en, *compr, *done, *vm, *vsrc),
            Rdna2Detail::Flat {
                seg,
                op,
                offset,
                lds,
                addr,
                saddr,
                vdst,
                ..
            } => self.translate_flat(*seg, *op, *offset, *lds, *addr, *saddr, *vdst),
            Rdna2Detail::Unknown { .. } => false,
        };

        if handled {
            self.translated_op_count += 1;
        } else {
            self.record_unsupported(inst);
        }
    }


    // -- Exec mask (single-lane model) --

    /// `s_*_saveexec_b32/b64` and `s_andn{1,2}_wrexec_b32/b64` on the single-lane
    /// `exec_mask` (`0u` / `1u`): `exec_mask = op(src0 & 1u, exec_mask) & 1u`,
    /// `scc = (exec_mask != 0u)`; `sdst` receives the old mask (saveexec) or the new mask
    /// (wrexec), with a zero high dword for `_b64`.
    pub(super) fn translate_exec_mask_write(
        &mut self,
        write: ExecMaskWrite,
        sdst: u8,
        ssrc0: u8,
        literal: Option<u32>,
    ) -> bool {
        if self.subgroups_active() {
            return self.translate_exec_mask_write_subgroups(write, sdst, ssrc0, literal);
        }
        let one = self.lit_u32(1);
        let s = if !self.vcc_is_u32 && ssrc0 == 106 {
            let cond = self.load_vcc();
            self.bool_to_u32(cond)
        } else if self.is_wave_bitmask_ssrc(ssrc0, write.wave64) {
            if ssrc0 == 193 && (write.wave64 || self.is_wave32) {
                one
            } else {
                let (lo, hi) = if write.wave64 {
                    self.read_ssrc_pair(ssrc0, literal)
                } else {
                    (self.read_src_u32(u16::from(ssrc0), literal), self.lit_u32(0))
                };
                self.extract_compute_lane_bit_from_mask(lo, hi)
            }
        } else {
            let src = if write.wave64 {
                self.read_ssrc_pair(ssrc0, literal).0
            } else {
                self.read_src_u32(u16::from(ssrc0), literal)
            };
            self.emit_bin(BinaryOperator::And, src, one)
        };
        let old = if self.exec_known_one {
            self.lit_u32(1)
        } else {
            self.load_exec()
        };
        let (bin, not_s, not_e, not_result) = match write.op {
            ExecMaskOp::AndSaveExec => (BinaryOperator::And, false, false, false),
            ExecMaskOp::OrSaveExec => (BinaryOperator::InclusiveOr, false, false, false),
            ExecMaskOp::XorSaveExec => (BinaryOperator::ExclusiveOr, false, false, false),
            ExecMaskOp::AndN2SaveExec | ExecMaskOp::AndN2WrExec => {
                (BinaryOperator::And, false, true, false)
            }
            ExecMaskOp::OrN2SaveExec => (BinaryOperator::InclusiveOr, false, true, false),
            ExecMaskOp::NandSaveExec => (BinaryOperator::And, false, false, true),
            ExecMaskOp::NorSaveExec => (BinaryOperator::InclusiveOr, false, false, true),
            ExecMaskOp::XnorSaveExec => (BinaryOperator::ExclusiveOr, false, false, true),
            ExecMaskOp::AndN1SaveExec | ExecMaskOp::AndN1WrExec => {
                (BinaryOperator::And, true, false, false)
            }
            ExecMaskOp::OrN1SaveExec => (BinaryOperator::InclusiveOr, true, false, false),
        };
        let lhs = if not_s { self.emit_bit_not(s) } else { s };
        let rhs = if not_e { self.emit_bit_not(old) } else { old };
        let raw = self.emit_bin(bin, lhs, rhs);
        let raw = if not_result {
            self.emit_bit_not(raw)
        } else {
            raw
        };
        // Both `s` and `old` only ever have bit 0 set (`0u` or `1u`). Pure `And`/`Or`/`Xor`,
        // `AndN2` (`s & ~old`), and `AndN1` (`~s & old`) already keep bits `[31:1]` zero, so
        // only ops that can invert upper bits into `1` need a trailing `& 1u`.
        let upper_bits_dirty = not_result
            || ((not_s || not_e) && bin != BinaryOperator::And);
        let new = if upper_bits_dirty {
            self.emit_bin(BinaryOperator::And, raw, one)
        } else {
            raw
        };

        let saved = if matches!(write.op, ExecMaskOp::AndN1WrExec | ExecMaskOp::AndN2WrExec) {
            new
        } else {
            old
        };
        if write.wave64 {
            let zero = self.lit_u32(0);
            self.store_sdst_pair(sdst, saved, zero);
        } else {
            self.store_sgpr_u32(sdst, saved);
        }
        if let Some(local) = self.exec_local {
            self.store_local(local, new);
        }
        self.update_scc_nonzero(new);
        true
    }

    // -- Structured control flow (rdna2_cfg) --

    /// `true` while lowering code that WGSL uniformity analysis treats as non-uniform:
    /// any nested structured body, or code following a nested `return`, loop/dispatch exit,
    /// or non-uniform conditional `discard`.
    pub(super) fn in_nonuniform_cf(&self) -> bool {
        (self.structured_cf && self.cf_depth > 0) || self.cf_nonuniform_return
    }

    /// `true` when the current block already ends in a control transfer, so further
    /// statements would be unreachable. Note: `Statement::Kill` (`discard;`) is NOT
    /// function-terminating in WGSL — a non-void fragment entry point must still `return`.
    pub(super) fn body_terminated(&self) -> bool {
        matches!(
            self.func.body.last(),
            Some(Statement::Return { .. } | Statement::Break | Statement::Continue)
        )
    }

    pub(super) fn push_stmt(&mut self, stmt: Statement) {
        if matches!(stmt, Statement::ControlBarrier(_)) {
            self.lds_pending_hazard = LdsHazard::None;
        }
        self.func.body.push(stmt, Span::UNDEFINED);
    }

    /// Emit the stage-correct `return` (`return out;` for vertex/fragment, `return;` for
    /// compute), flushing any pending fragment `vm` export discard check beforehand.
    pub(super) fn emit_stage_return(&mut self) {
        if self.stage == ShaderStage::Fragment && self.ps_pending_vm_discard {
            self.emit_fragment_exec_discard();
            self.ps_pending_vm_discard = false;
        }
        let out_local = match self.stage {
            ShaderStage::Vertex => self.vs_out_local,
            ShaderStage::Fragment => self.ps_out_local,
            ShaderStage::Compute => None,
        };
        let value = out_local.map(|local| self.load_local(local));
        self.push_stmt(Statement::Return { value });
        if self.cf_depth > 0 {
            self.cf_nonuniform_return = true;
        }
    }

    /// Lower `f` into a fresh nested block (one structured nesting level deeper).
    pub(super) fn lower_nested(&mut self, f: impl FnOnce(&mut Self)) -> naga::Block {
        let saved = std::mem::replace(&mut self.func.body, naga::Block::new());
        let saved_pending_vm = self.ps_pending_vm_discard;
        self.cf_depth += 1;
        f(self);
        self.cf_depth -= 1;
        self.ps_pending_vm_discard = saved_pending_vm;
        std::mem::replace(&mut self.func.body, saved)
    }

    /// Lower `f` into a fresh nested block of a provably workgroup-uniform `if`, preserving
    /// `self.cf_depth` so enclosed `pg6_wave_lds` wave reductions remain in uniform control flow.
    fn lower_nested_uniform(&mut self, f: impl FnOnce(&mut Self)) -> naga::Block {
        let saved = std::mem::replace(&mut self.func.body, naga::Block::new());
        let saved_pending_vm = self.ps_pending_vm_discard;
        f(self);
        self.ps_pending_vm_discard = saved_pending_vm;
        std::mem::replace(&mut self.func.body, saved)
    }

    pub(super) fn new_cf_local(&mut self, prefix: &str) -> Handle<LocalVariable> {
        let name = format!("{prefix}{}", self.cf_local_counter);
        self.cf_local_counter += 1;
        self.func.local_variables.append(
            LocalVariable {
                name: Some(name),
                ty: self.types.u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        )
    }

    pub(super) fn new_cf_bool_local(&mut self, prefix: &str) -> Handle<LocalVariable> {
        let name = format!("{prefix}{}", self.cf_local_counter);
        self.cf_local_counter += 1;
        let bool_ty = insert_type(
            &mut self.module,
            None,
            naga::TypeInner::Scalar(naga::Scalar::BOOL),
        );
        self.func.local_variables.append(
            LocalVariable {
                name: Some(name),
                ty: bool_ty,
                init: None,
            },
            Span::UNDEFINED,
        )
    }

    /// WGSL condition for "branch of `kind` is taken" (`scc` is `bool`, `vcc` is `u32` or
    /// `bool` in ballot mode, and `exec_mask` is `u32`).
    pub(super) fn branch_condition(&mut self, kind: BranchKind) -> Handle<Expression> {
        match kind {
            BranchKind::Unconditional => self.lit_bool(true),
            BranchKind::Scc1 => self.load_scc(),
            BranchKind::Vccnz => self.load_vcc_nonzero(),
            BranchKind::Scc0 => {
                let v = self.load_scc();
                self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: v,
                })
            }
            BranchKind::Vccz => {
                let v = self.load_vcc_nonzero();
                self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: v,
                })
            }
            BranchKind::Execz | BranchKind::Execnz => {
                if self.subgroups_active() {
                    let nz = self.load_exec_nonzero_subgroups();
                    if kind == BranchKind::Execz {
                        self.emit_expr(Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: nz,
                        })
                    } else {
                        nz
                    }
                } else {
                    let e = self.load_exec();
                    let zero = self.lit_u32(0);
                    let op = if kind == BranchKind::Execz {
                        BinaryOperator::Equal
                    } else {
                        BinaryOperator::NotEqual
                    };
                    self.emit_bin(op, e, zero)
                }
            }
        }
    }

    /// Translate every instruction of a basic block, including its trailing control
    /// instruction (branches count as translated: their control flow is structured).
    ///
    /// Register values never carry over between blocks as folded constants: every read
    /// re-loads the function-scope `var`, so values assigned on one path or loop iteration
    /// can never leak into a merge block or loop header.
    pub(super) fn lower_basic_block(
        &mut self,
        id: BlockId,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        ngg_handshake_barriers: &BTreeSet<usize>,
        exec_cfg: &ExecCfgAnalysis,
        exec_state: &mut ExecFlowState,
        flattened_exec: bool,
    ) {
        let Some(block) = cfg.blocks.get(id) else {
            return;
        };
        if !flattened_exec {
            *exec_state = exec_state.combine_sound(exec_cfg.block_in(id));
        }
        self.sync_exec_state(*exec_state);

        let mut idx = block.instr_range.start;
        let end = block.instr_range.end;
        let subgroups_active = self.subgroups_active();
        let wave_lane_exec = self.wave_lane_exec_active();
        while idx < end {
            if self.body_terminated() {
                break;
            }
            if !subgroups_active
                && self.exec_may_be_zero()
                && let Some(first_inst) = insts.get(idx)
                && is_exec_run_gateable_inst(first_inst, self.stage, false)
            {
                let mut scan = idx;
                let mut run_end = idx;
                let mut gateable_count = 0usize;
                let mut has_mem_or_image = false;
                let mut has_nontrivial_valu = false;
                while scan < end {
                    let Some(cur) = insts.get(scan) else {
                        break;
                    };
                    if is_exec_run_gateable_inst(cur, self.stage, false) {
                        gateable_count += 1;
                        let is_mem = is_exec_run_memory_or_image_inst(cur);
                        has_mem_or_image |= is_mem;
                        if !is_mem
                            && !matches!(
                                cur.detail,
                                Rdna2Detail::Vop1 { op: 0x01, src0, .. } if src0 != 0xF9
                            )
                        {
                            has_nontrivial_valu = true;
                        }
                        scan += 1;
                        run_end = scan;
                    } else if is_exec_run_noop_bridge_inst(cur) {
                        scan += 1;
                    } else {
                        break;
                    }
                }
                if has_mem_or_image
                    || gateable_count >= 3
                    || (gateable_count >= 2 && has_nontrivial_valu)
                {
                    if self.stage == ShaderStage::Compute
                        && self.lds_global.is_some()
                        && self.lds_pending_hazard != LdsHazard::None
                        && !self.in_nonuniform_cf()
                        && (idx..run_end).any(|k| {
                            insts.get(k).is_some_and(|inst| {
                                !inst.truncated
                                    && matches!(
                                        inst.detail,
                                        Rdna2Detail::Ds { op, .. }
                                            if classify_lds_hazard_access(op)
                                                .is_some_and(|a| self.lds_pending_hazard.conflicts_with(a))
                                    )
                            })
                        })
                    {
                        self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
                    }
                    self.emit_exec_guarded_side_effect(|s| {
                        for k in idx..run_end {
                            if s.body_terminated() {
                                break;
                            }
                            if let Some(inst) = insts.get(k) {
                                s.translate_instruction(k, inst);
                            }
                        }
                    });
                    // Gateable ops and zero-statement bridges never write EXEC or SGPRs;
                    // `emit_exec_guarded_side_effect` restored `self.exec_known_one = false`.
                    idx = run_end;
                    continue;
                }
            }
            if let Some(inst) = insts.get(idx) {
                if ngg_handshake_barriers.contains(&idx) {
                    self.translated_op_count += 1;
                    self.note_comments.push(format!(
                        "// note [0x{:04x}] s_barrier: GFX10.3 NGG MSG_GS_ALLOC_REQ dummy-export handshake (serialized before top-level s_barrier)",
                        inst.offset
                    ));
                    idx += 1;
                    continue;
                }
                self.translate_instruction(idx, inst);
                transfer_exec_inst(exec_state, inst, subgroups_active, wave_lane_exec);
                self.sync_exec_state(*exec_state);
            }
            idx += 1;
        }
    }

    /// Fast path for straight-line (branchless) programs, keeping `transfer_exec_inst` in sync
    /// so constant-mask SGPRs (`s_bfm`, `s_brev`, `s_bitreplicate`, etc.) and `exec_known_one`
    /// track identically to structured-CF lowering.
    pub(super) fn lower_straight_line(&mut self, insts: &[Rdna2Instruction]) {
        let mut exec_state = ExecFlowState::ENTRY;
        let subgroups_active = self.subgroups_active();
        let wave_lane_exec = self.wave_lane_exec_active();
        self.sync_exec_state(exec_state);
        for (inst_idx, inst) in insts.iter().enumerate() {
            if self.body_terminated() {
                break;
            }
            self.translate_instruction(inst_idx, inst);
            transfer_exec_inst(&mut exec_state, inst, subgroups_active, wave_lane_exec);
            self.sync_exec_state(exec_state);
        }
    }

    /// Lower a structured control-flow tree from [`structure_cfg`] into naga IR.
    ///
    /// When a shader contains multiple loops or nested loops (`loop_count > 1`, including
    /// structured loops nested inside structured loops or irreducible dispatchers), a single
    /// function-scoped `_pg6_loop` budget counter is allocated once at entry and shared across
    /// every loop/dispatch header. That caps total per-invocation loop steps at
    /// [`STRUCTURED_LOOP_MAX_ITERATIONS`] (preventing depth-2 `65,536 * 65,536 = 4.29B`
    /// nested-loop TDR GPU hangs on unexpected inputs) while preserving 100% exact execution
    /// on valid shaders and reducing function-local register pressure from N loop counters to 1.
    pub(super) fn lower_structured(
        &mut self,
        node: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
    ) {
        let loop_count = Self::count_structured_loops(node);
        let shared_budget = if loop_count > 1 {
            let budget = self.new_cf_local("_pg6_loop");
            let zero = self.lit_u32(0);
            self.store_local(budget, zero);
            Some(budget)
        } else {
            None
        };
        // Multi-level exit selector (one per function, `0u` = no exit pending).
        let sel = node.uses_selector().then(|| {
            let sel = self.new_cf_local("_pg6_sel");
            let zero = self.lit_u32(0);
            self.store_local(sel, zero);
            sel
        });
        let ngg_handshake_barriers = if self.stage == ShaderStage::Compute && self.mesh_output.is_some() {
            find_ngg_alloc_handshake_barriers(node, cfg, insts)
        } else {
            BTreeSet::new()
        };
        let locals = CfLocals {
            budget: shared_budget,
            sel,
            ngg_handshake_barriers: &ngg_handshake_barriers,
            flattened_exec: false,
            in_uniform_if: false,
        };
        let exec_cfg = ExecCfgAnalysis::analyze(
            cfg,
            insts,
            self.subgroups_active(),
            self.wave_lane_exec_active(),
        );
        let mut exec_state = ExecFlowState::ENTRY;
        self.sync_exec_state(exec_state);
        self.lower_structured_with_budget(node, cfg, insts, locals, &exec_cfg, &mut exec_state);
    }

    fn count_structured_loops(node: &StructuredNode) -> usize {
        match node {
            StructuredNode::Block(_)
            | StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return
            | StructuredNode::SetSel(_) => 0,
            StructuredNode::Breakable { body } => Self::count_structured_loops(body),
            StructuredNode::IfSel { then_branch, .. } => Self::count_structured_loops(then_branch),
            StructuredNode::Seq(nodes) => nodes.iter().map(Self::count_structured_loops).sum(),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                Self::count_structured_loops(then_branch)
                    + else_branch
                        .as_deref()
                        .map_or(0, Self::count_structured_loops)
            }
            StructuredNode::Loop { body } => 1 + Self::count_structured_loops(body),
            StructuredNode::Dispatch { .. } => 1,
        }
    }

    pub(super) fn lower_structured_with_budget(
        &mut self,
        node: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        locals: CfLocals<'_>,
        exec_cfg: &ExecCfgAnalysis,
        exec_state: &mut ExecFlowState,
    ) {
        let shared_budget = locals.budget;
        if self.body_terminated() {
            return;
        }
        if !matches!(
            node,
            StructuredNode::Block(_)
                | StructuredNode::Seq(_)
                | StructuredNode::Break
                | StructuredNode::Continue
                | StructuredNode::Return
                | StructuredNode::SetSel(_)
        ) && self.stage == ShaderStage::Compute
            && self.lds_global.is_some()
            && self.lds_pending_hazard != LdsHazard::None
            && !self.in_nonuniform_cf()
            && node_has_lds_access(node, cfg, insts)
        {
            self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
        }
        match node {
            StructuredNode::Block(id) => {
                self.lower_basic_block(
                    *id,
                    cfg,
                    insts,
                    locals.ngg_handshake_barriers,
                    exec_cfg,
                    exec_state,
                    locals.flattened_exec,
                );
            }
            StructuredNode::Seq(nodes) => {
                for n in nodes {
                    if self.body_terminated() {
                        break;
                    }
                    self.lower_structured_with_budget(
                        n,
                        cfg,
                        insts,
                        locals,
                        exec_cfg,
                        exec_state,
                    );
                }
            }
            StructuredNode::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                if *cond == BranchKind::Execnz
                    && else_branch.is_none()
                    && self.stage == ShaderStage::Compute
                    && !self.in_nonuniform_cf()
                    && !self.subgroups_active()
                    && self.exec_local.is_some()
                {
                    let lane_spill_vgprs: BTreeSet<u8> =
                        self.vgpr_lane_slots.keys().copied().collect();
                    if can_flatten_uniform_exec_nz(then_branch, cfg, insts, &lane_spill_vgprs) {
                        // On RDNA2, `s_cbranch_execz` only skips when ALL 64 lanes have EXEC==0;
                        // vector ops inside are already lane-predicated by `exec_mask != 0u`.
                        // Flattening at `cf_depth == 0` preserves WGSL §16.4 workgroup uniformity
                        // so enclosed `pg6_wave_lds` reductions execute losslessly.
                        exec_state.exec_known_one = false;
                        exec_state.sgpr_known_one_mask = 0;
                        self.sync_exec_state(*exec_state);
                        let flat_locals = CfLocals {
                            flattened_exec: true,
                            ..locals
                        };
                        self.lower_structured_with_budget(
                            then_branch,
                            cfg,
                            insts,
                            flat_locals,
                            exec_cfg,
                            exec_state,
                        );
                        return;
                    }
                }
                let mut uniform_if = false;
                let condition = self.branch_condition(*cond);
                if self.stage == ShaderStage::Compute
                    && !self.in_nonuniform_cf()
                    && !self.subgroups_active()
                {
                    let lane_spill_vgprs: BTreeSet<u8> =
                        self.vgpr_lane_slots.keys().copied().collect();
                    let has_wave = structured_has_wave_op(then_branch, cfg, insts, &lane_spill_vgprs)
                        || else_branch
                            .as_deref()
                            .is_some_and(|e| structured_has_wave_op(e, cfg, insts, &lane_spill_vgprs));
                    if has_wave {
                        let no_exit = !structured_has_early_exit(then_branch)
                            && else_branch.as_deref().is_none_or(|e| !structured_has_early_exit(e));
                        if matches!(cond, BranchKind::Scc0 | BranchKind::Scc1)
                            && no_exit
                            && is_expr_workgroup_uniform_at_body(
                                &self.module,
                                &self.func,
                                condition,
                                !locals.in_uniform_if,
                            )
                        {
                            uniform_if = true;
                        } else if !(self.lds_global.is_some()
                            && self.lds_dwords > LDS_WORKGROUP_DWORDS)
                            && can_flatten_pure_wave_if(
                                then_branch,
                                else_branch.as_deref(),
                                cfg,
                                insts,
                                &lane_spill_vgprs,
                            )
                        {
                            self.lower_flattened_pure_wave_if(
                                *cond,
                                then_branch,
                                else_branch.as_deref(),
                                cfg,
                                insts,
                                locals,
                                exec_cfg,
                                exec_state,
                            );
                            return;
                        }
                    }
                }
                let child_locals = if uniform_if {
                    CfLocals { in_uniform_if: true, ..locals }
                } else {
                    locals
                };
                let entry_state = *exec_state;
                let subgroups_active = self.subgroups_active();
                let mut then_state = refine_branch_edge(entry_state, *cond, true, subgroups_active);
                let mut then_terminated = false;
                let lower_arm = |s: &mut Self, arm: &StructuredNode, state: &mut ExecFlowState, term: &mut bool| {
                    s.sync_exec_state(*state);
                    s.lower_structured_with_budget(arm, cfg, insts, child_locals, exec_cfg, state);
                    *term = s.body_terminated();
                };
                let accept = if uniform_if {
                    self.lower_nested_uniform(|s| lower_arm(s, then_branch, &mut then_state, &mut then_terminated))
                } else {
                    self.lower_nested(|s| lower_arm(s, then_branch, &mut then_state, &mut then_terminated))
                };
                let mut else_state =
                    refine_branch_edge(entry_state, *cond, false, subgroups_active);
                let mut else_terminated = false;
                let reject = match else_branch {
                    Some(e) if uniform_if => {
                        self.lower_nested_uniform(|s| lower_arm(s, e, &mut else_state, &mut else_terminated))
                    }
                    Some(e) => {
                        self.lower_nested(|s| lower_arm(s, e, &mut else_state, &mut else_terminated))
                    }
                    None => naga::Block::new(),
                };
                *exec_state = match (then_terminated, else_terminated) {
                    (true, true) => ExecFlowState::BOTTOM,
                    (true, false) => else_state,
                    (false, true) => then_state,
                    (false, false) => then_state.meet(else_state),
                };
                self.sync_exec_state(*exec_state);
                self.push_stmt(Statement::If {
                    condition,
                    accept,
                    reject,
                });
            }
            StructuredNode::Loop { body } => {
                let guard = if let Some(budget) = shared_budget {
                    budget
                } else {
                    let g = self.new_cf_local("_pg6_loop");
                    let zero = self.lit_u32(0);
                    self.store_local(g, zero);
                    g
                };
                let summary = summarize_structured_exec_effects(body, cfg, insts);
                let loop_invariant_state = ExecFlowState {
                    exec_known_one: if summary.modifies_exec {
                        false
                    } else {
                        exec_state.exec_known_one
                    },
                    sgpr_known_one_mask: exec_state.sgpr_known_one_mask
                        & !summary.clobbered_sgpr_mask,
                    sgpr_const_mask: exec_state.sgpr_const_mask & !summary.clobbered_sgpr_mask,
                };
                let body = self.lower_nested(|s| {
                    let mut body_state = loop_invariant_state;
                    s.sync_exec_state(body_state);
                    s.emit_iteration_guard(guard, STRUCTURED_LOOP_MAX_ITERATIONS);
                    s.lower_structured_with_budget(
                        body,
                        cfg,
                        insts,
                        locals,
                        exec_cfg,
                        &mut body_state,
                    );
                });
                *exec_state = loop_invariant_state;
                self.sync_exec_state(*exec_state);
                self.push_stmt(Statement::Loop {
                    body,
                    continuing: naga::Block::new(),
                    break_if: None,
                });
                // WGSL §15.1 / §16.4 (Tint + Naga): `CF_after` of a return-free `loop` reconverges
                // and inherits `CF_start` uniformity (matching `wave_emul::ir_analysis::BarrierWalker`).
                // Any nested `return` already sets `cf_nonuniform_return` for Compute/Mesh barriers;
                // Fragment modules emit `diagnostic(off, derivative_uniformity);`.
            }
            StructuredNode::Breakable { body } => {
                // Runs once from entry; afterwards only facts the body cannot change survive
                // (every `break` out of it sees at least those).
                let summary = summarize_structured_exec_effects(body, cfg, insts);
                let after = ExecFlowState {
                    exec_known_one: !summary.modifies_exec && exec_state.exec_known_one,
                    sgpr_known_one_mask: exec_state.sgpr_known_one_mask
                        & !summary.clobbered_sgpr_mask,
                    sgpr_const_mask: exec_state.sgpr_const_mask & !summary.clobbered_sgpr_mask,
                };
                let mut body_state = *exec_state;
                if count_local_breaks(body) <= MAX_FLAG_BREAKABLE_SITES {
                    // Lower one-shot `Breakable` via a boolean skip flag instead of `Statement::Loop`
                    // so WGSL §16.4 uniformity analysis preserves workgroup uniformity after the
                    // block (unblocking `pg6_wave_lds` DPP/`v_readlane_b32` reductions downstream).
                    let brk = self.new_cf_bool_local("_pg6_brk");
                    let fls = self.lit_bool(false);
                    self.store_local(brk, fls);
                    self.sync_exec_state(body_state);
                    self.lower_breakable_body(
                        body,
                        brk,
                        cfg,
                        insts,
                        locals,
                        exec_cfg,
                        &mut body_state,
                    );
                    *exec_state = after;
                    self.sync_exec_state(*exec_state);
                } else {
                    let body = self.lower_nested(|s| {
                        s.sync_exec_state(body_state);
                        s.lower_structured_with_budget(
                            body,
                            cfg,
                            insts,
                            locals,
                            exec_cfg,
                            &mut body_state,
                        );
                    });
                    *exec_state = after;
                    self.sync_exec_state(*exec_state);
                    self.push_stmt(Statement::Loop {
                        body,
                        continuing: naga::Block::new(),
                        break_if: None,
                    });
                    // Like `StructuredNode::Loop`, a return-free `Breakable` reconverges cleanly.
                }
            }
            StructuredNode::SetSel(v) => {
                if let Some(sel) = locals.sel {
                    let v = self.lit_u32(*v);
                    self.store_local(sel, v);
                }
            }
            StructuredNode::IfSel { value, then_branch } => {
                let Some(sel) = locals.sel else {
                    return;
                };
                if crate::rdna2_cfg::cascade_opt::is_branchless_sel_clear(*value, then_branch) {
                    let cur = self.load_local(sel);
                    let want = self.lit_u32(*value);
                    let is_target = self.emit_bin(BinaryOperator::Equal, cur, want);
                    let zero = self.lit_u32(0);
                    let next = self.emit_select(is_target, zero, cur);
                    self.store_local(sel, next);
                    return;
                }
                let cur = self.load_local(sel);
                let want = self.lit_u32(*value);
                let op = if *value == 0 {
                    BinaryOperator::NotEqual
                } else {
                    BinaryOperator::Equal
                };
                let condition = self.emit_bin(op, cur, want);
                let entry_state = *exec_state;
                let mut then_state = entry_state;
                let mut then_terminated = false;
                let accept = self.lower_nested(|s| {
                    s.sync_exec_state(then_state);
                    s.lower_structured_with_budget(
                        then_branch,
                        cfg,
                        insts,
                        locals,
                        exec_cfg,
                        &mut then_state,
                    );
                    then_terminated = s.body_terminated();
                });
                *exec_state = if then_terminated {
                    entry_state
                } else {
                    entry_state.meet(then_state)
                };
                self.sync_exec_state(*exec_state);
                self.push_stmt(Statement::If {
                    condition,
                    accept,
                    reject: naga::Block::new(),
                });
            }
            StructuredNode::Break => self.push_stmt(Statement::Break),
            StructuredNode::Continue => self.push_stmt(Statement::Continue),
            StructuredNode::Return => self.emit_stage_return(),
            StructuredNode::Dispatch {
                entry,
                blocks,
                max_iterations,
            } => {
                self.lower_dispatch(
                    *entry,
                    blocks,
                    *max_iterations,
                    shared_budget,
                    cfg,
                    insts,
                    exec_cfg,
                    exec_state,
                );
                // Like `StructuredNode::Loop`, a return-free `Dispatch` loop reconverges cleanly.
            }
        }
    }

    /// `if (guard >= max) { break; } guard = guard + 1u;`
    pub(super) fn emit_iteration_guard(&mut self, guard: Handle<LocalVariable>, max: u32) {
        let g = self.load_local(guard);
        let limit = self.lit_u32(max);
        let done = self.emit_bin(BinaryOperator::GreaterEqual, g, limit);
        let mut brk = naga::Block::new();
        brk.push(Statement::Break, Span::UNDEFINED);
        self.push_stmt(Statement::If {
            condition: done,
            accept: brk,
            reject: naga::Block::new(),
        });
        let one = self.lit_u32(1);
        let next = self.emit_bin(BinaryOperator::Add, g, one);
        self.store_local(guard, next);
    }

    /// Edge to `target` inside a dispatcher: program exit returns, member blocks set the
    /// program counter, anything else leaves the dispatcher.
    pub(super) fn dispatch_transfer(
        &mut self,
        target: BlockId,
        members: &BTreeSet<BlockId>,
        pc: Handle<LocalVariable>,
        cfg: &ControlFlowGraph,
    ) {
        if Some(target) == cfg.exit_block {
            self.emit_stage_return();
        } else {
            let next = if members.contains(&target) {
                u32::try_from(target).unwrap_or(DISPATCH_EXIT_PC)
            } else {
                DISPATCH_EXIT_PC
            };
            let v = self.lit_u32(next);
            self.store_local(pc, v);
        }
    }

    /// Bounded `loop { switch (pc) { ... } }` fallback for irreducible regions.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_dispatch(
        &mut self,
        entry: BlockId,
        blocks: &[BlockId],
        max_iterations: u32,
        shared_budget: Option<Handle<LocalVariable>>,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        exec_cfg: &ExecCfgAnalysis,
        exec_state: &mut ExecFlowState,
    ) {
        let members: BTreeSet<BlockId> = blocks
            .iter()
            .copied()
            .filter(|&b| {
                b < cfg.blocks.len() && u32::try_from(b).is_ok_and(|v| v != DISPATCH_EXIT_PC)
            })
            .collect();
        let pc = self.new_cf_local("_pg6_pc");
        let entry_pc = if members.contains(&entry) {
            u32::try_from(entry).unwrap_or(DISPATCH_EXIT_PC)
        } else {
            DISPATCH_EXIT_PC
        };
        let v = self.lit_u32(entry_pc);
        self.store_local(pc, v);
        let local_iter = if shared_budget.is_none() || max_iterations < STRUCTURED_LOOP_MAX_ITERATIONS
        {
            let iter = self.new_cf_local("_pg6_iter");
            let zero = self.lit_u32(0);
            self.store_local(iter, zero);
            Some(iter)
        } else {
            None
        };

        let entry_known_one = exec_state.exec_known_one;
        let summary = summarize_blocks_exec_effects(blocks, cfg, insts);
        let body = self.lower_nested(|s| {
            if let Some(budget) = shared_budget {
                s.emit_iteration_guard(budget, STRUCTURED_LOOP_MAX_ITERATIONS);
            }
            if let Some(iter) = local_iter {
                s.emit_iteration_guard(iter, max_iterations);
            }
            // Load `cur` and `exit` before lowering cases so `cur` dominates both the lockstep
            // `subgroupMin(cur)` guard and the switch selector.
            let cur = s.load_local(pc);
            let exit = s.lit_u32(DISPATCH_EXIT_PC);
            let mut cases = Vec::with_capacity(members.len() + 1);
            for &id in &members {
                let Some(block) = cfg.blocks.get(id) else {
                    continue;
                };
                let terminator = block.terminator;
                let case_body = s.lower_nested(|s| {
                    let mut case_state = exec_cfg.block_in(id);
                    if dispatch_block_entry_exec_known_one(
                        id,
                        entry,
                        entry_known_one,
                        s.subgroups_active(),
                        cfg,
                    ) {
                        case_state.exec_known_one = true;
                    }
                    s.sync_exec_state(case_state);
                    let no_ngg_barriers = BTreeSet::new();
                    s.lower_basic_block(
                        id,
                        cfg,
                        insts,
                        &no_ngg_barriers,
                        exec_cfg,
                        &mut case_state,
                        false,
                    );
                    if s.body_terminated() {
                        return;
                    }
                    match terminator {
                        Terminator::End => s.emit_stage_return(),
                        Terminator::Fallthrough(t) | Terminator::Branch(t) => {
                            s.dispatch_transfer(t, &members, pc, cfg);
                        }
                        Terminator::CondBranch {
                            kind,
                            target,
                            fallthrough,
                        } => {
                            let condition = s.branch_condition(kind);
                            let accept =
                                s.lower_nested(|s| s.dispatch_transfer(target, &members, pc, cfg));
                            let reject = s.lower_nested(|s| {
                                s.dispatch_transfer(fallthrough, &members, pc, cfg);
                            });
                            s.push_stmt(Statement::If {
                                condition,
                                accept,
                                reject,
                            });
                        }
                    }
                });
                cases.push(SwitchCase {
                    value: SwitchValue::U32(u32::try_from(id).unwrap_or(DISPATCH_EXIT_PC)),
                    body: case_body,
                    fall_through: false,
                });
            }
            let mut default_body = naga::Block::new();
            let exit_def = s.lit_u32(DISPATCH_EXIT_PC);
            let ptr = s.raw_expr(Expression::LocalVariable(pc));
            default_body.push(
                Statement::Store {
                    pointer: ptr,
                    value: exit_def,
                },
                Span::UNDEFINED,
            );
            cases.push(SwitchCase {
                value: SwitchValue::Default,
                body: default_body,
                fall_through: false,
            });
            emit_dispatch_switch_body(s, cur, exit, cases);
        });
        *exec_state = ExecFlowState {
            exec_known_one: if summary.modifies_exec {
                false
            } else {
                exec_state.exec_known_one
            },
            sgpr_known_one_mask: exec_state.sgpr_known_one_mask & !summary.clobbered_sgpr_mask,
            sgpr_const_mask: exec_state.sgpr_const_mask & !summary.clobbered_sgpr_mask,
        };
        self.sync_exec_state(*exec_state);
        self.push_stmt(Statement::Loop {
            body,
            continuing: naga::Block::new(),
            break_if: None,
        });
    }

    // -- Finalize function & module --

    pub(super) fn finish(
        mut self,
        entry_name: String,
    ) -> (
        Module,
        usize,
        usize,
        Vec<String>,
        Vec<String>,
        Vec<WgslBindingInfo>,
        BTreeSet<(u32, u32)>,
        BTreeSet<(u32, u32)>,
        usize,
        usize,
    ) {
        // Emit stage return statement (unless structured lowering already ended the body
        // with one).
        if !self.body_terminated() {
            self.emit_stage_return();
        }

        let (naga_stage, workgroup_size) = match self.stage {
            ShaderStage::Vertex => (NagaStage::Vertex, [0, 0, 0]),
            ShaderStage::Fragment => (NagaStage::Fragment, [0, 0, 0]),
            ShaderStage::Compute => {
                let wg = if self.flatten_subgroup_workgroup() {
                    let flat = self.workgroup_size[0]
                        .max(1)
                        .saturating_mul(self.workgroup_size[1].max(1))
                        .saturating_mul(self.workgroup_size[2].max(1));
                    [flat, 1, 1]
                } else {
                    self.workgroup_size
                };
                (NagaStage::Compute, wg)
            }
        };

        self.module.entry_points.push(EntryPoint {
            name: entry_name,
            stage: naga_stage,
            early_depth_test: None,
            workgroup_size,
            workgroup_size_overrides: None,
            function: self.func,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });

        (
            self.module,
            self.translated_op_count,
            self.unsupported_op_count,
            self.unsupported_comments,
            self.note_comments,
            self.emitted_bindings,
            self.atomic_only_slots,
            self.bounded_only_stex_slots,
            self.cbv_merged_into_storage,
            self.uniform_promoted_to_storage,
        )
    }
}

/// Function-scope control-flow locals shared by every structured construct.
#[derive(Clone, Copy)]
pub(super) struct CfLocals<'a> {
    /// Shared loop iteration budget (when the tree has more than one loop).
    pub(super) budget: Option<Handle<LocalVariable>>,
    /// Multi-level exit selector (when the tree uses one).
    pub(super) sel: Option<Handle<LocalVariable>>,
    /// GFX10.3 NGG `MSG_GS_ALLOC_REQ` dummy-export handshake `s_barrier` instruction indices.
    pub(super) ngg_handshake_barriers: &'a BTreeSet<usize>,
    /// `true` inside a flattened top-level `Execnz` wave-reduction subtree where `exec_mask` may
    /// be `0u` on inactive lanes (disables `exec_cfg.block_in` known-1 assumption).
    pub(super) flattened_exec: bool,
    /// `true` inside a provably workgroup-uniform `if` where `func.body` only holds the current
    /// arm's statements rather than the full function entry prefix.
    pub(super) in_uniform_if: bool,
}
