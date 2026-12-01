
use naga::{
    AtomicFunction, BinaryOperator, Expression, GlobalVariable, Handle, MathFunction,
    PredeclaredType, Scalar, ScalarKind, Span, Statement, SwitchCase, SwitchValue,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2SwizzleMode, decode_ds_swizzle_offset};

use super::ir_state::{CbvGlobalTarget, IrEmitter};
use super::isa_helpers::{
    BufferAtomicOp, CbvKey, ChoiceWrite, DsAtomicOp, DsLdsOp, ResourceKey, StorageBufOpKind,
    StorageDispatch, VertexInputMode, checked_sgpr_reg, checked_vgpr_reg, ds_lds_op,
    mtbuf_load_components, mtbuf_storage_op, mubuf_atomic_op, mubuf_load_components,
    mubuf_storage_op, smem_load_dword_count,
};
use super::plan::vertex_fetch_slot;
use super::types::LDS_WORKGROUP_INDEX_MASK;

impl IrEmitter {
    pub(super) fn translate_smem(
        &mut self,
        inst_idx: usize,
        op: u8,
        sdata: u8,
        sbase: u8,
        soffset: u8,
        byte_offset: i32,
    ) -> bool {
        if let Some(write_len) = self.choice_def_writes.get(&inst_idx).map(Vec::len) {
            for i in 0..write_len {
                let (choice_id, write) = self.choice_def_writes[&inst_idx][i];
                if let Some(&sel_local) = self.choice_sel_locals.get(choice_id) {
                    let val = match write {
                        ChoiceWrite::Const(arm) => self.lit_u32(arm),
                        ChoiceWrite::CopySgpr(reg) => self.load_sgpr_u32(reg),
                    };
                    self.store_local(sel_local, val);
                }
            }
        }
        if self.vsharp_fetch_insts.contains(&inst_idx) {
            return true;
        }
        if let Some(dwords) = self.rodata_smem_const_loads.get(&inst_idx).cloned() {
            for (k, word) in dwords.into_iter().enumerate() {
                if let Some(dst_reg) = checked_sgpr_reg(sdata, k as u8) {
                    let lit = self.lit_u32(word);
                    self.store_sgpr_u32(dst_reg, lit);
                }
            }
            return true;
        }
        if let Some(&pool_id) = self.rodata_smem_pool_loads.get(&inst_idx)
            && let Some(count) = smem_load_dword_count(op)
            && let Some(&(pool_global, pool_len)) = self.rodata_pool_globals.get(pool_id)
        {
            let has_dynamic_offset = soffset <= 105 || soffset == 124;
            let base_word = if has_dynamic_offset {
                let s_off = if soffset == 124 {
                    self.load_m0()
                } else {
                    self.load_sgpr_u32(soffset)
                };
                let imm_off = self.lit_u32(byte_offset as u32);
                let byte_sum = self.emit_bin(BinaryOperator::Add, s_off, imm_off);
                let two = self.lit_u32(2);
                self.emit_bin(BinaryOperator::ShiftRight, byte_sum, two)
            } else {
                let static_w = if byte_offset > 0 {
                    (byte_offset as u32) / 4
                } else {
                    0
                };
                self.lit_u32(static_w)
            };
            let pool_ptr = self.raw_expr(Expression::GlobalVariable(pool_global));
            let len_lit = self.lit_u32(pool_len);
            let max_lit = self.lit_u32(pool_len.saturating_sub(1));
            let zero = self.lit_u32(0);
            for k in 0..count {
                let Some(dst_reg) = checked_sgpr_reg(sdata, k) else {
                    break;
                };
                let idx_k = if k == 0 {
                    base_word
                } else {
                    let k_lit = self.lit_u32(u32::from(k));
                    self.emit_bin(BinaryOperator::Add, base_word, k_lit)
                };
                let safe_idx = self.emit_expr(Expression::Math {
                    fun: MathFunction::Min,
                    arg: idx_k,
                    arg1: Some(max_lit),
                    arg2: None,
                    arg3: None,
                });
                let elem_ptr = self.emit_expr(Expression::Access {
                    base: pool_ptr,
                    index: safe_idx,
                });
                let loaded = self.emit_expr(Expression::Load { pointer: elem_ptr });
                let in_bounds = self.emit_bin(BinaryOperator::Less, idx_k, len_lit);
                let val = self.emit_expr(Expression::Select {
                    condition: in_bounds,
                    accept: loaded,
                    reject: zero,
                });
                self.store_sgpr_u32(dst_reg, val);
            }
            return true;
        }
        // s_gl1_inv / s_dcache_inv / s_atc_probe / s_atc_probe_buffer: cache/probe hints (no-op)
        if matches!(op, 0x20 | 0x21 | 0x26 | 0x27) {
            return true;
        }
        let Some(count) = smem_load_dword_count(op) else {
            return false;
        };
        let cbv_key = self
            .indirect_smem_cbv_keys
            .get(&inst_idx)
            .copied()
            .unwrap_or(CbvKey {
                base_sbase: sbase,
                user_sgpr: None,
                table_offset: None,
                dynamic_heap: None,
                cbv_indexed_heap: None,
                lane_indexed_heap: None,
            });
        let has_dynamic_offset = soffset <= 105 || soffset == 124;
        let cb_target = if has_dynamic_offset
            && let Some(&buf_global) = self.cb_dynamic_storage_globals.get(&cbv_key)
        {
            CbvGlobalTarget::Storage { global: buf_global }
        } else {
            let Some(&t) = self.cb_globals.get(&cbv_key) else {
                return false;
            };
            t
        };
        let base_word_dyn = if has_dynamic_offset {
            let s_off = if soffset == 124 {
                self.load_m0()
            } else {
                self.load_sgpr_u32(soffset)
            };
            let imm_off = self.lit_u32(byte_offset as u32);
            let byte_sum = self.emit_expr(Expression::Binary {
                op: BinaryOperator::Add,
                left: s_off,
                right: imm_off,
            });
            let two = self.lit_u32(2);
            Some(self.emit_expr(Expression::Binary {
                op: BinaryOperator::ShiftRight,
                left: byte_sum,
                right: two,
            }))
        } else {
            None
        };

        let static_base_word = if byte_offset > 0 {
            (byte_offset as u32) / 4
        } else {
            0
        };

        match cb_target {
            CbvGlobalTarget::Uniform {
                global: cb_global,
                vec4_count: cb_vec4_count,
            } => {
                let total_dwords = cb_vec4_count.max(1).saturating_mul(4);
                let is_buffer_load = matches!(op, 0x08..=0x0C);
                let cb_ptr = self.raw_expr(Expression::GlobalVariable(cb_global));
                let data_ptr = self.emit_expr(Expression::AccessIndex {
                    base: cb_ptr,
                    index: 0,
                });
                let mut cached_static_vec: Option<(u32, Handle<Expression>)> = None;
                let dyn_lits = base_word_dyn.map(|_| {
                    (
                        self.lit_u32(total_dwords),
                        self.lit_u32(total_dwords - 1),
                        self.lit_u32(0),
                        self.lit_u32(2),
                        self.lit_u32(3),
                    )
                });

                for k in 0..count {
                    let Some(dst_reg) = checked_sgpr_reg(sdata, k) else {
                        break;
                    };
                    let elem_val = if let (
                        Some(base_w),
                        Some((total_lit, max_word_lit, zero, two, three)),
                    ) = (base_word_dyn, dyn_lits)
                    {
                        let raw_word = if k == 0 {
                            base_w
                        } else {
                            let k_lit = self.lit_u32(u32::from(k));
                            self.emit_bin(BinaryOperator::Add, base_w, k_lit)
                        };
                        if is_buffer_load {
                            // Exact RDNA2 V# OOB-zero semantics when a dynamic `s_buffer_load*`
                            // remains on a fixed-size uniform fallback (e.g. stage at the
                            // 16-storage-buffer ceiling): never wrap modulo `total_dwords`, which
                            // aliases out-of-range offsets back to dword 0 and corrupts loop bounds.
                            let in_bounds = self.emit_bin(BinaryOperator::Less, raw_word, total_lit);
                            let safe_word = self.emit_expr(Expression::Math {
                                fun: MathFunction::Min,
                                arg: raw_word,
                                arg1: Some(max_word_lit),
                                arg2: None,
                                arg3: None,
                            });
                            let vec_idx = self.emit_bin(BinaryOperator::ShiftRight, safe_word, two);
                            let comp_idx = self.emit_bin(BinaryOperator::And, safe_word, three);
                            let vec_ptr = self.emit_expr(Expression::Access {
                                base: data_ptr,
                                index: vec_idx,
                            });
                            let vec_val = self.emit_expr(Expression::Load { pointer: vec_ptr });
                            let loaded = self.emit_expr(Expression::Access {
                                base: vec_val,
                                index: comp_idx,
                            });
                            self.emit_select(in_bounds, loaded, zero)
                        } else {
                            let bounded_word =
                                self.emit_bin(BinaryOperator::Modulo, raw_word, total_lit);
                            let vec_idx =
                                self.emit_bin(BinaryOperator::ShiftRight, bounded_word, two);
                            let comp_idx = self.emit_bin(BinaryOperator::And, bounded_word, three);
                            let vec_ptr = self.emit_expr(Expression::Access {
                                base: data_ptr,
                                index: vec_idx,
                            });
                            let vec_val = self.emit_expr(Expression::Load { pointer: vec_ptr });
                            self.emit_expr(Expression::Access {
                                base: vec_val,
                                index: comp_idx,
                            })
                        }
                    } else {
                        let word_idx =
                            (static_base_word.saturating_add(u32::from(k))) % total_dwords;
                        let vec_idx = word_idx / 4;
                        let comp_idx = word_idx % 4;
                        let vec_val = match cached_static_vec {
                            Some((cached_idx, handle)) if cached_idx == vec_idx => handle,
                            _ => {
                                let vec_ptr = self.emit_expr(Expression::AccessIndex {
                                    base: data_ptr,
                                    index: vec_idx,
                                });
                                let loaded = self.emit_expr(Expression::Load { pointer: vec_ptr });
                                cached_static_vec = Some((vec_idx, loaded));
                                loaded
                            }
                        };
                        self.emit_expr(Expression::AccessIndex {
                            base: vec_val,
                            index: comp_idx,
                        })
                    };

                    self.store_sgpr_u32(dst_reg, elem_val);
                }
            }
            CbvGlobalTarget::Storage { global: buf_global } => {
                let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
                let buf_len = self.emit_expr(Expression::ArrayLength(buf_ptr));
                let one = self.lit_u32(1);
                let clamped_len = self.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: buf_len,
                    arg1: Some(one),
                    arg2: None,
                    arg3: None,
                });
                let max_idx = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: clamped_len,
                    right: one,
                });

                let zero = self.lit_u32(0);
                for k in 0..count {
                    let Some(dst_reg) = checked_sgpr_reg(sdata, k) else {
                        break;
                    };
                    let word_idx = if let Some(base_w) = base_word_dyn {
                        if k == 0 {
                            base_w
                        } else {
                            let k_lit = self.lit_u32(u32::from(k));
                            self.emit_expr(Expression::Binary {
                                op: BinaryOperator::Add,
                                left: base_w,
                                right: k_lit,
                            })
                        }
                    } else {
                        self.lit_u32(static_base_word.saturating_add(u32::from(k)))
                    };
                    let in_bounds = self.emit_bin(BinaryOperator::Less, word_idx, buf_len);
                    let safe_idx = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: word_idx,
                        arg1: Some(max_idx),
                        arg2: None,
                        arg3: None,
                    });
                    let elem_ptr = self.emit_expr(Expression::Access {
                        base: buf_ptr,
                        index: safe_idx,
                    });
                    let raw_val = self.emit_expr(Expression::Load { pointer: elem_ptr });
                    let elem_val = self.emit_select(in_bounds, raw_val, zero);
                    self.store_sgpr_u32(dst_reg, elem_val);
                }
            }
        }

        true
    }


    // -- MUBUF / MTBUF vertex attribute fetch & storage buffer load/store helpers --

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_mubuf_or_mtbuf(
        &mut self,
        inst_idx: usize,
        is_mtbuf: bool,
        op: u8,
        format: u8,
        byte_offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> bool {
        if self.stage == ShaderStage::Vertex && !self.vertex_storage_buf_insts.contains(&inst_idx) {
            let vb_slot = self.vertex_fetch_vb_slots.get(&inst_idx).copied().unwrap_or(0);
            return self.translate_vertex_buf_fetch(
                vb_slot,
                is_mtbuf,
                op,
                format,
                byte_offset,
                vdata,
            );
        }
        if !is_mtbuf && mubuf_atomic_op(op).is_some() {
            return self.translate_storage_buf_atomic(
                inst_idx,
                op,
                byte_offset,
                offen,
                idxen,
                glc,
                vaddr,
                vdata,
                srsrc,
                soffset,
            );
        }
        self.translate_storage_buf_op(
            inst_idx,
            is_mtbuf,
            op,
            byte_offset,
            offen,
            idxen,
            vaddr,
            vdata,
            srsrc,
            soffset,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_storage_buf_byte_addr(
        &mut self,
        stride: u32,
        byte_offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        soffset: u8,
    ) -> Handle<Expression> {
        // Compute effective byte address: vaddr_contrib + soffset + imm_offset
        let mut byte_addr: Option<Handle<Expression>> = None;
        if offen && idxen {
            let idx_f = self.load_vgpr_f32(vaddr);
            let idx_u = self.bitcast_f32_to_u32(idx_f);
            let stride_lit = self.lit_u32(stride);
            let idx_bytes = self.emit_expr(Expression::Binary {
                op: BinaryOperator::Multiply,
                left: idx_u,
                right: stride_lit,
            });
            let off_f = self.load_vgpr_offset_f32(vaddr, 1);
            let off_u = self.bitcast_f32_to_u32(off_f);
            let sum = self.emit_expr(Expression::Binary {
                op: BinaryOperator::Add,
                left: idx_bytes,
                right: off_u,
            });
            byte_addr = Some(sum);
        } else if offen {
            let off_f = self.load_vgpr_f32(vaddr);
            byte_addr = Some(self.bitcast_f32_to_u32(off_f));
        } else if idxen {
            let idx_f = self.load_vgpr_f32(vaddr);
            let idx_u = self.bitcast_f32_to_u32(idx_f);
            if stride == 1 {
                byte_addr = Some(idx_u);
            } else {
                let stride_lit = self.lit_u32(stride);
                byte_addr = Some(self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: idx_u,
                    right: stride_lit,
                }));
            }
        }

        let soff_expr = if soffset <= 105 {
            Some(self.load_sgpr_u32(soffset))
        } else if soffset == 124 {
            Some(self.load_m0())
        } else if (129..=208).contains(&soffset) {
            Some(self.read_src_u32(u16::from(soffset), None))
        } else {
            None
        };
        if let Some(se) = soff_expr {
            byte_addr = Some(match byte_addr {
                Some(cur) => self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: cur,
                    right: se,
                }),
                None => se,
            });
        }

        if byte_offset != 0 {
            let imm = self.lit_u32(u32::from(byte_offset));
            byte_addr = Some(match byte_addr {
                Some(cur) => self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: cur,
                    right: imm,
                }),
                None => imm,
            });
        }

        byte_addr.unwrap_or_else(|| self.lit_u32(0))
    }

    #[allow(clippy::too_many_arguments)]
    fn translate_storage_buf_atomic(
        &mut self,
        inst_idx: usize,
        op: u8,
        byte_offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> bool {
        if self.stage == ShaderStage::Vertex {
            return false;
        }
        let Some(atomic_op) = mubuf_atomic_op(op) else {
            return false;
        };
        let (two_way_dispatch, bounded_dispatch, key) =
            match self.inst_storage_buf_dispatches.get(&inst_idx) {
                Some(StorageDispatch::TwoWayChoice { choice_id, keys }) => {
                    (Some((*choice_id, *keys)), None, keys[0])
                }
                Some(StorageDispatch::BoundedIndexed { choice_id, keys }) => (
                    None,
                    (!keys.is_empty()).then_some((*choice_id, keys.len())),
                    keys.first().copied().unwrap_or(ResourceKey::RawSlot(srsrc)),
                ),
                None => (
                    None,
                    None,
                    self.inst_storage_buf_keys
                        .get(&inst_idx)
                        .copied()
                        .unwrap_or(ResourceKey::RawSlot(srsrc)),
                ),
            };
        let Some(&(buf_global, writable, is_atomic)) = self.storage_buf_globals.get(&key) else {
            return false;
        };
        if !writable || !is_atomic {
            return false;
        }

        let eff_byte_addr =
            self.emit_storage_buf_byte_addr(4, byte_offset, offen, idxen, vaddr, soffset);
        let two = self.lit_u32(2);
        let base_dword = self.emit_expr(Expression::Binary {
            op: BinaryOperator::ShiftRight,
            left: eff_byte_addr,
            right: two,
        });

        let src_f = self.load_vgpr_f32(vdata);
        let src_val = self.bitcast_f32_to_u32(src_f);
        let cmp_val = if atomic_op == BufferAtomicOp::CmpSwap {
            let cmp_f = self.load_vgpr_offset_f32(vdata, 1);
            Some(self.bitcast_f32_to_u32(cmp_f))
        } else {
            None
        };

        let emit_atomic_on_global = |s: &mut Self, g: Handle<GlobalVariable>| {
            let ptr = s.raw_expr(Expression::GlobalVariable(g));
            let len = s.emit_expr(Expression::ArrayLength(ptr));
            let in_bounds = s.emit_bin(BinaryOperator::Less, base_dword, len);
            let accept = s.lower_nested(|s| {
                let elem_ptr = s.emit_expr(Expression::Access {
                    base: ptr,
                    index: base_dword,
                });
                match atomic_op {
                    BufferAtomicOp::CmpSwap => {
                        let cmp = cmp_val.unwrap_or_else(|| s.lit_u32(0));
                        let cmp_ty = s.module.generate_predeclared_type(
                            PredeclaredType::AtomicCompareExchangeWeakResult(Scalar::U32),
                        );
                        let res = s.raw_expr(Expression::AtomicResult {
                            ty: cmp_ty,
                            comparison: true,
                        });
                        s.push_stmt(Statement::Atomic {
                            pointer: elem_ptr,
                            fun: AtomicFunction::Exchange { compare: Some(cmp) },
                            value: src_val,
                            result: Some(res),
                        });
                        if glc {
                            let old_val = s.emit_expr(Expression::AccessIndex {
                                base: res,
                                index: 0,
                            });
                            s.store_vgpr_u32(vdata, old_val);
                        }
                    }
                    other => {
                        let fun = match other {
                            BufferAtomicOp::Swap => AtomicFunction::Exchange { compare: None },
                            BufferAtomicOp::Add => AtomicFunction::Add,
                            BufferAtomicOp::Sub => AtomicFunction::Subtract,
                            BufferAtomicOp::UMin => AtomicFunction::Min,
                            BufferAtomicOp::UMax => AtomicFunction::Max,
                            BufferAtomicOp::And => AtomicFunction::And,
                            BufferAtomicOp::Or => AtomicFunction::InclusiveOr,
                            BufferAtomicOp::Xor => AtomicFunction::ExclusiveOr,
                            BufferAtomicOp::CmpSwap => unreachable!(),
                        };
                        let res = s.raw_expr(Expression::AtomicResult {
                            ty: s.types.u32_ty,
                            comparison: false,
                        });
                        s.push_stmt(Statement::Atomic {
                            pointer: elem_ptr,
                            fun,
                            value: src_val,
                            result: Some(res),
                        });
                        if glc {
                            s.store_vgpr_u32(vdata, res);
                        }
                    }
                }
            });
            let reject = if glc {
                s.lower_nested(|s| {
                    let zero = s.lit_u32(0);
                    s.store_vgpr_u32(vdata, zero);
                })
            } else {
                naga::Block::new()
            };
            s.push_stmt(Statement::If {
                condition: in_bounds,
                accept,
                reject,
            });
        };

        if let Some((choice_id, keys)) = two_way_dispatch
            && let Some(&sel_local) = self.choice_sel_locals.get(choice_id)
            && let (Some(&(g0, true, true)), Some(&(g1, true, true))) = (
                self.storage_buf_globals.get(&keys[0]),
                self.storage_buf_globals.get(&keys[1]),
            )
        {
            let sel = self.load_local(sel_local);
            let zero = self.lit_u32(0);
            let cond = self.emit_bin(BinaryOperator::Equal, sel, zero);
            let accept = self.lower_nested(|s| emit_atomic_on_global(s, g0));
            let reject = self.lower_nested(|s| emit_atomic_on_global(s, g1));
            self.push_stmt(Statement::If {
                condition: cond,
                accept,
                reject,
            });
            return true;
        }
        if let Some((choice_id, len)) = bounded_dispatch
            && let Some(&sel_local) = self.choice_sel_locals.get(choice_id)
        {
            let selector = self.load_local(sel_local);
            let mut cases = Vec::with_capacity(len + 1);
            for k in 0..len {
                let arm_key = match &self.inst_storage_buf_dispatches[&inst_idx] {
                    StorageDispatch::BoundedIndexed { keys, .. } => keys[k],
                    _ => unreachable!(),
                };
                let body = if let Some(&(g, true, true)) = self.storage_buf_globals.get(&arm_key) {
                    self.lower_nested(|s| emit_atomic_on_global(s, g))
                } else {
                    naga::Block::new()
                };
                cases.push(SwitchCase {
                    value: SwitchValue::U32(k as u32),
                    body,
                    fall_through: false,
                });
            }
            let default_body = if glc {
                self.lower_nested(|s| {
                    let zero = s.lit_u32(0);
                    s.store_vgpr_u32(vdata, zero);
                })
            } else {
                naga::Block::new()
            };
            cases.push(SwitchCase {
                value: SwitchValue::Default,
                body: default_body,
                fall_through: false,
            });
            self.push_stmt(Statement::Switch { selector, cases });
            return true;
        }

        emit_atomic_on_global(self, buf_global);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_storage_buf_op(
        &mut self,
        inst_idx: usize,
        is_mtbuf: bool,
        op: u8,
        byte_offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> bool {
        let Some(buf_op) = (if is_mtbuf {
            mtbuf_storage_op(op)
        } else {
            mubuf_storage_op(op)
        }) else {
            return false;
        };
        let rodata_pool = if !buf_op.is_store() {
            self.rodata_buf_loads
                .get(&inst_idx)
                .and_then(|&pool_id| self.rodata_pool_globals.get(pool_id).copied())
        } else {
            None
        };
        let (two_way_dispatch, bounded_dispatch, buf_global) = if let Some((pool_global, _)) =
            rodata_pool
        {
            (None, None, pool_global)
        } else {
            let (two_way_dispatch, bounded_dispatch, key) = if buf_op.is_store() {
                match self.inst_storage_buf_dispatches.get(&inst_idx) {
                    Some(StorageDispatch::TwoWayChoice { choice_id, keys }) => {
                        (Some((*choice_id, *keys)), None, keys[0])
                    }
                    Some(StorageDispatch::BoundedIndexed { choice_id, keys }) => (
                        None,
                        (!keys.is_empty()).then_some((*choice_id, keys.len())),
                        keys.first().copied().unwrap_or(ResourceKey::RawSlot(srsrc)),
                    ),
                    None => (
                        None,
                        None,
                        self.inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(srsrc)),
                    ),
                }
            } else {
                (
                    None,
                    None,
                    self.inst_storage_buf_keys
                        .get(&inst_idx)
                        .copied()
                        .unwrap_or(ResourceKey::RawSlot(srsrc)),
                )
            };
            let Some(&(buf_global, writable, _)) = self.storage_buf_globals.get(&key) else {
                return false;
            };
            if buf_op.is_store() && !writable {
                return false;
            }
            (two_way_dispatch, bounded_dispatch, buf_global)
        };

        let eff_byte_addr = self.emit_storage_buf_byte_addr(
            buf_op.elem_stride_bytes(),
            byte_offset,
            offen,
            idxen,
            vaddr,
            soffset,
        );
        let two = self.lit_u32(2);
        let base_dword = self.emit_expr(Expression::Binary {
            op: BinaryOperator::ShiftRight,
            left: eff_byte_addr,
            right: two,
        });

        // Emit TwoWayChoice / BoundedIndexed stores before computing `buf_global` length so we
        // never emit a dead `arrayLength` expression for `buf_global`.
        if let StorageBufOpKind::StoreDwords(comps) = buf_op
            && (two_way_dispatch.is_some() || bounded_dispatch.is_some())
        {
            let mut vals = [None; 4];
            let n = usize::from(comps.min(4));
            let emit_arm = |s: &mut Self, g: Handle<GlobalVariable>, vals: &[Option<Handle<Expression>>; 4]| {
                let ptr = s.raw_expr(Expression::GlobalVariable(g));
                let len = s.emit_expr(Expression::ArrayLength(ptr));
                let one_l = s.lit_u32(1);
                let cl = s.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: len,
                    arg1: Some(one_l),
                    arg2: None,
                    arg3: None,
                });
                let max_i = s.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: cl,
                    right: one_l,
                });
                for (k, &vu) in vals.iter().take(n).enumerate() {
                    let Some(vu) = vu else { continue };
                    let idx_k = if k == 0 {
                        base_dword
                    } else {
                        let k_lit = s.lit_u32(k as u32);
                        s.emit_expr(Expression::Binary {
                            op: BinaryOperator::Add,
                            left: base_dword,
                            right: k_lit,
                        })
                    };
                    let safe_idx = s.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: idx_k,
                        arg1: Some(max_i),
                        arg2: None,
                        arg3: None,
                    });
                    let elem_ptr = s.emit_expr(Expression::Access {
                        base: ptr,
                        index: safe_idx,
                    });
                    s.func.body.push(
                        Statement::Store {
                            pointer: elem_ptr,
                            value: vu,
                        },
                        Span::UNDEFINED,
                    );
                }
            };
            if let Some((choice_id, keys)) = two_way_dispatch
                && let Some(&sel_local) = self.choice_sel_locals.get(choice_id)
                && let (Some(&(g0, true, _)), Some(&(g1, true, _))) = (
                    self.storage_buf_globals.get(&keys[0]),
                    self.storage_buf_globals.get(&keys[1]),
                )
            {
                for (k, slot) in vals.iter_mut().enumerate().take(n) {
                    let vf = self.load_vgpr_offset_f32(vdata, k as u8);
                    *slot = Some(self.bitcast_f32_to_u32(vf));
                }
                let sel = self.load_local(sel_local);
                let zero = self.lit_u32(0);
                let cond = self.emit_bin(BinaryOperator::Equal, sel, zero);
                let accept = self.lower_nested(|s| emit_arm(s, g0, &vals));
                let reject = self.lower_nested(|s| emit_arm(s, g1, &vals));
                self.func.body.push(
                    Statement::If {
                        condition: cond,
                        accept,
                        reject,
                    },
                    Span::UNDEFINED,
                );
                return true;
            }
            if let Some((choice_id, len)) = bounded_dispatch
                && let Some(&sel_local) = self.choice_sel_locals.get(choice_id)
            {
                for (k, slot) in vals.iter_mut().enumerate().take(n) {
                    let vf = self.load_vgpr_offset_f32(vdata, k as u8);
                    *slot = Some(self.bitcast_f32_to_u32(vf));
                }
                let selector = self.load_local(sel_local);
                let mut cases = Vec::with_capacity(len + 1);
                for k in 0..len {
                    let arm_key = match &self.inst_storage_buf_dispatches[&inst_idx] {
                        StorageDispatch::BoundedIndexed { keys, .. } => keys[k],
                        _ => unreachable!(),
                    };
                    let body = if let Some(&(g, true, _)) = self.storage_buf_globals.get(&arm_key) {
                        self.lower_nested(|s| emit_arm(s, g, &vals))
                    } else {
                        naga::Block::new()
                    };
                    cases.push(SwitchCase {
                        value: SwitchValue::U32(k as u32),
                        body,
                        fall_through: false,
                    });
                }
                cases.push(SwitchCase {
                    value: SwitchValue::Default,
                    body: naga::Block::new(),
                    fall_through: false,
                });
                self.func.body.push(
                    Statement::Switch { selector, cases },
                    Span::UNDEFINED,
                );
                return true;
            }
        }

        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let (rodata_len_lit, max_idx) = if let Some((_, pool_len)) = rodata_pool {
            (
                Some(self.lit_u32(pool_len)),
                self.lit_u32(pool_len.saturating_sub(1)),
            )
        } else {
            let buf_len = self.emit_expr(Expression::ArrayLength(buf_ptr));
            let one = self.lit_u32(1);
            let clamped_len = self.emit_expr(Expression::Math {
                fun: MathFunction::Max,
                arg: buf_len,
                arg1: Some(one),
                arg2: None,
                arg3: None,
            });
            let max_i = self.emit_expr(Expression::Binary {
                op: BinaryOperator::Subtract,
                left: clamped_len,
                right: one,
            });
            (None, max_i)
        };
        let load_word = |s: &mut Self, idx: Handle<Expression>| -> Handle<Expression> {
            let safe_idx = s.emit_expr(Expression::Math {
                fun: MathFunction::Min,
                arg: idx,
                arg1: Some(max_idx),
                arg2: None,
                arg3: None,
            });
            let elem_ptr = s.emit_expr(Expression::Access {
                base: buf_ptr,
                index: safe_idx,
            });
            let word = s.emit_expr(Expression::Load { pointer: elem_ptr });
            if let Some(len_lit) = rodata_len_lit {
                let in_bounds = s.emit_bin(BinaryOperator::Less, idx, len_lit);
                let zero = s.lit_u32(0);
                s.emit_expr(Expression::Select {
                    condition: in_bounds,
                    accept: word,
                    reject: zero,
                })
            } else {
                word
            }
        };

        match buf_op {
            StorageBufOpKind::LoadUbyte | StorageBufOpKind::LoadSbyte => {
                let word = load_word(self, base_dword);
                let mask3 = self.lit_u32(3);
                let byte_lane = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: eff_byte_addr,
                    right: mask3,
                });
                let three = self.lit_u32(3);
                let bit_shift = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: byte_lane,
                    right: three,
                });
                let shifted = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: word,
                    right: bit_shift,
                });
                if buf_op == StorageBufOpKind::LoadUbyte {
                    let mask_ff = self.lit_u32(0xFF);
                    let val = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::And,
                        left: shifted,
                        right: mask_ff,
                    });
                    self.store_vgpr_u32(vdata, val);
                } else {
                    let s_raw = self.bitcast_u32_to_i32(shifted);
                    let sh24 = self.lit_u32(24);
                    let shl = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftLeft,
                        left: s_raw,
                        right: sh24,
                    });
                    let sext = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftRight,
                        left: shl,
                        right: sh24,
                    });
                    self.store_vgpr_i32(vdata, sext);
                }
                true
            }
            StorageBufOpKind::LoadUshort | StorageBufOpKind::LoadSshort => {
                let word = load_word(self, base_dword);
                let mask2 = self.lit_u32(2);
                let half_lane = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: eff_byte_addr,
                    right: mask2,
                });
                let three = self.lit_u32(3);
                let bit_shift = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: half_lane,
                    right: three,
                });
                let shifted = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: word,
                    right: bit_shift,
                });
                if buf_op == StorageBufOpKind::LoadUshort {
                    let mask_ffff = self.lit_u32(0xFFFF);
                    let val = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::And,
                        left: shifted,
                        right: mask_ffff,
                    });
                    self.store_vgpr_u32(vdata, val);
                } else {
                    let s_raw = self.bitcast_u32_to_i32(shifted);
                    let sh16 = self.lit_u32(16);
                    let shl = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftLeft,
                        left: s_raw,
                        right: sh16,
                    });
                    let sext = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftRight,
                        left: shl,
                        right: sh16,
                    });
                    self.store_vgpr_i32(vdata, sext);
                }
                true
            }
            StorageBufOpKind::LoadDwords(comps) => {
                let n = usize::from(comps.min(4));
                let mut loaded = [None; 4];
                for (k, slot) in loaded.iter_mut().enumerate().take(n) {
                    let idx_k = if k == 0 {
                        base_dword
                    } else {
                        let k_lit = self.lit_u32(k as u32);
                        self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Add,
                            left: base_dword,
                            right: k_lit,
                        })
                    };
                    *slot = Some(load_word(self, idx_k));
                }
                for (k, word) in loaded.into_iter().take(n).enumerate() {
                    if let Some(word) = word {
                        self.store_vgpr_offset_u32(vdata, k as u8, word);
                    }
                }
                true
            }
            StorageBufOpKind::StoreDwords(comps) => {
                for k in 0..comps {
                    let idx_k = if k == 0 {
                        base_dword
                    } else {
                        let k_lit = self.lit_u32(u32::from(k));
                        self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Add,
                            left: base_dword,
                            right: k_lit,
                        })
                    };
                    let safe_idx = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: idx_k,
                        arg1: Some(max_idx),
                        arg2: None,
                        arg3: None,
                    });
                    let elem_ptr = self.emit_expr(Expression::Access {
                        base: buf_ptr,
                        index: safe_idx,
                    });
                    let vf = self.load_vgpr_offset_f32(vdata, k);
                    let vu = self.bitcast_f32_to_u32(vf);
                    self.func.body.push(
                        Statement::Store {
                            pointer: elem_ptr,
                            value: vu,
                        },
                        Span::UNDEFINED,
                    );
                }
                true
            }
        }
    }

    // -- DS (LDS Workgroup Shared Memory) --

    pub(super) fn emit_compute_local_index(&mut self) -> Handle<Expression> {
        if self.stage != ShaderStage::Compute {
            return self.lit_u32(0);
        }
        if self.mesh_output.is_some() {
            return self.raw_expr(Expression::FunctionArgument(3));
        }
        let local_id = self.raw_expr(Expression::FunctionArgument(0));
        let lx = self.emit_expr(Expression::AccessIndex {
            base: local_id,
            index: 0,
        });
        let [wg_x, wg_y, wg_z] = self.workgroup_size;
        let mut idx = lx;
        if wg_y > 1 {
            let ly = self.emit_expr(Expression::AccessIndex {
                base: local_id,
                index: 1,
            });
            let wg_x_lit = self.lit_u32(wg_x.max(1));
            let y_part = self.emit_bin(BinaryOperator::Multiply, ly, wg_x_lit);
            idx = self.emit_bin(BinaryOperator::Add, idx, y_part);
        }
        if wg_z > 1 {
            let lz = self.emit_expr(Expression::AccessIndex {
                base: local_id,
                index: 2,
            });
            let wg_xy_lit = self.lit_u32(wg_x.max(1).saturating_mul(wg_y.max(1)));
            let z_part = self.emit_bin(BinaryOperator::Multiply, lz, wg_xy_lit);
            idx = self.emit_bin(BinaryOperator::Add, idx, z_part);
        }
        idx
    }

    pub(super) fn lds_masked_dword_index(
        &mut self,
        base_addr_u32: Handle<Expression>,
        byte_offset: u32,
    ) -> Handle<Expression> {
        let eff_addr = if byte_offset == 0 {
            base_addr_u32
        } else {
            let off_lit = self.lit_u32(byte_offset);
            self.emit_expr(Expression::Binary {
                op: BinaryOperator::Add,
                left: base_addr_u32,
                right: off_lit,
            })
        };
        let two = self.lit_u32(2);
        let dword_idx = self.emit_expr(Expression::Binary {
            op: BinaryOperator::ShiftRight,
            left: eff_addr,
            right: two,
        });
        let mask = self.lit_u32(LDS_WORKGROUP_INDEX_MASK);
        self.emit_expr(Expression::Binary {
            op: BinaryOperator::And,
            left: dword_idx,
            right: mask,
        })
    }

    pub(super) fn translate_ds_wave_op(
        &mut self,
        lds_op: DsLdsOp,
        offset0: u8,
        offset1: u8,
        addr: u8,
        data0: u8,
        vdst: u8,
    ) -> bool {
        let fallback_val = match lds_op {
            DsLdsOp::Swizzle => {
                let f = self.load_vgpr_f32(addr);
                self.bitcast_f32_to_u32(f)
            }
            DsLdsOp::Permute | DsLdsOp::BPermute => {
                let f = self.load_vgpr_f32(data0);
                self.bitcast_f32_to_u32(f)
            }
            _ => return false,
        };

        // Hardware WebGPU `subgroups` fast path (`#2178`): zero `pg6_wave_lds`, zero barriers!
        // `DsLdsOp::Permute` (forward scatter with highest-lane-wins collision semantics) falls
        // through to the `pg6_wave_lds` path below.
        if self.subgroups_active() {
            match lds_op {
                DsLdsOp::Swizzle => {
                    let imm16 = u16::from(offset0) | (u16::from(offset1) << 8);
                    let res = match decode_ds_swizzle_offset(imm16) {
                        Rdna2SwizzleMode::BitMode {
                            and_mask: 0x1F,
                            or_mask: 0,
                            xor_mask,
                        } => {
                            if xor_mask == 0 {
                                fallback_val
                            } else {
                                let xor_lit = self.lit_u32(u32::from(xor_mask));
                                self.emit_wave_shuffle_xor(fallback_val, xor_lit)
                            }
                        }
                        Rdna2SwizzleMode::QuadPerm {
                            lanes: [0, 1, 2, 3],
                        } => fallback_val,
                        Rdna2SwizzleMode::QuadPerm {
                            lanes: [1, 0, 3, 2],
                        } => {
                            let m = self.lit_u32(1);
                            self.emit_wave_shuffle_xor(fallback_val, m)
                        }
                        Rdna2SwizzleMode::QuadPerm {
                            lanes: [2, 3, 0, 1],
                        } => {
                            let m = self.lit_u32(2);
                            self.emit_wave_shuffle_xor(fallback_val, m)
                        }
                        Rdna2SwizzleMode::QuadPerm {
                            lanes: [3, 2, 1, 0],
                        } => {
                            let m = self.lit_u32(3);
                            self.emit_wave_shuffle_xor(fallback_val, m)
                        }
                        Rdna2SwizzleMode::QuadPerm { lanes } => {
                            let sg_lane = self.emit_subgroup_invocation_id();
                            let mask63 = self.lit_u32(63);
                            let lane = self.emit_bin(BinaryOperator::And, sg_lane, mask63);
                            let mask60 = self.lit_u32(60);
                            let mask3 = self.lit_u32(3);
                            let quad_base = self.emit_bin(BinaryOperator::And, lane, mask60);
                            let quad_id = self.emit_bin(BinaryOperator::And, lane, mask3);
                            let mut picked = self.lit_u32(u32::from(lanes[0]));
                            for (q, &target) in lanes.iter().enumerate().skip(1) {
                                let q_lit = self.lit_u32(q as u32);
                                let is_q = self.emit_bin(BinaryOperator::Equal, quad_id, q_lit);
                                let t_lit = self.lit_u32(u32::from(target));
                                picked = self.emit_select(is_q, t_lit, picked);
                            }
                            let src_lane =
                                self.emit_bin(BinaryOperator::InclusiveOr, quad_base, picked);
                            self.emit_wave_shuffle(fallback_val, src_lane)
                        }
                        Rdna2SwizzleMode::BitMode {
                            and_mask,
                            or_mask,
                            xor_mask,
                        } => {
                            let sg_lane = self.emit_subgroup_invocation_id();
                            let mask63 = self.lit_u32(63);
                            let lane = self.emit_bin(BinaryOperator::And, sg_lane, mask63);
                            let c32 = self.lit_u32(32);
                            let mask31 = self.lit_u32(31);
                            let hi_bit = self.emit_bin(BinaryOperator::And, lane, c32);
                            let lo5 = self.emit_bin(BinaryOperator::And, lane, mask31);
                            let and_l = self.lit_u32(u32::from(and_mask));
                            let or_l = self.lit_u32(u32::from(or_mask));
                            let xor_l = self.lit_u32(u32::from(xor_mask));
                            let t0 = self.emit_bin(BinaryOperator::And, lo5, and_l);
                            let t1 = self.emit_bin(BinaryOperator::InclusiveOr, t0, or_l);
                            let t2 = self.emit_bin(BinaryOperator::ExclusiveOr, t1, xor_l);
                            let t2_clamped = self.emit_bin(BinaryOperator::And, t2, mask31);
                            let src_lane =
                                self.emit_bin(BinaryOperator::InclusiveOr, hi_bit, t2_clamped);
                            self.emit_wave_shuffle(fallback_val, src_lane)
                        }
                    };
                    self.store_vgpr_u32(vdst, res);
                    return true;
                }
                DsLdsOp::BPermute => {
                    let addr_f = self.load_vgpr_f32(addr);
                    let addr_u = self.bitcast_f32_to_u32(addr_f);
                    let two = self.lit_u32(2);
                    let mask63 = self.lit_u32(63);
                    let lane_raw = self.emit_bin(BinaryOperator::ShiftRight, addr_u, two);
                    let src_lane = self.emit_bin(BinaryOperator::And, lane_raw, mask63);
                    let res = self.emit_wave_shuffle(fallback_val, src_lane);
                    self.store_vgpr_u32(vdst, res);
                    return true;
                }
                _ => {}
            }
        }

        if self.in_nonuniform_cf() {
            self.store_vgpr_u32(vdst, fallback_val);
            return true;
        }
        let Some(wave_lds) = self.wave_lds_global else {
            self.store_vgpr_u32(vdst, fallback_val);
            return true;
        };

        let wave_ptr = self.raw_expr(Expression::GlobalVariable(wave_lds));
        let local_idx = self.emit_compute_local_index();
        let mask255 = self.lit_u32(255);
        let mask63 = self.lit_u32(63);
        let wave_base_mask = self.lit_u32(0xFFFF_FFC0);
        let slot = self.emit_bin(BinaryOperator::And, local_idx, mask255);
        let wave_base = self.emit_bin(BinaryOperator::And, slot, wave_base_mask);
        let lane = self.emit_bin(BinaryOperator::And, slot, mask63);

        match lds_op {
            DsLdsOp::Swizzle => {
                let my_ptr = self.emit_expr(Expression::Access {
                    base: wave_ptr,
                    index: slot,
                });
                self.push_stmt(Statement::Store {
                    pointer: my_ptr,
                    value: fallback_val,
                });
                self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));

                let imm16 = u16::from(offset0) | (u16::from(offset1) << 8);
                let src_lane = match decode_ds_swizzle_offset(imm16) {
                    Rdna2SwizzleMode::QuadPerm { lanes } => {
                        let mask60 = self.lit_u32(60);
                        let mask3 = self.lit_u32(3);
                        let quad_base = self.emit_bin(BinaryOperator::And, lane, mask60);
                        let quad_id = self.emit_bin(BinaryOperator::And, lane, mask3);
                        let mut picked = self.lit_u32(u32::from(lanes[0]));
                        for (q, &target) in lanes.iter().enumerate().skip(1) {
                            let q_lit = self.lit_u32(q as u32);
                            let is_q = self.emit_bin(BinaryOperator::Equal, quad_id, q_lit);
                            let t_lit = self.lit_u32(u32::from(target));
                            picked = self.emit_select(is_q, t_lit, picked);
                        }
                        self.emit_bin(BinaryOperator::InclusiveOr, quad_base, picked)
                    }
                    Rdna2SwizzleMode::BitMode {
                        and_mask,
                        or_mask,
                        xor_mask,
                    } => {
                        let c32 = self.lit_u32(32);
                        let mask31 = self.lit_u32(31);
                        let hi_bit = self.emit_bin(BinaryOperator::And, lane, c32);
                        let lo5 = self.emit_bin(BinaryOperator::And, lane, mask31);
                        let and_l = self.lit_u32(u32::from(and_mask));
                        let or_l = self.lit_u32(u32::from(or_mask));
                        let xor_l = self.lit_u32(u32::from(xor_mask));
                        let t0 = self.emit_bin(BinaryOperator::And, lo5, and_l);
                        let t1 = self.emit_bin(BinaryOperator::InclusiveOr, t0, or_l);
                        let t2 = self.emit_bin(BinaryOperator::ExclusiveOr, t1, xor_l);
                        let t2_clamped = self.emit_bin(BinaryOperator::And, t2, mask31);
                        self.emit_bin(BinaryOperator::InclusiveOr, hi_bit, t2_clamped)
                    }
                };
                let clamped_lane = self.emit_bin(BinaryOperator::And, src_lane, mask63);
                // `wave_base` has only bits [7:6] set (`slot & 0xC0`), `clamped_lane` has bits [5:0]
                // -> `wave_base | clamped_lane` is already in `0..=255`.
                let target_slot = self.emit_bin(BinaryOperator::InclusiveOr, wave_base, clamped_lane);
                let src_ptr = self.emit_expr(Expression::Access {
                    base: wave_ptr,
                    index: target_slot,
                });
                let res = self.emit_expr(Expression::Load { pointer: src_ptr });
                self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
                self.store_vgpr_u32(vdst, res);
                true
            }
            DsLdsOp::BPermute => {
                let my_ptr = self.emit_expr(Expression::Access {
                    base: wave_ptr,
                    index: slot,
                });
                self.push_stmt(Statement::Store {
                    pointer: my_ptr,
                    value: fallback_val,
                });
                self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));

                let addr_f = self.load_vgpr_f32(addr);
                let addr_u = self.bitcast_f32_to_u32(addr_f);
                let two = self.lit_u32(2);
                let lane_raw = self.emit_bin(BinaryOperator::ShiftRight, addr_u, two);
                let src_lane = self.emit_bin(BinaryOperator::And, lane_raw, mask63);
                let target_slot = self.emit_bin(BinaryOperator::InclusiveOr, wave_base, src_lane);
                let src_ptr = self.emit_expr(Expression::Access {
                    base: wave_ptr,
                    index: target_slot,
                });
                let res = self.emit_expr(Expression::Load { pointer: src_ptr });
                self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
                self.store_vgpr_u32(vdst, res);
                true
            }
            DsLdsOp::Permute => {
                let my_ptr = self.emit_expr(Expression::Access {
                    base: wave_ptr,
                    index: slot,
                });
                let zero = self.lit_u32(0);
                self.push_stmt(Statement::Store {
                    pointer: my_ptr,
                    value: zero,
                });
                self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));

                let addr_f = self.load_vgpr_f32(addr);
                let addr_u = self.bitcast_f32_to_u32(addr_f);
                let two = self.lit_u32(2);
                let lane_raw = self.emit_bin(BinaryOperator::ShiftRight, addr_u, two);
                let dst_lane = self.emit_bin(BinaryOperator::And, lane_raw, mask63);
                let target_slot = self.emit_bin(BinaryOperator::InclusiveOr, wave_base, dst_lane);
                let dst_ptr = self.emit_expr(Expression::Access {
                    base: wave_ptr,
                    index: target_slot,
                });
                self.push_stmt(Statement::Store {
                    pointer: dst_ptr,
                    value: fallback_val,
                });
                self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));

                let res = self.emit_expr(Expression::Load { pointer: my_ptr });
                self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
                self.store_vgpr_u32(vdst, res);
                true
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_ds(
        &mut self,
        op: u8,
        offset0: u8,
        offset1: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        vdst: u8,
    ) -> bool {
        let Some(lds_op) = ds_lds_op(op) else {
            return false;
        };
        if matches!(
            lds_op,
            DsLdsOp::Swizzle | DsLdsOp::Permute | DsLdsOp::BPermute
        ) {
            if self.stage == ShaderStage::Compute
                || (self.subgroups_active()
                    && matches!(lds_op, DsLdsOp::Swizzle | DsLdsOp::BPermute))
            {
                return self.translate_ds_wave_op(lds_op, offset0, offset1, addr, data0, vdst);
            }
            return false;
        }
        if self.stage != ShaderStage::Compute {
            return false;
        }
        let Some(lds_global) = self.lds_global else {
            return false;
        };

        let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
        let addr_f = self.load_vgpr_f32(addr);
        let addr_u = self.bitcast_f32_to_u32(addr_f);

        // Sub-dword byte/short LDS reads & writes:
        //   0x39 ds_read_i8, 0x3A ds_read_u8, 0x3B ds_read_i16, 0x3C ds_read_u16
        //   0x1E ds_write_b8, 0x1F ds_write_b16
        if matches!(op, 0x1E | 0x1F | 0x39..=0x3C) {
            let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
            let eff_addr = if imm16 == 0 {
                addr_u
            } else {
                let off_lit = self.lit_u32(imm16);
                self.emit_bin(BinaryOperator::Add, addr_u, off_lit)
            };
            let idx = self.lds_masked_dword_index(eff_addr, 0);
            let elem_ptr = self.emit_expr(Expression::Access {
                base: lds_ptr,
                index: idx,
            });
            let mask3 = self.lit_u32(3);
            let sh3 = self.lit_u32(3);
            let byte_lane = self.emit_bin(BinaryOperator::And, eff_addr, mask3);
            let shift = self.emit_bin(BinaryOperator::ShiftLeft, byte_lane, sh3);
            let word = self.emit_expr(Expression::Load { pointer: elem_ptr });

            match op {
                0x39..=0x3C => {
                    let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, shift);
                    match op {
                        0x3A => {
                            let m8 = self.lit_u32(0xFF);
                            let val = self.emit_bin(BinaryOperator::And, shifted, m8);
                            self.store_vgpr_u32(vdst, val);
                        }
                        0x39 => {
                            let s_i = self.bitcast_u32_to_i32(shifted);
                            let sh24 = self.lit_u32(24);
                            let shl = self.emit_bin(BinaryOperator::ShiftLeft, s_i, sh24);
                            let val = self.emit_bin(BinaryOperator::ShiftRight, shl, sh24);
                            self.store_vgpr_i32(vdst, val);
                        }
                        0x3C => {
                            let m16 = self.lit_u32(0xFFFF);
                            let val = self.emit_bin(BinaryOperator::And, shifted, m16);
                            self.store_vgpr_u32(vdst, val);
                        }
                        _ => {
                            let s_i = self.bitcast_u32_to_i32(shifted);
                            let sh16 = self.lit_u32(16);
                            let shl = self.emit_bin(BinaryOperator::ShiftLeft, s_i, sh16);
                            let val = self.emit_bin(BinaryOperator::ShiftRight, shl, sh16);
                            self.store_vgpr_i32(vdst, val);
                        }
                    }
                    return true;
                }
                _ => {
                    let width_mask = self.lit_u32(if op == 0x1E { 0xFF } else { 0xFFFF });
                    let vf = self.load_vgpr_f32(data0);
                    let vu = self.bitcast_f32_to_u32(vf);
                    let masked_val = self.emit_bin(BinaryOperator::And, vu, width_mask);
                    let placed = self.emit_bin(BinaryOperator::ShiftLeft, masked_val, shift);
                    let slot_mask = self.emit_bin(BinaryOperator::ShiftLeft, width_mask, shift);
                    let inv_mask = self.emit_bit_not(slot_mask);
                    let cleared = self.emit_bin(BinaryOperator::And, word, inv_mask);
                    let new_word = self.emit_bin(BinaryOperator::InclusiveOr, cleared, placed);
                    self.func.body.push(
                        Statement::Store {
                            pointer: elem_ptr,
                            value: new_word,
                        },
                        Span::UNDEFINED,
                    );
                    return true;
                }
            }
        }

        match lds_op {
            DsLdsOp::ReadContiguous(n) => {
                let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
                let count = usize::from(n.min(4));
                let mut loaded = [None; 4];
                for (k, slot) in loaded.iter_mut().enumerate().take(count) {
                    let idx = self
                        .lds_masked_dword_index(addr_u, imm16.saturating_add((k as u32) * 4));
                    let elem_ptr = self.emit_expr(Expression::Access {
                        base: lds_ptr,
                        index: idx,
                    });
                    *slot = Some(self.emit_expr(Expression::Load { pointer: elem_ptr }));
                }
                for (k, word) in loaded.into_iter().take(count).enumerate() {
                    if let Some(word) = word {
                        self.store_vgpr_offset_u32(vdst, k as u8, word);
                    }
                }
                true
            }
            DsLdsOp::WriteContiguous(n) => {
                let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
                for k in 0..n {
                    let idx = self.lds_masked_dword_index(addr_u, imm16.saturating_add(u32::from(k) * 4));
                    let elem_ptr = self.emit_expr(Expression::Access {
                        base: lds_ptr,
                        index: idx,
                    });
                    let vf = self.load_vgpr_offset_f32(data0, k);
                    let vu = self.bitcast_f32_to_u32(vf);
                    self.func.body.push(
                        Statement::Store {
                            pointer: elem_ptr,
                            value: vu,
                        },
                        Span::UNDEFINED,
                    );
                }
                true
            }
            DsLdsOp::Read2 { stride_bytes } => {
                let idx0 = self.lds_masked_dword_index(addr_u, u32::from(offset0) * stride_bytes);
                let ptr0 = self.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx0,
                });
                let w0 = self.emit_expr(Expression::Load { pointer: ptr0 });

                let idx1 = self.lds_masked_dword_index(addr_u, u32::from(offset1) * stride_bytes);
                let ptr1 = self.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx1,
                });
                let w1 = self.emit_expr(Expression::Load { pointer: ptr1 });

                self.store_vgpr_u32(vdst, w0);
                self.store_vgpr_offset_u32(vdst, 1, w1);
                true
            }
            DsLdsOp::Write2 { stride_bytes } => {
                let idx0 = self.lds_masked_dword_index(addr_u, u32::from(offset0) * stride_bytes);
                let ptr0 = self.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx0,
                });
                let vf0 = self.load_vgpr_f32(data0);
                let vu0 = self.bitcast_f32_to_u32(vf0);
                self.func.body.push(
                    Statement::Store {
                        pointer: ptr0,
                        value: vu0,
                    },
                    Span::UNDEFINED,
                );

                let idx1 = self.lds_masked_dword_index(addr_u, u32::from(offset1) * stride_bytes);
                let ptr1 = self.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx1,
                });
                let vf1 = self.load_vgpr_f32(data1);
                let vu1 = self.bitcast_f32_to_u32(vf1);
                self.func.body.push(
                    Statement::Store {
                        pointer: ptr1,
                        value: vu1,
                    },
                    Span::UNDEFINED,
                );
                true
            }
            DsLdsOp::Atomic {
                op: atomic_op,
                returns_value,
            } => {
                let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
                let idx = self.lds_masked_dword_index(addr_u, imm16);
                let elem_ptr = self.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx,
                });
                let val = match atomic_op {
                    DsAtomicOp::Inc | DsAtomicOp::Dec => self.lit_u32(1),
                    _ => {
                        let vf = self.load_vgpr_f32(data0);
                        self.bitcast_f32_to_u32(vf)
                    }
                };
                let fun = match atomic_op {
                    DsAtomicOp::Add | DsAtomicOp::Inc => AtomicFunction::Add,
                    DsAtomicOp::Sub | DsAtomicOp::Dec => AtomicFunction::Subtract,
                    DsAtomicOp::UMin => AtomicFunction::Min,
                    DsAtomicOp::UMax => AtomicFunction::Max,
                    DsAtomicOp::And => AtomicFunction::And,
                    DsAtomicOp::Or => AtomicFunction::InclusiveOr,
                    DsAtomicOp::Xor => AtomicFunction::ExclusiveOr,
                    DsAtomicOp::Swap => AtomicFunction::Exchange { compare: None },
                };
                let res = self.raw_expr(Expression::AtomicResult {
                    ty: self.types.u32_ty,
                    comparison: false,
                });
                self.push_stmt(Statement::Atomic {
                    pointer: elem_ptr,
                    fun,
                    value: val,
                    result: Some(res),
                });
                if returns_value {
                    self.store_vgpr_u32(vdst, res);
                }
                true
            }
            DsLdsOp::Swizzle | DsLdsOp::Permute | DsLdsOp::BPermute => unreachable!(),
        }
    }

    pub(super) fn translate_vertex_buf_fetch(
        &mut self,
        vb_slot: u32,
        is_mtbuf: bool,
        op: u8,
        format: u8,
        byte_offset: u16,
        vdata: u8,
    ) -> bool {
        if self.stage != ShaderStage::Vertex
            || self.vertex_input_mode != VertexInputMode::Attributes
        {
            return false;
        }
        let Some(arg_idx) = self.vs_in_arg else {
            return false;
        };
        let Some(comps) = (if is_mtbuf {
            mtbuf_load_components(op)
        } else {
            mubuf_load_components(op)
        }) else {
            return false;
        };
        let (attr_offset, shift) = vertex_fetch_slot(is_mtbuf, op, format, byte_offset);
        let Some(&(member_idx, attr_comps, scalar_kind)) =
            self.vs_attr_by_offset.get(&(vb_slot, attr_offset))
        else {
            return false;
        };
        let vs_in = self.raw_expr(Expression::FunctionArgument(arg_idx));
        let attr_val = self.emit_expr(Expression::AccessIndex {
            base: vs_in,
            index: member_idx,
        });
        for c in 0..comps {
            let src_c = c.saturating_add(shift);
            if src_c < attr_comps {
                let elem = if attr_comps == 1 {
                    attr_val
                } else {
                    self.emit_expr(Expression::AccessIndex {
                        base: attr_val,
                        index: u32::from(src_c),
                    })
                };
                match scalar_kind {
                    ScalarKind::Uint => self.store_vgpr_offset_u32(vdata, c, elem),
                    ScalarKind::Sint => self.store_vgpr_offset_i32(vdata, c, elem),
                    _ => self.store_vgpr_offset_f32(vdata, c, elem),
                }
            } else {
                let fallback = match scalar_kind {
                    ScalarKind::Uint => self.lit_u32(if c == 3 { 1 } else { 0 }),
                    ScalarKind::Sint => self.lit_i32(if c == 3 { 1 } else { 0 }),
                    _ => self.lit_f32(if c == 3 { 1.0 } else { 0.0 }),
                };
                match scalar_kind {
                    ScalarKind::Uint => self.store_vgpr_offset_u32(vdata, c, fallback),
                    ScalarKind::Sint => self.store_vgpr_offset_i32(vdata, c, fallback),
                    _ => self.store_vgpr_offset_f32(vdata, c, fallback),
                }
            }
        }
        true
    }



    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_flat(
        &mut self,
        seg: u8,
        op: u8,
        offset: i16,
        lds: bool,
        addr: u8,
        saddr: u8,
        vdst: u8,
    ) -> bool {
        if self.stage == ShaderStage::Vertex
            || self.mesh_output.is_some()
            || lds
            || !matches!(seg, 0 | 2)
        {
            return false;
        }
        if !matches!(op, 0x08..=0x0F) {
            return false;
        }

        let (mut cur_lo, mut cur_hi) = if seg == 2 && saddr != 0x7F {
            let base_lo = match checked_sgpr_reg(saddr, 0) {
                Some(r) => self.load_sgpr_u32(r),
                None => self.lit_u32(0),
            };
            let base_hi = match checked_sgpr_reg(saddr, 1) {
                Some(r) => self.load_sgpr_u32(r),
                None => self.lit_u32(0),
            };
            let v_off_f = self.load_vgpr_f32(addr);
            let v_off_lo = self.bitcast_f32_to_u32(v_off_f);
            let v_off_hi = self.lit_u32(0);
            self.emit_add_u64(base_lo, base_hi, v_off_lo, v_off_hi)
        } else {
            let lo_f = self.load_vgpr_f32(addr);
            let lo = self.bitcast_f32_to_u32(lo_f);
            let hi = match checked_vgpr_reg(addr, 1) {
                Some(r) => {
                    let f = self.load_vgpr_f32(r);
                    self.bitcast_f32_to_u32(f)
                }
                None => self.lit_u32(0),
            };
            (lo, hi)
        };

        if offset != 0 {
            let off64 = i64::from(offset) as u64;
            let off_lo = self.lit_u32(off64 as u32);
            let off_hi = self.lit_u32((off64 >> 32) as u32);
            (cur_lo, cur_hi) = self.emit_add_u64(cur_lo, cur_hi, off_lo, off_hi);
        }

        let vec2_u32_ty = self.vec2_u32_ty();
        match op {
            0x0C | 0x0D | 0x0E | 0x0F => {
                let count: u8 = match op {
                    0x0C => 1,
                    0x0D => 2,
                    0x0F => 3,
                    0x0E => 4,
                    _ => unreachable!(),
                };
                for k in 0..count {
                    let (w_lo, w_hi) = if k == 0 {
                        (cur_lo, cur_hi)
                    } else {
                        let delta_lo = self.lit_u32(u32::from(k) * 4);
                        let delta_hi = self.lit_u32(0);
                        self.emit_add_u64(cur_lo, cur_hi, delta_lo, delta_hi)
                    };
                    let addr_vec = self.emit_expr(Expression::Compose {
                        ty: vec2_u32_ty,
                        components: vec![w_lo, w_hi],
                    });
                    let loaded = self.call_pg6_load32(addr_vec);
                    self.store_vgpr_offset_u32(vdst, k, loaded);
                }
                true
            }
            0x08..=0x0B => {
                let align_mask = self.lit_u32(!3u32);
                let aligned_lo = self.emit_bin(BinaryOperator::And, cur_lo, align_mask);
                let addr_vec = self.emit_expr(Expression::Compose {
                    ty: vec2_u32_ty,
                    components: vec![aligned_lo, cur_hi],
                });
                let word = self.call_pg6_load32(addr_vec);
                let three = self.lit_u32(3);
                let byte_off = self.emit_bin(BinaryOperator::And, cur_lo, three);
                let bit_shift = self.emit_bin(BinaryOperator::ShiftLeft, byte_off, three);
                let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, bit_shift);
                match op {
                    0x08 => {
                        let mask = self.lit_u32(0xFF);
                        let val = self.emit_bin(BinaryOperator::And, shifted, mask);
                        self.store_vgpr_u32(vdst, val);
                    }
                    0x09 => {
                        let shifted_i = self.bitcast_u32_to_i32(shifted);
                        let s24_l = self.lit_u32(24);
                        let s24_r = self.lit_u32(24);
                        let hi = self.emit_bin(BinaryOperator::ShiftLeft, shifted_i, s24_l);
                        let sext = self.emit_bin(BinaryOperator::ShiftRight, hi, s24_r);
                        self.store_vgpr_i32(vdst, sext);
                    }
                    0x0A => {
                        let mask = self.lit_u32(0xFFFF);
                        let val = self.emit_bin(BinaryOperator::And, shifted, mask);
                        self.store_vgpr_u32(vdst, val);
                    }
                    0x0B => {
                        let shifted_i = self.bitcast_u32_to_i32(shifted);
                        let s16_l = self.lit_u32(16);
                        let s16_r = self.lit_u32(16);
                        let hi = self.emit_bin(BinaryOperator::ShiftLeft, shifted_i, s16_l);
                        let sext = self.emit_bin(BinaryOperator::ShiftRight, hi, s16_r);
                        self.store_vgpr_i32(vdst, sext);
                    }
                    _ => unreachable!(),
                }
                true
            }
            _ => false,
        }
    }

}
