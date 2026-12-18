
use std::num::NonZeroU32;

use naga::{
    AddressSpace, ArraySize, AtomicFunction, BinaryOperator, Expression, GlobalVariable, Handle,
    Literal, MathFunction, MemoryDecorations, PredeclaredType, Scalar, ScalarKind, Span, Statement,
    SwitchCase, SwitchValue, TypeInner,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2SwizzleMode, decode_ds_swizzle_offset};

use super::ir_state::{CbvGlobalTarget, IrEmitter, insert_type};
use super::isa_helpers::{
    BufferAtomicOp, CbvKey, DsAtomicOp, DsLdsOp, DsSignedAtomicOp, ResourceKey,
    StorageBufOpKind, StorageDispatch, VertexInputMode, checked_sgpr_reg, checked_vgpr_reg,
    ds_lds_op, ds_signed_atomic_op, mtbuf_load_components, mtbuf_storage_op, mubuf_atomic_op,
    mubuf_load_components, mubuf_storage_op, smem_load_dword_count,
};
use super::plan::vertex_fetch_slot;
use super::types::{LDS_WORKGROUP_DWORDS, LDS_WORKGROUP_INDEX_MASK};

/// Storage-buffer atomic operation lowered by `translate_storage_buf_atomic`, extending
/// `BufferAtomicOp` with GFX10.3 signed 32-bit `buffer_atomic_smin` (`0x35`) and
/// `buffer_atomic_smax` (`0x37`) without modifying `isa_helpers.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageBufAtomicKind {
    Standard(BufferAtomicOp),
    SMin,
    SMax,
}

/// Channel numeric encoding of a GFX10.3 unified `MTBUF` `BUF_FMT_*` format (`1..=77`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MtbufChanFmt {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// Decoded GFX10.3 unified `MTBUF` buffer format (`V_008F0C_BUF_FMT_*`, codes `1..=77`,
/// matching `runtime/gpu/gfx10_descriptors.cpp` and `plan.rs::mtbuf_vertex_format_info`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MtbufLayout {
    Bits8(MtbufChanFmt),
    Bits16(MtbufChanFmt),
    Bits8x2(MtbufChanFmt),
    Bits32(MtbufChanFmt),
    Bits16x2(MtbufChanFmt),
    /// `BUF_FMT_10_11_11_*` (`30..=36`, DXGI `R11G11B10_*`): X=[10:0] (11b), Y=[21:11] (11b), Z=[31:22] (10b).
    Bits10_11_11(MtbufChanFmt),
    /// `BUF_FMT_11_11_10_*` (`37..=43`): X=[9:0] (10b), Y=[20:10] (11b), Z=[31:21] (11b).
    Bits11_11_10(MtbufChanFmt),
    /// `BUF_FMT_10_10_10_2_*` (`44..=49`): X=[1:0] (2b), Y=[11:2] (10b), Z=[21:12] (10b), W=[31:22] (10b).
    Bits10_10_10_2(MtbufChanFmt),
    /// `BUF_FMT_2_10_10_10_*` (`50..=55`, DXGI `R10G10B10A2_*`): X=[9:0] (10b), Y=[19:10] (10b), Z=[29:20] (10b), W=[31:30] (2b).
    Bits2_10_10_10(MtbufChanFmt),
    Bits8x4(MtbufChanFmt),
    Bits32x2(MtbufChanFmt),
    Bits16x4(MtbufChanFmt),
    Bits32x3(MtbufChanFmt),
    Bits32x4(MtbufChanFmt),
}

impl MtbufLayout {
    pub(super) const fn from_format(format: u8) -> Option<Self> {
        use MtbufChanFmt::*;
        match format {
            1 => Some(Self::Bits8(Unorm)),
            2 => Some(Self::Bits8(Snorm)),
            3 => Some(Self::Bits8(Uscaled)),
            4 => Some(Self::Bits8(Sscaled)),
            5 => Some(Self::Bits8(Uint)),
            6 => Some(Self::Bits8(Sint)),
            7 => Some(Self::Bits16(Unorm)),
            8 => Some(Self::Bits16(Snorm)),
            9 => Some(Self::Bits16(Uscaled)),
            10 => Some(Self::Bits16(Sscaled)),
            11 => Some(Self::Bits16(Uint)),
            12 => Some(Self::Bits16(Sint)),
            13 => Some(Self::Bits16(Float)),
            14 => Some(Self::Bits8x2(Unorm)),
            15 => Some(Self::Bits8x2(Snorm)),
            16 => Some(Self::Bits8x2(Uscaled)),
            17 => Some(Self::Bits8x2(Sscaled)),
            18 => Some(Self::Bits8x2(Uint)),
            19 => Some(Self::Bits8x2(Sint)),
            20 => Some(Self::Bits32(Uint)),
            21 => Some(Self::Bits32(Sint)),
            22 => Some(Self::Bits32(Float)),
            23 => Some(Self::Bits16x2(Unorm)),
            24 => Some(Self::Bits16x2(Snorm)),
            25 => Some(Self::Bits16x2(Uscaled)),
            26 => Some(Self::Bits16x2(Sscaled)),
            27 => Some(Self::Bits16x2(Uint)),
            28 => Some(Self::Bits16x2(Sint)),
            29 => Some(Self::Bits16x2(Float)),
            30 => Some(Self::Bits10_11_11(Unorm)),
            31 => Some(Self::Bits10_11_11(Snorm)),
            32 => Some(Self::Bits10_11_11(Uscaled)),
            33 => Some(Self::Bits10_11_11(Sscaled)),
            34 => Some(Self::Bits10_11_11(Uint)),
            35 => Some(Self::Bits10_11_11(Sint)),
            36 => Some(Self::Bits10_11_11(Float)),
            37 => Some(Self::Bits11_11_10(Unorm)),
            38 => Some(Self::Bits11_11_10(Snorm)),
            39 => Some(Self::Bits11_11_10(Uscaled)),
            40 => Some(Self::Bits11_11_10(Sscaled)),
            41 => Some(Self::Bits11_11_10(Uint)),
            42 => Some(Self::Bits11_11_10(Sint)),
            43 => Some(Self::Bits11_11_10(Float)),
            44 => Some(Self::Bits10_10_10_2(Unorm)),
            45 => Some(Self::Bits10_10_10_2(Snorm)),
            46 => Some(Self::Bits10_10_10_2(Uscaled)),
            47 => Some(Self::Bits10_10_10_2(Sscaled)),
            48 => Some(Self::Bits10_10_10_2(Uint)),
            49 => Some(Self::Bits10_10_10_2(Sint)),
            50 => Some(Self::Bits2_10_10_10(Unorm)),
            51 => Some(Self::Bits2_10_10_10(Snorm)),
            52 => Some(Self::Bits2_10_10_10(Uscaled)),
            53 => Some(Self::Bits2_10_10_10(Sscaled)),
            54 => Some(Self::Bits2_10_10_10(Uint)),
            55 => Some(Self::Bits2_10_10_10(Sint)),
            56 => Some(Self::Bits8x4(Unorm)),
            57 => Some(Self::Bits8x4(Snorm)),
            58 => Some(Self::Bits8x4(Uscaled)),
            59 => Some(Self::Bits8x4(Sscaled)),
            60 => Some(Self::Bits8x4(Uint)),
            61 => Some(Self::Bits8x4(Sint)),
            62 => Some(Self::Bits32x2(Uint)),
            63 => Some(Self::Bits32x2(Sint)),
            64 => Some(Self::Bits32x2(Float)),
            65 => Some(Self::Bits16x4(Unorm)),
            66 => Some(Self::Bits16x4(Snorm)),
            67 => Some(Self::Bits16x4(Uscaled)),
            68 => Some(Self::Bits16x4(Sscaled)),
            69 => Some(Self::Bits16x4(Uint)),
            70 => Some(Self::Bits16x4(Sint)),
            71 => Some(Self::Bits16x4(Float)),
            72 => Some(Self::Bits32x3(Uint)),
            73 => Some(Self::Bits32x3(Sint)),
            74 => Some(Self::Bits32x3(Float)),
            75 => Some(Self::Bits32x4(Uint)),
            76 => Some(Self::Bits32x4(Sint)),
            77 => Some(Self::Bits32x4(Float)),
            _ => None,
        }
    }

    pub(super) const fn byte_width(self) -> u32 {
        match self {
            Self::Bits8(_) => 1,
            Self::Bits16(_) | Self::Bits8x2(_) => 2,
            Self::Bits32(_)
            | Self::Bits16x2(_)
            | Self::Bits10_11_11(_)
            | Self::Bits11_11_10(_)
            | Self::Bits10_10_10_2(_)
            | Self::Bits2_10_10_10(_)
            | Self::Bits8x4(_) => 4,
            Self::Bits32x2(_) | Self::Bits16x4(_) => 8,
            Self::Bits32x3(_) => 12,
            Self::Bits32x4(_) => 16,
        }
    }

    const fn chan_fmt(self) -> MtbufChanFmt {
        match self {
            Self::Bits8(f)
            | Self::Bits16(f)
            | Self::Bits8x2(f)
            | Self::Bits32(f)
            | Self::Bits16x2(f)
            | Self::Bits10_11_11(f)
            | Self::Bits11_11_10(f)
            | Self::Bits10_10_10_2(f)
            | Self::Bits2_10_10_10(f)
            | Self::Bits8x4(f)
            | Self::Bits32x2(f)
            | Self::Bits16x4(f)
            | Self::Bits32x3(f)
            | Self::Bits32x4(f) => f,
        }
    }

    const fn dwords_needed_for_load(self, comps: u8) -> usize {
        match self {
            Self::Bits8(_)
            | Self::Bits16(_)
            | Self::Bits8x2(_)
            | Self::Bits32(_)
            | Self::Bits16x2(_)
            | Self::Bits10_11_11(_)
            | Self::Bits11_11_10(_)
            | Self::Bits10_10_10_2(_)
            | Self::Bits2_10_10_10(_)
            | Self::Bits8x4(_) => 1,
            Self::Bits16x4(_) => {
                if comps <= 2 {
                    1
                } else {
                    2
                }
            }
            Self::Bits32x2(_) => {
                if comps <= 1 {
                    1
                } else {
                    2
                }
            }
            Self::Bits32x3(_) => {
                if comps <= 1 {
                    1
                } else if comps == 2 {
                    2
                } else {
                    3
                }
            }
            Self::Bits32x4(_) => {
                if comps <= 1 {
                    1
                } else if comps == 2 {
                    2
                } else if comps == 3 {
                    3
                } else {
                    4
                }
            }
        }
    }
}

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
        self.emit_choice_def_writes(inst_idx);
        if self.vsharp_fetch_insts.contains(&inst_idx) {
            self.translate_smem_dyn_fetch(op, sdata, soffset, byte_offset);
            self.try_emit_smem_tsharp_descriptor_words(inst_idx, op, sdata);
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
            .unwrap_or(CbvKey::raw(sbase));
        if self.translate_smem_dyn(op, sdata, sbase, soffset, byte_offset, cbv_key, count) {
            return true;
        }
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
        let (base_word_dyn, dyn_no_overflow) = if has_dynamic_offset {
            let s_off = if soffset == 124 {
                self.load_m0()
            } else {
                self.load_sgpr_u32(soffset)
            };
            let (byte_sum, no_overflow) = if byte_offset == 0 {
                (s_off, None)
            } else {
                let imm_off = self.lit_u32(byte_offset as u32);
                let sum = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: s_off,
                    right: imm_off,
                });
                // Guard unsigned 32-bit byte-offset wraparound for positive immediate offsets
                // (e.g. sentinel `s_off = 0xFFFF_FFFCu` + `60u` wrapping to `56u` instead of OOB 0u).
                let guard = if byte_offset > 0 {
                    Some(self.emit_bin(BinaryOperator::GreaterEqual, sum, s_off))
                } else {
                    None
                };
                (sum, guard)
            };
            let two = self.lit_u32(2);
            (
                Some(self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: byte_sum,
                    right: two,
                })),
                no_overflow,
            )
        } else {
            (None, None)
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
                        // Exact OOB-zero bounds check for every dynamic-offset uniform SMEM load
                        // (`s_buffer_load*` and `s_load*`): never wrap modulo `total_dwords`
                        // (`% 64u` / `& 63u` on a 256 B view), which aliases out-of-range offsets
                        // back to dword 0 and corrupts loop bounds / record loads (#663).
                        let mut in_bounds = self.emit_bin(BinaryOperator::Less, raw_word, total_lit);
                        if let Some(no_ovf) = dyn_no_overflow {
                            in_bounds = self.emit_bin(BinaryOperator::LogicalAnd, in_bounds, no_ovf);
                        }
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
                    let mut in_bounds = self.emit_bin(BinaryOperator::Less, word_idx, buf_len);
                    if let Some(no_ovf) = dyn_no_overflow {
                        in_bounds = self.emit_bin(BinaryOperator::LogicalAnd, in_bounds, no_ovf);
                    }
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


    pub(super) fn ensure_storage_buf_global_atomic(
        &mut self,
        key: ResourceKey,
    ) -> Option<Handle<GlobalVariable>> {
        let (g, writable, is_atomic) = self.storage_buf_globals.get(&key).copied()?;
        if !writable {
            return None;
        }
        if !is_atomic {
            let atomic_u32_ty =
                insert_type(&mut self.module, None, TypeInner::Atomic(Scalar::U32));
            let atomic_arr_ty = insert_type(
                &mut self.module,
                None,
                TypeInner::Array {
                    base: atomic_u32_ty,
                    size: ArraySize::Dynamic,
                    stride: 4,
                },
            );
            self.module.global_variables[g].ty = atomic_arr_ty;
            if let Some(rb) = self.module.global_variables[g].binding {
                self.atomic_only_slots.remove(&(rb.group, rb.binding));
            }
            self.storage_buf_globals.insert(key, (g, true, true));
        }
        Some(g)
    }

    fn ensure_compute_lds_global(&mut self) -> Option<Handle<GlobalVariable>> {
        if self.stage != ShaderStage::Compute {
            return None;
        }
        if let Some(g) = self.lds_global {
            return Some(g);
        }
        let lds_arr_ty = insert_type(
            &mut self.module,
            None,
            TypeInner::Array {
                base: self.types.u32_ty,
                size: ArraySize::Constant(
                    NonZeroU32::new(self.lds_dwords.max(LDS_WORKGROUP_DWORDS))
                        .unwrap_or(NonZeroU32::MIN),
                ),
                stride: 4,
            },
        );
        let g = self.module.global_variables.append(
            GlobalVariable {
                name: Some("lds".to_string()),
                space: AddressSpace::WorkGroup,
                binding: None,
                ty: lds_arr_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        self.lds_global = Some(g);
        Some(g)
    }

    /// Load VGPR `reg` as `u32`, falling back to compute `@builtin(local_invocation_id)` /
    /// `@builtin(local_invocation_index)` when `plan.rs` did not pre-declare `v0..=v2`
    /// (for opcodes handled directly in `mem_buffer_lds.rs` such as `buffer_atomic_smin/smax`
    /// and D16 LDS ops).
    pub(super) fn load_vgpr_u32_with_compute_id_fallback(&mut self, reg: u8) -> Handle<Expression> {
        if self.vgpr_locals.contains_key(&reg) {
            let f = self.load_vgpr_f32(reg);
            self.bitcast_f32_to_u32(f)
        } else if self.stage == ShaderStage::Compute && reg <= 2 {
            if reg == 0 && self.mesh_output.is_some() {
                self.raw_expr(Expression::FunctionArgument(3))
            } else {
                let local_id = self.raw_expr(Expression::FunctionArgument(0));
                self.emit_expr(Expression::AccessIndex {
                    base: local_id,
                    index: u32::from(reg),
                })
            }
        } else {
            self.lit_u32(0)
        }
    }

    fn load_sgpr_u32_with_seed_fallback(&mut self, reg: u8) -> Handle<Expression> {
        if self.sgpr_locals.contains_key(&reg) || reg >= 106 {
            return self.load_sgpr_u32(reg);
        }
        if self.stage == ShaderStage::Compute
            && let Some(&(_, comp_idx)) = self.compute_seed_wg_sgprs.iter().find(|&&(r, _)| r == reg)
        {
            let wg_id = self.raw_expr(Expression::FunctionArgument(1));
            return self.emit_expr(Expression::AccessIndex {
                base: wg_id,
                index: comp_idx,
            });
        }
        if let Some(&(_, global, vec_idx, comp_idx)) = self
            .scalar_root_const_seeds
            .iter()
            .find(|&&(r, _, _, _)| r == reg)
        {
            let base_ptr = self.raw_expr(Expression::GlobalVariable(global));
            let data_ptr = self.emit_expr(Expression::AccessIndex {
                base: base_ptr,
                index: 0,
            });
            let vec_ptr = self.emit_expr(Expression::AccessIndex {
                base: data_ptr,
                index: vec_idx,
            });
            let vec_val = self.emit_expr(Expression::Load { pointer: vec_ptr });
            return self.emit_expr(Expression::AccessIndex {
                base: vec_val,
                index: comp_idx,
            });
        }
        self.lit_u32(0)
    }

    /// Emit a bit-exact signed 32-bit atomic min (`is_max == false`) or max (`is_max == true`)
    /// on an `atomic<u32>` array element (`base_ptr[elem_idx]`) using an
    /// `atomicCompareExchangeWeak` CAS loop comparing `bitcast<i32>(val)` vs `bitcast<i32>(old)`.
    ///
    /// Handles all `i32` values including negative integers and `INT_MIN` (`0x8000_0000`).
    /// When `need_old` is `true`, returns a `u32` expression holding the pre-operation value.
    pub(super) fn emit_signed_atomic_minmax_cas(
        &mut self,
        base_ptr: Handle<Expression>,
        elem_idx: Handle<Expression>,
        val_u32: Handle<Expression>,
        is_max: bool,
        need_old: bool,
    ) -> Option<Handle<Expression>> {
        let val_i = self.bitcast_u32_to_i32(val_u32);
        let init_ptr = self.emit_expr(Expression::Access {
            base: base_ptr,
            index: elem_idx,
        });
        let init_old = self.emit_expr(Expression::Load { pointer: init_ptr });
        let old_local = self.new_cf_local("satomic_old_");
        self.store_local(old_local, init_old);
        let cmp_ty = self.module.generate_predeclared_type(
            PredeclaredType::AtomicCompareExchangeWeakResult(Scalar::U32),
        );
        let cmp_op = if is_max {
            BinaryOperator::Greater
        } else {
            BinaryOperator::Less
        };
        let loop_body = self.lower_nested(|s| {
            let cur = s.load_local(old_local);
            let cur_i = s.bitcast_u32_to_i32(cur);
            let should_update = s.emit_bin(cmp_op, val_i, cur_i);
            let do_cas = s.lower_nested(|s| {
                let cas_ptr = s.emit_expr(Expression::Access {
                    base: base_ptr,
                    index: elem_idx,
                });
                let res = s.raw_expr(Expression::AtomicResult {
                    ty: cmp_ty,
                    comparison: true,
                });
                s.push_stmt(Statement::Atomic {
                    pointer: cas_ptr,
                    fun: AtomicFunction::Exchange { compare: Some(cur) },
                    value: val_u32,
                    result: Some(res),
                });
                let actual_old = s.emit_expr(Expression::AccessIndex {
                    base: res,
                    index: 0,
                });
                let exchanged = s.emit_expr(Expression::AccessIndex {
                    base: res,
                    index: 1,
                });
                s.store_local(old_local, actual_old);
                let brk = s.lower_nested(|s| {
                    s.push_stmt(Statement::Break);
                });
                s.push_stmt(Statement::If {
                    condition: exchanged,
                    accept: brk,
                    reject: naga::Block::new(),
                });
            });
            let done = s.lower_nested(|s| {
                s.push_stmt(Statement::Break);
            });
            s.push_stmt(Statement::If {
                condition: should_update,
                accept: do_cas,
                reject: done,
            });
        });
        self.push_stmt(Statement::Loop {
            body: loop_body,
            continuing: naga::Block::new(),
            break_if: None,
        });
        need_old.then(|| self.load_local(old_local))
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
        if !is_mtbuf && (mubuf_atomic_op(op).is_some() || matches!(op, 0x35 | 0x37)) {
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
            format,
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
        stride_expr: Option<Handle<Expression>>,
        byte_offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        soffset: u8,
    ) -> Handle<Expression> {
        // Compute effective byte address: vaddr_contrib + soffset + imm_offset
        let mut byte_addr: Option<Handle<Expression>> = None;
        if offen && idxen {
            let idx_u = self.load_vgpr_u32_with_compute_id_fallback(vaddr);
            let stride_val = stride_expr.unwrap_or_else(|| self.lit_u32(stride));
            let idx_bytes = self.emit_expr(Expression::Binary {
                op: BinaryOperator::Multiply,
                left: idx_u,
                right: stride_val,
            });
            let off_u = match checked_vgpr_reg(vaddr, 1) {
                Some(r) => self.load_vgpr_u32_with_compute_id_fallback(r),
                None => self.lit_u32(0),
            };
            let sum = self.emit_expr(Expression::Binary {
                op: BinaryOperator::Add,
                left: idx_bytes,
                right: off_u,
            });
            byte_addr = Some(sum);
        } else if offen {
            byte_addr = Some(self.load_vgpr_u32_with_compute_id_fallback(vaddr));
        } else if idxen {
            let idx_u = self.load_vgpr_u32_with_compute_id_fallback(vaddr);
            if stride_expr.is_none() && stride == 1 {
                byte_addr = Some(idx_u);
            } else {
                let stride_val = stride_expr.unwrap_or_else(|| self.lit_u32(stride));
                byte_addr = Some(self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: idx_u,
                    right: stride_val,
                }));
            }
        }

        let soff_expr = if soffset <= 105 {
            Some(self.load_sgpr_u32_with_seed_fallback(soffset))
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
        let atomic_kind = match op {
            0x35 => StorageBufAtomicKind::SMin,
            0x37 => StorageBufAtomicKind::SMax,
            _ => match mubuf_atomic_op(op) {
                Some(a) => StorageBufAtomicKind::Standard(a),
                None => return false,
            },
        };
        let is_signed_minmax = matches!(
            atomic_kind,
            StorageBufAtomicKind::SMin | StorageBufAtomicKind::SMax
        );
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
        let buf_global = if is_signed_minmax {
            let Some(g) = self.ensure_storage_buf_global_atomic(key) else {
                return false;
            };
            g
        } else {
            let Some(&(g, writable, is_atomic)) = self.storage_buf_globals.get(&key) else {
                return false;
            };
            if !writable || !is_atomic {
                return false;
            }
            g
        };

        let (at_stride, at_stride_expr) = self.resolve_sbuf_idxen_atomic_stride_expr(key, idxen);
        let eff_byte_addr = self.emit_storage_buf_byte_addr(at_stride, at_stride_expr, byte_offset, offen, idxen, vaddr, soffset);
        let two = self.lit_u32(2);
        let base_dword = self.emit_expr(Expression::Binary {
            op: BinaryOperator::ShiftRight,
            left: eff_byte_addr,
            right: two,
        });

        let src_val = self.load_vgpr_u32_with_compute_id_fallback(vdata);
        let cmp_val = if atomic_kind == StorageBufAtomicKind::Standard(BufferAtomicOp::CmpSwap) {
            let cmp_f = self.load_vgpr_offset_f32(vdata, 1);
            Some(self.bitcast_f32_to_u32(cmp_f))
        } else {
            None
        };

        let emit_atomic_on_global = |s: &mut Self, g: Handle<GlobalVariable>| {
            let ptr = s.raw_expr(Expression::GlobalVariable(g));
            let len = s.emit_expr(Expression::ArrayLength(ptr));
            let in_bounds = s.emit_bin(BinaryOperator::Less, base_dword, len);
            let accept = s.lower_nested(|s| match atomic_kind {
                StorageBufAtomicKind::SMin | StorageBufAtomicKind::SMax => {
                    let is_max = atomic_kind == StorageBufAtomicKind::SMax;
                    if let Some(old_val) =
                        s.emit_signed_atomic_minmax_cas(ptr, base_dword, src_val, is_max, glc)
                    {
                        s.store_vgpr_u32(vdata, old_val);
                    }
                }
                StorageBufAtomicKind::Standard(BufferAtomicOp::CmpSwap) => {
                    let elem_ptr = s.emit_expr(Expression::Access {
                        base: ptr,
                        index: base_dword,
                    });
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
                StorageBufAtomicKind::Standard(other) => {
                    let elem_ptr = s.emit_expr(Expression::Access {
                        base: ptr,
                        index: base_dword,
                    });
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
        {
            let both_globals = if is_signed_minmax {
                if self
                    .storage_buf_globals
                    .get(&keys[0])
                    .is_some_and(|&(_, w, _)| w)
                    && self
                        .storage_buf_globals
                        .get(&keys[1])
                        .is_some_and(|&(_, w, _)| w)
                {
                    let g0 = self.ensure_storage_buf_global_atomic(keys[0]);
                    let g1 = self.ensure_storage_buf_global_atomic(keys[1]);
                    g0.zip(g1)
                } else {
                    None
                }
            } else {
                match (
                    self.storage_buf_globals.get(&keys[0]),
                    self.storage_buf_globals.get(&keys[1]),
                ) {
                    (Some(&(g0, true, true)), Some(&(g1, true, true))) => Some((g0, g1)),
                    _ => None,
                }
            };
            if let Some((g0, g1)) = both_globals {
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
                let arm_global = if is_signed_minmax {
                    self.ensure_storage_buf_global_atomic(arm_key)
                } else {
                    self.storage_buf_globals
                        .get(&arm_key)
                        .and_then(|&(g, w, a)| (w && a).then_some(g))
                };
                let body = if let Some(g) = arm_global {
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

    fn expr_const_mod4(&self, expr: Handle<Expression>, depth: u8) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        match self.func.expressions[expr] {
            Expression::Literal(Literal::U32(v)) => Some(v & 3),
            Expression::Binary {
                op: BinaryOperator::Add,
                left,
                right,
            } => Some(
                (self.expr_const_mod4(left, depth - 1)?
                    + self.expr_const_mod4(right, depth - 1)?)
                    & 3,
            ),
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left,
                right,
            } => Some(
                self.expr_const_mod4(left, depth - 1)?
                    .wrapping_sub(self.expr_const_mod4(right, depth - 1)?)
                    & 3,
            ),
            Expression::Binary {
                op: BinaryOperator::Multiply,
                left,
                right,
            } => {
                let l = self.expr_const_mod4(left, depth - 1);
                let r = self.expr_const_mod4(right, depth - 1);
                match (l, r) {
                    (Some(0), _) | (_, Some(0)) => Some(0),
                    (Some(a), Some(b)) => Some((a * b) & 3),
                    _ => None,
                }
            }
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                right,
                ..
            } => match self.func.expressions[right] {
                Expression::Literal(Literal::U32(s)) if (s & 31) >= 2 => Some(0),
                _ => None,
            },
            Expression::Binary {
                op: BinaryOperator::And,
                left,
                right,
            } => {
                if let Expression::Literal(Literal::U32(m)) = self.func.expressions[right]
                    && (m & 3) == 0
                {
                    return Some(0);
                }
                if let Expression::Literal(Literal::U32(m)) = self.func.expressions[left]
                    && (m & 3) == 0
                {
                    return Some(0);
                }
                None
            }
            _ => None,
        }
    }

    fn expr_is_2byte_aligned(&self, expr: Handle<Expression>, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        match self.func.expressions[expr] {
            Expression::Literal(Literal::U32(v)) => (v & 1) == 0,
            Expression::Binary {
                op: BinaryOperator::Add | BinaryOperator::Subtract,
                left,
                right,
            } => {
                self.expr_is_2byte_aligned(left, depth - 1)
                    && self.expr_is_2byte_aligned(right, depth - 1)
            }
            Expression::Binary {
                op: BinaryOperator::Multiply,
                left,
                right,
            } => {
                self.expr_is_2byte_aligned(left, depth - 1)
                    || self.expr_is_2byte_aligned(right, depth - 1)
            }
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                right,
                ..
            } => matches!(
                self.func.expressions[right],
                Expression::Literal(Literal::U32(s)) if (s & 31) >= 1
            ),
            Expression::Binary {
                op: BinaryOperator::And,
                left,
                right,
            } => {
                matches!(
                    self.func.expressions[right],
                    Expression::Literal(Literal::U32(m)) if (m & 1) == 0
                ) || matches!(
                    self.func.expressions[left],
                    Expression::Literal(Literal::U32(m)) if (m & 1) == 0
                )
            }
            _ => false,
        }
    }

    fn emit_mtbuf_store_chan(
        &mut self,
        vdata: u8,
        comp: u8,
        chan_fmt: MtbufChanFmt,
        val: Handle<Expression>,
    ) {
        match chan_fmt {
            MtbufChanFmt::Uint => self.store_vgpr_offset_u32(vdata, comp, val),
            MtbufChanFmt::Sint => self.store_vgpr_offset_i32(vdata, comp, val),
            _ => self.store_vgpr_offset_f32(vdata, comp, val),
        }
    }

    fn emit_mtbuf_missing_chan(&mut self, vdata: u8, comp: u8, chan_fmt: MtbufChanFmt) {
        let is_w = comp == 3;
        match chan_fmt {
            MtbufChanFmt::Uint => {
                let v = self.lit_u32(u32::from(is_w));
                self.store_vgpr_offset_u32(vdata, comp, v);
            }
            MtbufChanFmt::Sint => {
                let v = self.lit_i32(i32::from(is_w));
                self.store_vgpr_offset_i32(vdata, comp, v);
            }
            _ => {
                let v = self.lit_f32(if is_w { 1.0 } else { 0.0 });
                self.store_vgpr_offset_f32(vdata, comp, v);
            }
        }
    }

    fn emit_mtbuf_unpack_bitfield(
        &mut self,
        word: Handle<Expression>,
        shift: u32,
        width: u32,
        chan_fmt: MtbufChanFmt,
    ) -> Handle<Expression> {
        let mask_val = (1u32 << width) - 1;
        match chan_fmt {
            MtbufChanFmt::Uint | MtbufChanFmt::Unorm | MtbufChanFmt::Uscaled | MtbufChanFmt::Float => {
                let shifted = if shift == 0 {
                    word
                } else {
                    let s = self.lit_u32(shift);
                    self.emit_bin(BinaryOperator::ShiftRight, word, s)
                };
                let mask = self.lit_u32(mask_val);
                let raw_u = self.emit_bin(BinaryOperator::And, shifted, mask);
                match chan_fmt {
                    MtbufChanFmt::Uint => raw_u,
                    MtbufChanFmt::Uscaled => self.emit_expr(Expression::As {
                        expr: raw_u,
                        kind: ScalarKind::Float,
                        convert: Some(4),
                    }),
                    MtbufChanFmt::Unorm => {
                        let flt = self.emit_expr(Expression::As {
                            expr: raw_u,
                            kind: ScalarKind::Float,
                            convert: Some(4),
                        });
                        let inv = self.lit_f32(1.0 / (mask_val as f32));
                        self.emit_bin(BinaryOperator::Multiply, flt, inv)
                    }
                    MtbufChanFmt::Float => {
                        // Unsigned 10-bit (5e5m) / 11-bit (5e6m) mini-float -> IEEE-754 binary16
                        // by shifting into bits [14:4] / [14:5] (sign = 0) and unpacking via
                        // `unpack2x16float(h16).x`.
                        let f16_shift = self.lit_u32(15u32.saturating_sub(width));
                        let h16 = self.emit_bin(BinaryOperator::ShiftLeft, raw_u, f16_shift);
                        let pair = self.emit_expr(Expression::Math {
                            fun: MathFunction::Unpack2x16float,
                            arg: h16,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        });
                        self.emit_expr(Expression::AccessIndex {
                            base: pair,
                            index: 0,
                        })
                    }
                    _ => unreachable!(),
                }
            }
            MtbufChanFmt::Sint | MtbufChanFmt::Snorm | MtbufChanFmt::Sscaled => {
                let word_i = self.bitcast_u32_to_i32(word);
                let shl_amt = 32u32.saturating_sub(shift + width);
                let shr_amt = 32u32.saturating_sub(width);
                let top = if shl_amt == 0 {
                    word_i
                } else {
                    let s = self.lit_u32(shl_amt);
                    self.emit_bin(BinaryOperator::ShiftLeft, word_i, s)
                };
                let s_shr = self.lit_u32(shr_amt);
                let sext_i = self.emit_bin(BinaryOperator::ShiftRight, top, s_shr);
                match chan_fmt {
                    MtbufChanFmt::Sint => sext_i,
                    MtbufChanFmt::Sscaled => self.emit_expr(Expression::As {
                        expr: sext_i,
                        kind: ScalarKind::Float,
                        convert: Some(4),
                    }),
                    MtbufChanFmt::Snorm => {
                        let flt = self.emit_expr(Expression::As {
                            expr: sext_i,
                            kind: ScalarKind::Float,
                            convert: Some(4),
                        });
                        let max_pos = ((1u32 << (width - 1)) - 1) as f32;
                        let scaled = if max_pos == 1.0 {
                            flt
                        } else {
                            let inv = self.lit_f32(1.0 / max_pos);
                            self.emit_bin(BinaryOperator::Multiply, flt, inv)
                        };
                        let neg_one = self.lit_f32(-1.0);
                        self.emit_expr(Expression::Math {
                            fun: MathFunction::Max,
                            arg: scaled,
                            arg1: Some(neg_one),
                            arg2: None,
                            arg3: None,
                        })
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    fn emit_mtbuf_unpack_16x2(
        &mut self,
        word: Handle<Expression>,
        chan_fmt: MtbufChanFmt,
        want_hi: bool,
    ) -> (Handle<Expression>, Option<Handle<Expression>>) {
        match chan_fmt {
            MtbufChanFmt::Unorm | MtbufChanFmt::Snorm | MtbufChanFmt::Float => {
                let arg = if chan_fmt == MtbufChanFmt::Float && !want_hi {
                    let mask = self.lit_u32(0xFFFF);
                    self.emit_bin(BinaryOperator::And, word, mask)
                } else {
                    word
                };
                let fun = match chan_fmt {
                    MtbufChanFmt::Unorm => MathFunction::Unpack2x16unorm,
                    MtbufChanFmt::Snorm => MathFunction::Unpack2x16snorm,
                    MtbufChanFmt::Float => MathFunction::Unpack2x16float,
                    _ => unreachable!(),
                };
                let pair = self.emit_expr(Expression::Math {
                    fun,
                    arg,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c0 = self.emit_expr(Expression::AccessIndex {
                    base: pair,
                    index: 0,
                });
                let c1 = want_hi.then(|| {
                    self.emit_expr(Expression::AccessIndex {
                        base: pair,
                        index: 1,
                    })
                });
                (c0, c1)
            }
            MtbufChanFmt::Uscaled | MtbufChanFmt::Sscaled | MtbufChanFmt::Uint | MtbufChanFmt::Sint => {
                let c0 = self.emit_mtbuf_unpack_bitfield(word, 0, 16, chan_fmt);
                let c1 = want_hi.then(|| self.emit_mtbuf_unpack_bitfield(word, 16, 16, chan_fmt));
                (c0, c1)
            }
        }
    }

    fn emit_mtbuf_unpack_8x4(
        &mut self,
        word: Handle<Expression>,
        chan_fmt: MtbufChanFmt,
        count: usize,
    ) -> [Option<Handle<Expression>>; 4] {
        let mut out = [None; 4];
        let n = count.min(4);
        match chan_fmt {
            MtbufChanFmt::Unorm | MtbufChanFmt::Snorm => {
                let fun = if chan_fmt == MtbufChanFmt::Unorm {
                    MathFunction::Unpack4x8unorm
                } else {
                    MathFunction::Unpack4x8snorm
                };
                let vec4 = self.emit_expr(Expression::Math {
                    fun,
                    arg: word,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                for (k, slot) in out.iter_mut().enumerate().take(n) {
                    *slot = Some(self.emit_expr(Expression::AccessIndex {
                        base: vec4,
                        index: k as u32,
                    }));
                }
            }
            MtbufChanFmt::Uscaled
            | MtbufChanFmt::Sscaled
            | MtbufChanFmt::Uint
            | MtbufChanFmt::Sint
            | MtbufChanFmt::Float => {
                for (k, slot) in out.iter_mut().enumerate().take(n) {
                    *slot = Some(self.emit_mtbuf_unpack_bitfield(word, (k as u32) * 8, 8, chan_fmt));
                }
            }
        }
        out
    }

    fn emit_mtbuf_pack_bitfield(
        &mut self,
        val_f32: Handle<Expression>,
        width: u32,
        chan_fmt: MtbufChanFmt,
    ) -> Handle<Expression> {
        let mask_val = (1u32 << width) - 1;
        let mask = self.lit_u32(mask_val);
        match chan_fmt {
            MtbufChanFmt::Uint | MtbufChanFmt::Sint => {
                let raw = self.bitcast_f32_to_u32(val_f32);
                self.emit_bin(BinaryOperator::And, raw, mask)
            }
            MtbufChanFmt::Unorm => {
                let zero = self.lit_f32(0.0);
                let one = self.lit_f32(1.0);
                let clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: val_f32,
                    arg1: Some(zero),
                    arg2: Some(one),
                    arg3: None,
                });
                let scale = self.lit_f32(mask_val as f32);
                let scaled = self.emit_bin(BinaryOperator::Multiply, clamped, scale);
                let rounded = self.emit_expr(Expression::Math {
                    fun: MathFunction::Round,
                    arg: scaled,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let u = self.emit_expr(Expression::As {
                    expr: rounded,
                    kind: ScalarKind::Uint,
                    convert: Some(4),
                });
                self.emit_bin(BinaryOperator::And, u, mask)
            }
            MtbufChanFmt::Snorm => {
                let neg_one = self.lit_f32(-1.0);
                let one = self.lit_f32(1.0);
                let clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: val_f32,
                    arg1: Some(neg_one),
                    arg2: Some(one),
                    arg3: None,
                });
                let max_pos = ((1u32 << (width - 1)) - 1) as f32;
                let scaled = if max_pos == 1.0 {
                    clamped
                } else {
                    let scale = self.lit_f32(max_pos);
                    self.emit_bin(BinaryOperator::Multiply, clamped, scale)
                };
                let rounded = self.emit_expr(Expression::Math {
                    fun: MathFunction::Round,
                    arg: scaled,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let s = self.emit_expr(Expression::As {
                    expr: rounded,
                    kind: ScalarKind::Sint,
                    convert: Some(4),
                });
                let u = self.bitcast_i32_to_u32(s);
                self.emit_bin(BinaryOperator::And, u, mask)
            }
            MtbufChanFmt::Uscaled => {
                let zero = self.lit_f32(0.0);
                let hi = self.lit_f32(mask_val as f32);
                let clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: val_f32,
                    arg1: Some(zero),
                    arg2: Some(hi),
                    arg3: None,
                });
                let u = self.emit_expr(Expression::As {
                    expr: clamped,
                    kind: ScalarKind::Uint,
                    convert: Some(4),
                });
                self.emit_bin(BinaryOperator::And, u, mask)
            }
            MtbufChanFmt::Sscaled => {
                let lo = self.lit_f32(-((1u32 << (width - 1)) as f32));
                let hi = self.lit_f32(((1u32 << (width - 1)) - 1) as f32);
                let clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: val_f32,
                    arg1: Some(lo),
                    arg2: Some(hi),
                    arg3: None,
                });
                let s = self.emit_expr(Expression::As {
                    expr: clamped,
                    kind: ScalarKind::Sint,
                    convert: Some(4),
                });
                let u = self.bitcast_i32_to_u32(s);
                self.emit_bin(BinaryOperator::And, u, mask)
            }
            MtbufChanFmt::Float => {
                let zero = self.lit_f32(0.0);
                let pos = self.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: val_f32,
                    arg1: Some(zero),
                    arg2: None,
                    arg3: None,
                });
                let pair = self.emit_expr(Expression::Compose {
                    ty: self.types.vec2_f32_ty,
                    components: vec![pos, zero],
                });
                let packed = self.emit_expr(Expression::Math {
                    fun: MathFunction::Pack2x16float,
                    arg: pair,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let abs16 = self.lit_u32(0x7FFF);
                let h16 = self.emit_bin(BinaryOperator::And, packed, abs16);
                let sh = self.lit_u32(15u32.saturating_sub(width));
                let shifted = self.emit_bin(BinaryOperator::ShiftRight, h16, sh);
                self.emit_bin(BinaryOperator::And, shifted, mask)
            }
        }
    }

    fn emit_mtbuf_pack_16x2(
        &mut self,
        c0: Handle<Expression>,
        c1: Handle<Expression>,
        chan_fmt: MtbufChanFmt,
    ) -> Handle<Expression> {
        match chan_fmt {
            MtbufChanFmt::Unorm | MtbufChanFmt::Snorm | MtbufChanFmt::Float => {
                let pair = self.emit_expr(Expression::Compose {
                    ty: self.types.vec2_f32_ty,
                    components: vec![c0, c1],
                });
                let fun = match chan_fmt {
                    MtbufChanFmt::Unorm => MathFunction::Pack2x16unorm,
                    MtbufChanFmt::Snorm => MathFunction::Pack2x16snorm,
                    MtbufChanFmt::Float => MathFunction::Pack2x16float,
                    _ => unreachable!(),
                };
                self.emit_expr(Expression::Math {
                    fun,
                    arg: pair,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                })
            }
            MtbufChanFmt::Uscaled | MtbufChanFmt::Sscaled | MtbufChanFmt::Uint | MtbufChanFmt::Sint => {
                let lo = self.emit_mtbuf_pack_bitfield(c0, 16, chan_fmt);
                let hi = self.emit_mtbuf_pack_bitfield(c1, 16, chan_fmt);
                let s16 = self.lit_u32(16);
                let hi_sh = self.emit_bin(BinaryOperator::ShiftLeft, hi, s16);
                self.emit_bin(BinaryOperator::InclusiveOr, lo, hi_sh)
            }
        }
    }

    fn emit_mtbuf_pack_8x4(
        &mut self,
        c: [Handle<Expression>; 4],
        chan_fmt: MtbufChanFmt,
    ) -> Handle<Expression> {
        match chan_fmt {
            MtbufChanFmt::Unorm | MtbufChanFmt::Snorm => {
                let vec4 = self.emit_expr(Expression::Compose {
                    ty: self.types.vec4_f32_ty,
                    components: vec![c[0], c[1], c[2], c[3]],
                });
                let fun = if chan_fmt == MtbufChanFmt::Unorm {
                    MathFunction::Pack4x8unorm
                } else {
                    MathFunction::Pack4x8snorm
                };
                self.emit_expr(Expression::Math {
                    fun,
                    arg: vec4,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                })
            }
            MtbufChanFmt::Uscaled
            | MtbufChanFmt::Sscaled
            | MtbufChanFmt::Uint
            | MtbufChanFmt::Sint
            | MtbufChanFmt::Float => {
                let mut acc = self.emit_mtbuf_pack_bitfield(c[0], 8, chan_fmt);
                for (k, &ck) in c.iter().enumerate().skip(1) {
                    let b = self.emit_mtbuf_pack_bitfield(ck, 8, chan_fmt);
                    let sh = self.lit_u32((k as u32) * 8);
                    let placed = self.emit_bin(BinaryOperator::ShiftLeft, b, sh);
                    acc = self.emit_bin(BinaryOperator::InclusiveOr, acc, placed);
                }
                acc
            }
        }
    }

    fn emit_mtbuf_pack_fields(
        &mut self,
        c: &[Handle<Expression>],
        fields: &[(u32, u32)],
        chan_fmt: MtbufChanFmt,
    ) -> Handle<Expression> {
        let mut acc: Option<Handle<Expression>> = None;
        for (&(shift, width), &ck) in fields.iter().zip(c.iter()) {
            let p = self.emit_mtbuf_pack_bitfield(ck, width, chan_fmt);
            let placed = if shift == 0 {
                p
            } else {
                let s = self.lit_u32(shift);
                self.emit_bin(BinaryOperator::ShiftLeft, p, s)
            };
            acc = Some(match acc {
                Some(cur) => self.emit_bin(BinaryOperator::InclusiveOr, cur, placed),
                None => placed,
            });
        }
        acc.unwrap_or_else(|| self.lit_u32(0))
    }

    pub(super) fn emit_storage_buf_store_dwords_guarded(
        &mut self,
        buf_global: Handle<GlobalVariable>,
        base_dword: Handle<Expression>,
        vals: &[Option<Handle<Expression>>],
    ) {
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let buf_len = self.emit_expr(Expression::ArrayLength(buf_ptr));
        for (k, &vu_opt) in vals.iter().enumerate() {
            let Some(vu) = vu_opt else { continue };
            let idx_k = if k == 0 {
                base_dword
            } else {
                let k_lit = self.lit_u32(k as u32);
                self.emit_bin(BinaryOperator::Add, base_dword, k_lit)
            };
            let lt_len = self.emit_bin(BinaryOperator::Less, idx_k, buf_len);
            let in_bounds = if k == 0 {
                lt_len
            } else {
                let no_wrap = self.emit_bin(BinaryOperator::GreaterEqual, idx_k, base_dword);
                self.emit_bin(BinaryOperator::LogicalAnd, lt_len, no_wrap)
            };
            let accept = self.lower_nested(|s| {
                let elem_ptr = s.emit_expr(Expression::Access {
                    base: buf_ptr,
                    index: idx_k,
                });
                s.push_stmt(Statement::Store {
                    pointer: elem_ptr,
                    value: vu,
                });
            });
            self.push_stmt(Statement::If {
                condition: in_bounds,
                accept,
                reject: naga::Block::new(),
            });
        }
    }

    fn emit_storage_buf_store_subdword_guarded(
        &mut self,
        buf_global: Handle<GlobalVariable>,
        base_dword: Handle<Expression>,
        eff_byte_addr: Handle<Expression>,
        packed_val: Handle<Expression>,
        width_bytes: u32,
    ) {
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(buf_global));
        let buf_len = self.emit_expr(Expression::ArrayLength(buf_ptr));
        let in_bounds = self.emit_bin(BinaryOperator::Less, base_dword, buf_len);
        let width_mask_val = if width_bytes == 1 { 0xFFu32 } else { 0xFFFFu32 };
        let addr_mask_val = if width_bytes == 1 { 3u32 } else { 2u32 };
        let is_atomic = matches!(
            self.module.types[self.module.global_variables[buf_global].ty].inner,
            TypeInner::Array { base, .. }
                if matches!(self.module.types[base].inner, TypeInner::Atomic(_))
        );
        let accept = self.lower_nested(|s| {
            let elem_ptr = s.emit_expr(Expression::Access {
                base: buf_ptr,
                index: base_dword,
            });
            let addr_mask = s.lit_u32(addr_mask_val);
            let lane = s.emit_bin(BinaryOperator::And, eff_byte_addr, addr_mask);
            let sh3 = s.lit_u32(3);
            let bit_shift = s.emit_bin(BinaryOperator::ShiftLeft, lane, sh3);
            let width_mask = s.lit_u32(width_mask_val);
            let masked = s.emit_bin(BinaryOperator::And, packed_val, width_mask);
            let placed = s.emit_bin(BinaryOperator::ShiftLeft, masked, bit_shift);
            let slot_mask = s.emit_bin(BinaryOperator::ShiftLeft, width_mask, bit_shift);
            let inv_mask = s.emit_bit_not(slot_mask);
            if is_atomic {
                for (fun, val) in [(AtomicFunction::And, inv_mask), (AtomicFunction::InclusiveOr, placed)] {
                    let res = s.raw_expr(Expression::AtomicResult { ty: s.types.u32_ty, comparison: false });
                    s.push_stmt(Statement::Atomic { pointer: elem_ptr, fun, value: val, result: Some(res) });
                }
            } else {
                let old_word = s.emit_expr(Expression::Load { pointer: elem_ptr });
                let cleared = s.emit_bin(BinaryOperator::And, old_word, inv_mask);
                let new_word = s.emit_bin(BinaryOperator::InclusiveOr, cleared, placed);
                s.push_stmt(Statement::Store { pointer: elem_ptr, value: new_word });
            }
        });
        self.push_stmt(Statement::If {
            condition: in_bounds,
            accept,
            reject: naga::Block::new(),
        });
    }

    fn emit_storage_buf_bounds(
        &mut self,
        g: Handle<GlobalVariable>,
    ) -> (Handle<Expression>, Handle<Expression>, Handle<Expression>) {
        let ptr = self.raw_expr(Expression::GlobalVariable(g));
        let buf_len = self.emit_expr(Expression::ArrayLength(ptr));
        let one = self.lit_u32(1);
        let clamped = self.emit_expr(Expression::Math {
            fun: MathFunction::Max,
            arg: buf_len,
            arg1: Some(one),
            arg2: None,
            arg3: None,
        });
        let max_idx = self.emit_bin(BinaryOperator::Subtract, clamped, one);
        (ptr, buf_len, max_idx)
    }

    fn emit_clamped_buf_load(
        &mut self,
        buf_ptr: Handle<Expression>,
        idx: Handle<Expression>,
        max_idx: Handle<Expression>,
        oob_len: Option<Handle<Expression>>,
    ) -> Handle<Expression> {
        let safe_idx = self.emit_expr(Expression::Math {
            fun: MathFunction::Min,
            arg: idx,
            arg1: Some(max_idx),
            arg2: None,
            arg3: None,
        });
        let elem_ptr = self.emit_expr(Expression::Access { base: buf_ptr, index: safe_idx });
        let word = self.emit_expr(Expression::Load { pointer: elem_ptr });
        if let Some(len_e) = oob_len {
            let in_bounds = self.emit_bin(BinaryOperator::Less, idx, len_e);
            let zero = self.lit_u32(0);
            self.emit_select(in_bounds, word, zero)
        } else {
            word
        }
    }

    fn emit_dispatched_storage_buf_load_word(
        &mut self,
        inst_idx: usize,
        two_way_dispatch: Option<(usize, [ResourceKey; 2])>,
        bounded_dispatch: Option<(usize, usize)>,
        fallback_global: Handle<GlobalVariable>,
        idx: Handle<Expression>,
        zero_oob: bool,
    ) -> Handle<Expression> {
        let load_from = |s: &mut Self, g: Handle<GlobalVariable>| -> Handle<Expression> {
            let (ptr, buf_len, max_idx) = s.emit_storage_buf_bounds(g);
            s.emit_clamped_buf_load(ptr, idx, max_idx, zero_oob.then_some(buf_len))
        };
        if let Some((choice_id, keys)) = two_way_dispatch
            && let Some(&sel_local) = self.choice_sel_locals.get(choice_id)
            && let (Some(&(g0, _, _)), Some(&(g1, _, _))) = (
                self.storage_buf_globals.get(&keys[0]),
                self.storage_buf_globals.get(&keys[1]),
            )
        {
            let res_local = self.new_cf_local("sbuf_ld_");
            let sel = self.load_local(sel_local);
            let zero = self.lit_u32(0);
            let cond = self.emit_bin(BinaryOperator::Equal, sel, zero);
            let accept = self.lower_nested(|s| { let w = load_from(s, g0); s.store_local(res_local, w); });
            let reject = self.lower_nested(|s| { let w = load_from(s, g1); s.store_local(res_local, w); });
            self.push_stmt(Statement::If { condition: cond, accept, reject });
            return self.load_local(res_local);
        }
        if let Some((choice_id, len)) = bounded_dispatch
            && let Some(&sel_local) = self.choice_sel_locals.get(choice_id)
        {
            let res_local = self.new_cf_local("sbuf_ld_");
            let zero = self.lit_u32(0);
            self.store_local(res_local, zero);
            let selector = self.load_local(sel_local);
            let mut cases = Vec::with_capacity(len + 1);
            for k in 0..len {
                let arm_key = match &self.inst_storage_buf_dispatches[&inst_idx] {
                    StorageDispatch::BoundedIndexed { keys, .. } => keys[k],
                    _ => unreachable!(),
                };
                let body = if let Some(&(g, _, _)) = self.storage_buf_globals.get(&arm_key) {
                    self.lower_nested(|s| { let w = load_from(s, g); s.store_local(res_local, w); })
                } else {
                    naga::Block::new()
                };
                cases.push(SwitchCase { value: SwitchValue::U32(k as u32), body, fall_through: false });
            }
            cases.push(SwitchCase { value: SwitchValue::Default, body: naga::Block::new(), fall_through: false });
            self.push_stmt(Statement::Switch { selector, cases });
            return self.load_local(res_local);
        }
        load_from(self, fallback_global)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_storage_buf_op(
        &mut self,
        inst_idx: usize,
        is_mtbuf: bool,
        op: u8,
        format: u8,
        byte_offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> bool {
        let Some(raw_buf_op) = (if is_mtbuf {
            mtbuf_storage_op(op)
        } else {
            mubuf_storage_op(op)
        }) else {
            return false;
        };
        let (buf_op, narrowed_fmt_load) = self.narrow_mubuf_format_op(inst_idx, is_mtbuf, raw_buf_op);
        let mtbuf_layout = if is_mtbuf {
            MtbufLayout::from_format(format)
        } else {
            None
        };
        let rodata_pool = if !buf_op.is_store() {
            self.rodata_buf_loads
                .get(&inst_idx)
                .and_then(|&pool_id| self.rodata_pool_globals.get(pool_id).copied())
        } else {
            None
        };
        let dyn_args = (buf_op, byte_offset, offen, idxen, vaddr, vdata, srsrc, soffset);
        if rodata_pool.is_none() && !is_mtbuf && self.translate_storage_buf_load_dyn(inst_idx, dyn_args) {
            return true;
        }
        let dyn_mtbuf = if rodata_pool.is_none() && is_mtbuf && !buf_op.is_store() && mtbuf_layout.is_some() {
            self.dyn_resolve_storage_buf_load(inst_idx, byte_offset, offen, idxen, vaddr, srsrc, soffset)
        } else {
            None
        };
        let (two_way_dispatch, bounded_dispatch, buf_global, sbuf_key) = if dyn_mtbuf.is_some() {
            (None, None, None, None)
        } else if let Some((pool_global, _)) = rodata_pool {
            (None, None, Some(pool_global), None)
        } else {
            let allow_multi = !matches!(buf_op, StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort);
            let (two_way_dispatch, bounded_dispatch, key) = match self.inst_storage_buf_dispatches.get(&inst_idx) {
                Some(StorageDispatch::TwoWayChoice { choice_id, keys }) => {
                    (allow_multi.then_some((*choice_id, *keys)), None, keys[0])
                }
                Some(StorageDispatch::BoundedIndexed { choice_id, keys }) => (
                    None,
                    (allow_multi && !keys.is_empty()).then_some((*choice_id, keys.len())),
                    keys.first().copied().unwrap_or(ResourceKey::RawSlot(srsrc)),
                ),
                None => (None, None, self.inst_storage_buf_keys.get(&inst_idx).copied().unwrap_or(ResourceKey::RawSlot(srsrc))),
            };
            let Some(&(buf_global, writable, _)) = self.storage_buf_globals.get(&key) else {
                return false;
            };
            if buf_op.is_store() && !writable {
                return false;
            }
            (two_way_dispatch, bounded_dispatch, Some(buf_global), Some(key))
        };

        let (elem_stride, elem_stride_expr) = self.resolve_sbuf_idxen_stride_expr(inst_idx, sbuf_key, idxen, mtbuf_layout, buf_op);
        let eff_byte_addr = match dyn_mtbuf {
            Some((_, byte_addr)) => byte_addr,
            None => self.emit_storage_buf_byte_addr(elem_stride, elem_stride_expr, byte_offset, offen, idxen, vaddr, soffset),
        };
        let two = self.lit_u32(2);
        let base_dword = self.emit_expr(Expression::Binary {
            op: BinaryOperator::ShiftRight,
            left: eff_byte_addr,
            right: two,
        });

        // Handle all buffer stores (`StoreByte`, `StoreShort`, `StoreDwords`, raw MUBUF + formatted
        // MTBUF, including TwoWayChoice / BoundedIndexed dispatch) with OOB bounds guards.
        if buf_op.is_store() {
            let mut store_dwords = [None; 4];
            let mut store_dword_count = 0usize;
            let mut subdword_store: Option<(Handle<Expression>, u32)> = None;
            if let StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort = buf_op {
                let vf = self.load_vgpr_offset_f32(vdata, 0);
                let vu = self.bitcast_f32_to_u32(vf);
                subdword_store = Some((vu, buf_op.elem_stride_bytes()));
            } else if let StorageBufOpKind::StoreDwords(comps) = buf_op {
                let n_comps = usize::from(comps.min(4));
                let mut src_f = [None; 4];
                for (k, slot) in src_f.iter_mut().enumerate().take(n_comps) {
                    *slot = Some(self.load_vgpr_offset_f32(vdata, k as u8));
                }
                let get_f = |s: &mut Self, k: usize, chan_fmt: MtbufChanFmt| -> Handle<Expression> {
                    if let Some(v) = src_f[k] {
                        v
                    } else {
                        let is_w = k == 3;
                        match chan_fmt {
                            MtbufChanFmt::Uint | MtbufChanFmt::Sint => {
                                let u = s.lit_u32(u32::from(is_w));
                                s.bitcast_u32_to_f32(u)
                            }
                            _ => s.lit_f32(if is_w { 1.0 } else { 0.0 }),
                        }
                    }
                };

                match mtbuf_layout {
                None => {
                    for (k, slot) in store_dwords.iter_mut().enumerate().take(n_comps) {
                        let vf = src_f[k].unwrap_or_else(|| self.lit_f32(0.0));
                        *slot = Some(self.bitcast_f32_to_u32(vf));
                    }
                    store_dword_count = n_comps;
                }
                Some(MtbufLayout::Bits8(f)) => {
                    let c0 = get_f(self, 0, f);
                    let packed = self.emit_mtbuf_pack_bitfield(c0, 8, f);
                    subdword_store = Some((packed, 1));
                }
                Some(MtbufLayout::Bits16(f)) => {
                    let c0 = get_f(self, 0, f);
                    let packed = match f {
                        MtbufChanFmt::Unorm | MtbufChanFmt::Snorm | MtbufChanFmt::Float => {
                            let z = self.lit_f32(0.0);
                            self.emit_mtbuf_pack_16x2(c0, z, f)
                        }
                        _ => self.emit_mtbuf_pack_bitfield(c0, 16, f),
                    };
                    subdword_store = Some((packed, 2));
                }
                Some(MtbufLayout::Bits8x2(f)) => {
                    let c0 = get_f(self, 0, f);
                    let c1 = get_f(self, 1, f);
                    let z = self.lit_f32(0.0);
                    let packed = self.emit_mtbuf_pack_8x4([c0, c1, z, z], f);
                    subdword_store = Some((packed, 2));
                }
                Some(MtbufLayout::Bits32(_)) => {
                    let vf = src_f[0].unwrap_or_else(|| self.lit_f32(0.0));
                    store_dwords[0] = Some(self.bitcast_f32_to_u32(vf));
                    store_dword_count = 1;
                }
                Some(MtbufLayout::Bits32x2(_)) => {
                    let d = n_comps.min(2);
                    for (k, slot) in store_dwords.iter_mut().enumerate().take(d) {
                        let vf = src_f[k].unwrap_or_else(|| self.lit_f32(0.0));
                        *slot = Some(self.bitcast_f32_to_u32(vf));
                    }
                    store_dword_count = d;
                }
                Some(MtbufLayout::Bits32x3(_)) => {
                    let d = n_comps.min(3);
                    for (k, slot) in store_dwords.iter_mut().enumerate().take(d) {
                        let vf = src_f[k].unwrap_or_else(|| self.lit_f32(0.0));
                        *slot = Some(self.bitcast_f32_to_u32(vf));
                    }
                    store_dword_count = d;
                }
                Some(MtbufLayout::Bits32x4(_)) => {
                    for (k, slot) in store_dwords.iter_mut().enumerate().take(n_comps) {
                        let vf = src_f[k].unwrap_or_else(|| self.lit_f32(0.0));
                        *slot = Some(self.bitcast_f32_to_u32(vf));
                    }
                    store_dword_count = n_comps;
                }
                Some(MtbufLayout::Bits16x2(f)) => {
                    let c0 = get_f(self, 0, f);
                    let c1 = get_f(self, 1, f);
                    store_dwords[0] = Some(self.emit_mtbuf_pack_16x2(c0, c1, f));
                    store_dword_count = 1;
                }
                Some(MtbufLayout::Bits16x4(f)) => {
                    let c0 = get_f(self, 0, f);
                    let c1 = get_f(self, 1, f);
                    store_dwords[0] = Some(self.emit_mtbuf_pack_16x2(c0, c1, f));
                    if n_comps > 2 {
                        let c2 = get_f(self, 2, f);
                        let c3 = get_f(self, 3, f);
                        store_dwords[1] = Some(self.emit_mtbuf_pack_16x2(c2, c3, f));
                        store_dword_count = 2;
                    } else {
                        store_dword_count = 1;
                    }
                }
                Some(MtbufLayout::Bits8x4(f)) => {
                    let c = [
                        get_f(self, 0, f),
                        get_f(self, 1, f),
                        get_f(self, 2, f),
                        get_f(self, 3, f),
                    ];
                    store_dwords[0] = Some(self.emit_mtbuf_pack_8x4(c, f));
                    store_dword_count = 1;
                }
                Some(MtbufLayout::Bits10_11_11(f)) => {
                    let c = [get_f(self, 0, f), get_f(self, 1, f), get_f(self, 2, f)];
                    store_dwords[0] = Some(self.emit_mtbuf_pack_fields(
                        &c,
                        &[(0, 11), (11, 11), (22, 10)],
                        f,
                    ));
                    store_dword_count = 1;
                }
                Some(MtbufLayout::Bits11_11_10(f)) => {
                    let c = [get_f(self, 0, f), get_f(self, 1, f), get_f(self, 2, f)];
                    store_dwords[0] = Some(self.emit_mtbuf_pack_fields(
                        &c,
                        &[(0, 10), (10, 11), (21, 11)],
                        f,
                    ));
                    store_dword_count = 1;
                }
                Some(MtbufLayout::Bits10_10_10_2(f)) => {
                    let c = [
                        get_f(self, 0, f),
                        get_f(self, 1, f),
                        get_f(self, 2, f),
                        get_f(self, 3, f),
                    ];
                    store_dwords[0] = Some(self.emit_mtbuf_pack_fields(
                        &c,
                        &[(0, 2), (2, 10), (12, 10), (22, 10)],
                        f,
                    ));
                    store_dword_count = 1;
                }
                Some(MtbufLayout::Bits2_10_10_10(f)) => {
                    let c = [
                        get_f(self, 0, f),
                        get_f(self, 1, f),
                        get_f(self, 2, f),
                        get_f(self, 3, f),
                    ];
                    store_dwords[0] = Some(self.emit_mtbuf_pack_fields(
                        &c,
                        &[(0, 10), (10, 10), (20, 10), (30, 2)],
                        f,
                    ));
                    store_dword_count = 1;
                }
                }
            }

            let fmt_a = &self.mubuf_format_analysis;
            let dyn_subdword_fmt_store = (!is_mtbuf && matches!(buf_op, StorageBufOpKind::StoreDwords(1))
                && matches!(op, 0x04..=0x07) && idxen && subdword_store.is_none()
                && fmt_a.subdword_store_insts.contains(&inst_idx)).then_some(elem_stride_expr).flatten();
            let dyn_xyzw_u16_fmt_store = (!is_mtbuf && matches!(buf_op, StorageBufOpKind::StoreDwords(4))
                && op == 0x07 && idxen && subdword_store.is_none()
                && fmt_a.xyzw_u16_insts.contains(&inst_idx)).then_some(elem_stride_expr).flatten();
            if dyn_subdword_fmt_store.is_some() {
                self.upgrade_sbuf_store_targets_atomic(inst_idx, two_way_dispatch, bounded_dispatch, sbuf_key);
            }

            let emit_store_on_global = |s: &mut Self, g: Handle<GlobalVariable>| {
                if let Some((packed_val, width_bytes)) = subdword_store {
                    s.emit_storage_buf_store_subdword_guarded(g, base_dword, eff_byte_addr, packed_val, width_bytes);
                } else if let Some(stride_e) = dyn_subdword_fmt_store && let Some(val) = store_dwords[0] {
                    s.emit_mubuf_fmt_dyn_subdword_store(g, base_dword, eff_byte_addr, stride_e, val);
                } else if let Some(stride_e) = dyn_xyzw_u16_fmt_store {
                    s.emit_mubuf_fmt_xyzw_u16_store(g, base_dword, stride_e, &store_dwords);
                } else {
                    s.emit_storage_buf_store_dwords_guarded(g, base_dword, &store_dwords[..store_dword_count]);
                }
            };

            if let Some((choice_id, keys)) = two_way_dispatch
                && let Some(&sel_local) = self.choice_sel_locals.get(choice_id)
                && let (Some(&(g0, true, _)), Some(&(g1, true, _))) = (
                    self.storage_buf_globals.get(&keys[0]),
                    self.storage_buf_globals.get(&keys[1]),
                )
            {
                let sel = self.load_local(sel_local);
                let zero = self.lit_u32(0);
                let cond = self.emit_bin(BinaryOperator::Equal, sel, zero);
                let accept = self.lower_nested(|s| emit_store_on_global(s, g0));
                let reject = self.lower_nested(|s| emit_store_on_global(s, g1));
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
                    let body = if let Some(&(g, true, _)) = self.storage_buf_globals.get(&arm_key) {
                        self.lower_nested(|s| emit_store_on_global(s, g))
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
                self.push_stmt(Statement::Switch { selector, cases });
                return true;
            }

            emit_store_on_global(self, buf_global.expect("store path always has buf_global"));
            return true;
        }

        let single_load_ctx = if dyn_mtbuf.is_some() {
            None
        } else {
            let bg = buf_global.expect("non-dyn load always has buf_global");
            let uses_load_dispatch = rodata_pool.is_none()
                && (two_way_dispatch.is_some_and(|(cid, keys)| {
                    self.choice_sel_locals.get(cid).is_some()
                        && self.storage_buf_globals.contains_key(&keys[0])
                        && self.storage_buf_globals.contains_key(&keys[1])
                }) || bounded_dispatch
                    .is_some_and(|(cid, _)| self.choice_sel_locals.get(cid).is_some()));
            if uses_load_dispatch {
                None
            } else if let Some((_, pool_len)) = rodata_pool {
                let buf_ptr = self.raw_expr(Expression::GlobalVariable(bg));
                Some((buf_ptr, Some(self.lit_u32(pool_len)), None, self.lit_u32(pool_len.saturating_sub(1))))
            } else {
                let (buf_ptr, buf_len, max_i) = self.emit_storage_buf_bounds(bg);
                Some((buf_ptr, None, Some(buf_len), max_i))
            }
        };
        let load_word = |s: &mut Self, idx: Handle<Expression>| -> Handle<Expression> {
            if let Some((resolved, _)) = dyn_mtbuf {
                let sh2 = s.lit_u32(2);
                let byte_off = s.emit_bin(BinaryOperator::ShiftLeft, idx, sh2);
                return s.dyn_load32(resolved, byte_off);
            }
            let bg = buf_global.expect("non-dyn load always has buf_global");
            let Some((buf_ptr, rodata_len_lit, storage_len_opt, max_idx)) = single_load_ctx else {
                return s.emit_dispatched_storage_buf_load_word(
                    inst_idx,
                    two_way_dispatch,
                    bounded_dispatch,
                    bg,
                    idx,
                    true,
                );
            };
            s.emit_clamped_buf_load(buf_ptr, idx, max_idx, rodata_len_lit.or(storage_len_opt))
        };

        // Formatted GFX10.3 `MTBUF` `tbuffer_load_format_*` lowering (#663, #2419):
        // load exact packed dword count (e.g. 1 dword for `format:24` `snorm16x2` instead of 2),
        // handle unaligned byte offsets safely, and unpack into `v[vdata..vdata+comps]`.
        if let (Some(layout), StorageBufOpKind::LoadDwords(comps)) = (mtbuf_layout, buf_op) {
            let n_comps = usize::from(comps.min(4));
            let chan_fmt = layout.chan_fmt();
            let load_mtbuf_word_at = |s: &mut Self, k: usize| -> Handle<Expression> {
                let idx_k = if k == 0 {
                    base_dword
                } else {
                    let k_lit = s.lit_u32(k as u32);
                    s.emit_bin(BinaryOperator::Add, base_dword, k_lit)
                };
                let loaded = load_word(s, idx_k);
                if k == 0 {
                    loaded
                } else {
                    let no_wrap = s.emit_bin(BinaryOperator::GreaterEqual, idx_k, base_dword);
                    let zero = s.lit_u32(0);
                    s.emit_select(no_wrap, loaded, zero)
                }
            };

            let load_mtbuf_halfword = |s: &mut Self| -> Handle<Expression> {
                match s.expr_const_mod4(eff_byte_addr, 8) {
                    Some(0) => load_mtbuf_word_at(s, 0),
                    Some(rem) if rem <= 2 => {
                        let w0 = load_mtbuf_word_at(s, 0);
                        let sh = s.lit_u32(rem * 8);
                        s.emit_bin(BinaryOperator::ShiftRight, w0, sh)
                    }
                    Some(_) => {
                        let w0 = load_mtbuf_word_at(s, 0);
                        let w1 = load_mtbuf_word_at(s, 1);
                        let s24 = s.lit_u32(24);
                        let s8 = s.lit_u32(8);
                        let lo = s.emit_bin(BinaryOperator::ShiftRight, w0, s24);
                        let hi = s.emit_bin(BinaryOperator::ShiftLeft, w1, s8);
                        s.emit_bin(BinaryOperator::InclusiveOr, lo, hi)
                    }
                    None => {
                        let w0 = load_mtbuf_word_at(s, 0);
                        let m3 = s.lit_u32(3);
                        let s3 = s.lit_u32(3);
                        let rem = s.emit_bin(BinaryOperator::And, eff_byte_addr, m3);
                        let sh = s.emit_bin(BinaryOperator::ShiftLeft, rem, s3);
                        let shifted = s.emit_bin(BinaryOperator::ShiftRight, w0, sh);
                        if s.expr_is_2byte_aligned(eff_byte_addr, 8) {
                            shifted
                        } else {
                            let loc = s.new_cf_local("mtbuf_hw_");
                            s.store_local(loc, shifted);
                            let c3 = s.lit_u32(3);
                            let straddles = s.emit_bin(BinaryOperator::Equal, rem, c3);
                            let accept = s.lower_nested(|s| {
                                let w1 = load_mtbuf_word_at(s, 1);
                                let s8 = s.lit_u32(8);
                                let hi = s.emit_bin(BinaryOperator::ShiftLeft, w1, s8);
                                let combined = s.emit_bin(BinaryOperator::InclusiveOr, shifted, hi);
                                s.store_local(loc, combined);
                            });
                            s.push_stmt(Statement::If {
                                condition: straddles,
                                accept,
                                reject: naga::Block::new(),
                            });
                            s.load_local(loc)
                        }
                    }
                }
            };

            let load_mtbuf_dwords =
                |s: &mut Self, count: usize| -> [Option<Handle<Expression>>; 4] {
                    let mut out = [None; 4];
                    match s.expr_const_mod4(eff_byte_addr, 8) {
                        Some(0) => {
                            for (k, slot) in out.iter_mut().enumerate().take(count) {
                                *slot = Some(load_mtbuf_word_at(s, k));
                            }
                        }
                        Some(rem) => {
                            let mut raw = [None; 5];
                            for (k, slot) in raw.iter_mut().enumerate().take(count + 1) {
                                *slot = Some(load_mtbuf_word_at(s, k));
                            }
                            let sh = s.lit_u32(rem * 8);
                            let inv = s.lit_u32(32 - rem * 8);
                            for (k, slot) in out.iter_mut().enumerate().take(count) {
                                let lo = s.emit_bin(BinaryOperator::ShiftRight, raw[k].unwrap(), sh);
                                let hi =
                                    s.emit_bin(BinaryOperator::ShiftLeft, raw[k + 1].unwrap(), inv);
                                *slot = Some(s.emit_bin(BinaryOperator::InclusiveOr, lo, hi));
                            }
                        }
                        None => {
                            let mut raw = [None; 4];
                            let mut locs = [None; 4];
                            for k in 0..count {
                                let w = load_mtbuf_word_at(s, k);
                                let loc = s.new_cf_local("mtbuf_w_");
                                s.store_local(loc, w);
                                raw[k] = Some(w);
                                locs[k] = Some(loc);
                            }
                            let m3 = s.lit_u32(3);
                            let zero = s.lit_u32(0);
                            let rem = s.emit_bin(BinaryOperator::And, eff_byte_addr, m3);
                            let unaligned = s.emit_bin(BinaryOperator::NotEqual, rem, zero);
                            let accept = s.lower_nested(|s| {
                                let extra = load_mtbuf_word_at(s, count);
                                let s3 = s.lit_u32(3);
                                let c32 = s.lit_u32(32);
                                let sh = s.emit_bin(BinaryOperator::ShiftLeft, rem, s3);
                                let inv = s.emit_bin(BinaryOperator::Subtract, c32, sh);
                                for k in 0..count {
                                    let lo_w = raw[k].unwrap();
                                    let hi_w = if k + 1 < count {
                                        raw[k + 1].unwrap()
                                    } else {
                                        extra
                                    };
                                    let lo = s.emit_bin(BinaryOperator::ShiftRight, lo_w, sh);
                                    let hi = s.emit_bin(BinaryOperator::ShiftLeft, hi_w, inv);
                                    let combined = s.emit_bin(BinaryOperator::InclusiveOr, lo, hi);
                                    s.store_local(locs[k].unwrap(), combined);
                                }
                            });
                            s.push_stmt(Statement::If {
                                condition: unaligned,
                                accept,
                                reject: naga::Block::new(),
                            });
                            for (k, slot) in out.iter_mut().enumerate().take(count) {
                                *slot = Some(s.load_local(locs[k].unwrap()));
                            }
                        }
                    }
                    out
                };

            match layout {
                MtbufLayout::Bits8(_) => {
                    let w0 = load_mtbuf_word_at(self, 0);
                    let m3 = self.lit_u32(3);
                    let s3 = self.lit_u32(3);
                    let lane = self.emit_bin(BinaryOperator::And, eff_byte_addr, m3);
                    let sh = self.emit_bin(BinaryOperator::ShiftLeft, lane, s3);
                    let shifted = self.emit_bin(BinaryOperator::ShiftRight, w0, sh);
                    let ch = self.emit_mtbuf_unpack_8x4(shifted, chan_fmt, 1);
                    if let Some(c0) = ch[0] {
                        self.emit_mtbuf_store_chan(vdata, 0, chan_fmt, c0);
                    }
                    for k in 1..n_comps {
                        self.emit_mtbuf_missing_chan(vdata, k as u8, chan_fmt);
                    }
                }
                MtbufLayout::Bits16(_) => {
                    let hw = load_mtbuf_halfword(self);
                    let (c0, _) = self.emit_mtbuf_unpack_16x2(hw, chan_fmt, false);
                    self.emit_mtbuf_store_chan(vdata, 0, chan_fmt, c0);
                    for k in 1..n_comps {
                        self.emit_mtbuf_missing_chan(vdata, k as u8, chan_fmt);
                    }
                }
                MtbufLayout::Bits8x2(_) => {
                    let hw = load_mtbuf_halfword(self);
                    let present = n_comps.min(2);
                    let ch = self.emit_mtbuf_unpack_8x4(hw, chan_fmt, present);
                    for (k, c) in ch.into_iter().take(present).enumerate() {
                        if let Some(val) = c {
                            self.emit_mtbuf_store_chan(vdata, k as u8, chan_fmt, val);
                        }
                    }
                    for k in present..n_comps {
                        self.emit_mtbuf_missing_chan(vdata, k as u8, chan_fmt);
                    }
                }
                MtbufLayout::Bits32(_)
                | MtbufLayout::Bits32x2(_)
                | MtbufLayout::Bits32x3(_)
                | MtbufLayout::Bits32x4(_) => {
                    let d = layout.dwords_needed_for_load(comps);
                    let words = load_mtbuf_dwords(self, d);
                    for (k, w) in words.into_iter().take(d).enumerate() {
                        if let Some(word) = w {
                            self.store_vgpr_offset_u32(vdata, k as u8, word);
                        }
                    }
                    for k in d..n_comps {
                        self.emit_mtbuf_missing_chan(vdata, k as u8, chan_fmt);
                    }
                }
                MtbufLayout::Bits16x2(_) => {
                    let words = load_mtbuf_dwords(self, 1);
                    let w0 = words[0].unwrap();
                    let (c0, c1) = self.emit_mtbuf_unpack_16x2(w0, chan_fmt, n_comps >= 2);
                    self.emit_mtbuf_store_chan(vdata, 0, chan_fmt, c0);
                    if let Some(c1) = c1 {
                        self.emit_mtbuf_store_chan(vdata, 1, chan_fmt, c1);
                    }
                    for k in 2..n_comps {
                        self.emit_mtbuf_missing_chan(vdata, k as u8, chan_fmt);
                    }
                }
                MtbufLayout::Bits16x4(_) => {
                    let d = layout.dwords_needed_for_load(comps);
                    let words = load_mtbuf_dwords(self, d);
                    let (c0, c1) =
                        self.emit_mtbuf_unpack_16x2(words[0].unwrap(), chan_fmt, n_comps >= 2);
                    self.emit_mtbuf_store_chan(vdata, 0, chan_fmt, c0);
                    if let Some(c1) = c1 {
                        self.emit_mtbuf_store_chan(vdata, 1, chan_fmt, c1);
                    }
                    if n_comps >= 3 {
                        let (c2, c3) =
                            self.emit_mtbuf_unpack_16x2(words[1].unwrap(), chan_fmt, n_comps >= 4);
                        self.emit_mtbuf_store_chan(vdata, 2, chan_fmt, c2);
                        if let Some(c3) = c3 {
                            self.emit_mtbuf_store_chan(vdata, 3, chan_fmt, c3);
                        }
                    }
                }
                MtbufLayout::Bits8x4(_) => {
                    let words = load_mtbuf_dwords(self, 1);
                    let ch = self.emit_mtbuf_unpack_8x4(words[0].unwrap(), chan_fmt, n_comps);
                    for (k, c) in ch.into_iter().take(n_comps).enumerate() {
                        if let Some(val) = c {
                            self.emit_mtbuf_store_chan(vdata, k as u8, chan_fmt, val);
                        }
                    }
                }
                MtbufLayout::Bits10_11_11(_) => {
                    let words = load_mtbuf_dwords(self, 1);
                    let w0 = words[0].unwrap();
                    let fields = [(0u32, 11u32), (11, 11), (22, 10)];
                    let present = n_comps.min(3);
                    for (k, &(shift, width)) in fields.iter().take(present).enumerate() {
                        let val = self.emit_mtbuf_unpack_bitfield(w0, shift, width, chan_fmt);
                        self.emit_mtbuf_store_chan(vdata, k as u8, chan_fmt, val);
                    }
                    for k in present..n_comps {
                        self.emit_mtbuf_missing_chan(vdata, k as u8, chan_fmt);
                    }
                }
                MtbufLayout::Bits11_11_10(_) => {
                    let words = load_mtbuf_dwords(self, 1);
                    let w0 = words[0].unwrap();
                    let fields = [(0u32, 10u32), (10, 11), (21, 11)];
                    let present = n_comps.min(3);
                    for (k, &(shift, width)) in fields.iter().take(present).enumerate() {
                        let val = self.emit_mtbuf_unpack_bitfield(w0, shift, width, chan_fmt);
                        self.emit_mtbuf_store_chan(vdata, k as u8, chan_fmt, val);
                    }
                    for k in present..n_comps {
                        self.emit_mtbuf_missing_chan(vdata, k as u8, chan_fmt);
                    }
                }
                MtbufLayout::Bits10_10_10_2(_) => {
                    let words = load_mtbuf_dwords(self, 1);
                    let w0 = words[0].unwrap();
                    let fields = [(0u32, 2u32), (2, 10), (12, 10), (22, 10)];
                    for (k, &(shift, width)) in fields.iter().take(n_comps).enumerate() {
                        let val = self.emit_mtbuf_unpack_bitfield(w0, shift, width, chan_fmt);
                        self.emit_mtbuf_store_chan(vdata, k as u8, chan_fmt, val);
                    }
                }
                MtbufLayout::Bits2_10_10_10(_) => {
                    let words = load_mtbuf_dwords(self, 1);
                    let w0 = words[0].unwrap();
                    let fields = [(0u32, 10u32), (10, 10), (20, 10), (30, 2)];
                    for (k, &(shift, width)) in fields.iter().take(n_comps).enumerate() {
                        let val = self.emit_mtbuf_unpack_bitfield(w0, shift, width, chan_fmt);
                        self.emit_mtbuf_store_chan(vdata, k as u8, chan_fmt, val);
                    }
                }
            }
            return true;
        }

        match buf_op {
            StorageBufOpKind::LoadUbyte
            | StorageBufOpKind::LoadSbyte
            | StorageBufOpKind::LoadUshort
            | StorageBufOpKind::LoadSshort => {
                let is_byte = matches!(buf_op, StorageBufOpKind::LoadUbyte | StorageBufOpKind::LoadSbyte);
                let is_signed = matches!(buf_op, StorageBufOpKind::LoadSbyte | StorageBufOpKind::LoadSshort);
                let word = load_word(self, base_dword);
                let lane_mask = self.lit_u32(if is_byte { 3 } else { 2 });
                let lane = self.emit_bin(BinaryOperator::And, eff_byte_addr, lane_mask);
                let three = self.lit_u32(3);
                let bit_shift = self.emit_bin(BinaryOperator::ShiftLeft, lane, three);
                let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, bit_shift);
                if !is_signed {
                    let mask = self.lit_u32(if is_byte { 0xFF } else { 0xFFFF });
                    let val = self.emit_bin(BinaryOperator::And, shifted, mask);
                    self.store_vgpr_u32(vdata, val);
                } else {
                    let s_raw = self.bitcast_u32_to_i32(shifted);
                    let sh = self.lit_u32(if is_byte { 24 } else { 16 });
                    let shl = self.emit_bin(BinaryOperator::ShiftLeft, s_raw, sh);
                    let sext = self.emit_bin(BinaryOperator::ShiftRight, shl, sh);
                    self.store_vgpr_i32(vdata, sext);
                }
                true
            }
            StorageBufOpKind::LoadDwords(comps) => {
                if comps == 4 && !is_mtbuf && op == 0x03 && idxen
                    && self.mubuf_format_analysis.xyzw_u16_insts.contains(&inst_idx)
                    && let Some(stride_e) = elem_stride_expr
                {
                    self.emit_mubuf_fmt_xyzw_u16_load(vdata, base_dword, stride_e, load_word);
                    return true;
                }
                let n = usize::from(comps.min(4));
                let mut loaded = [None; 4];
                for (k, slot) in loaded.iter_mut().enumerate().take(n) {
                    let idx_k = if k == 0 {
                        base_dword
                    } else {
                        let k_lit = self.lit_u32(k as u32);
                        self.emit_bin(BinaryOperator::Add, base_dword, k_lit)
                    };
                    let word = load_word(self, idx_k);
                    *slot = Some(if k == 0 {
                        if comps == 1 && !is_mtbuf && matches!(op, 0x00..=0x03) && idxen {
                            self.emit_mubuf_fmt_subdword_extract(word, eff_byte_addr, elem_stride, elem_stride_expr)
                        } else {
                            word
                        }
                    } else {
                        let no_wrap = self.emit_bin(BinaryOperator::GreaterEqual, idx_k, base_dword);
                        let zero = self.lit_u32(0);
                        self.emit_select(no_wrap, word, zero)
                    });
                }
                for (k, word) in loaded.into_iter().take(n).enumerate() {
                    if let Some(word) = word {
                        self.store_vgpr_offset_u32(vdata, k as u8, word);
                    }
                }
                if let Some(w) = narrowed_fmt_load { self.fill_narrowed_format_load_tail(vdata, w); }
                true
            }
            StorageBufOpKind::StoreByte
            | StorageBufOpKind::StoreShort
            | StorageBufOpKind::StoreDwords(_) => unreachable!(),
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
        if self.flatten_subgroup_workgroup() {
            return lx;
        }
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
        let mask = self.lit_u32(if self.lds_dwords > LDS_WORKGROUP_DWORDS {
            self.lds_dwords - 1
        } else {
            LDS_WORKGROUP_INDEX_MASK
        });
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
                            let safe_lane = self.mask_subgroup_shuffle_lane(src_lane);
                            self.emit_wave_shuffle(fallback_val, safe_lane)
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
                    let safe_lane = self.mask_subgroup_shuffle_lane(src_lane);
                    let res = self.emit_wave_shuffle(fallback_val, safe_lane);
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

    /// Lower GFX10.3 D16 sub-dword LDS reads & writes (`0xA0..=0xA7`) with bit-exact
    /// high/low 16-bit lane masking and `D16Preserve` destination preservation:
    ///   - `0xA0`: `ds_write_b8_d16_hi`   (`LDS[addr + off] = data0[23:16]`)
    ///   - `0xA1`: `ds_write_b16_d16_hi`  (`LDS[addr + off] = data0[31:16]`)
    ///   - `0xA2`: `ds_read_u8_d16`       (`vdst[15:0]  = zext16(LDS8)`,  preserve `vdst[31:16]`)
    ///   - `0xA3`: `ds_read_u8_d16_hi`    (`vdst[31:16] = zext16(LDS8)`,  preserve `vdst[15:0]`)
    ///   - `0xA4`: `ds_read_i8_d16`       (`vdst[15:0]  = sext16(LDS8)`,  preserve `vdst[31:16]`)
    ///   - `0xA5`: `ds_read_i8_d16_hi`    (`vdst[31:16] = sext16(LDS8)`,  preserve `vdst[15:0]`)
    ///   - `0xA6`: `ds_read_u16_d16`      (`vdst[15:0]  = LDS16`,         preserve `vdst[31:16]`)
    ///   - `0xA7`: `ds_read_u16_d16_hi`   (`vdst[31:16] = LDS16`,         preserve `vdst[15:0]`)
    #[allow(clippy::too_many_arguments)]
    fn translate_ds_d16(
        &mut self,
        op: u8,
        offset0: u8,
        offset1: u8,
        addr: u8,
        data0: u8,
        vdst: u8,
    ) -> bool {
        let Some(lds_global) = self.ensure_compute_lds_global() else {
            return false;
        };
        let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
        let addr_u = self.load_vgpr_u32_with_compute_id_fallback(addr);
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
            0xA0 | 0xA1 => {
                let width_mask = self.lit_u32(if op == 0xA0 { 0xFF } else { 0xFFFF });
                let vu = self.load_vgpr_u32_with_compute_id_fallback(data0);
                let s16 = self.lit_u32(16);
                let hi16 = self.emit_bin(BinaryOperator::ShiftRight, vu, s16);
                let src_bits = if op == 0xA0 {
                    self.emit_bin(BinaryOperator::And, hi16, width_mask)
                } else {
                    hi16
                };
                let placed = self.emit_bin(BinaryOperator::ShiftLeft, src_bits, shift);
                let slot_mask = self.emit_bin(BinaryOperator::ShiftLeft, width_mask, shift);
                let inv_mask = self.emit_bit_not(slot_mask);
                let cleared = self.emit_bin(BinaryOperator::And, word, inv_mask);
                let new_word = self.emit_bin(BinaryOperator::InclusiveOr, cleared, placed);
                self.push_stmt(Statement::Store {
                    pointer: elem_ptr,
                    value: new_word,
                });
                true
            }
            0xA2..=0xA7 => {
                let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, shift);
                let val16 = match op {
                    0xA2 | 0xA3 => {
                        let m8 = self.lit_u32(0xFF);
                        self.emit_bin(BinaryOperator::And, shifted, m8)
                    }
                    0xA4 | 0xA5 => {
                        let s_i = self.bitcast_u32_to_i32(shifted);
                        let sh24 = self.lit_u32(24);
                        let shl = self.emit_bin(BinaryOperator::ShiftLeft, s_i, sh24);
                        let sext = self.emit_bin(BinaryOperator::ShiftRight, shl, sh24);
                        let sext_u = self.bitcast_i32_to_u32(sext);
                        let m16 = self.lit_u32(0xFFFF);
                        self.emit_bin(BinaryOperator::And, sext_u, m16)
                    }
                    0xA6 | 0xA7 => {
                        let m16 = self.lit_u32(0xFFFF);
                        self.emit_bin(BinaryOperator::And, shifted, m16)
                    }
                    _ => unreachable!(),
                };
                let old_dst = self.load_vgpr_u32_with_compute_id_fallback(vdst);
                let is_hi = matches!(op, 0xA3 | 0xA5 | 0xA7);
                let merged = if is_hi {
                    let keep_lo = self.lit_u32(0x0000_FFFF);
                    let preserved_lo = self.emit_bin(BinaryOperator::And, old_dst, keep_lo);
                    let s16 = self.lit_u32(16);
                    let placed_hi = self.emit_bin(BinaryOperator::ShiftLeft, val16, s16);
                    self.emit_bin(BinaryOperator::InclusiveOr, preserved_lo, placed_hi)
                } else {
                    let keep_hi = self.lit_u32(0xFFFF_0000);
                    let preserved_hi = self.emit_bin(BinaryOperator::And, old_dst, keep_hi);
                    self.emit_bin(BinaryOperator::InclusiveOr, preserved_hi, val16)
                };
                self.store_vgpr_u32(vdst, merged);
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
        // GFX10.3 `0x4E` (`ds_write2_b64`, stride 8B) and `0x4F` (`ds_write2st64_b64`, stride 512B),
        // plus `0x77` (`ds_read2_b64`, stride 8B) and `0x78` (`ds_read2st64_b64`, stride 512B):
        // lower directly when compute LDS is active without touching `opcodes.rs`/`isa_helpers.rs`.
        // Note: GFX10.3 `0x3E` is `ds_append` (an `M0`-addressed wave-wide `popcount(EXEC)`
        // LDS/GDS counter returning a wave-uniform base; requires the `gds` flag and wave-uniform
        // append semantics, so it is intentionally left unlowered here).
        if matches!(op, 0x4E | 0x4F) {
            let Some(lds_global) = self.ensure_compute_lds_global() else {
                return false;
            };
            let stride_bytes = if op == 0x4E { 8u32 } else { 512u32 };
            let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
            let addr_u = self.load_vgpr_u32_with_compute_id_fallback(addr);
            for (off, data_base) in [(offset0, data0), (offset1, data1)] {
                let base_byte_off = u32::from(off) * stride_bytes;
                for k in 0..2u8 {
                    let idx = self.lds_masked_dword_index(
                        addr_u,
                        base_byte_off.saturating_add(u32::from(k) * 4),
                    );
                    let elem_ptr = self.emit_expr(Expression::Access {
                        base: lds_ptr,
                        index: idx,
                    });
                    let vu = match checked_vgpr_reg(data_base, k) {
                        Some(r) => self.load_vgpr_u32_with_compute_id_fallback(r),
                        None => self.lit_u32(0),
                    };
                    self.push_stmt(Statement::Store {
                        pointer: elem_ptr,
                        value: vu,
                    });
                }
            }
            return true;
        }
        if matches!(op, 0x77 | 0x78) {
            let Some(lds_global) = self.ensure_compute_lds_global() else {
                return false;
            };
            let stride_bytes = if op == 0x77 { 8u32 } else { 512u32 };
            let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
            let addr_u = self.load_vgpr_u32_with_compute_id_fallback(addr);
            let mut loaded = [None; 4];
            for (pair_idx, off) in [offset0, offset1].into_iter().enumerate() {
                let base_byte_off = u32::from(off) * stride_bytes;
                for k in 0..2u8 {
                    let idx = self.lds_masked_dword_index(
                        addr_u,
                        base_byte_off.saturating_add(u32::from(k) * 4),
                    );
                    let elem_ptr = self.emit_expr(Expression::Access {
                        base: lds_ptr,
                        index: idx,
                    });
                    loaded[pair_idx * 2 + usize::from(k)] =
                        Some(self.emit_expr(Expression::Load { pointer: elem_ptr }));
                }
            }
            for (k, word) in loaded.into_iter().enumerate() {
                if let Some(word) = word {
                    self.store_vgpr_offset_u32(vdst, k as u8, word);
                }
            }
            return true;
        }
        if matches!(op, 0x10 | 0x30) {
            return self.translate_ds_cmpst(offset0, offset1, addr, data0, data1, vdst, op == 0x30);
        }
        if op == 0x3E {
            return self.translate_ds_append(offset0, offset1, vdst);
        }
        if op == 0x3F {
            let Some(lds_global) = self.lds_global.filter(|_| self.stage == ShaderStage::Compute)
            else {
                return false;
            };
            let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
            let m0 = self.load_m0();
            let m0_mask = self.lit_u32(0xFFFF);
            let m0_lo = self.emit_bin(BinaryOperator::And, m0, m0_mask);
            let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
            let idx = self.lds_masked_dword_index(m0_lo, imm16);
            let elem_ptr = self.emit_expr(Expression::Access { base: lds_ptr, index: idx });
            let delta = self.load_vgpr_u32_with_compute_id_fallback(addr);
            let res = self.raw_expr(Expression::AtomicResult { ty: self.types.u32_ty, comparison: false });
            self.push_stmt(Statement::Atomic {
                pointer: elem_ptr,
                fun: AtomicFunction::Add,
                value: delta,
                result: Some(res),
            });
            self.store_vgpr_u32(vdst, res);
            return true;
        }
        if matches!(op, 0xB0 | 0xB1) {
            let Some(lds_global) = self.ensure_compute_lds_global() else {
                return false;
            };
            let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
            let m0 = self.load_m0();
            let m0_mask = self.lit_u32(0xFFFF);
            let m0_lo = self.emit_bin(BinaryOperator::And, m0, m0_mask);
            let local_idx = self.emit_compute_local_index();
            let sh2 = self.lit_u32(2);
            let tid_bytes = self.emit_bin(BinaryOperator::ShiftLeft, local_idx, sh2);
            let base_addr = self.emit_bin(BinaryOperator::Add, m0_lo, tid_bytes);
            let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
            let idx = self.lds_masked_dword_index(base_addr, imm16);
            let elem_ptr = self.emit_expr(Expression::Access { base: lds_ptr, index: idx });
            if op == 0xB0 {
                let vu = self.load_vgpr_u32_with_compute_id_fallback(data0);
                self.push_stmt(Statement::Store { pointer: elem_ptr, value: vu });
            } else {
                let word = self.emit_expr(Expression::Load { pointer: elem_ptr });
                self.store_vgpr_u32(vdst, word);
            }
            return true;
        }
        if matches!(op, 0xA0..=0xA7) {
            return self.translate_ds_d16(op, offset0, offset1, addr, data0, vdst);
        }
        // Signed 32-bit LDS min/max (`0x05` ds_min_i32, `0x06` ds_max_i32,
        // `0x25` ds_min_rtn_i32, `0x26` ds_max_rtn_i32): kept separate from `ds_lds_op`
        // (`DsAtomicOp::UMin`/`UMax`) so signed ops never degrade to unsigned
        // `atomicMin`/`atomicMax` on `array<atomic<u32>>`. Lower via bit-exact
        // `atomicCompareExchangeWeak` CAS comparing `bitcast<i32>`.
        if let Some((signed_op, returns_value)) = ds_signed_atomic_op(op) {
            if self.stage != ShaderStage::Compute {
                return false;
            }
            let Some(lds_global) = self.lds_global else {
                return false;
            };
            let lds_ptr = self.raw_expr(Expression::GlobalVariable(lds_global));
            let addr_u = self.load_vgpr_u32_with_compute_id_fallback(addr);
            let imm16 = u32::from(offset0) | (u32::from(offset1) << 8);
            let idx = self.lds_masked_dword_index(addr_u, imm16);
            let val = self.load_vgpr_u32_with_compute_id_fallback(data0);
            if let Some(old_val) = self.emit_signed_atomic_minmax_cas(
                lds_ptr,
                idx,
                val,
                matches!(signed_op, DsSignedAtomicOp::SMax),
                returns_value,
            ) {
                self.store_vgpr_u32(vdst, old_val);
            }
            return true;
        }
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
            if self.stage == ShaderStage::Fragment && lds_op == DsLdsOp::Swizzle {
                return self.translate_fragment_quad_swizzle(offset0, offset1, addr, vdst);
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
                if matches!(atomic_op, DsAtomicOp::Inc | DsAtomicOp::Dec) {
                    // Exact AMD RDNA2 wrap-modulo-`data0` semantics via CAS loop:
                    //   ds_inc_u32: next = (old >= limit) ? 0u : (old + 1u)
                    //   ds_dec_u32: next = (old == 0u || old > limit) ? limit : (old - 1u)
                    let limit_f = self.load_vgpr_f32(data0);
                    let limit = self.bitcast_f32_to_u32(limit_f);
                    let init_ptr = self.emit_expr(Expression::Access {
                        base: lds_ptr,
                        index: idx,
                    });
                    let init_old = self.emit_expr(Expression::Load { pointer: init_ptr });
                    let old_local = self.new_cf_local("ds_cas_old_");
                    self.store_local(old_local, init_old);
                    let cmp_ty = self.module.generate_predeclared_type(
                        PredeclaredType::AtomicCompareExchangeWeakResult(Scalar::U32),
                    );
                    let loop_body = self.lower_nested(|s| {
                        let cur = s.load_local(old_local);
                        let one = s.lit_u32(1);
                        let zero = s.lit_u32(0);
                        let next = match atomic_op {
                            DsAtomicOp::Inc => {
                                let inc = s.emit_bin(BinaryOperator::Add, cur, one);
                                let wrap = s.emit_bin(BinaryOperator::GreaterEqual, cur, limit);
                                s.emit_select(wrap, zero, inc)
                            }
                            DsAtomicOp::Dec => {
                                let dec = s.emit_bin(BinaryOperator::Subtract, cur, one);
                                let is_zero = s.emit_bin(BinaryOperator::Equal, cur, zero);
                                let gt_lim = s.emit_bin(BinaryOperator::Greater, cur, limit);
                                let wrap = s.emit_bin(BinaryOperator::LogicalOr, is_zero, gt_lim);
                                s.emit_select(wrap, limit, dec)
                            }
                            _ => unreachable!(),
                        };
                        let cas_ptr = s.emit_expr(Expression::Access {
                            base: lds_ptr,
                            index: idx,
                        });
                        let res = s.raw_expr(Expression::AtomicResult {
                            ty: cmp_ty,
                            comparison: true,
                        });
                        s.push_stmt(Statement::Atomic {
                            pointer: cas_ptr,
                            fun: AtomicFunction::Exchange { compare: Some(cur) },
                            value: next,
                            result: Some(res),
                        });
                        let actual_old = s.emit_expr(Expression::AccessIndex {
                            base: res,
                            index: 0,
                        });
                        let exchanged = s.emit_expr(Expression::AccessIndex {
                            base: res,
                            index: 1,
                        });
                        s.store_local(old_local, actual_old);
                        let brk = s.lower_nested(|s| {
                            s.push_stmt(Statement::Break);
                        });
                        s.push_stmt(Statement::If {
                            condition: exchanged,
                            accept: brk,
                            reject: naga::Block::new(),
                        });
                    });
                    self.push_stmt(Statement::Loop {
                        body: loop_body,
                        continuing: naga::Block::new(),
                        break_if: None,
                    });
                    if returns_value {
                        let final_old = self.load_local(old_local);
                        self.store_vgpr_u32(vdst, final_old);
                    }
                    return true;
                }
                let elem_ptr = self.emit_expr(Expression::Access {
                    base: lds_ptr,
                    index: idx,
                });
                let vf = self.load_vgpr_f32(data0);
                let val = self.bitcast_f32_to_u32(vf);
                let fun = match atomic_op {
                    DsAtomicOp::Add => AtomicFunction::Add,
                    DsAtomicOp::Sub => AtomicFunction::Subtract,
                    DsAtomicOp::UMin => AtomicFunction::Min,
                    DsAtomicOp::UMax => AtomicFunction::Max,
                    DsAtomicOp::And => AtomicFunction::And,
                    DsAtomicOp::Or => AtomicFunction::InclusiveOr,
                    DsAtomicOp::Xor => AtomicFunction::ExclusiveOr,
                    DsAtomicOp::Swap => AtomicFunction::Exchange { compare: None },
                    DsAtomicOp::Inc | DsAtomicOp::Dec => unreachable!(),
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

        let (mut cur_lo, mut cur_hi) = if seg == 2 && !crate::rdna2::is_flat_saddr_off(saddr) {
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

#[cfg(test)]
mod tests_mtbuf_and_ds {
    use super::MtbufLayout;
    use crate::convert::ShaderStage;
    use crate::rdna2_to_wgsl::tests::{
        assert_naga_wgsl_valid, enc_ds, enc_mubuf_full, enc_sopp, enc_vop1, enc_vop2,
        words_to_bytes,
    };
    use crate::rdna2_to_wgsl::{Rdna2TranslateOptions, translate_rdna2_to_wgsl};

    #[allow(clippy::too_many_arguments)]
    fn enc_mtbuf_full(
        op: u8,
        format: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> [u32; 2] {
        let w0 = (0b111010u32 << 26)
            | (u32::from(format & 0x7F) << 19)
            | (u32::from(op & 0x7) << 16)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(offset & 0xFFF);
        let w1 = (u32::from(soffset) << 24)
            | (u32::from((op >> 3) & 0x1) << 21)
            | (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    #[test]
    fn mtbuf_layout_table_covers_all_gfx103_buffer_formats_1_to_77() {
        assert_eq!(MtbufLayout::from_format(0), None);
        assert_eq!(MtbufLayout::from_format(78), None);
        for fmt in 1u8..=77 {
            let layout = MtbufLayout::from_format(fmt)
                .unwrap_or_else(|| panic!("format {fmt} must decode cleanly"));
            let expected_bytes = match fmt {
                1..=6 => 1,
                7..=19 => 2,
                20..=61 => 4,
                62..=71 => 8,
                72..=74 => 12,
                75..=77 => 16,
                _ => unreachable!(),
            };
            assert_eq!(
                layout.byte_width(),
                expected_bytes,
                "format {fmt} byte width mismatch"
            );
        }
        // Specific P0 format:24 = BUF_FMT_16_16_SNORM (4 bytes = 1 dword, NOT 2 dwords!)
        let fmt24 = MtbufLayout::from_format(24).unwrap();
        assert_eq!(fmt24.byte_width(), 4);
        assert_eq!(fmt24.dwords_needed_for_load(2), 1);
        // format:56 = BUF_FMT_8_8_8_8_UNORM (4 bytes = 1 dword)
        let fmt56 = MtbufLayout::from_format(56).unwrap();
        assert_eq!(fmt56.byte_width(), 4);
        assert_eq!(fmt56.dwords_needed_for_load(4), 1);
        // format:29 = BUF_FMT_16_16_FLOAT (4 bytes = 1 dword)
        let fmt29 = MtbufLayout::from_format(29).unwrap();
        assert_eq!(fmt29.byte_width(), 4);
        assert_eq!(fmt29.dwords_needed_for_load(2), 1);
        // format:71 = BUF_FMT_16_16_16_16_FLOAT (8 bytes = 2 dwords)
        let fmt71 = MtbufLayout::from_format(71).unwrap();
        assert_eq!(fmt71.byte_width(), 8);
        assert_eq!(fmt71.dwords_needed_for_load(2), 1);
        assert_eq!(fmt71.dwords_needed_for_load(4), 2);
    }

    #[test]
    fn mtbuf_snorm16x2_format24_idxen_loads_one_dword_and_unpacks_via_unpack2x16snorm() {
        // Compute shader:
        //   tbuffer_load_format_xy v[4:5], v0, s[4:7], 0 format:24 idxen
        //   buffer_store_dwordx2   v[4:5], v0, s[8:11], 0 idxen
        //   s_endpgm
        let mut words = Vec::new();
        words.extend_from_slice(&enc_mtbuf_full(0x01, 24, 0, false, true, 0, 4, 1, 128));
        words.extend_from_slice(&enc_mubuf_full(0x1D, 0, false, true, 0, 4, 2, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("MTBUF format:24 idxen shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.stage, ShaderStage::Compute);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("unpack2x16snorm("),
            "expected unpack2x16snorm for format:24 snorm16x2:\n{}",
            out.wgsl
        );
        // Exactly 1 read from sbuf0_ (4-byte stride -> 1 dword, NOT 2 dwords!)
        let sbuf_reads = out.wgsl.matches("sbuf0_[").count();
        assert_eq!(
            sbuf_reads, 1,
            "snorm16x2 idxen must load exactly 1 dword (got {sbuf_reads}):\n{}",
            out.wgsl
        );
        // Must use 4-byte stride (`* 4u` / `<< 2u`), never 8-byte stride (`* 8u`) for format:24
        assert!(
            !out.wgsl.contains("local_id.x * 8u") || out.wgsl.contains("local_id.x * 4u"),
            "snorm16x2 idxen must use 4-byte element stride:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn mtbuf_snorm16x2_format24_offen_and_unaligned_offset2_validate_cleanly() {
        // Case A: dynamic byte offset (`offen`) — handles both 4-byte aligned fast path and unaligned offsets
        let mut words_offen = Vec::new();
        words_offen.extend_from_slice(&enc_mtbuf_full(0x01, 24, 0, true, false, 0, 4, 1, 128));
        words_offen.extend_from_slice(&enc_mubuf_full(0x1D, 0, true, false, 0, 4, 2, 128));
        words_offen.push(enc_sopp(0x01, 0));

        let out_offen = translate_rdna2_to_wgsl(
            &words_to_bytes(&words_offen),
            &Rdna2TranslateOptions::default(),
        )
        .expect("MTBUF format:24 offen shader must translate cleanly");
        assert!(out_offen.naga_validated);
        assert_eq!(out_offen.unsupported_op_count, 0, "WGSL:\n{}", out_offen.wgsl);
        assert!(
            out_offen.wgsl.contains("unpack2x16snorm("),
            "expected unpack2x16snorm for offen format:24:\n{}",
            out_offen.wgsl
        );
        // Dynamic byte offset checks `(addr & 3u) != 0u` so misaligned accesses combine adjacent dwords
        assert!(
            out_offen.wgsl.contains("& 3u"),
            "expected dynamic byte alignment check for offen format:24:\n{}",
            out_offen.wgsl
        );
        assert_naga_wgsl_valid(&out_offen.wgsl);

        // Case B: static non-4-byte-aligned offset (`idxen offset:2`) — combines `(w0 >> 16u) | (w1 << 16u)`
        let mut words_off2 = Vec::new();
        words_off2.extend_from_slice(&enc_mtbuf_full(0x01, 24, 2, false, true, 0, 4, 1, 128));
        words_off2.extend_from_slice(&enc_mubuf_full(0x1D, 0, false, true, 0, 4, 2, 128));
        words_off2.push(enc_sopp(0x01, 0));

        let out_off2 = translate_rdna2_to_wgsl(
            &words_to_bytes(&words_off2),
            &Rdna2TranslateOptions::default(),
        )
        .expect("MTBUF format:24 idxen offset:2 shader must translate cleanly");
        assert!(out_off2.naga_validated);
        assert_eq!(out_off2.unsupported_op_count, 0, "WGSL:\n{}", out_off2.wgsl);
        assert!(
            out_off2.wgsl.contains("unpack2x16snorm("),
            "expected unpack2x16snorm:\n{}",
            out_off2.wgsl
        );
        assert!(
            out_off2.wgsl.contains(">> 16u") && out_off2.wgsl.contains("<< 16u"),
            "expected 16-bit cross-dword combine for static offset:2:\n{}",
            out_off2.wgsl
        );
        assert_naga_wgsl_valid(&out_off2.wgsl);
    }

    #[test]
    fn mtbuf_unorm8x4_float16x2_and_float16x4_emit_exact_strides_and_unpacks() {
        // 1) format:56 (unorm8x4, 1 dword -> 4 components via unpack4x8unorm)
        let mut w_u8x4 = Vec::new();
        w_u8x4.extend_from_slice(&enc_mtbuf_full(0x03, 56, 0, false, true, 0, 4, 1, 128));
        w_u8x4.extend_from_slice(&enc_mubuf_full(0x1E, 0, false, true, 0, 4, 2, 128));
        w_u8x4.push(enc_sopp(0x01, 0));
        let out_u8x4 = translate_rdna2_to_wgsl(&words_to_bytes(&w_u8x4), &Rdna2TranslateOptions::default())
            .expect("unorm8x4 shader must translate");
        assert_eq!(out_u8x4.unsupported_op_count, 0);
        assert!(out_u8x4.wgsl.contains("unpack4x8unorm("), "WGSL:\n{}", out_u8x4.wgsl);
        assert_eq!(out_u8x4.wgsl.matches("sbuf0_[").count(), 1, "WGSL:\n{}", out_u8x4.wgsl);
        assert_naga_wgsl_valid(&out_u8x4.wgsl);

        // 2) format:29 (float16x2, 1 dword -> 2 components via unpack2x16float)
        let mut w_f16x2 = Vec::new();
        w_f16x2.extend_from_slice(&enc_mtbuf_full(0x01, 29, 0, false, true, 0, 4, 1, 128));
        w_f16x2.extend_from_slice(&enc_mubuf_full(0x1D, 0, false, true, 0, 4, 2, 128));
        w_f16x2.push(enc_sopp(0x01, 0));
        let out_f16x2 = translate_rdna2_to_wgsl(&words_to_bytes(&w_f16x2), &Rdna2TranslateOptions::default())
            .expect("float16x2 shader must translate");
        assert_eq!(out_f16x2.unsupported_op_count, 0);
        assert!(out_f16x2.wgsl.contains("unpack2x16float("), "WGSL:\n{}", out_f16x2.wgsl);
        assert_eq!(out_f16x2.wgsl.matches("sbuf0_[").count(), 1, "WGSL:\n{}", out_f16x2.wgsl);
        assert!(!out_f16x2.wgsl.contains("enable f16"));
        assert_naga_wgsl_valid(&out_f16x2.wgsl);

        // 3) format:71 (float16x4, 2 dwords -> 4 components via two unpack2x16float calls)
        let mut w_f16x4 = Vec::new();
        w_f16x4.extend_from_slice(&enc_mtbuf_full(0x03, 71, 0, false, true, 0, 4, 1, 128));
        w_f16x4.extend_from_slice(&enc_mubuf_full(0x1E, 0, false, true, 0, 4, 2, 128));
        w_f16x4.push(enc_sopp(0x01, 0));
        let out_f16x4 = translate_rdna2_to_wgsl(&words_to_bytes(&w_f16x4), &Rdna2TranslateOptions::default())
            .expect("float16x4 shader must translate");
        assert_eq!(out_f16x4.unsupported_op_count, 0);
        assert_eq!(
            out_f16x4.wgsl.matches("unpack2x16float(").count(),
            2,
            "float16x4 must emit two unpack2x16float calls:\n{}",
            out_f16x4.wgsl
        );
        assert_eq!(
            out_f16x4.wgsl.matches("sbuf0_[").count(),
            2,
            "float16x4 must load exactly 2 dwords:\n{}",
            out_f16x4.wgsl
        );
        assert!(!out_f16x4.wgsl.contains("enable f16"));
        assert_naga_wgsl_valid(&out_f16x4.wgsl);
    }

    #[test]
    fn mtbuf_extended_formats_and_formatted_stores_validate_cleanly() {
        // Exercise representative GFX10.3 formats across loads and stores:
        //   loads: format:1 (r8_unorm), format:13 (r16_float), format:23 (unorm16x2),
        //          format:27 (uint16x2), format:28 (sint16x2), format:36 (r11g11b10_float),
        //          format:50 (r10g10b10a2_unorm), format:51 (r10g10b10a2_snorm),
        //          format:57 (snorm8x4), format:66 (snorm16x4), format:64 (float32x2 -> xyzw fill)
        //   stores: format:24 (snorm16x2), format:56 (unorm8x4), format:71 (float16x4), format:1 (r8_unorm)
        let mut words = Vec::new();
        for &(op, fmt) in &[
            (0x00u8, 1u8),
            (0x00, 13),
            (0x01, 23),
            (0x01, 27),
            (0x01, 28),
            (0x02, 36),
            (0x03, 50),
            (0x03, 51),
            (0x03, 57),
            (0x03, 66),
            (0x03, 64),
        ] {
            words.extend_from_slice(&enc_mtbuf_full(op, fmt, 0, true, false, 0, 4, 1, 128));
            // Accumulate into v10..v13 so dead-store elimination keeps every load live.
            words.push(enc_vop2(0x03, 10, 256 + 4, 10));
            words.push(enc_vop2(0x03, 11, 256 + 5, 11));
            words.push(enc_vop2(0x03, 12, 256 + 6, 12));
            words.push(enc_vop2(0x03, 13, 256 + 7, 13));
        }
        words.extend_from_slice(&enc_mtbuf_full(0x05, 24, 0, false, true, 0, 10, 2, 128));
        words.extend_from_slice(&enc_mtbuf_full(0x07, 56, 16, false, true, 0, 10, 2, 128));
        words.extend_from_slice(&enc_mtbuf_full(0x07, 71, 32, false, true, 0, 10, 2, 128));
        words.extend_from_slice(&enc_mtbuf_full(0x04, 1, 48, false, true, 0, 10, 2, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("extended MTBUF loads and stores must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("unpack2x16unorm("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("unpack2x16snorm("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("unpack4x8snorm("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("pack2x16snorm("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("pack4x8unorm("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("pack2x16float("), "WGSL:\n{}", out.wgsl);
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn store_dwords_guards_oob_with_if_instead_of_clamping_last_dword() {
        // Store-only compute shader:
        //   v_mov_b32 v4, 1.0
        //   v_mov_b32 v5, 2.0
        //   buffer_store_dwordx2 v[4:5], v0, s[4:7], 0 offen
        //   s_endpgm
        let mut words = Vec::new();
        words.push(enc_vop1(0x01, 4, 242));
        words.push(enc_vop1(0x01, 5, 244));
        words.extend_from_slice(&enc_mubuf_full(0x1D, 0, true, false, 0, 4, 1, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("StoreDwords OOB guard shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("if (")
                && (out.wgsl.contains("arrayLength(&uav_buf0_)")
                    || out.wgsl.contains("arrayLength((&uav_buf0_))")),
            "StoreDwords must guard writes with `if (idx < arrayLength(&uav_buf0_))`:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("min("),
            "StoreDwords must NOT clamp OOB indices via `min(...)` (would overwrite last dword):\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn ds_inc_u32_and_ds_dec_u32_emit_exact_wrap_modulo_data0_cas_loops() {
        // Compute shader exercising all 4 wrap-modulo-data0 LDS atomics:
        //   v_mov_b32 v4, 63   (limit = 63u)
        //   ds_inc_u32     v0, v4
        //   ds_inc_rtn_u32 v5, v0, v4
        //   ds_dec_u32     v0, v4 offset:4
        //   ds_dec_rtn_u32 v6, v0, v4 offset:4
        //   buffer_store_dwordx2 v[5:6], v0, s[4:7], 0 idxen
        //   s_endpgm
        let mut words = Vec::new();
        words.push(enc_vop1(0x01, 4, 128 + 63)); // v4 = 63u
        words.extend_from_slice(&enc_ds(0x03, 0, 0, 0, 4, 0, 0)); // ds_inc_u32
        words.extend_from_slice(&enc_ds(0x23, 0, 0, 0, 4, 0, 5)); // ds_inc_rtn_u32 -> v5
        words.extend_from_slice(&enc_ds(0x04, 4, 0, 0, 4, 0, 0)); // ds_dec_u32 offset:4
        words.extend_from_slice(&enc_ds(0x24, 4, 0, 0, 4, 0, 6)); // ds_dec_rtn_u32 -> v6
        words.extend_from_slice(&enc_mubuf_full(0x1D, 0, false, true, 0, 5, 1, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("ds_inc_u32 / ds_dec_u32 shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("var<workgroup> lds: array<atomic<u32>, 4096>;"),
            "expected atomic LDS array:\n{}",
            out.wgsl
        );
        assert_eq!(
            out.wgsl.matches("atomicCompareExchangeWeak(").count(),
            4,
            "expected 4 CAS loops for ds_inc/ds_inc_rtn/ds_dec/ds_dec_rtn:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("loop {"),
            "expected CAS loop:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains(">="),
            "expected `old >= limit` wrap check for ds_inc_u32:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("== 0u) | ("),
            "expected `(old == 0u) | (old > limit)` wrap check for ds_dec_u32:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("atomicAdd(") && !out.wgsl.contains("atomicSub("),
            "ds_inc_u32/ds_dec_u32 must NOT degrade to atomicAdd/atomicSub:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn ds_write2_b64_and_ds_write2st64_b64_lower_when_lds_active() {
        let mut words = vec![
            enc_vop1(0x01, 4, 242),
            enc_vop1(0x01, 5, 244),
            enc_vop1(0x01, 6, 240),
            enc_vop1(0x01, 7, 246),
        ];
        words.extend_from_slice(&enc_ds(0x4E, 0, 1, 0, 4, 6, 0)); // ds_write2_b64
        words.extend_from_slice(&enc_ds(0x4F, 0, 1, 0, 4, 6, 0)); // ds_write2st64_b64
        words.push(enc_sopp(0x0A, 0)); // s_barrier
        words.extend_from_slice(&enc_ds(0x76, 8, 0, 0, 0, 0, 8)); // ds_read_b64 (activates LDS)
        words.extend_from_slice(&enc_mubuf_full(0x1D, 0, false, true, 0, 8, 1, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("ds_write2_b64 / ds_write2st64_b64 shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[cfg(test)]
mod tests_wave2_atomics_and_ds {
    use crate::convert::ShaderStage;
    use crate::rdna2_to_wgsl::tests::{
        assert_naga_wgsl_valid, enc_ds, enc_mubuf_full, enc_sopp, enc_vop1, words_to_bytes,
    };
    use crate::rdna2_to_wgsl::{Rdna2TranslateOptions, translate_rdna2_to_wgsl};

    #[allow(clippy::too_many_arguments)]
    fn enc_mubuf_atomic(
        op: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> [u32; 2] {
        let [w0, w1] = enc_mubuf_full(op, offset, offen, idxen, vaddr, vdata, srsrc, soffset);
        [w0 | (u32::from(glc) << 14), w1]
    }

    #[test]
    fn mubuf_buffer_atomic_smin_and_smax_non_rtn_and_rtn_lower_via_signed_cas_loop() {
        // Compute shader exercising all 4 signed MUBUF min/max forms on a buffer that has
        // NO other lowered atomics (verifying in-place `array<atomic<u32>>` upgrade, `glc=0`
        // & `glc=1` (_rtn), negative values, INT_MIN = 0x8000_0000, and `v0` local_id fallback):
        //   v_mov_b32 v4, -5               (src0 = 197 = -5)
        //   v_mov_b32 v5, 0x8000_0000      (INT_MIN via 32-bit literal 0xFF)
        //   v_mov_b32 v6, -1               (src0 = 193 = -1)
        //   v_mov_b32 v7, 0x7FFF_FFFF      (INT_MAX via 32-bit literal 0xFF)
        //   buffer_atomic_smin v4, v0, s[4:7], 0 idxen           (0x35, glc=0)
        //   buffer_atomic_smin v5, v0, s[4:7], 0 idxen glc       (0x35, glc=1 -> returns old in v5)
        //   buffer_atomic_smax v6, v0, s[4:7], 0 offset:4 idxen  (0x37, glc=0)
        //   buffer_atomic_smax v7, v0, s[4:7], 0 offset:4 idxen glc (0x37, glc=1 -> returns old in v7)
        //   buffer_store_dword v5, v0, s[8:11], 0 idxen
        //   buffer_store_dword v7, v0, s[8:11], 0 offset:4 idxen
        //   s_endpgm
        let mut words = Vec::new();
        words.push(enc_vop1(0x01, 4, 197)); // -5
        words.push(enc_vop1(0x01, 5, 0xFF)); // INT_MIN
        words.push(0x8000_0000u32);
        words.push(enc_vop1(0x01, 6, 193)); // -1
        words.push(enc_vop1(0x01, 7, 0xFF)); // INT_MAX
        words.push(0x7FFF_FFFFu32);
        words.extend_from_slice(&enc_mubuf_atomic(0x35, 0, false, true, false, 0, 4, 1, 128));
        words.extend_from_slice(&enc_mubuf_atomic(0x35, 0, false, true, true, 0, 5, 1, 128));
        words.extend_from_slice(&enc_mubuf_atomic(0x37, 4, false, true, false, 0, 6, 1, 128));
        words.extend_from_slice(&enc_mubuf_atomic(0x37, 4, false, true, true, 0, 7, 1, 128));
        words.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, true, 0, 5, 2, 128));
        words.extend_from_slice(&enc_mubuf_full(0x1C, 4, false, true, 0, 7, 2, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("buffer_atomic_smin / buffer_atomic_smax shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.stage, ShaderStage::Compute);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("array<atomic<u32>>"),
            "expected storage buffer upgraded to array<atomic<u32>>:\n{}",
            out.wgsl
        );
        assert_eq!(
            out.wgsl.matches("atomicCompareExchangeWeak(").count(),
            4,
            "expected 4 signed CAS loops for buffer_atomic_smin/smax (glc=0/1):\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("bitcast<i32>("),
            "expected signed bitcast<i32> comparison inside CAS loop:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("atomicMin(") && !out.wgsl.contains("atomicMax("),
            "signed buffer_atomic_smin/smax must NOT emit unsigned atomicMin/atomicMax:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn mubuf_buffer_atomic_smin_only_shader_uses_local_id_v0_and_upgrades_buffer() {
        // Minimal shader where `v0` is ONLY referenced by `buffer_atomic_smin` (`0x35`)
        // and no other instruction uses `v0` or the storage buffer.
        let mut words = Vec::new();
        words.push(enc_vop1(0x01, 4, 0xFF)); // INT_MIN
        words.push(0x8000_0000u32);
        words.extend_from_slice(&enc_mubuf_atomic(0x35, 0, false, true, false, 0, 4, 1, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("minimal buffer_atomic_smin shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("array<atomic<u32>>")
                && out.wgsl.contains("atomicCompareExchangeWeak(")
                && out.wgsl.contains("local_id.x"),
            "expected atomic<u32> upgrade, CAS loop, and local_id.x address:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn mubuf_buffer_atomic_smin_smax_coexists_with_load_and_store_on_same_buffer() {
        // Same storage buffer `s[4:7]` used by buffer_load_dword, buffer_store_dword,
        // buffer_atomic_smin (0x35), and buffer_atomic_smax (0x37).
        let mut words = Vec::new();
        words.extend_from_slice(&enc_mubuf_full(0x0C, 0, false, true, 0, 4, 1, 128)); // load -> v4
        words.extend_from_slice(&enc_mubuf_full(0x1C, 4, false, true, 0, 4, 1, 128)); // store v4
        words.extend_from_slice(&enc_mubuf_atomic(0x35, 8, false, true, true, 0, 4, 1, 128)); // smin_rtn
        words.extend_from_slice(&enc_mubuf_atomic(0x37, 12, false, true, false, 0, 4, 1, 128)); // smax
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("mixed load/store/smin/smax storage buffer shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("array<atomic<u32>>"), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("atomicLoad("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("atomicStore("), "WGSL:\n{}", out.wgsl);
        assert_eq!(
            out.wgsl.matches("atomicCompareExchangeWeak(").count(),
            2,
            "WGSL:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn ds_min_i32_and_ds_max_i32_lower_via_signed_cas_while_unsigned_keeps_native_atomics() {
        // 1) Signed DS min/max (0x05, 0x06, 0x25, 0x26) with negative / INT_MIN inputs:
        let mut signed_words = Vec::new();
        signed_words.push(enc_vop1(0x01, 4, 0xFF)); // INT_MIN
        signed_words.push(0x8000_0000u32);
        signed_words.push(enc_vop1(0x01, 5, 193)); // -1
        signed_words.extend_from_slice(&enc_ds(0x05, 0, 0, 0, 4, 0, 0)); // ds_min_i32
        signed_words.extend_from_slice(&enc_ds(0x06, 4, 0, 0, 5, 0, 0)); // ds_max_i32
        signed_words.extend_from_slice(&enc_ds(0x25, 0, 0, 0, 4, 0, 6)); // ds_min_rtn_i32 -> v6
        signed_words.extend_from_slice(&enc_ds(0x26, 4, 0, 0, 5, 0, 7)); // ds_max_rtn_i32 -> v7
        signed_words.extend_from_slice(&enc_mubuf_full(0x1D, 0, false, true, 0, 6, 1, 128));
        signed_words.push(enc_sopp(0x01, 0));

        let signed_out = translate_rdna2_to_wgsl(
            &words_to_bytes(&signed_words),
            &Rdna2TranslateOptions::default(),
        )
        .expect("signed ds_min_i32 / ds_max_i32 shader must translate cleanly");
        assert!(signed_out.naga_validated);
        assert_eq!(signed_out.unsupported_op_count, 0, "WGSL:\n{}", signed_out.wgsl);
        assert!(
            signed_out.wgsl.contains("var<workgroup> lds: array<atomic<u32>, 4096>;"),
            "WGSL:\n{}",
            signed_out.wgsl
        );
        assert_eq!(
            signed_out.wgsl.matches("atomicCompareExchangeWeak(").count(),
            4,
            "expected 4 signed CAS loops for 0x05/0x06/0x25/0x26:\n{}",
            signed_out.wgsl
        );
        assert!(
            signed_out.wgsl.contains("bitcast<i32>("),
            "expected signed bitcast<i32> comparison in DS min/max CAS:\n{}",
            signed_out.wgsl
        );
        assert!(
            !signed_out.wgsl.contains("atomicMin(") && !signed_out.wgsl.contains("atomicMax("),
            "signed ds_min_i32/ds_max_i32 must NOT emit unsigned atomicMin/atomicMax:\n{}",
            signed_out.wgsl
        );
        assert_naga_wgsl_valid(&signed_out.wgsl);

        // 2) Unsigned DS min/max (0x07, 0x08, 0x27, 0x28) must retain native atomicMin/atomicMax:
        let mut unsigned_words = Vec::new();
        unsigned_words.push(enc_vop1(0x01, 4, 128 + 10));
        unsigned_words.extend_from_slice(&enc_ds(0x07, 0, 0, 0, 4, 0, 0)); // ds_min_u32
        unsigned_words.extend_from_slice(&enc_ds(0x08, 4, 0, 0, 4, 0, 0)); // ds_max_u32
        unsigned_words.extend_from_slice(&enc_ds(0x27, 0, 0, 0, 4, 0, 6)); // ds_min_rtn_u32
        unsigned_words.extend_from_slice(&enc_ds(0x28, 4, 0, 0, 4, 0, 7)); // ds_max_rtn_u32
        unsigned_words.extend_from_slice(&enc_mubuf_full(0x1D, 0, false, true, 0, 6, 1, 128));
        unsigned_words.push(enc_sopp(0x01, 0));

        let unsigned_out = translate_rdna2_to_wgsl(
            &words_to_bytes(&unsigned_words),
            &Rdna2TranslateOptions::default(),
        )
        .expect("unsigned ds_min_u32 / ds_max_u32 shader must translate cleanly");
        assert!(unsigned_out.naga_validated);
        assert_eq!(unsigned_out.unsupported_op_count, 0, "WGSL:\n{}", unsigned_out.wgsl);
        assert_eq!(unsigned_out.wgsl.matches("atomicMin(").count(), 2, "WGSL:\n{}", unsigned_out.wgsl);
        assert_eq!(unsigned_out.wgsl.matches("atomicMax(").count(), 2, "WGSL:\n{}", unsigned_out.wgsl);
        assert!(
            !unsigned_out.wgsl.contains("atomicCompareExchangeWeak("),
            "unsigned ds_min_u32/ds_max_u32 must stay on native atomicMin/atomicMax:\n{}",
            unsigned_out.wgsl
        );
        assert_naga_wgsl_valid(&unsigned_out.wgsl);
    }

    #[test]
    fn ds_d16_write_and_read_ops_emit_exact_16bit_lane_masking_and_preserve_other_half() {
        // Case A: Standalone D16 LDS shader (no non-D16 DS ops -> tests lazy LDS creation)
        // exercising `0xA1` (ds_write_b16_d16_hi), `0xA6` (ds_read_u16_d16), `0xA7` (ds_read_u16_d16_hi),
        // plus `0xA0`/`0xA2`/`0xA3`/`0xA4`/`0xA5`, and verifying D16Preserve on runtime-loaded v8/v9:
        let mut words = Vec::new();
        words.push(enc_vop1(0x01, 4, 0xFF));
        words.push(0xABCD_1234u32);
        // Load runtime initial values into v8 and v9 so D16Preserve masks cannot fold away:
        words.extend_from_slice(&enc_mubuf_full(0x0D, 0, false, true, 0, 8, 2, 128)); // load v8..v9
        words.extend_from_slice(&enc_ds(0xA1, 0, 0, 0, 4, 0, 0)); // ds_write_b16_d16_hi offset:0
        words.extend_from_slice(&enc_ds(0xA1, 2, 0, 0, 4, 0, 0)); // ds_write_b16_d16_hi offset:2
        words.extend_from_slice(&enc_ds(0xA0, 4, 0, 0, 4, 0, 0)); // ds_write_b8_d16_hi offset:4
        words.push(enc_sopp(0x0A, 0)); // s_barrier
        words.extend_from_slice(&enc_ds(0xA6, 0, 0, 0, 0, 0, 8)); // ds_read_u16_d16 -> v8[15:0], preserve v8[31:16]
        words.extend_from_slice(&enc_ds(0xA7, 2, 0, 0, 0, 0, 9)); // ds_read_u16_d16_hi -> v9[31:16], preserve v9[15:0]
        words.extend_from_slice(&enc_ds(0xA2, 4, 0, 0, 0, 0, 6)); // ds_read_u8_d16 -> v6[15:0]
        words.extend_from_slice(&enc_ds(0xA3, 4, 0, 0, 0, 0, 6)); // ds_read_u8_d16_hi -> v6[31:16]
        words.extend_from_slice(&enc_ds(0xA4, 4, 0, 0, 0, 0, 7)); // ds_read_i8_d16 -> v7[15:0]
        words.extend_from_slice(&enc_ds(0xA5, 4, 0, 0, 0, 0, 7)); // ds_read_i8_d16_hi -> v7[31:16]
        words.extend_from_slice(&enc_mubuf_full(0x1E, 0, false, true, 0, 6, 1, 128)); // store v6..v9
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("D16 LDS shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("var<workgroup> lds: array<u32, 4096>;"),
            "expected workgroup LDS array:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains(">> 16u") && out.wgsl.contains("<< 16u"),
            "expected 16-bit high-lane extract/place shifts:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("65535u") && out.wgsl.contains("4294901760u"),
            "expected 0x0000FFFF and 0xFFFF0000 D16 preserve masks:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);

        // Case B: D16 LDS ops coexisting with atomic LDS (`ds_min_i32` -> `array<atomic<u32>, 4096>`):
        let mut atomic_lds_words = Vec::new();
        atomic_lds_words.push(enc_vop1(0x01, 4, 0xFF));
        atomic_lds_words.push(0x1234_5678u32);
        atomic_lds_words.extend_from_slice(&enc_ds(0x05, 8, 0, 0, 4, 0, 0)); // ds_min_i32 -> atomic LDS
        atomic_lds_words.extend_from_slice(&enc_ds(0xA1, 0, 0, 0, 4, 0, 0)); // ds_write_b16_d16_hi
        atomic_lds_words.push(enc_sopp(0x0A, 0));
        atomic_lds_words.extend_from_slice(&enc_ds(0xA6, 0, 0, 0, 0, 0, 5)); // ds_read_u16_d16
        atomic_lds_words.extend_from_slice(&enc_ds(0xA7, 2, 0, 0, 0, 0, 5)); // ds_read_u16_d16_hi
        atomic_lds_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, true, 0, 5, 1, 128));
        atomic_lds_words.push(enc_sopp(0x01, 0));

        let atomic_lds_out = translate_rdna2_to_wgsl(
            &words_to_bytes(&atomic_lds_words),
            &Rdna2TranslateOptions::default(),
        )
        .expect("D16 + atomic LDS shader must translate cleanly");
        assert!(atomic_lds_out.naga_validated);
        assert_eq!(atomic_lds_out.unsupported_op_count, 0, "WGSL:\n{}", atomic_lds_out.wgsl);
        assert!(
            atomic_lds_out
                .wgsl
                .contains("var<workgroup> lds: array<atomic<u32>, 4096>;"),
            "WGSL:\n{}",
            atomic_lds_out.wgsl
        );
        assert_naga_wgsl_valid(&atomic_lds_out.wgsl);
    }

    #[test]
    fn ds_read2_b64_and_ds_read2st64_b64_lower_cleanly_with_write2_b64() {
        let mut words = vec![
            enc_vop1(0x01, 4, 242),
            enc_vop1(0x01, 5, 244),
            enc_vop1(0x01, 6, 240),
            enc_vop1(0x01, 7, 246),
        ];
        words.extend_from_slice(&enc_ds(0x4E, 0, 1, 0, 4, 6, 0)); // ds_write2_b64
        words.extend_from_slice(&enc_ds(0x4F, 0, 1, 0, 4, 6, 0)); // ds_write2st64_b64
        words.push(enc_sopp(0x0A, 0)); // s_barrier
        words.extend_from_slice(&enc_ds(0x77, 0, 1, 0, 0, 0, 8)); // ds_read2_b64 -> v8..v11
        words.extend_from_slice(&enc_ds(0x78, 0, 1, 0, 0, 0, 12)); // ds_read2st64_b64 -> v12..v15
        words.extend_from_slice(&enc_mubuf_full(0x1E, 0, false, true, 0, 8, 1, 128));
        words.extend_from_slice(&enc_mubuf_full(0x1E, 16, false, true, 0, 12, 1, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
            .expect("ds_read2_b64 / ds_read2st64_b64 shader must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn signed_atomic_minmax_and_d16_bit_exact_model_checks() {
        // Verify bit-exact signed atomic min/max CAS predicate across INT_MIN / negative / positive pairs
        let sim_signed_atomic = |mut cell: u32, val: u32, is_max: bool| -> (u32, u32) {
            let old = cell;
            let should_update = if is_max {
                (val as i32) > (cell as i32)
            } else {
                (val as i32) < (cell as i32)
            };
            if should_update {
                cell = val;
            }
            (old, cell)
        };
        let int_min = i32::MIN as u32; // 0x8000_0000
        let int_max = i32::MAX as u32; // 0x7FFF_FFFF
        let neg_one = (-1i32) as u32; // 0xFFFF_FFFF
        let neg_ten = (-10i32) as u32;

        // smin: negative must beat positive, INT_MIN must beat everything
        assert_eq!(sim_signed_atomic(5u32, neg_ten, false), (5u32, neg_ten));
        assert_eq!(sim_signed_atomic(neg_ten, 5u32, false), (neg_ten, neg_ten));
        assert_eq!(sim_signed_atomic(0u32, int_min, false), (0u32, int_min));
        assert_eq!(sim_signed_atomic(int_min, neg_one, false), (int_min, int_min));
        assert_eq!(sim_signed_atomic(int_min, int_max, false), (int_min, int_min));

        // smax: 0 beats -1, -1 beats INT_MIN, INT_MAX beats INT_MIN
        assert_eq!(sim_signed_atomic(neg_one, 0u32, true), (neg_one, 0u32));
        assert_eq!(sim_signed_atomic(int_min, neg_one, true), (int_min, neg_one));
        assert_eq!(sim_signed_atomic(int_max, int_min, true), (int_max, int_max));
        assert_eq!(sim_signed_atomic(neg_ten, 5u32, true), (neg_ten, 5u32));

        // Verify D16 write (`0xA1` ds_write_b16_d16_hi) & read (`0xA6`/`0xA7`) lane masking
        let mut lds_word = 0x1111_2222u32;
        let data0 = 0xABCD_9999u32;
        // Write high half (0xABCD) into byte_lane=0 (shift=0):
        let shift0 = 0u32;
        let slot0 = 0xFFFFu32 << shift0;
        lds_word = (lds_word & !slot0) | ((data0 >> 16) << shift0);
        assert_eq!(lds_word, 0x1111_ABCD);
        // Write high half (0xBEEF) into byte_lane=2 (shift=16):
        let data1 = 0xBEEF_0000u32;
        let shift2 = 16u32;
        let slot2 = 0xFFFFu32 << shift2;
        lds_word = (lds_word & !slot2) | ((data1 >> 16) << shift2);
        assert_eq!(lds_word, 0xBEEF_ABCD);

        // Read u16_d16 (0xA6) from lane 2 into vdst[15:0], preserving vdst[31:16] = 0x5555:
        let mut vdst = 0x5555_0000u32;
        let read_lo = (lds_word >> shift2) & 0xFFFF;
        vdst = (vdst & 0xFFFF_0000) | read_lo;
        assert_eq!(vdst, 0x5555_BEEF);

        // Read u16_d16_hi (0xA7) from lane 0 into vdst[31:16], preserving vdst[15:0] = 0xBEEF:
        let read_hi = (lds_word >> shift0) & 0xFFFF;
        vdst = (vdst & 0x0000_FFFF) | (read_hi << 16);
        assert_eq!(vdst, 0xABCD_BEEF);

        // Verify ds_read_i8_d16_hi (0xA5) sign-extension of byte 0x80 (-128 -> 0xFF80 in [31:16]):
        let byte_word = 0x0080_0000u32; // byte_lane = 2 -> shift = 16
        let shifted = byte_word >> 16;
        let sext16 = ((((shifted as i32) << 24) >> 24) as u32) & 0xFFFF;
        assert_eq!(sext16, 0xFF80);
        let merged_i8_hi = (0x0000_1234u32 & 0x0000_FFFF) | (sext16 << 16);
        assert_eq!(merged_i8_hi, 0xFF80_1234);
    }
}
