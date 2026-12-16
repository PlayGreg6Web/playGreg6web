//! GFX10.3 T# image descriptor word synthesis (`GetDimensions` lowering).
//!
//! DXC for Scarlett lowers HLSL `Texture*.GetDimensions(width, height[, depth/layers, levels])`
//! by reading bitfields directly from the 8-dword GFX10.3 `SQ_IMG_RSRC` (T#) loaded into SGPRs
//! via `s_load_dwordx8` / `s_load_dwordx16`:
//! - `W0` (`s+0`): non-zero base address (null-descriptor checks compare `W0`/`W1` against 0).
//! - `W1` (`s+1`): `[31:30] = (width - 1) & 3`, `[28:20] = IMG_FMT` (non-zero for bound texture).
//! - `W2` (`s+2`): `[13:0] = (width - 1) >> 2`, `[29:14] = height - 1`, `[31] = resource_level (1)`.
//! - `W3` (`s+3`): `[15:12] = base_level (0)`, `[19:16] = last_level (num_levels - 1)`,
//!   `[31:28] = SQ_RSRC_IMG_*` type.
//! - `W4` (`s+4`): `[12:0] = depth - 1` (3D) or `last_array` (2DArray / Cube / CubeArray).
//!
//! Without synthesizing these words, `W1..W4` remain 0, causing `s_cmp_eq_i32 W1, 0` null checks
//! and `width <= x` dispatch bounds checks to constant-fold to empty/early-out, which lets IR
//! dead-code elimination wipe entire compute shaders (e.g. clustered light-grid builders) down to
//! an empty `return;`.

use std::collections::BTreeMap;

use naga::{BinaryOperator, Expression, GlobalVariable, Handle, ImageQuery, MathFunction};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::exec_dataflow::inst_write_effects;
use super::ir_state::IrEmitter;
use super::isa_helpers::{
    ResourceKey, TexDim, checked_sgpr_reg, checked_vgpr_reg, mimg_addr_layout, mtbuf_storage_op,
    mubuf_is_atomic, mubuf_storage_op,
};

/// Compact per-shader context carried on `ShaderPlan` and `IrEmitter`.
#[derive(Debug, Clone, Default)]
pub(super) struct TSharpDimsContext {
    /// `smem_inst_idx -> [(mimg_rsrc_sgpr, ResourceKey, is_storage)]`
    pub(super) defs: BTreeMap<usize, Vec<(u8, ResourceKey, bool)>>,
    /// 128-bit bitmask of SGPR indices (`0..106`) read by any non-MIMG/non-SMEM ALU/compare op.
    /// Synthesis only runs for T# loads whose descriptor words are actually inspected by ALU.
    non_mimg_read_sgprs: [u64; 2],
}

impl TSharpDimsContext {
    pub(super) fn build(
        instructions: &[Rdna2Instruction],
        defs: BTreeMap<usize, Vec<(u8, ResourceKey, bool)>>,
    ) -> Self {
        let non_mimg_read_sgprs = if defs.is_empty() {
            [0; 2]
        } else {
            collect_non_mimg_read_sgprs(instructions)
        };
        Self {
            defs,
            non_mimg_read_sgprs,
        }
    }

    #[inline]
    fn sgpr_is_read(&self, reg: u8) -> bool {
        if reg < 64 {
            (self.non_mimg_read_sgprs[0] & (1u64 << reg)) != 0
        } else if reg < 128 {
            (self.non_mimg_read_sgprs[1] & (1u64 << (reg - 64))) != 0
        } else {
            false
        }
    }
}

/// Record a resolved `MIMG` T# origin back onto its defining `s_load_dwordx8`/`x16` instruction.
pub(super) fn record_smem_tsharp_def(
    defs: &mut BTreeMap<usize, Vec<(u8, ResourceKey, bool)>>,
    def_inst_idx: usize,
    rsrc_sgpr: Option<u8>,
    key: ResourceKey,
    is_storage: bool,
) {
    let Some(sgpr) = rsrc_sgpr else {
        return;
    };
    let entry = defs.entry(def_inst_idx).or_default();
    if !entry
        .iter()
        .any(|&(s, k, st)| s == sgpr && k == key && st == is_storage)
    {
        entry.push((sgpr, key, is_storage));
    }
}

/// Remap `ResourceKey`s inside `smem_tsharp_defs` after `plan.rs` binding canonicalization.
pub(super) fn remap_tsharp_defs(
    defs: &mut BTreeMap<usize, Vec<(u8, ResourceKey, bool)>>,
    tex_remap: &BTreeMap<ResourceKey, ResourceKey>,
    stex_remap: &BTreeMap<ResourceKey, ResourceKey>,
) {
    if tex_remap.is_empty() && stex_remap.is_empty() {
        return;
    }
    for entries in defs.values_mut() {
        for &mut (_, ref mut key, is_storage) in entries.iter_mut() {
            let map = if is_storage { stex_remap } else { tex_remap };
            if let Some(&canon) = map.get(key) {
                *key = canon;
            }
        }
    }
}

#[inline]
fn mark_sgpr(mask: &mut [u64; 2], reg: u8) {
    if reg < 64 {
        mask[0] |= 1u64 << reg;
    } else if reg <= 105 {
        mask[1] |= 1u64 << (reg - 64);
    }
}

#[inline]
fn mark_src_u16(mask: &mut [u64; 2], src: u16) {
    if src <= 105 {
        mark_sgpr(mask, src as u8);
    }
}

fn collect_non_mimg_read_sgprs(instructions: &[Rdna2Instruction]) -> [u64; 2] {
    let mut mask = [0u64; 2];
    for inst in instructions {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 { ssrc0, .. } => {
                mark_sgpr(&mut mask, *ssrc0);
                // 64-bit SOP1 reads `[ssrc0, ssrc0 + 1]`.
                if let Some(hi) = checked_sgpr_reg(*ssrc0, 1) {
                    mark_sgpr(&mut mask, hi);
                }
            }
            Rdna2Detail::Sop2 { ssrc0, ssrc1, .. } | Rdna2Detail::Sopc { ssrc0, ssrc1, .. } => {
                mark_sgpr(&mut mask, *ssrc0);
                mark_sgpr(&mut mask, *ssrc1);
            }
            Rdna2Detail::Sopk { sdst, .. } => {
                mark_sgpr(&mut mask, *sdst);
            }
            Rdna2Detail::Vop1 { src0, .. }
            | Rdna2Detail::Vop2 { src0, .. }
            | Rdna2Detail::Vopc { src0, .. } => {
                mark_src_u16(&mut mask, *src0);
            }
            Rdna2Detail::Vop3 {
                src0, src1, src2, ..
            }
            | Rdna2Detail::Vop3P {
                src0, src1, src2, ..
            } => {
                mark_src_u16(&mut mask, *src0);
                mark_src_u16(&mut mask, *src1);
                mark_src_u16(&mut mask, *src2);
            }
            _ => {}
        }
    }
    mask
}

#[derive(Clone, Copy)]
enum TsharpTarget {
    Texture {
        global: Handle<GlobalVariable>,
        dim: TexDim,
        is_storage: bool,
    },
    AtomicShadowBuffer {
        global: Handle<GlobalVariable>,
        dim: TexDim,
    },
    BankedTexture {
        bank: crate::reflect::TexBankKind,
        dim: TexDim,
    },
}

impl IrEmitter {
    fn resolve_tsharp_global(
        &self,
        key: ResourceKey,
        is_storage: bool,
    ) -> Option<TsharpTarget> {
        if is_storage {
            if let Some(&(global, dim, _)) = self.storage_tex_globals.get(&key) {
                return Some(TsharpTarget::Texture { global, dim, is_storage: true });
            }
            if let Some(&(global, dim)) = self.atomic_image_globals.get(&key) {
                return Some(TsharpTarget::AtomicShadowBuffer { global, dim });
            }
            if let Some(&(global, dim, _)) = self.tex_globals.get(&key) {
                return Some(TsharpTarget::Texture { global, dim, is_storage: false });
            }
            None
        } else {
            if let Some(bank) = self
                .tex_bank_heap
                .as_ref()
                .and_then(|tb| tb.primary_tex_bank(key))
            {
                let dim = match bank {
                    crate::reflect::TexBankKind::Tex2d => TexDim::D2,
                    _ => TexDim::D2Array,
                };
                return Some(TsharpTarget::BankedTexture { bank, dim });
            }
            if let Some(&(global, dim, _)) = self.tex_globals.get(&key) {
                return Some(TsharpTarget::Texture { global, dim, is_storage: false });
            }
            if let Some(&(global, dim)) = self.tex_compare_globals.get(&key) {
                return Some(TsharpTarget::Texture { global, dim, is_storage: false });
            }
            if let Some(&(global, dim, _)) = self.storage_tex_globals.get(&key) {
                return Some(TsharpTarget::Texture { global, dim, is_storage: true });
            }
            if let Some(&(global, dim)) = self.atomic_image_globals.get(&key) {
                return Some(TsharpTarget::AtomicShadowBuffer { global, dim });
            }
            None
        }
    }

    /// Synthesize GFX10.3 T# image descriptor words (`W0..W4`) when an `s_load_dwordx8` /
    /// `s_load_dwordx16` loads a known texture descriptor whose words are inspected by ALU ops
    /// (e.g. DXC's `Texture*.GetDimensions()` lowering).
    pub(super) fn try_emit_smem_tsharp_descriptor_words(
        &mut self,
        inst_idx: usize,
        op: u8,
        sdata: u8,
    ) -> bool {
        // Only 8-dword (`s_load_dwordx8`) and 16-dword (`s_load_dwordx16`) descriptor loads.
        if !matches!(op, 0x03 | 0x04) {
            return false;
        }
        let Some(entries) = self.tsharp_dims.defs.get(&inst_idx).cloned() else {
            return false;
        };
        let mut emitted_any = false;
        let mut seen_slot_mask = 0u8;
        for (rsrc_sgpr, key, is_storage) in entries {
            let slot_off: u8 = if op == 0x04 && rsrc_sgpr >= sdata && (rsrc_sgpr - sdata) >= 8 {
                8
            } else {
                0
            };
            let slot_bit = 1u8 << (slot_off / 8);
            if (seen_slot_mask & slot_bit) != 0 {
                continue;
            }
            let Some(base_reg) = checked_sgpr_reg(sdata, slot_off) else {
                continue;
            };
            let any_word_read = (0..5u8)
                .filter_map(|k| checked_sgpr_reg(base_reg, k))
                .any(|r| self.tsharp_dims.sgpr_is_read(r));
            if !any_word_read {
                continue;
            }
            let Some(target) = self.resolve_tsharp_global(key, is_storage) else {
                continue;
            };
            seen_slot_mask |= slot_bit;
            emitted_any = true;
            self.emit_gfx103_tsharp_words(base_reg, target);
        }
        emitted_any
    }

    fn emit_gfx103_tsharp_words(&mut self, base_reg: u8, target: TsharpTarget) {
        let (tex_dim, is_storage, width_raw, height_raw, texture_dims_and_image, banked_dims) =
            match target {
                TsharpTarget::Texture {
                    global,
                    dim,
                    is_storage,
                } => {
                    let image = self.raw_expr(Expression::GlobalVariable(global));
                    let dims = self.emit_expr(Expression::ImageQuery {
                        image,
                        query: ImageQuery::Size { level: None },
                    });
                    let width_raw = self.emit_expr(Expression::AccessIndex {
                        base: dims,
                        index: 0,
                    });
                    let height_raw = self.emit_expr(Expression::AccessIndex {
                        base: dims,
                        index: 1,
                    });
                    (dim, is_storage, width_raw, height_raw, Some((dims, image)), None)
                }
                TsharpTarget::AtomicShadowBuffer { global, dim } => {
                    let buf_ptr = self.raw_expr(Expression::GlobalVariable(global));
                    let width_raw = self.emit_atomic_header_load(buf_ptr, 0);
                    let height_raw = self.emit_atomic_header_load(buf_ptr, 1);
                    (dim, true, width_raw, height_raw, None, None)
                }
                TsharpTarget::BankedTexture { bank, dim } => {
                    let zero_u = self.lit_u32(0);
                    let Some(dims4) = self.emit_tex_bank_dims(bank, base_reg / 4, zero_u) else {
                        return;
                    };
                    let width_raw = self.emit_expr(Expression::AccessIndex {
                        base: dims4,
                        index: 0,
                    });
                    let height_raw = self.emit_expr(Expression::AccessIndex {
                        base: dims4,
                        index: 1,
                    });
                    (dim, false, width_raw, height_raw, None, Some(dims4))
                }
            };
        let one = self.lit_u32(1);
        let width_clamped = self.emit_math(MathFunction::Max, width_raw, Some(one), None);
        let height_clamped = self.emit_math(MathFunction::Max, height_raw, Some(one), None);
        let wm1 = self.emit_bin(BinaryOperator::Subtract, width_clamped, one);
        let hm1 = self.emit_bin(BinaryOperator::Subtract, height_clamped, one);

        // W0: non-zero base address sentinel.
        if self.tsharp_dims.sgpr_is_read(base_reg) {
            self.store_sgpr_u32(base_reg, one);
        }

        // W1: [31:30] = (width - 1) & 3, [20] = 1 (non-zero IMG_FMT so `s_cmp_eq W1, 0` is false).
        if let Some(r1) = checked_sgpr_reg(base_reg, 1)
            && self.tsharp_dims.sgpr_is_read(r1)
        {
            let mask3 = self.lit_u32(3);
            let sh30 = self.lit_u32(30);
            let fmt_nonzero = self.lit_u32(1u32 << 20);
            let w_lo = self.emit_bin(BinaryOperator::And, wm1, mask3);
            let w_lo_hi = self.emit_bin(BinaryOperator::ShiftLeft, w_lo, sh30);
            let w1 = self.emit_bin(BinaryOperator::InclusiveOr, w_lo_hi, fmt_nonzero);
            self.store_sgpr_u32(r1, w1);
        }

        // W2: [13:0] = (width - 1) >> 2, [29:14] = height - 1, [31] = resource_level (1).
        if let Some(r2) = checked_sgpr_reg(base_reg, 2)
            && self.tsharp_dims.sgpr_is_read(r2)
        {
            let two = self.lit_u32(2);
            let mask14 = self.lit_u32(0x3FFF);
            let mask16 = self.lit_u32(0xFFFF);
            let sh14 = self.lit_u32(14);
            let rsrc_lvl = self.lit_u32(0x8000_0000);
            let w_hi_raw = self.emit_bin(BinaryOperator::ShiftRight, wm1, two);
            let w_hi = self.emit_bin(BinaryOperator::And, w_hi_raw, mask14);
            let h_masked = self.emit_bin(BinaryOperator::And, hm1, mask16);
            let h_shifted = self.emit_bin(BinaryOperator::ShiftLeft, h_masked, sh14);
            let wh = self.emit_bin(BinaryOperator::InclusiveOr, w_hi, h_shifted);
            let w2 = self.emit_bin(BinaryOperator::InclusiveOr, wh, rsrc_lvl);
            self.store_sgpr_u32(r2, w2);
        }

        // W3: [15:12] = base_level (0 — `textureDimensions` already reflects view base mip),
        //     [19:16] = last_level (num_levels - 1), [31:28] = SQ_RSRC_IMG_* type.
        if let Some(r3) = checked_sgpr_reg(base_reg, 3)
            && self.tsharp_dims.sgpr_is_read(r3)
        {
            let img_type: u32 = match tex_dim {
                TexDim::D2 => 9,
                TexDim::D3 => 10,
                TexDim::Cube | TexDim::CubeArray => 11,
                TexDim::D2Array => 13,
            };
            let type_bits = self.lit_u32(img_type << 28);
            let w3 = if is_storage {
                type_bits
            } else if let Some((_, image)) = texture_dims_and_image {
                let num_levels = self.emit_expr(Expression::ImageQuery {
                    image,
                    query: ImageQuery::NumLevels,
                });
                let levels_clamped = self.emit_math(MathFunction::Max, num_levels, Some(one), None);
                let last_lvl = self.emit_bin(BinaryOperator::Subtract, levels_clamped, one);
                let mask4 = self.lit_u32(0xF);
                let sh16 = self.lit_u32(16);
                let last_masked = self.emit_bin(BinaryOperator::And, last_lvl, mask4);
                let last_shifted = self.emit_bin(BinaryOperator::ShiftLeft, last_masked, sh16);
                self.emit_bin(BinaryOperator::InclusiveOr, last_shifted, type_bits)
            } else if let Some(dims4) = banked_dims {
                let num_levels = self.emit_expr(Expression::AccessIndex {
                    base: dims4,
                    index: 3,
                });
                let levels_clamped = self.emit_math(MathFunction::Max, num_levels, Some(one), None);
                let last_lvl = self.emit_bin(BinaryOperator::Subtract, levels_clamped, one);
                let mask4 = self.lit_u32(0xF);
                let sh16 = self.lit_u32(16);
                let last_masked = self.emit_bin(BinaryOperator::And, last_lvl, mask4);
                let last_shifted = self.emit_bin(BinaryOperator::ShiftLeft, last_masked, sh16);
                self.emit_bin(BinaryOperator::InclusiveOr, last_shifted, type_bits)
            } else {
                type_bits
            };
            self.store_sgpr_u32(r3, w3);
        }

        // W4: [12:0] = depth - 1 (3D) or last_array (2DArray / Cube / CubeArray), [28:16] = 0.
        if let Some(r4) = checked_sgpr_reg(base_reg, 4)
            && self.tsharp_dims.sgpr_is_read(r4)
        {
            let mask13 = self.lit_u32(0x1FFF);
            let w4 = match target {
                TsharpTarget::AtomicShadowBuffer { global, dim } => match dim {
                    TexDim::D2 => self.lit_u32(0),
                    TexDim::D3 | TexDim::D2Array | TexDim::Cube | TexDim::CubeArray => {
                        let buf_ptr = self.raw_expr(Expression::GlobalVariable(global));
                        let depth_raw = self.emit_atomic_header_load(buf_ptr, 2);
                        let depth_clamped =
                            self.emit_math(MathFunction::Max, depth_raw, Some(one), None);
                        let dm1 = self.emit_bin(BinaryOperator::Subtract, depth_clamped, one);
                        self.emit_bin(BinaryOperator::And, dm1, mask13)
                    }
                },
                TsharpTarget::BankedTexture { dim, .. } => match dim {
                    TexDim::D2Array => {
                        let dims4 = banked_dims.expect("banked texture target has dims4");
                        let layers = self.emit_expr(Expression::AccessIndex {
                            base: dims4,
                            index: 2,
                        });
                        let layers_clamped =
                            self.emit_math(MathFunction::Max, layers, Some(one), None);
                        let lm1 = self.emit_bin(BinaryOperator::Subtract, layers_clamped, one);
                        self.emit_bin(BinaryOperator::And, lm1, mask13)
                    }
                    _ => self.lit_u32(0),
                },
                TsharpTarget::Texture { .. } => {
                    let (dims, image) = texture_dims_and_image.expect("texture target has dims");
                    match tex_dim {
                        TexDim::D3 => {
                            let depth_raw = self.emit_expr(Expression::AccessIndex {
                                base: dims,
                                index: 2,
                            });
                            let depth_clamped =
                                self.emit_math(MathFunction::Max, depth_raw, Some(one), None);
                            let dm1 = self.emit_bin(BinaryOperator::Subtract, depth_clamped, one);
                            self.emit_bin(BinaryOperator::And, dm1, mask13)
                        }
                        TexDim::D2Array => {
                            let layers = self.emit_expr(Expression::ImageQuery {
                                image,
                                query: ImageQuery::NumLayers,
                            });
                            let layers_clamped =
                                self.emit_math(MathFunction::Max, layers, Some(one), None);
                            let lm1 = self.emit_bin(BinaryOperator::Subtract, layers_clamped, one);
                            self.emit_bin(BinaryOperator::And, lm1, mask13)
                        }
                        TexDim::Cube => {
                            if is_storage {
                                let layers = self.emit_expr(Expression::ImageQuery {
                                    image,
                                    query: ImageQuery::NumLayers,
                                });
                                let layers_clamped =
                                    self.emit_math(MathFunction::Max, layers, Some(one), None);
                                let lm1 =
                                    self.emit_bin(BinaryOperator::Subtract, layers_clamped, one);
                                self.emit_bin(BinaryOperator::And, lm1, mask13)
                            } else {
                                self.lit_u32(5)
                            }
                        }
                        TexDim::CubeArray => {
                            let layers = self.emit_expr(Expression::ImageQuery {
                                image,
                                query: ImageQuery::NumLayers,
                            });
                            let total_faces = if is_storage {
                                layers
                            } else {
                                let six = self.lit_u32(6);
                                self.emit_bin(BinaryOperator::Multiply, layers, six)
                            };
                            let clamped =
                                self.emit_math(MathFunction::Max, total_faces, Some(one), None);
                            let lm1 = self.emit_bin(BinaryOperator::Subtract, clamped, one);
                            self.emit_bin(BinaryOperator::And, lm1, mask13)
                        }
                        TexDim::D2 => self.lit_u32(0),
                    }
                }
            };
            self.store_sgpr_u32(r4, w4);
        }
    }
}

/// Returns true when a `dmask:0xf` `image_store` writes 4 provably identical copies of the same
/// 32-bit value (e.g. AMD DXC `v_mov_b32 v[d+1..d+3], v[d]` or `v_lshrrev_b64 v[d], 0, 0|-1`
/// pair splats for `RWTexture*<uint>`).
pub(super) fn is_splatted_1ch_store(
    active: &[Rdna2Instruction],
    block_start: usize,
    inst_idx: usize,
    vdata: u8,
) -> bool {
    if vdata > 252 {
        return false;
    }
    let (mut copy_src, mut clobbered) = ([None::<u16>; 4], [false; 4]);
    for i in (block_start.max(inst_idx.saturating_sub(24))..inst_idx).rev() {
        let Some(inst) = active.get(i) else { continue };
        // Never look past an EXEC mask write or an SGPR overwrite of a tracked copy source.
        let (writes_exec, sgpr_clobber) = inst_write_effects(inst);
        if writes_exec
            || (sgpr_clobber != 0
                && copy_src
                    .iter()
                    .flatten()
                    .any(|&s| s < 128 && (sgpr_clobber & (1u128 << s)) != 0))
        {
            break;
        }
        // DXC splats 0 or -1 across 4 channels via two `v_lshrrev_b64 v[d], 0, 0|-1` pairs.
        if let Rdna2Detail::Vop3 {
            op: 0x300,
            vdst,
            src0: 128,
            src1,
            literal: None,
            ..
        } = &inst.detail
            && matches!(*src1, 128 | 193)
        {
            let mut clobbered_src = false;
            for d in [*vdst, vdst.saturating_add(1)] {
                if d >= vdata && d < vdata + 4 {
                    let ch = usize::from(d - vdata);
                    if !clobbered[ch] && copy_src[ch].is_none() {
                        copy_src[ch] = Some(*src1);
                    }
                } else if copy_src.iter().any(|&s| s == Some(256u16 + u16::from(d))) {
                    clobbered_src = true;
                }
            }
            if clobbered_src {
                break;
            }
            continue;
        }
        let mov = match &inst.detail {
            Rdna2Detail::Vop1 {
                op: 0x01,
                vdst,
                src0,
                literal: None,
            }
            | Rdna2Detail::Vop3 {
                op: 0x181,
                vdst,
                src0,
                abs: 0,
                neg: 0,
                omod: 0,
                clamp: false,
                literal: None,
                ..
            } => Some((*vdst, *src0)),
            _ => None,
        };
        if let Some((vdst, src0)) = mov {
            if vdst >= vdata && vdst < vdata + 4 {
                let ch = usize::from(vdst - vdata);
                if !clobbered[ch] && copy_src[ch].is_none() {
                    copy_src[ch] = Some(src0);
                }
            } else if copy_src
                .iter()
                .any(|&s| s == Some(256u16 + u16::from(vdst)))
            {
                break;
            }
            continue;
        }
        let vgpr_dst_range: Option<(u8, u8)> = match &inst.detail {
            Rdna2Detail::Vop1 { op, vdst, .. } if !matches!(*op, 0x00 | 0x02 | 0x1B | 0x41) => {
                Some((*vdst, 1))
            }
            Rdna2Detail::Vop2 { vdst, .. } | Rdna2Detail::Vop3P { vdst, .. } => Some((*vdst, 1)),
            Rdna2Detail::Vop3 { op, vdst, .. } if *op > 0xFF && !matches!(*op, 0x182 | 0x360) => {
                let cnt = if matches!(
                    *op,
                    0x14C | 0x160 | 0x164 | 0x16E | 0x170 | 0x171 | 0x280 | 0x2FF..=0x301 | 0x367
                ) {
                    2
                } else {
                    1
                };
                Some((*vdst, cnt))
            }
            Rdna2Detail::Vintrp { vdst, .. } => Some((*vdst, 1)),
            Rdna2Detail::Mimg { op, dmask, d16, glc, vdata: mv, .. } => {
                let eff = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
                if *op == 0x0E {
                    Some((*mv, eff.count_ones() as u8))
                } else if matches!(*op, 0x0F..=0x1F) {
                    (*glc).then_some((*mv, eff.count_ones().max(1) as u8))
                } else if matches!(*op, 0xE6 | 0xE7) {
                    Some((*mv, 4))
                } else if let Some(layout) = mimg_addr_layout(*op) && !layout.is_store {
                    let comps = if layout.is_gather4 { 4 } else { eff.count_ones() };
                    let cnt = if *d16 { comps.div_ceil(2) } else { comps } as u8;
                    Some((*mv, cnt))
                } else {
                    None
                }
            }
            Rdna2Detail::Mubuf { op, glc, vdata: mv, .. } => {
                if let Some(buf_op) = mubuf_storage_op(*op) && !buf_op.is_store() {
                    Some((*mv, buf_op.vdata_count()))
                } else if *glc && mubuf_is_atomic(*op) {
                    Some((*mv, if *op >= 0x50 { 2 } else { 1 }))
                } else {
                    None
                }
            }
            Rdna2Detail::Mtbuf { op, vdata: mv, .. } => {
                mtbuf_storage_op(*op)
                    .filter(|b| !b.is_store())
                    .map(|b| (*mv, b.vdata_count()))
            }
            Rdna2Detail::Flat { op, glc, vdst, .. } => {
                if matches!(*op, 0x08..=0x0F) {
                    let cnt = match *op { 0x0D => 2u8, 0x0F => 3, 0x0E => 4, _ => 1 };
                    Some((*vdst, cnt))
                } else if *glc && matches!(*op, 0x30..=0x60) {
                    Some((*vdst, if *op >= 0x50 { 2 } else { 1 }))
                } else {
                    None
                }
            }
            Rdna2Detail::Ds { op, vdst, .. } => match *op {
                0x37 | 0x38 | 0x76 => Some((*vdst, 2)),
                0xFE => Some((*vdst, 3)),
                0x77 | 0x78 | 0xFF => Some((*vdst, 4)),
                0x20..=0x30 | 0x35..=0x3F | 0x55 | 0xA2..=0xA7 | 0xB1..=0xB6 => Some((*vdst, 1)),
                _ => None,
            },
            _ => None,
        };
        if let Some((base, cnt)) = vgpr_dst_range {
            let mut clobbered_src = false;
            for off in 0..cnt {
                let Some(d) = checked_vgpr_reg(base, off) else { break };
                if copy_src.iter().any(|&s| s == Some(256u16 + u16::from(d))) {
                    clobbered_src = true;
                    break;
                }
                if d >= vdata && d < vdata + 4 {
                    let ch = usize::from(d - vdata);
                    if copy_src[ch].is_none() {
                        clobbered[ch] = true;
                    }
                }
            }
            if clobbered_src {
                break;
            }
        }
    }
    let resolved = |ch: usize| -> Option<u16> {
        copy_src[ch].or_else(|| (!clobbered[ch]).then_some(256u16 + u16::from(vdata) + ch as u16))
    };
    let all_same = |s: u16| -> bool {
        (0..4).all(|ch| {
            copy_src[ch] == Some(s)
                || (copy_src[ch].is_none() && !clobbered[ch] && s == 256u16 + u16::from(vdata) + ch as u16)
        })
    };
    copy_src.iter().flatten().any(|&s| all_same(s))
        || matches!(resolved(0), Some(s) if all_same(s) && copy_src.iter().any(Option::is_some))
}

#[cfg(test)]
mod tests {
    use crate::convert::ShaderStage;
    use crate::rdna2::decode_program;

    use super::super::types::{Rdna2StageOverride, Rdna2TranslateOptions};
    use super::super::translate_rdna2_to_wgsl;

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0x17Du32 << 23) | (u32::from(sdst) << 16) | (u32::from(op) << 8) | u32::from(ssrc0)
    }

    fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0x2u32 << 30)
            | (u32::from(op) << 23)
            | (u32::from(sdst) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0x17Eu32 << 23) | (u32::from(op) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
    }

    fn enc_sopp(op: u8, simm16: i16) -> u32 {
        (0x17Fu32 << 23) | (u32::from(op) << 16) | u32::from(simm16 as u16)
    }

    fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32) -> [u32; 2] {
        let w0 = (0x3Du32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(sdata) << 6)
            | u32::from(sbase_pair);
        let w1 = (u32::from(soffset) << 25) | ((offset as u32) & 0x001F_FFFF);
        [w0, w1]
    }

    fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
        (0x3Fu32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0)
    }

    fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
        (0x3Eu32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0)
    }

    fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        let w0 = (0x35u32 << 26) | (u32::from(op) << 16) | u32::from(vdst);
        let w1 = u32::from(src0) | (u32::from(src1) << 9) | (u32::from(src2) << 18);
        [w0, w1]
    }

    fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc_q: u8) -> [u32; 2] {
        let w0 = (0x3Cu32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(dmask) << 8)
            | (u32::from(dim) << 3)
            | (1u32 << 12); // unorm
        let w1 = u32::from(vaddr) | (u32::from(vdata) << 8) | (u32::from(srsrc_q) << 16);
        [w0, w1]
    }

    #[test]
    fn tsharp_get_dimensions_prevents_dce_wipe_and_emits_texture_dimensions() {
        let mut w = Vec::new();
        // s[8:9] = descriptor table pointer from s5
        w.push(enc_sop1(0x03, 8, 5)); // s_mov_b32 s8, s5
        w.push(enc_sop1(0x03, 9, 128)); // s_mov_b32 s9, 0
        // Load T# at offset 0x40 into s[16:23] (SR0) and UAV T# at 0x80 into s[24:31]
        w.extend_from_slice(&enc_smem(0x03, 16, 4, 0x7D, 0x40));
        w.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x80));
        // DXC GetDimensions() on s[16:23]: width from W1[31:30] + W2[13:0], null check W1 == 0
        w.push(enc_sop2(0x27, 10, 17, 255)); // s_bfe_u32 s10, s17, 0x0002001e
        w.push(0x0002_001E);
        w.push(enc_sop2(0x00, 10, 10, 129)); // s_add_u32 s10, s10, 1
        w.push(enc_sop2(0x0E, 11, 18, 255)); // s_and_b32 s11, s18, 0x3fff
        w.push(0x0000_3FFF);
        w.push(enc_sop2(0x2F, 11, 11, 10)); // s_lshl2_add_u32 s11, s11, s10
        w.push(enc_sopc(0x00, 17, 128)); // s_cmp_eq_i32 s17, 0
        w.push(enc_sop2(0x0A, 11, 128, 11)); // s_cselect_b32 s11, 0, s11
        w.push(enc_vopc(0xCB, 11, 0)); // v_cmp_le_u32 vcc, s11, v0
        w.push(enc_sop2(0x16, 126, 106, 106)); // s_nor_b64 exec, vcc, vcc
        w.push(enc_sopp(0x08, 4)); // s_cbranch_execz -> s_endpgm (+4 dwords)
        // Live body: image_load + image_store
        w.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 2, 4)); // image_load v2, v0, s[16:23]
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 2, 6)); // image_store v2, v0, s[24:31]
        w.push(enc_sopp(0x01, 0)); // s_endpgm

        let bytes = words_to_bytes(&w);
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [8, 8, 1],
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert_eq!(out.stage, ShaderStage::Compute);
        assert!(out.naga_validated);
        assert!(
            out.wgsl.contains("textureDimensions("),
            "expected synthesized T# textureDimensions in WGSL:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureLoad(") && out.wgsl.contains("textureStore("),
            "expected compute body NOT to be DCE-wiped:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn v_bcnt_u32_b32_0x364_emits_count_one_bits_without_clobbering_next_vgpr() {
        let mut w = Vec::new();
        // s[8:9] = descriptor table ptr from s5; load UAV T# into s[16:23]
        w.push(enc_sop1(0x03, 8, 5));
        w.push(enc_sop1(0x03, 9, 128));
        w.extend_from_slice(&enc_smem(0x03, 16, 4, 0x7D, 0x0));
        // v2 = 7 (must NOT be clobbered by v_bcnt_u32_b32 v1, v0, 0!)
        w.push(enc_vop1(0x01, 2, 128 + 7)); // v_mov_b32 v2, 7
        w.push(enc_vop1(0x01, 3, 128 + 9)); // v_mov_b32 v3, 9
        w.extend_from_slice(&enc_vop3(0x364, 1, 256, 128, 0)); // v_bcnt_u32_b32 v1, v0, 0
        // Store v1 at coord (v2, v3)
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 2, 1, 4)); // image_store v1, v2, s[16:23]
        w.push(enc_sopp(0x01, 0));

        let bytes = words_to_bytes(&w);
        let insts = decode_program(&bytes);
        assert!(
            insts.iter().any(|i| i.mnemonic == "v_bcnt_u32_b32"),
            "0x364 must decode as v_bcnt_u32_b32"
        );
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated);
        assert!(
            out.wgsl.contains("countOneBits("),
            "0x364 must emit countOneBits:\n{}",
            out.wgsl
        );
        // Coord X must be 7u (from v2 = 7), NOT 0i from a bogus 64-bit hi-word clobber!
        assert!(
            out.wgsl.contains("7u") && !out.wgsl.contains("vec2<i32>(0i,"),
            "v_bcnt_u32_b32 must not clobber v2:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn tsharp_dims_on_atomic_image_shadow_buffer_uses_atomic_load_header() {
        // Load T# for an RWTexture2D<uint> used with image_atomic_add (lowered to an
        // atomic<u32> shadow buffer, NOT a Naga Image), while ALU inspects W1/W2 for GetDimensions.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 8, 5)); // s_mov_b32 s8, s5
        w.push(enc_sop1(0x03, 9, 128)); // s_mov_b32 s9, 0
        w.extend_from_slice(&enc_smem(0x03, 16, 4, 0x7D, 0x0)); // s_load_dwordx8 s[16:23], s[8:9], 0
        // Extract width from W1[31:30] + W2[13:0]
        w.push(enc_sop2(0x1E, 10, 17, 128 + 30)); // s_lshr_b32 s10, s17, 30
        w.push(enc_sop2(0x00, 10, 10, 129)); // s_add_u32 s10, s10, 1
        w.push(enc_sop2(0x0E, 11, 18, 255)); // s_and_b32 s11, s18, 0x3fff
        w.push(0x0000_3FFF);
        w.push(enc_sop2(0x2F, 11, 11, 10)); // s_lshl2_add_u32 s11, s11, s10
        w.push(enc_vop1(0x01, 2, 11)); // v_mov_b32 v2, s11
        // image_atomic_add (op=0x11) on s[16:23] at (v0, v1) with data v2
        w.extend_from_slice(&enc_mimg(0x11, 0x1, 1, 0, 2, 4));
        w.push(enc_sopp(0x01, 0));

        let bytes = words_to_bytes(&w);
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [8, 8, 1],
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated, "must validate cleanly:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("atomicLoad(") && out.wgsl.contains("atomicAdd("),
            "expected atomicLoad header dims + atomicAdd in WGSL:\n{}",
            out.wgsl
        );
    }
}

