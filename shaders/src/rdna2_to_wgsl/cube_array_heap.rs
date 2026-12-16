//! Standard WebGPU 1.0 lowering for `lane_indexed_resource_heap` cubemap textures (#3380, #3404).
//!
//! Without non-standard `binding_array<texture_cube<f32>, N>` extensions, a lane-indexed
//! `ResourceDescriptorHeap` cubemap previously degraded to constant heap slot 0 (`null`), killing
//! HDR IBL / reflection cubemaps across deferred lighting & forward passes.
//!
//! This pass lowers every float `lane_indexed_resource_heap` cubemap binding (`TexDim::Cube`,
//! non-depth, non-integer) into 100% core WebGPU 1.0 WGSL:
//! - Declares the texture binding as `texture_cube_array<f32>` (`view_dimension: "cube-array"`).
//! - Emits one shared read-only storage LUT per stage:
//!   `@group(0) @binding(B_lut) var<storage, read> pg6_cube_lut: array<u32>;`
//!   mapping dynamic descriptor-heap slot index -> packed cubemap array layer index (or `0xFFFFFFFFu`
//!   when the slot does not hold a resident cubemap).
//! - Intercepts suppressed `s_load_dwordx8` T# fetches to record each T# register group's live
//!   heap slot index (`byte_off >> shift`, or `byte_off / stride`) in a function-local `u32`.
//! - Intercepts `image_sample*` on promoted cubemap keys to look up `pg6_cube_lut[slot_idx]`,
//!   sample `textureSampleLevel` / `textureSampleGrad` / `textureSampleBias` / `textureSample`
//!   on the `texture_cube_array<f32>` with full bounds checks, and return `vec4<f32>(0.0)` for
//!   absent/out-of-bounds slots (matching D3D12 null SRV semantics).

use std::collections::{BTreeMap, BTreeSet};

use naga::{
    AddressSpace, ArraySize, BinaryOperator, Expression, GlobalVariable, Handle, ImageQuery,
    LocalVariable, MathFunction, MemoryDecorations, ResourceBinding, SampleLevel, ScalarKind, Span,
    StorageAccess, TypeInner, VectorSize,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::ir_state::{IrEmitter, insert_type};
use super::isa_helpers::{
    ProgramPlan, ResourceKey, TexDim, checked_vgpr_reg, mimg_addr_layout,
};
use super::origin_lattice::decode_inline_u32_src;
use super::types::{WgslBindingInfo, WgslBindingSource};

/// Stage-level lowering state for lane-indexed cubemap array heap bindings.
#[derive(Debug, Clone)]
pub(super) struct CubeArrayHeapPlan {
    /// Promoted `LaneIndexedResourceHeap` `TexDim::Cube` keys in this stage.
    pub(super) cube_keys: BTreeSet<ResourceKey>,
    /// Shared `@group(0)` read-only storage LUT mapping `heap_slot_index -> cube_array_layer`.
    pub(super) lut_global: Handle<GlobalVariable>,
    /// Per-T#-register-group (`srsrc = sdata / 4`) local holding the live heap slot index.
    pub(super) slot_locals: BTreeMap<u8, Handle<LocalVariable>>,
    /// Byte-offset shift/stride for converting `s_load_dwordx8` byte offset into heap slot index.
    pub(super) shift: u32,
    pub(super) stride: u32,
}

#[inline]
pub(super) fn is_lane_indexed_cube_key(key: ResourceKey) -> bool {
    matches!(
        key,
        ResourceKey::LaneIndexedResourceHeap(_)
            | ResourceKey::LaneIndexedResourceHeapWithCbvOffset { .. }
    )
}

#[inline]
fn key_shift_stride(key: ResourceKey) -> (u32, u32) {
    match key {
        ResourceKey::LaneIndexedResourceHeap(h)
        | ResourceKey::LaneIndexedResourceHeapWithCbvOffset { heap: h, .. } => {
            (u32::from(h.shift), h.stride)
        }
        _ => (5, 32),
    }
}

/// Returns `TexDim::CubeArray` when `key` is a float non-depth `lane_indexed_resource_heap`
/// cubemap binding, otherwise returns `raw_dim` unchanged.
#[inline]
pub(super) fn effective_tex_dim(
    key: ResourceKey,
    raw_dim: TexDim,
    is_depth: bool,
    is_int: bool,
) -> TexDim {
    if raw_dim == TexDim::Cube && !is_depth && !is_int && is_lane_indexed_cube_key(key) {
        TexDim::CubeArray
    } else {
        raw_dim
    }
}

fn plan_has_promoted_cube_keys(plan: &ProgramPlan) -> bool {
    plan.tex_slots.iter().any(|&key| {
        let raw_dim = plan.tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
        let is_depth = plan.tex_is_depth.contains(&key) && raw_dim.supports_depth();
        let is_int = plan.tex_int_types.contains_key(&key);
        effective_tex_dim(key, raw_dim, is_depth, is_int) == TexDim::CubeArray
            && raw_dim == TexDim::Cube
    })
}

/// Ensures every dynamic `soffset` SGPR used by suppressed `s_load_dwordx8` T# fetches has a
/// materialized SGPR local when the stage has a promoted lane-indexed cubemap binding.
pub(super) fn reserve_sgprs(plan: &mut ProgramPlan, active: &[Rdna2Instruction]) {
    if !plan_has_promoted_cube_keys(plan) {
        return;
    }
    for (idx, inst) in active.iter().enumerate() {
        if !plan.vsharp_fetch_insts.contains(&idx) {
            continue;
        }
        if let Rdna2Detail::Smem {
            op: 0x03, soffset, ..
        } = inst.detail
        {
            if soffset <= 105 {
                plan.sgprs.insert(soffset);
            } else if soffset == 124 {
                plan.needs_m0 = true;
            }
        }
    }
}

/// Initializes `emitter.cube_array_heap` (adding the shared `pg6_cube_lut` read-only storage
/// binding and per-T# slot locals) when the stage has promoted lane-indexed cubemap bindings.
pub(super) fn init(emitter: &mut IrEmitter, plan: &ProgramPlan, active: &[Rdna2Instruction]) {
    let mut cube_keys = BTreeSet::new();
    let mut shift = 5u32;
    let mut stride = 32u32;
    for &key in &plan.tex_slots {
        let raw_dim = plan.tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
        let is_depth = plan.tex_is_depth.contains(&key) && raw_dim.supports_depth();
        let is_int = plan.tex_int_types.contains_key(&key);
        if raw_dim == TexDim::Cube
            && effective_tex_dim(key, raw_dim, is_depth, is_int) == TexDim::CubeArray
        {
            if cube_keys.is_empty() {
                let (sh, st) = key_shift_stride(key);
                shift = sh;
                stride = st;
            }
            cube_keys.insert(key);
        }
    }
    if cube_keys.is_empty() {
        return;
    }

    // Pick a collision-free group-0 binding slot for `pg6_cube_lut`.
    let used_g0: BTreeSet<u32> = emitter
        .emitted_bindings
        .iter()
        .filter(|b| b.group == 0)
        .map(|b| b.binding)
        .collect();
    let base_start = if emitter.stage == ShaderStage::Fragment {
        128u32
    } else {
        0u32
    };
    let mut lut_binding = base_start;
    while used_g0.contains(&lut_binding) {
        lut_binding = lut_binding.saturating_add(1);
    }

    let u32_arr_ty = insert_type(
        &mut emitter.module,
        None,
        TypeInner::Array {
            base: emitter.types.u32_ty,
            size: ArraySize::Dynamic,
            stride: 4,
        },
    );
    let lut_global = emitter.module.global_variables.append(
        GlobalVariable {
            name: Some("pg6_cube_lut".to_string()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: lut_binding,
            }),
            ty: u32_arr_ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );
    emitter.emitted_bindings.push(WgslBindingInfo {
        group: 0,
        binding: lut_binding,
        kind: "read-only-storage",
        name: "pg6_cube_lut".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: Some(4),
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::CubeArrayLut),
        unresolved_reason: None,
        sample_type: None,
    });

    // Allocate one `u32` local per T# register group (`srsrc = sdata / 4`) touched by any
    // suppressed `s_load_dwordx8`, plus any `srsrc` sampled by a promoted cube MIMG.
    let mut srsrcs = BTreeSet::new();
    for (idx, inst) in active.iter().enumerate() {
        match inst.detail {
            Rdna2Detail::Smem {
                op: 0x03, sdata, ..
            } if plan.vsharp_fetch_insts.contains(&idx) => {
                srsrcs.insert(sdata / 4);
            }
            Rdna2Detail::Mimg { srsrc, .. }
                if plan
                    .inst_tex_keys
                    .get(&idx)
                    .is_some_and(|k| cube_keys.contains(k)) =>
            {
                srsrcs.insert(srsrc);
            }
            _ => {}
        }
    }
    let mut slot_locals = BTreeMap::new();
    let invalid_slot = emitter.lit_u32(u32::MAX);
    for srsrc in srsrcs {
        let local = emitter.func.local_variables.append(
            LocalVariable {
                name: Some(format!("pg6_cube_slot_{srsrc}")),
                ty: emitter.types.u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        emitter.store_local(local, invalid_slot);
        slot_locals.insert(srsrc, local);
    }

    emitter.cube_array_heap = Some(CubeArrayHeapPlan {
        cube_keys,
        lut_global,
        slot_locals,
        shift,
        stride,
    });
}

impl IrEmitter {
    /// Records the live descriptor-heap slot index from a suppressed `s_load_dwordx8` T# fetch
    /// when this stage uses standard WebGPU 1.0 cubemap array heap lowering.
    pub(super) fn record_cube_array_tsharp_fetch(
        &mut self,
        inst_idx: usize,
        op: u8,
        sdata: u8,
        soffset: u8,
        byte_offset: i32,
    ) {
        if op != 0x03 || !self.vsharp_fetch_insts.contains(&inst_idx) {
            return;
        }
        let Some((slot_local, shift, stride)) = self.cube_array_heap.as_ref().and_then(|p| {
            p.slot_locals
                .get(&(sdata / 4))
                .copied()
                .map(|l| (l, p.shift, p.stride))
        }) else {
            return;
        };

        let dyn_off = if soffset <= 105 {
            Some(self.load_sgpr_u32(soffset))
        } else if soffset == 124 {
            Some(self.load_m0())
        } else {
            None
        };
        let imm_u = byte_offset as u32;
        let byte_off_expr = match dyn_off {
            Some(base) if imm_u == 0 => base,
            Some(base) => {
                let imm = self.lit_u32(imm_u);
                self.emit_bin(BinaryOperator::Add, base, imm)
            }
            None => {
                let base_u = decode_inline_u32_src(u16::from(soffset), None).unwrap_or(0) as u32;
                self.lit_u32(base_u.wrapping_add(imm_u))
            }
        };

        let slot_expr = if stride != 0 && stride != (1u32.checked_shl(shift).unwrap_or(0)) {
            let div = self.lit_u32(stride);
            self.emit_bin(BinaryOperator::Divide, byte_off_expr, div)
        } else if shift > 0 && shift < 32 {
            let sh = self.lit_u32(shift);
            self.emit_bin(BinaryOperator::ShiftRight, byte_off_expr, sh)
        } else {
            byte_off_expr
        };
        self.store_local(slot_local, slot_expr);
    }

    /// Lowers `image_sample*` on a promoted `lane_indexed_resource_heap` cubemap binding via
    /// `texture_cube_array<f32>` + `pg6_cube_lut`. Returns `None` for all other MIMG ops so the
    /// standard MIMG translator handles them untouched.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_translate_cube_array_heap_mimg(
        &mut self,
        inst_idx: usize,
        op: u8,
        dmask: u8,
        dim: u8,
        a16: bool,
        d16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
        vdata: u8,
        srsrc: u8,
        ssamp: u8,
    ) -> Option<bool> {
        let key = self.inst_tex_keys.get(&inst_idx).copied()?;
        let (lut_global, slot_local) = {
            let plan = self.cube_array_heap.as_ref()?;
            if !plan.cube_keys.contains(&key) {
                return None;
            }
            (plan.lut_global, plan.slot_locals.get(&srsrc).copied())
        };
        let layout = mimg_addr_layout(op)?;
        if layout.is_load
            || layout.is_store
            || layout.is_atomic
            || layout.is_get_lod
            || layout.is_gather4
            || layout.compare_off.is_some()
        {
            return None;
        }
        let &(tex_global, tex_dim, tex_is_depth) = self.tex_globals.get(&key)?;
        if tex_dim != TexDim::CubeArray || tex_is_depth {
            return None;
        }
        let skey = self
            .inst_samp_keys
            .get(&inst_idx)
            .copied()
            .unwrap_or(ResourceKey::RawSlot(ssamp));
        let samp_is_banked = self
            .tex_bank_heap
            .as_ref()
            .is_some_and(|tb| tb.is_banked_sampler(skey));
        let samp_global = if samp_is_banked {
            None
        } else {
            Some(self.samp_globals.get(&skey)?.0)
        };
        if dmask == 0 {
            return Some(true);
        }

        let addr_vgpr = |slot_idx: u8| -> Option<u8> {
            let s = usize::from(slot_idx);
            if nsize > 0 && s > 0 && s <= usize::from(nsize) && s <= nsa_vaddrs.len() {
                Some(nsa_vaddrs[s - 1])
            } else {
                checked_vgpr_reg(vaddr, slot_idx)
            }
        };
        let load_addr_f32 = |emitter: &mut Self, base: u8, delta: u8| -> Handle<Expression> {
            match base.checked_add(delta).and_then(&addr_vgpr) {
                Some(r) => emitter.load_vgpr_f32(r),
                None => emitter.lit_f32(0.0),
            }
        };
        let load_addr_u32 = |emitter: &mut Self, base: u8, delta: u8| -> Handle<Expression> {
            match base.checked_add(delta).and_then(&addr_vgpr) {
                Some(r) => emitter.load_vgpr_offset_u32(r, 0),
                None => emitter.lit_u32(0),
            }
        };

        // Decode cube coordinates `(u, v, w [, lod])`.
        let raw_dim = dim & 0x7;
        let inst_has_3d_grad = raw_dim == 2;
        let inst_has_1d_grad = matches!(raw_dim, 0 | 4);
        let uv_base = if layout.grad_off.is_some() {
            if inst_has_3d_grad {
                layout.uv_off.checked_add(2)
            } else if inst_has_1d_grad {
                layout.uv_off.checked_sub(2)
            } else {
                Some(layout.uv_off)
            }
        } else {
            Some(layout.uv_off)
        };
        let (u, v, w, explicit_lod) = if a16 {
            let base = uv_base.unwrap_or(0);
            let p0 = load_addr_u32(self, base, 0);
            let p1 = load_addr_u32(self, base, 1);
            let uv_vec = self.emit_expr(Expression::Math {
                fun: MathFunction::Unpack2x16float,
                arg: p0,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            let wl_vec = self.emit_expr(Expression::Math {
                fun: MathFunction::Unpack2x16float,
                arg: p1,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            let u = self.emit_expr(Expression::AccessIndex {
                base: uv_vec,
                index: 0,
            });
            let v = self.emit_expr(Expression::AccessIndex {
                base: uv_vec,
                index: 1,
            });
            let w = self.emit_expr(Expression::AccessIndex {
                base: wl_vec,
                index: 0,
            });
            let lod = layout.lod_off.is_some().then(|| {
                self.emit_expr(Expression::AccessIndex {
                    base: wl_vec,
                    index: 1,
                })
            });
            (u, v, w, lod)
        } else {
            let base = uv_base.unwrap_or(0);
            let u = load_addr_f32(self, base, 0);
            let v = load_addr_f32(self, base, 1);
            let w = load_addr_f32(self, base, 2);
            let lod = layout.lod_off.is_some().then(|| load_addr_f32(self, base, 3));
            (u, v, w, lod)
        };

        // Reconstruct cube direction vector from RDNA2 `(u, v, face_id)` coordinates.
        let w_floor = self.emit_expr(Expression::Math {
            fun: MathFunction::Floor,
            arg: w,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let lo = self.lit_f32(0.0);
        let hi = self.lit_f32(16_777_215.0);
        let w_clamped = self.emit_expr(Expression::Math {
            fun: MathFunction::Clamp,
            arg: w_floor,
            arg1: Some(lo),
            arg2: Some(hi),
            arg3: None,
        });
        let w_u = self.emit_expr(Expression::As {
            expr: w_clamped,
            kind: ScalarKind::Uint,
            convert: Some(4),
        });
        let mask7 = self.lit_u32(7);
        let face_u = self.emit_bin(BinaryOperator::And, w_u, mask7);
        let bias15 = self.lit_f32(1.5);
        let two = self.lit_f32(2.0);
        let u_centered = self.emit_bin(BinaryOperator::Subtract, u, bias15);
        let v_centered = self.emit_bin(BinaryOperator::Subtract, v, bias15);
        let s = self.emit_bin(BinaryOperator::Multiply, u_centered, two);
        let t = self.emit_bin(BinaryOperator::Multiply, v_centered, two);
        let dir = self.emit_rdna2_cube_face_vec(face_u, s, t, true);

        // Look up dynamic heap slot index -> packed cube array layer via `pg6_cube_lut`.
        let image = self.raw_expr(Expression::GlobalVariable(tex_global));
        let sampler = samp_global.map(|sg| self.raw_expr(Expression::GlobalVariable(sg)));
        let slot_idx = match slot_local {
            Some(local) => self.load_local(local),
            None => self.lit_u32(u32::MAX),
        };
        let lut_ptr = self.raw_expr(Expression::GlobalVariable(lut_global));
        let lut_len = self.emit_expr(Expression::ArrayLength(lut_ptr));
        let one_u = self.lit_u32(1);
        let max_len = self.emit_expr(Expression::Math {
            fun: MathFunction::Max,
            arg: lut_len,
            arg1: Some(one_u),
            arg2: None,
            arg3: None,
        });
        let last_idx = self.emit_bin(BinaryOperator::Subtract, max_len, one_u);
        let clamped_idx = self.emit_expr(Expression::Math {
            fun: MathFunction::Min,
            arg: slot_idx,
            arg1: Some(last_idx),
            arg2: None,
            arg3: None,
        });
        let elem_ptr = self.emit_expr(Expression::Access {
            base: lut_ptr,
            index: clamped_idx,
        });
        let raw_layer = self.emit_expr(Expression::Load { pointer: elem_ptr });
        let num_layers = self.emit_expr(Expression::ImageQuery {
            image,
            query: ImageQuery::NumLayers,
        });
        let slot_in_bounds = self.emit_bin(BinaryOperator::Less, slot_idx, lut_len);
        let layer_in_bounds = self.emit_bin(BinaryOperator::Less, raw_layer, num_layers);
        let ok = self.emit_bin(BinaryOperator::LogicalAnd, slot_in_bounds, layer_in_bounds);
        let zero_u = self.lit_u32(0);
        let safe_layer_u = self.emit_select(ok, raw_layer, zero_u);
        let safe_layer_i = self.emit_expr(Expression::As {
            expr: safe_layer_u,
            kind: ScalarKind::Sint,
            convert: Some(4),
        });

        let allow_implicit_deriv = self.stage == ShaderStage::Fragment;
        let level = if layout.is_zero_lod {
            SampleLevel::Exact(self.lit_f32(0.0))
        } else if layout.lod_off.is_some() {
            let lod = explicit_lod.unwrap_or_else(|| self.lit_f32(0.0));
            SampleLevel::Exact(lod)
        } else if let Some(grad_off) = layout.grad_off {
            let dy_base = if inst_has_3d_grad {
                3u8
            } else if inst_has_1d_grad {
                1u8
            } else {
                2u8
            };
            let dudx = load_addr_f32(self, grad_off, 0);
            let dvdx = if inst_has_1d_grad {
                self.lit_f32(0.0)
            } else {
                load_addr_f32(self, grad_off, 1)
            };
            let dudy = load_addr_f32(self, grad_off, dy_base);
            let dvdy = if inst_has_1d_grad {
                self.lit_f32(0.0)
            } else {
                load_addr_f32(self, grad_off, dy_base.saturating_add(1))
            };
            let dsx = self.emit_bin(BinaryOperator::Multiply, dudx, two);
            let dtx = self.emit_bin(BinaryOperator::Multiply, dvdx, two);
            let dsy = self.emit_bin(BinaryOperator::Multiply, dudy, two);
            let dty = self.emit_bin(BinaryOperator::Multiply, dvdy, two);
            let x = self.emit_rdna2_cube_face_vec(face_u, dsx, dtx, false);
            let y = self.emit_rdna2_cube_face_vec(face_u, dsy, dty, false);
            SampleLevel::Gradient { x, y }
        } else if let Some(bias_off) = layout.bias_off {
            if allow_implicit_deriv {
                let raw_bias = load_addr_f32(self, bias_off, 0);
                let lo_b = self.lit_f32(-16.0);
                let hi_b = self.lit_f32(15.99);
                let clamped_bias = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: raw_bias,
                    arg1: Some(lo_b),
                    arg2: Some(hi_b),
                    arg3: None,
                });
                SampleLevel::Bias(clamped_bias)
            } else {
                self.fallback_stats.sample_lod0_downgrades += 1;
                SampleLevel::Exact(self.lit_f32(0.0))
            }
        } else if allow_implicit_deriv {
            SampleLevel::Auto
        } else {
            self.fallback_stats.sample_lod0_downgrades += 1;
            SampleLevel::Exact(self.lit_f32(0.0))
        };

        let raw_sample = if let Some(sampler) = sampler {
            self.emit_expr(Expression::ImageSample {
                image,
                sampler,
                gather: None,
                coordinate: dir,
                array_index: Some(safe_layer_i),
                offset: None,
                level,
                depth_ref: None,
                clamp_to_edge: false,
            })
        } else {
            self.try_emit_cube_array_with_banked_sampler(
                tex_global,
                skey,
                ssamp,
                dir,
                safe_layer_i,
                level,
            )?
        };
        let zero_f = self.lit_f32(0.0);
        let zero_vec4 = self.emit_expr(Expression::Splat {
            size: VectorSize::Quad,
            value: zero_f,
        });
        let mut sample = self.emit_select(ok, raw_sample, zero_vec4);
        if let Some(&swizzle) = self.tex_swizzles.get(&tex_global) {
            sample = self.apply_vec4_swizzle(sample, ScalarKind::Float, swizzle);
        }

        // Write active `dmask` components into `vdata..` (matching `mem_image_exp.rs` `d16` packing).
        let mut active_ch = Vec::with_capacity(4);
        for ch in 0..4u32 {
            if (dmask & (1 << ch)) != 0 {
                let comp = self.emit_expr(Expression::AccessIndex {
                    base: sample,
                    index: ch,
                });
                active_ch.push(comp);
            }
        }
        if d16 {
            for (slot, pair) in active_ch.chunks(2).enumerate() {
                if let Some(dst_reg) = checked_vgpr_reg(vdata, slot as u8) {
                    let lo_f = pair[0];
                    if let Some(&hi_f) = pair.get(1) {
                        let v2 = self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![lo_f, hi_f],
                        });
                        let packed = self.emit_expr(Expression::Math {
                            fun: MathFunction::Pack2x16float,
                            arg: v2,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        });
                        self.store_vgpr_u32(dst_reg, packed);
                    } else {
                        self.store_vgpr_f16_lo(dst_reg, lo_f);
                    }
                }
            }
        } else {
            for (slot, comp) in active_ch.into_iter().enumerate() {
                if let Some(dst_reg) = checked_vgpr_reg(vdata, slot as u8) {
                    self.store_vgpr_f32(dst_reg, comp);
                }
            }
        }
        Some(true)
    }
}
