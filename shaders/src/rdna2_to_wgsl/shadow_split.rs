//! Dual-use shadow map comparison-binding splitting (R22 P0 #1) and
//! `EXP MRTZ` depth / sample-mask (`SV_Depth` / `SV_Coverage`) export lowering (R22 P1 #7).
//!
//! * **Dual-use shadow compare split:** When a 2D / 2D-array / cube / cube-array SRV (or a
//!   sampler) is used in BOTH hardware depth comparison ops (`image_sample_c*` /
//!   `image_gather4_c*`) and non-comparison ops (`image_sample` / `image_gather4` /
//!   `image_load` — standard PCSS blocker search + PCF), WebGPU forbids binding one WGSL
//!   variable as both `texture_*<f32>` and `texture_depth_*` (or `sampler` and
//!   `sampler_comparison`). Rather than stripping depth/comparison types and falling back to
//!   Forward-Z software `<=` (which inverts Reverse-Z shadows and loses hardware 2x2 PCF),
//!   this module splits the comparison usage onto a dedicated `texture_depth_*` and/or
//!   `sampler_comparison` WGSL binding sharing the exact same `origin_analysis` D3D12
//!   descriptor source.
//! * **`EXP MRTZ` export lowering:** In GFX10.3 `EXP MRTZ`, `en` bit 0 (`0x1`) enables
//!   `SV_Depth` (`vsrc[0]`), bit 1 (`0x2`) enables `SV_StencilRef` (`vsrc[1]`, no WebGPU
//!   core equivalent), and bit 2 (`0x4`) enables `SV_Coverage` (`vsrc[2]` uncompressed, or
//!   low 16 bits of `vsrc[1]` compressed). Only emit/write `@builtin(frag_depth)` when
//!   `(en & 0x1) != 0`, and emit/write `@builtin(sample_mask)` when `(en & 0x4) != 0`.

use std::collections::{BTreeMap, BTreeSet};

use naga::{
    AddressSpace, BinaryOperator, Expression, GlobalVariable, Handle, ImageClass, ImageDimension,
    ImageQuery, MathFunction, MemoryDecorations, Module, ResourceBinding, ScalarKind, Span,
    Statement, SwizzleComponent, Type, TypeInner, VectorSize,
};

use super::ir_state::{IrEmitter, alloc_group0_binding, insert_type};
use super::isa_helpers::{ResourceKey, TexDim};
use super::srv_swizzle::SrvChannel;
use super::types::WgslBindingInfo;
use super::unresolved_reason::UnresolvedReason;

/// Dawn / WebGPU Tier-2 (D3D12 & Metal) per-stage sampled-texture binding ceiling.
/// Dual-use shadow compare splitting must never push a stage past this limit, because
/// exceeding `maxSampledTexturesPerShaderStage` causes unconditional pipeline creation
/// failure (`binding_limit_overflow`) and skips every draw/pass of that shader.
pub(super) const MAX_SAMPLED_TEXTURES_BEFORE_COMPARE_SPLIT: usize = 48;

/// Classification of compare-used textures and samplers into compare-only vs dual-use split.
#[derive(Debug, Default)]
pub(super) struct ShadowComparePlan {
    /// Textures whose primary binding is `texture_depth_*` (compare-only, depth-capable).
    pub(super) tex_is_depth: BTreeSet<ResourceKey>,
    /// Dual-use textures whose primary binding stays `texture_*<f32>` (for non-compare ops)
    /// and which receive an additional `texture_depth_*` binding sharing the exact same
    /// descriptor source for hardware `textureSampleCompare*` / `textureGatherCompare`.
    pub(super) tex_compare_split: BTreeSet<ResourceKey>,
    /// Samplers whose primary binding is `sampler_comparison` (used only in depth-capable
    /// comparison ops).
    pub(super) samp_is_comparison: BTreeSet<ResourceKey>,
    /// Dual-use samplers whose primary binding stays `sampler` (for non-compare ops or
    /// non-depth 3D compare fallback) and which receive an additional `sampler_comparison`
    /// binding sharing the exact same descriptor source for hardware depth comparison ops.
    pub(super) samp_compare_split: BTreeSet<ResourceKey>,
}

/// Partition compare-used textures and samplers into pure depth/comparison bindings vs
/// dual-use split bindings so every depth-capable (`2d`, `2d-array`, `cube`, `cube-array`)
/// comparison op uses hardware `textureSampleCompare*` / `textureGatherCompare` with the
/// sampler's real D3D12 `ComparisonFunc` (preserving Reverse-Z and 2x2 PCF).
///
/// Only non-depth-capable dimensions (specifically `TexDim::D3`, which has no WebGPU
/// `texture_depth_3d`) remain on the regular `texture_3d<f32>` + `sampler` fallback path.
pub(super) fn plan_shadow_compare_split(
    tex_dims: &BTreeMap<ResourceKey, TexDim>,
    tex_has_compare: &BTreeSet<ResourceKey>,
    tex_has_non_compare: &BTreeSet<ResourceKey>,
    samp_has_compare: &BTreeSet<ResourceKey>,
    samp_has_non_compare: &BTreeSet<ResourceKey>,
    compare_tex_samp_pairs: &BTreeSet<(ResourceKey, ResourceKey)>,
) -> ShadowComparePlan {
    let mut plan = ShadowComparePlan::default();

    let tex_can_depth = |k: &ResourceKey| -> bool {
        tex_dims.get(k).copied().unwrap_or(TexDim::D2).supports_depth()
    };

    for &tk in tex_has_compare {
        if !tex_can_depth(&tk) {
            continue;
        }
        if tex_has_non_compare.contains(&tk) {
            plan.tex_compare_split.insert(tk);
        } else {
            plan.tex_is_depth.insert(tk);
        }
    }

    // If dual-use shadow compare splitting would exceed the 48 sampled-texture per-stage
    // ceiling (Dawn D3D12 / Metal / Chrome WebGPU), fold `D2`/`D2Array` dual-use shadow maps
    // back onto a single `texture_depth_*` binding. Hardware comparison ops still run via
    // `textureSampleCompare*` / `textureGatherCompare`, while non-compare ops lower via
    // sampler-free `textureLoad` (`depth_tex_load_sample`) so no extra binding is needed and
    // no `Filtering` sampler compatibility violation can occur.
    let total_sampled = tex_dims.len().saturating_add(plan.tex_compare_split.len());
    if total_sampled > MAX_SAMPLED_TEXTURES_BEFORE_COMPARE_SPLIT {
        let mut excess = total_sampled - MAX_SAMPLED_TEXTURES_BEFORE_COMPARE_SPLIT;
        let foldable: Vec<ResourceKey> = plan
            .tex_compare_split
            .iter()
            .copied()
            .filter(|k| {
                matches!(
                    tex_dims.get(k).copied().unwrap_or(TexDim::D2),
                    TexDim::D2 | TexDim::D2Array
                )
            })
            .collect();
        for tk in foldable {
            if excess == 0 {
                break;
            }
            plan.tex_compare_split.remove(&tk);
            plan.tex_is_depth.insert(tk);
            excess -= 1;
        }
    }

    let mut samp_has_depth_pair: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut samp_has_non_depth_pair: BTreeSet<ResourceKey> = BTreeSet::new();
    for &(tk, sk) in compare_tex_samp_pairs {
        if tex_can_depth(&tk) {
            samp_has_depth_pair.insert(sk);
        } else {
            samp_has_non_depth_pair.insert(sk);
        }
    }

    for &sk in samp_has_compare {
        if !samp_has_depth_pair.contains(&sk) {
            continue;
        }
        let needs_regular =
            samp_has_non_compare.contains(&sk) || samp_has_non_depth_pair.contains(&sk);
        if needs_regular {
            plan.samp_compare_split.insert(sk);
        } else {
            plan.samp_is_comparison.insert(sk);
        }
    }

    plan
}

/// Lazily interned Naga `texture_depth_*` and `sampler_comparison` type handles.
#[derive(Default)]
pub(super) struct DepthTypeCache {
    tex_depth_2d: Option<Handle<Type>>,
    tex_depth_2d_array: Option<Handle<Type>>,
    tex_depth_cube: Option<Handle<Type>>,
    tex_depth_cube_array: Option<Handle<Type>>,
    cmp_sampler: Option<Handle<Type>>,
}

impl DepthTypeCache {
    pub(super) fn depth_image_type(&mut self, module: &mut Module, tex_dim: TexDim) -> Handle<Type> {
        let (slot, dim, arrayed) = match tex_dim {
            TexDim::D2Array => (&mut self.tex_depth_2d_array, ImageDimension::D2, true),
            TexDim::Cube => (&mut self.tex_depth_cube, ImageDimension::Cube, false),
            TexDim::CubeArray => (&mut self.tex_depth_cube_array, ImageDimension::Cube, true),
            TexDim::D2 | TexDim::D3 => (&mut self.tex_depth_2d, ImageDimension::D2, false),
        };
        *slot.get_or_insert_with(|| {
            insert_type(
                module,
                None,
                TypeInner::Image {
                    dim,
                    arrayed,
                    class: ImageClass::Depth { multi: false },
                },
            )
        })
    }

    pub(super) fn cmp_sampler_type(&mut self, module: &mut Module) -> Handle<Type> {
        *self.cmp_sampler.get_or_insert_with(|| {
            insert_type(module, None, TypeInner::Sampler { comparison: true })
        })
    }
}

/// Emit a dedicated `texture_depth_*` binding for a dual-use shadow map, sharing the exact
/// same `origin_analysis` descriptor source as its primary float `texture_*<f32>` binding.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_split_shadow_tex_binding(
    module: &mut Module,
    depth_types: &mut DepthTypeCache,
    used_group0_bindings: &mut BTreeSet<(u32, u32)>,
    emitted_bindings: &mut Vec<WgslBindingInfo>,
    tex_compare_globals: &mut BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim)>,
    unresolved_reasons: &BTreeMap<ResourceKey, UnresolvedReason>,
    binding_base: u32,
    next_extra_binding: &mut u32,
    idx: usize,
    key: ResourceKey,
    tex_dim: TexDim,
) {
    let preferred = binding_base.saturating_add(*next_extra_binding);
    *next_extra_binding = next_extra_binding.saturating_add(1);
    let binding_num = alloc_group0_binding(used_group0_bindings, preferred);
    let name = format!("tex{idx}_cmp");
    let ty = depth_types.depth_image_type(module, tex_dim);
    let g = module.global_variables.append(
        GlobalVariable {
            name: Some(name.clone()),
            space: AddressSpace::Handle,
            binding: Some(ResourceBinding {
                group: 0,
                binding: binding_num,
            }),
            ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );
    tex_compare_globals.insert(key, (g, tex_dim));
    let source = key.to_source();
    emitted_bindings.push(WgslBindingInfo {
        group: 0,
        binding: binding_num,
        kind: tex_dim.wgsl_binding_kind(true),
        name,
        view_dimension: Some(tex_dim.view_dimension_name()),
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source,
        unresolved_reason: if source.is_none() {
            unresolved_reasons.get(&key).map(|r| r.as_str())
        } else {
            None
        },
        sample_type: Some("depth"),
    });
}

/// Emit a dedicated `sampler_comparison` binding for a dual-use sampler, sharing the exact
/// same `origin_analysis` descriptor source as its primary `sampler` binding.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_split_shadow_samp_binding(
    module: &mut Module,
    depth_types: &mut DepthTypeCache,
    used_group0_bindings: &mut BTreeSet<(u32, u32)>,
    emitted_bindings: &mut Vec<WgslBindingInfo>,
    samp_compare_globals: &mut BTreeMap<ResourceKey, Handle<GlobalVariable>>,
    unresolved_reasons: &BTreeMap<ResourceKey, UnresolvedReason>,
    binding_base: u32,
    next_extra_binding: &mut u32,
    idx: usize,
    key: ResourceKey,
) {
    let preferred = binding_base.saturating_add(*next_extra_binding);
    *next_extra_binding = next_extra_binding.saturating_add(1);
    let binding_num = alloc_group0_binding(used_group0_bindings, preferred);
    let name = format!("samp{idx}_cmp");
    let ty = depth_types.cmp_sampler_type(module);
    let g = module.global_variables.append(
        GlobalVariable {
            name: Some(name.clone()),
            space: AddressSpace::Handle,
            binding: Some(ResourceBinding {
                group: 0,
                binding: binding_num,
            }),
            ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );
    samp_compare_globals.insert(key, g);
    let source = key.to_source();
    emitted_bindings.push(WgslBindingInfo {
        group: 0,
        binding: binding_num,
        kind: "sampler_comparison",
        name,
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source,
        unresolved_reason: if source.is_none() {
            unresolved_reasons.get(&key).map(|r| r.as_str())
        } else {
            None
        },
        sample_type: None,
    });
}

impl IrEmitter {
    /// Resolve the texture binding for an MIMG sample/gather instruction, selecting the
    /// split `texture_depth_*` global when `is_compare` is true and one was emitted.
    pub(super) fn resolve_sample_tex(
        &self,
        key: ResourceKey,
        is_compare: bool,
    ) -> Option<(Handle<GlobalVariable>, TexDim, bool)> {
        if is_compare && let Some(&(g, dim)) = self.tex_compare_globals.get(&key) {
            return Some((g, dim, true));
        }
        self.tex_globals.get(&key).copied()
    }

    /// Resolve the sampler binding for an MIMG sample/gather instruction, selecting the
    /// split `sampler_comparison` global ONLY when the texture side is also depth (`use_cmp`).
    pub(super) fn resolve_sample_sampler(
        &self,
        key: ResourceKey,
        use_cmp: bool,
    ) -> Option<(Handle<GlobalVariable>, bool)> {
        if use_cmp && let Some(&g) = self.samp_compare_globals.get(&key) {
            return Some((g, true));
        }
        self.samp_globals.get(&key).copied()
    }

    /// Lower a non-hardware-compare `image_sample*` or `image_gather4` on a `texture_depth_2d` /
    /// `texture_depth_2d_array` binding via sampler-free `textureLoad`.
    ///
    /// WebGPU forbids pairing a `texture_depth_*` binding with a `Filtering` sampler in
    /// `textureSample*` / `textureGather`, so when a dual-use shadow map stays folded into a
    /// single `texture_depth_*` binding (to fit within `maxSampledTexturesPerShaderStage = 48`),
    /// non-compare reads lower to clamped `textureLoad` calls that require no sampler at all.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn depth_tex_load_sample(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        image: Handle<Expression>,
        coord: Handle<Expression>,
        array_index: Option<Handle<Expression>>,
        explicit_lod: Option<Handle<Expression>>,
        gather: Option<SwizzleComponent>,
        cmp_z_ref: Option<Handle<Expression>>,
    ) -> Handle<Expression> {
        let level = match explicit_lod.filter(|_| gather.is_none()) {
            Some(lod) => {
                let num_levels = self.emit_expr(Expression::ImageQuery {
                    image,
                    query: ImageQuery::NumLevels,
                });
                let num_levels_f = self.emit_expr(Expression::As {
                    expr: num_levels,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let one = self.lit_f32(1.0);
                let max_level = self.emit_bin(BinaryOperator::Subtract, num_levels_f, one);
                let half = self.lit_f32(0.5);
                let biased = self.emit_bin(BinaryOperator::Add, lod, half);
                let rounded = self.emit_math(MathFunction::Floor, biased, None, None);
                let upper = self.emit_math(MathFunction::Min, rounded, Some(max_level), None);
                let zero = self.lit_f32(0.0);
                let clamped = self.emit_math(MathFunction::Max, upper, Some(zero), None);
                self.emit_expr(Expression::As {
                    expr: clamped,
                    kind: ScalarKind::Sint,
                    convert: Some(4),
                })
            }
            None => self.lit_i32(0),
        };
        let array_index = array_index.map(|arr| {
            let layers = self.emit_expr(Expression::ImageQuery {
                image,
                query: ImageQuery::NumLayers,
            });
            let layers_i = self.emit_expr(Expression::As {
                expr: layers,
                kind: ScalarKind::Sint,
                convert: Some(4),
            });
            let one = self.lit_i32(1);
            let last = self.emit_bin(BinaryOperator::Subtract, layers_i, one);
            let upper = self.emit_math(MathFunction::Min, arr, Some(last), None);
            let zero = self.lit_i32(0);
            self.emit_math(MathFunction::Max, upper, Some(zero), None)
        });
        let dims_u = self.emit_expr(Expression::ImageQuery {
            image,
            query: ImageQuery::Size { level: Some(level) },
        });
        let dims_f = self.emit_expr(Expression::As {
            expr: dims_u,
            kind: ScalarKind::Float,
            convert: Some(4),
        });
        let one = self.lit_f32(1.0);
        let one_vec = self.emit_expr(Expression::Splat {
            size: VectorSize::Bi,
            value: one,
        });
        let max_texel = self.emit_bin(BinaryOperator::Subtract, dims_f, one_vec);
        let scaled = self.emit_bin(BinaryOperator::Multiply, coord, dims_f);

        let load_depth = |s: &mut Self, texel: Handle<Expression>| -> Handle<Expression> {
            s.emit_expr(Expression::ImageLoad {
                image,
                coordinate: texel,
                array_index,
                sample: None,
                level: Some(level),
            })
        };

        if let Some(comp) = gather {
            let comp_idx = match comp {
                SwizzleComponent::X => 0usize,
                SwizzleComponent::Y => 1,
                SwizzleComponent::Z => 2,
                SwizzleComponent::W => 3,
            };
            let target = self
                .tex_swizzles
                .get(&tex_global)
                .map(|m| m.0[comp_idx])
                .unwrap_or(match comp {
                    SwizzleComponent::X => SrvChannel::R,
                    SwizzleComponent::Y => SrvChannel::G,
                    SwizzleComponent::Z => SrvChannel::B,
                    SwizzleComponent::W => SrvChannel::A,
                });
            let gathered = match target {
                SrvChannel::Zero | SrvChannel::G | SrvChannel::B => {
                    let z = self.lit_f32(0.0);
                    self.emit_expr(Expression::Splat {
                        size: VectorSize::Quad,
                        value: z,
                    })
                }
                SrvChannel::One | SrvChannel::A => {
                    let o = self.lit_f32(1.0);
                    self.emit_expr(Expression::Splat {
                        size: VectorSize::Quad,
                        value: o,
                    })
                }
                SrvChannel::R => {
                    let half = self.lit_f32(0.5);
                    let half_vec = self.emit_expr(Expression::Splat {
                        size: VectorSize::Bi,
                        value: half,
                    });
                    let base = self.emit_bin(BinaryOperator::Subtract, scaled, half_vec);
                    let base = self.emit_math(MathFunction::Floor, base, None, None);
                    let mut taps = Vec::with_capacity(4);
                    for (dx, dy) in [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
                        let (dx, dy) = (self.lit_f32(dx), self.lit_f32(dy));
                        let off = self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![dx, dy],
                        });
                        let tap = self.emit_bin(BinaryOperator::Add, base, off);
                        let texel = self.clamp_texel_coord(tap, max_texel, VectorSize::Bi);
                        taps.push(load_depth(self, texel));
                    }
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec4_f32_ty,
                        components: taps,
                    })
                }
            };
            if let Some(z_ref) = cmp_z_ref {
                let z_vec = self.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: z_ref,
                });
                let passed = self.emit_bin(BinaryOperator::LessEqual, z_vec, gathered);
                let one_f = self.lit_f32(1.0);
                let zero_f = self.lit_f32(0.0);
                let one_v = self.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: one_f,
                });
                let zero_v = self.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: zero_f,
                });
                return self.emit_select(passed, one_v, zero_v);
            }
            return gathered;
        }

        let texel = self.clamp_texel_coord(scaled, max_texel, VectorSize::Bi);
        let raw_depth = load_depth(self, texel);
        if let Some(z_ref) = cmp_z_ref {
            let passed = self.emit_bin(BinaryOperator::LessEqual, z_ref, raw_depth);
            let one_f = self.lit_f32(1.0);
            let zero_f = self.lit_f32(0.0);
            let cmp_f = self.emit_select(passed, one_f, zero_f);
            self.emit_expr(Expression::Splat {
                size: VectorSize::Quad,
                value: cmp_f,
            })
        } else {
            self.finalize_tex_sample(tex_global, raw_depth, true)
        }
    }

    /// Lower GFX10.3 `EXP MRTZ` for a Fragment shader (R22 P1 #7):
    /// * `(en & 0x1) != 0`: write `@builtin(frag_depth)` from `vsrc[0]` (or `unpack2x16float(vsrc[0]).x` when `compr`).
    /// * `(en & 0x4) != 0`: write `@builtin(sample_mask)` from `bitcast<u32>(vsrc[2])` (or `bitcast<u32>(vsrc[1]) & 0xFFFFu` when `compr`).
    /// * Never writes `0.0` to `@builtin(frag_depth)` when `(en & 0x1) == 0` (which would kill pixels under Reverse-Z!).
    pub(super) fn emit_mrtz_export(
        &mut self,
        en: u8,
        compr: bool,
        done: bool,
        vm: bool,
        vsrc: [u8; 4],
    ) -> bool {
        let Some(out_local) = self.ps_out_local else {
            return false;
        };
        if (en & 0x1) != 0
            && let Some(depth_member_idx) = self.ps_depth_member_index
        {
            let depth_val = if compr {
                let vf = self.load_vgpr_f32(vsrc[0]);
                let vu = self.bitcast_f32_to_u32(vf);
                let pair = self.emit_expr(Expression::Math {
                    fun: MathFunction::Unpack2x16float,
                    arg: vu,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.emit_expr(Expression::AccessIndex {
                    base: pair,
                    index: 0,
                })
            } else {
                self.load_vgpr_f32(vsrc[0])
            };
            let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
            let field_ptr = self.emit_expr(Expression::AccessIndex {
                base: base_ptr,
                index: depth_member_idx,
            });
            self.func.body.push(
                Statement::Store {
                    pointer: field_ptr,
                    value: depth_val,
                },
                Span::UNDEFINED,
            );
        }
        if (en & 0x4) != 0
            && let Some(mask_member_idx) = self.ps_sample_mask_member_index
        {
            let mask_val = if compr {
                let vf = self.load_vgpr_f32(vsrc[1]);
                let vu = self.bitcast_f32_to_u32(vf);
                let lo16 = self.lit_u32(0xFFFF);
                self.emit_bin(BinaryOperator::And, vu, lo16)
            } else {
                let vf = self.load_vgpr_f32(vsrc[2]);
                self.bitcast_f32_to_u32(vf)
            };
            let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
            let field_ptr = self.emit_expr(Expression::AccessIndex {
                base: base_ptr,
                index: mask_member_idx,
            });
            self.func.body.push(
                Statement::Store {
                    pointer: field_ptr,
                    value: mask_val,
                },
                Span::UNDEFINED,
            );
        }
        if vm || (done && self.ps_pending_vm_discard) {
            if done {
                self.emit_fragment_exec_discard();
                self.ps_pending_vm_discard = false;
            } else {
                self.ps_pending_vm_discard = true;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2_to_wgsl::{Rdna2TranslateOptions, translate_rdna2_to_wgsl};

    #[test]
    fn shadow_split_folds_dual_use_depth_when_exceeding_48_sampled_textures() {
        let mut tex_dims = BTreeMap::new();
        for i in 0..48u16 {
            let dim = if i == 46 { TexDim::D2Array } else { TexDim::D2 };
            tex_dims.insert(
                ResourceKey::Table {
                    user_sgpr: 0,
                    table_byte_offset: u32::from(i) * 32,
                },
                dim,
            );
        }
        let dual_key = ResourceKey::Table {
            user_sgpr: 0,
            table_byte_offset: 46 * 32,
        };
        let mut tex_has_compare = BTreeSet::new();
        tex_has_compare.insert(dual_key);
        let mut tex_has_non_compare = BTreeSet::new();
        tex_has_non_compare.insert(dual_key);
        let samp_cmp = ResourceKey::RawSlot(12);
        let samp_reg = ResourceKey::RawSlot(0);
        let mut samp_has_compare = BTreeSet::new();
        samp_has_compare.insert(samp_cmp);
        let mut samp_has_non_compare = BTreeSet::new();
        samp_has_non_compare.insert(samp_reg);
        let mut pairs = BTreeSet::new();
        pairs.insert((dual_key, samp_cmp));

        let plan = plan_shadow_compare_split(
            &tex_dims,
            &tex_has_compare,
            &tex_has_non_compare,
            &samp_has_compare,
            &samp_has_non_compare,
            &pairs,
        );

        assert!(
            plan.tex_compare_split.is_empty(),
            "48 textures + 1 split would exceed 48; dual-use D2Array must fold back"
        );
        assert!(plan.tex_is_depth.contains(&dual_key));
        assert!(plan.samp_is_comparison.contains(&samp_cmp));
        assert_eq!(tex_dims.len() + plan.tex_compare_split.len(), 48);

        // With 47 textures, splitting stays within 48 and still emits the split binding.
        tex_dims.remove(&ResourceKey::Table {
            user_sgpr: 0,
            table_byte_offset: 47 * 32,
        });
        let plan_under = plan_shadow_compare_split(
            &tex_dims,
            &tex_has_compare,
            &tex_has_non_compare,
            &samp_has_compare,
            &samp_has_non_compare,
            &pairs,
        );
        assert!(plan_under.tex_compare_split.contains(&dual_key));
        assert!(!plan_under.tex_is_depth.contains(&dual_key));
        assert_eq!(tex_dims.len() + plan_under.tex_compare_split.len(), 48);
    }

    #[test]
    fn folded_48_texture_dual_use_shadow_translates_with_naga_and_texture_load() {
        // Build a fragment shader referencing 48 distinct SRV textures via `s_load_dwordx8`
        // from user_sgpr0 table offsets 0..47*32, where texture #46 (D2Array) is used in BOTH
        // `image_sample_c_lz` (hardware PCF) and non-compare `image_sample_lz` + `image_gather4`.
        let enc_smem_load_x8 = |sdata: u32, sbase_reg: u32, offset: u32| -> [u32; 2] {
            // s_load_dwordx8 (op=0x03) from 64-bit descriptor table ptr in s[sbase_reg..sbase_reg+1]
            let w0 = (0b111101u32 << 26) | (0x03u32 << 18) | ((sdata & 0x7F) << 6) | ((sbase_reg >> 1) & 0x3F);
            // soffset = 0x7D (NULL / immediate-only offset) in bits 25..31
            let w1 = (0x7Du32 << 25) | (offset & 0x1FFFFF);
            [w0, w1]
        };
        let enc_mimg = |op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc_idx: u8, ssamp_idx: u8| -> [u32; 2] {
            let w0 = (0b111100u32 << 26)
                | (u32::from(op) << 18)
                | (u32::from(dmask & 0xF) << 8)
                | (u32::from(dim & 0x7) << 3);
            let w1 = u32::from(vaddr)
                | (u32::from(vdata) << 8)
                | (u32::from(srsrc_idx & 0x1F) << 16)
                | (u32::from(ssamp_idx & 0x1F) << 21);
            [w0, w1]
        };
        let enc_vop1 = |op: u8, vdst: u8, src0: u16| -> u32 {
            (0b0111111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
        };
        let enc_vop2 = |op: u8, vdst: u8, src0: u16, vsrc1: u8| -> u32 {
            (u32::from(op & 0x3F) << 25)
                | (u32::from(vdst) << 17)
                | (u32::from(vsrc1) << 9)
                | u32::from(src0 & 0x1FF)
        };
        let enc_exp = |target: u8, en: u8, vsrc: [u8; 4]| -> [u32; 2] {
            let w0 = (0b111110u32 << 26) | (1u32 << 12) | (1u32 << 11) | (u32::from(target) << 4) | u32::from(en);
            let w1 = u32::from(vsrc[0])
                | (u32::from(vsrc[1]) << 8)
                | (u32::from(vsrc[2]) << 16)
                | (u32::from(vsrc[3]) << 24);
            [w0, w1]
        };

        let mut words = Vec::new();
        // v0 = 0.5 (z_ref / u), v1 = 0.25 (v), v2 = 0.0 (slice), v10 = accumulator
        words.push(enc_vop1(0x01, 0, 240)); // v0 = 0.5
        words.push(enc_vop1(0x01, 1, 240)); // v1 = 0.5
        words.push(enc_vop1(0x01, 2, 128)); // v2 = 0
        words.push(enc_vop1(0x01, 10, 128)); // v10 = 0

        // Set up 64-bit descriptor table pointer in s[24:25] from graphics user SGPR s8 (hi32 = 0)
        // s_mov_b32 s24, s8; s_mov_b32 s25, 0
        words.push((0b101111101u32 << 23) | (24u32 << 16) | (0x03u32 << 8) | 8u32);
        words.push((0b101111101u32 << 23) | (25u32 << 16) | (0x03u32 << 8) | 0x80u32);

        // Sample 47 regular 2D textures (table offsets 0..45 and 47) using srsrc=s[32:39] (slot 8), ssamp=s[16:19] (slot 4)
        for i in 0..48u32 {
            if i == 46 {
                continue;
            }
            words.extend_from_slice(&enc_smem_load_x8(32, 24, i * 32));
            // image_sample_lz (0x27), dim=1 (2D), vaddr=v0..v1, vdata=v4, srsrc=32/4=8, ssamp=16/4=4
            words.extend_from_slice(&enc_mimg(0x27, 0x1, 1, 0, 4, 8, 4));
            words.push(enc_vop2(0x03, 10, 256 + 4, 10)); // v10 += v4
        }

        // Texture #46: D2Array (GFX10.3 dim=5), used in compare (ssamp=20/4=5) AND non-compare sample + gather4 (ssamp=16/4=4)
        words.extend_from_slice(&enc_smem_load_x8(32, 24, 46 * 32));
        // image_sample_c_lz (0x2F), dim=5 (2DArray), vaddr=v0..v3 (z_ref, u, v, slice), vdata=v5, srsrc=8, ssamp=5
        words.extend_from_slice(&enc_mimg(0x2F, 0x1, 5, 0, 5, 8, 5));
        // image_sample_lz (0x27), dim=5 (2DArray), vaddr=v0..v2 (u, v, slice), vdata=v6, srsrc=8, ssamp=4
        words.extend_from_slice(&enc_mimg(0x27, 0x1, 5, 0, 6, 8, 4));
        // image_gather4 (0x40), dim=5 (2DArray), vaddr=v0..v2, vdata=v12..v15 (does not clobber v10!), srsrc=8, ssamp=4
        words.extend_from_slice(&enc_mimg(0x40, 0x1, 5, 0, 12, 8, 4));

        words.push(enc_vop2(0x03, 10, 256 + 5, 10));
        words.push(enc_vop2(0x03, 10, 256 + 6, 10));
        words.push(enc_vop2(0x03, 10, 256 + 12, 10));
        words.extend_from_slice(&enc_exp(0, 0xF, [10, 10, 10, 10]));
        words.push((0b101111111u32 << 23) | (0x01u32 << 16)); // s_endpgm

        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
            .expect("48-texture folded dual-use shadow shader must translate cleanly");
        assert!(out.naga_validated, "WGSL must pass Naga validation:\n{}", out.wgsl);

        let sampled_tex_count = out
            .bindings
            .iter()
            .filter(|b| b.kind.starts_with("texture_") && !b.kind.starts_with("texture_storage_"))
            .count();
        assert_eq!(
            sampled_tex_count, 48,
            "folded shader must emit exactly 48 sampled texture bindings (not 49)\nWGSL:\n{}",
            out.wgsl
        );
        assert!(
            out.bindings.iter().all(|b| !b.name.ends_with("_cmp")),
            "no split _cmp texture binding may be emitted at the 48-texture ceiling"
        );
        assert!(
            out.wgsl.contains("texture_depth_2d_array"),
            "dual-use shadow map must stay texture_depth_2d_array"
        );
        assert!(
            out.wgsl.contains("textureSampleCompareLevel("),
            "compare op must keep hardware textureSampleCompareLevel"
        );
        assert!(
            out.wgsl.contains("textureLoad("),
            "non-compare sample/gather on folded depth texture must lower to sampler-free textureLoad"
        );
    }
}
