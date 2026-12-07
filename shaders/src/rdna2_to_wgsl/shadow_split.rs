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
    MathFunction, MemoryDecorations, Module, ResourceBinding, Span, Statement, Type, TypeInner,
};

use super::ir_state::{IrEmitter, alloc_group0_binding, insert_type};
use super::isa_helpers::{ResourceKey, TexDim};
use super::types::WgslBindingInfo;
use super::unresolved_reason::UnresolvedReason;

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
