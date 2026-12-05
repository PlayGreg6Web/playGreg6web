//! Over-limit unresolved read-only binding compaction (`#2419`, `#663`).
//!
//! At runtime (`runtime/gpu/stage_reflection.cpp` and `web/workers/wgpu_worker.js`), every
//! `source: None` (unresolved) read-only binding of a given WebGPU resource class binds the
//! **exact same** worker-owned default/zero dummy resource (`reg = space = kNoIndex`).
//!
//! When a shader stage exceeds its per-stage [`StageBindingLimits`] (or needs storage/uniform/
//! sampled-texture headroom for spillover/demotion), this pass losslessly:
//! 1. **Phase A (same-class collapse):** Redirects duplicate unresolved read-only globals of the
//!    same resource class and compatible Naga type onto the lowest-slot surviving unresolved
//!    primary global, preserving runtime telemetry (`source: None` and `unresolved_reason`) and
//!    exact `arrayLength` / zero-load semantics.
//! 2. **Phase B (cross-class unresolved CBV <-> RO-storage fold):** Folds unresolved
//!    `var<uniform> Rdna2Cbv` and `var<storage, read> Rdna2Cbv` bindings into an existing
//!    unresolved `var<storage, read> array<u32>` (or across uniform/storage `Rdna2Cbv` when no
//!    unresolved `array<u32>` exists), freeing slots at zero cost in the other class.
//!
//! Never touches writable storage buffers (`StorageAccess::STORE` / `ATOMIC`), written storage
//! textures, runtime-owned group-3 bindings, or shaders already within `limits`.

use naga::{
    AddressSpace, GlobalVariable, Handle, ImageClass, ImageDimension, Module, Scalar, Span,
    StorageAccess, StorageFormat, Type, TypeInner, VectorSize,
};

use super::{
    GlobalAction, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts, StageBindingLimitAudit,
    StageBindingLimits, StorageElemKey, UniformElemKey, classify_cbv_chains_in_function,
    collect_call_arg_globals, collect_written_image_globals, is_rdna2_cbv_vec4_u32_struct,
    is_runtime_u32_storage_array, is_runtime_u32_struct, module_has_local_pointer_in_space,
    rebuild_globals_with_remap, rewrite_folded_cbvs_in_function, sync_bindings_with_module,
};
use crate::rdna2_to_wgsl::WgslBindingInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum UnresolvedCollapseKey {
    Uniform(UniformElemKey),
    ReadOnlyStorage(StorageElemKey),
    SampledImage {
        dim: ImageDimension,
        arrayed: bool,
        class: ImageClass,
    },
    ReadOnlyStorageImage {
        dim: ImageDimension,
        arrayed: bool,
        format: StorageFormat,
        access: StorageAccess,
    },
    Sampler {
        comparison: bool,
    },
}

struct UnresolvedEntry {
    key: UnresolvedCollapseKey,
    slot: (u32, u32),
    handle: Handle<GlobalVariable>,
    b_idx: usize,
    ty: Handle<Type>,
    cbv_vec4_count: u32,
}

#[derive(Clone, Copy)]
struct OverLimitPressure {
    need_ub: bool,
    need_sb: bool,
    need_st: bool,
    need_tex: bool,
    need_smp: bool,
}

impl OverLimitPressure {
    fn from_counts(counts: StageBindingCounts, limits: StageBindingLimits) -> Option<Self> {
        if StageBindingLimitAudit::from_counts(counts, limits).within_limits() {
            return None;
        }
        let excess_ub = counts.uniform_buffers.saturating_sub(limits.max_uniform_buffers);
        let need_st_spill_sb = counts.storage_textures > limits.max_storage_textures
            && counts.storage_buffers >= limits.max_storage_buffers;
        let need_sb = counts.storage_buffers > limits.max_storage_buffers
            || need_st_spill_sb
            || (excess_ub > 0
                && counts.storage_buffers.saturating_add(excess_ub) > limits.max_storage_buffers);
        let need_ub = counts.uniform_buffers > limits.max_uniform_buffers
            || counts.storage_buffers > limits.max_storage_buffers
            || need_st_spill_sb;
        let need_st = counts.storage_textures > limits.max_storage_textures;
        let need_tex = counts.sampled_textures > limits.max_sampled_textures
            || counts.storage_textures > limits.max_storage_textures;
        let need_smp = counts.samplers > limits.max_samplers;
        Some(Self {
            need_ub,
            need_sb,
            need_st,
            need_tex,
            need_smp,
        })
    }
}

/// Phase A: collapse duplicate `source: None` read-only bindings within each over-limit (or
/// spillover-constrained) resource class onto the lowest-slot surviving unresolved primary.
fn collapse_same_class_unresolved(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    pressure: OverLimitPressure,
) -> usize {
    let call_args = collect_call_arg_globals(module);
    let written_imgs = if pressure.need_st {
        Some(collect_written_image_globals(module))
    } else {
        None
    };

    let mut entries: Vec<UnresolvedEntry> = Vec::new();
    {
        let slot_index = SlotIndex::new(bindings);
        for (handle, var) in module.global_variables.iter() {
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            if bindings[b_idx].source.is_some() {
                continue;
            }
            let is_call_arg = call_args[handle.index()];
            let (key, cbv_vec4_count) = match var.space {
                AddressSpace::Uniform if pressure.need_ub && bindings[b_idx].kind == "uniform" => {
                    let (elem_key, cnt) = if !is_call_arg
                        && let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty)
                    {
                        (UniformElemKey::CbvVec4U32Struct, cnt)
                    } else {
                        (UniformElemKey::TypeHandle(var.ty), 0)
                    };
                    (Some(UnresolvedCollapseKey::Uniform(elem_key)), cnt)
                }
                AddressSpace::Storage { access }
                    if pressure.need_sb
                        && access == StorageAccess::LOAD
                        && bindings[b_idx].kind == "read-only-storage" =>
                {
                    let (elem_key, cnt) = if !is_call_arg {
                        if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                            (StorageElemKey::CbvVec4U32Struct, cnt)
                        } else if is_runtime_u32_struct(module, var.ty) {
                            (StorageElemKey::RuntimeU32Struct, 0)
                        } else {
                            (StorageElemKey::TypeHandle(var.ty), 0)
                        }
                    } else {
                        (StorageElemKey::TypeHandle(var.ty), 0)
                    };
                    (Some(UnresolvedCollapseKey::ReadOnlyStorage(elem_key)), cnt)
                }
                AddressSpace::Handle => {
                    let key = match module.types[var.ty].inner {
                        TypeInner::Image {
                            dim,
                            arrayed,
                            class: ImageClass::Storage { format, access },
                        } if pressure.need_st
                            && !is_call_arg
                            && !access.contains(StorageAccess::ATOMIC)
                            && !written_imgs
                                .as_ref()
                                .is_some_and(|w| w[handle.index()]) =>
                        {
                            Some(UnresolvedCollapseKey::ReadOnlyStorageImage {
                                dim,
                                arrayed,
                                format,
                                access,
                            })
                        }
                        TypeInner::Image {
                            dim,
                            arrayed,
                            class,
                        } if pressure.need_tex
                            && !matches!(class, ImageClass::Storage { .. }) =>
                        {
                            Some(UnresolvedCollapseKey::SampledImage {
                                dim,
                                arrayed,
                                class,
                            })
                        }
                        TypeInner::Sampler { comparison } if pressure.need_smp => {
                            Some(UnresolvedCollapseKey::Sampler { comparison })
                        }
                        _ => None,
                    };
                    (key, 0)
                }
                _ => (None, 0),
            };
            let Some(key) = key else {
                continue;
            };
            entries.push(UnresolvedEntry {
                key,
                slot: (rb.group, rb.binding),
                handle,
                b_idx,
                ty: var.ty,
                cbv_vec4_count,
            });
        }
    }

    if entries.len() < 2 {
        return 0;
    }

    // Group identical keys with ascending `(group, binding)` so the lowest-slot entry survives.
    entries.sort_unstable_by(|a, b| a.key.cmp(&b.key).then_with(|| a.slot.cmp(&b.slot)));

    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut folded = 0usize;
    let mut primary_idx = 0usize;

    for i in 1..entries.len() {
        let (left, right) = entries.split_at_mut(i);
        let primary = &mut left[primary_idx];
        let dup = &right[0];
        if dup.key != primary.key {
            primary_idx = i;
            continue;
        }

        if actions.is_empty() {
            actions.resize(module.global_variables.len(), GlobalAction::Keep);
        }
        actions[dup.handle.index()] = GlobalAction::Redirect(primary.handle);
        folded += 1;

        if bindings[primary.b_idx].unresolved_reason.is_none() {
            bindings[primary.b_idx].unresolved_reason = bindings[dup.b_idx].unresolved_reason;
        }

        match primary.key {
            UnresolvedCollapseKey::ReadOnlyStorage(StorageElemKey::CbvVec4U32Struct) => {
                if dup.cbv_vec4_count > primary.cbv_vec4_count {
                    primary.cbv_vec4_count = dup.cbv_vec4_count;
                    primary.ty = dup.ty;
                    module.global_variables[primary.handle].ty = dup.ty;
                }
            }
            UnresolvedCollapseKey::Uniform(elem_key) => {
                if elem_key == UniformElemKey::CbvVec4U32Struct
                    && dup.cbv_vec4_count > primary.cbv_vec4_count
                {
                    primary.cbv_vec4_count = dup.cbv_vec4_count;
                    primary.ty = dup.ty;
                    module.global_variables[primary.handle].ty = dup.ty;
                }
                if let Some(d_min) = bindings[dup.b_idx].min_binding_size_bytes {
                    let p_min = bindings[primary.b_idx].min_binding_size_bytes.unwrap_or(0);
                    bindings[primary.b_idx].min_binding_size_bytes = Some(p_min.max(d_min));
                }
                if let Some(d_hi) = bindings[dup.b_idx].highest_vec4_offset {
                    let p_hi = bindings[primary.b_idx].highest_vec4_offset.unwrap_or(0);
                    bindings[primary.b_idx].highest_vec4_offset = Some(p_hi.max(d_hi));
                }
            }
            _ => {}
        }
    }

    if folded > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    folded
}

/// Phase B1: fold unresolved `Rdna2Cbv` (`var<storage, read>` and/or `var<uniform>`) into an
/// existing unresolved `var<storage, read> array<u32>` (both bind the identical all-zero dummy
/// buffer at runtime).
fn fold_unresolved_cbv_into_unresolved_u32_sbuf(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    pressure: OverLimitPressure,
) -> (usize, usize) {
    if (!pressure.need_ub && !pressure.need_sb)
        || module.global_variables.len() < 2
        || bindings.len() < 2
    {
        return (0, 0);
    }

    let slot_index = SlotIndex::new(bindings);
    let mut target_sbuf: Option<((u32, u32), Handle<GlobalVariable>)> = None;
    for (h, var) in module.global_variables.iter() {
        let AddressSpace::Storage { access } = var.space else {
            continue;
        };
        if access != StorageAccess::LOAD {
            continue;
        }
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP || !is_runtime_u32_storage_array(module, var.ty) {
            continue;
        }
        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
            continue;
        };
        if bindings[b_idx].source.is_some() || bindings[b_idx].kind != "read-only-storage" {
            continue;
        }
        let slot = (rb.group, rb.binding);
        if target_sbuf.is_none_or(|(cur_slot, _)| slot < cur_slot) {
            target_sbuf = Some((slot, h));
        }
    }
    let Some((_, target_sbuf_h)) = target_sbuf else {
        return (0, 0);
    };

    let num_globals = module.global_variables.len();
    let mut candidate_targets: Vec<Option<(Handle<GlobalVariable>, bool)>> = vec![None; num_globals];
    let mut any_candidate = false;

    for (h, var) in module.global_variables.iter() {
        if h == target_sbuf_h {
            continue;
        }
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP || is_rdna2_cbv_vec4_u32_struct(module, var.ty).is_none()
        {
            continue;
        }
        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
            continue;
        };
        if bindings[b_idx].source.is_some() {
            continue;
        }
        let is_uniform = match var.space {
            AddressSpace::Uniform if pressure.need_ub && bindings[b_idx].kind == "uniform" => true,
            AddressSpace::Storage { access }
                if pressure.need_sb
                    && access == StorageAccess::LOAD
                    && bindings[b_idx].kind == "read-only-storage" =>
            {
                false
            }
            _ => continue,
        };
        candidate_targets[h.index()] = Some((target_sbuf_h, is_uniform));
        any_candidate = true;
    }
    if !any_candidate {
        return (0, 0);
    }

    let candidate_bits: Vec<bool> = candidate_targets.iter().map(Option::is_some).collect();
    let mut disqualified = vec![false; num_globals];
    for ep in &module.entry_points {
        let _ = classify_cbv_chains_in_function(&ep.function, &candidate_bits, &mut disqualified);
    }
    for (_, func) in module.functions.iter() {
        let _ = classify_cbv_chains_in_function(func, &candidate_bits, &mut disqualified);
    }

    let mut cb_to_sbuf: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut storage_folded = 0usize;
    let mut uniform_merged = 0usize;

    for (idx, target) in candidate_targets.into_iter().enumerate() {
        let Some((sbuf_h, is_uniform)) = target else {
            continue;
        };
        if disqualified[idx] {
            continue;
        }
        if actions.is_empty() {
            actions.resize(num_globals, GlobalAction::Keep);
        }
        cb_to_sbuf[idx] = Some((sbuf_h, 0));
        actions[idx] = GlobalAction::Prune;
        if is_uniform {
            uniform_merged += 1;
        } else {
            storage_folded += 1;
        }
    }
    if storage_folded == 0 && uniform_merged == 0 {
        return (0, 0);
    }

    let vec4_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );
    for ep in &mut module.entry_points {
        rewrite_folded_cbvs_in_function(&mut ep.function, &cb_to_sbuf, vec4_u32_ty);
    }
    for (_, func) in module.functions.iter_mut() {
        rewrite_folded_cbvs_in_function(func, &cb_to_sbuf, vec4_u32_ty);
    }

    rebuild_globals_with_remap(module, &actions);
    sync_bindings_with_module(module, bindings);

    (storage_folded, uniform_merged)
}

/// Phase B2: when no unresolved `array<u32>` exists (or both unresolved `Rdna2Cbv` classes survive),
/// cross-fold unresolved `var<uniform> Rdna2Cbv` <-> `var<storage, read> Rdna2Cbv` to relieve
/// whichever class is over limit without adding a slot in the other class.
fn fold_unresolved_cbv_across_address_spaces(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    counts: StageBindingCounts,
    limits: StageBindingLimits,
) -> (usize, usize) {
    let over_ub = counts.uniform_buffers > limits.max_uniform_buffers;
    let need_st_spill_sb = counts.storage_textures > limits.max_storage_textures
        && counts.storage_buffers >= limits.max_storage_buffers;
    let over_sb = counts.storage_buffers > limits.max_storage_buffers || need_st_spill_sb;
    if (!over_ub && !over_sb) || module.global_variables.len() < 2 || bindings.len() < 2 {
        return (0, 0);
    }
    if module_has_local_pointer_in_space(module, |s| {
        s == AddressSpace::Uniform || matches!(s, AddressSpace::Storage { .. })
    }) {
        return (0, 0);
    }

    let call_args = collect_call_arg_globals(module);
    let mut unres_ub: Option<((u32, u32), Handle<GlobalVariable>, usize, u32, Handle<Type>)> = None;
    let mut unres_sb: Option<((u32, u32), Handle<GlobalVariable>, usize, u32, Handle<Type>)> = None;
    {
        let slot_index = SlotIndex::new(bindings);
        for (h, var) in module.global_variables.iter() {
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP || call_args[h.index()] {
                continue;
            }
            let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) else {
                continue;
            };
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            if bindings[b_idx].source.is_some() {
                continue;
            }
            let slot = (rb.group, rb.binding);
            match var.space {
                AddressSpace::Uniform if bindings[b_idx].kind == "uniform" => {
                    if unres_ub.is_none_or(|cur| slot < cur.0) {
                        unres_ub = Some((slot, h, b_idx, cnt, var.ty));
                    }
                }
                AddressSpace::Storage { access }
                    if access == StorageAccess::LOAD
                        && bindings[b_idx].kind == "read-only-storage" =>
                {
                    if unres_sb.is_none_or(|cur| slot < cur.0) {
                        unres_sb = Some((slot, h, b_idx, cnt, var.ty));
                    }
                }
                _ => {}
            }
        }
    }

    let (Some((_, u_h, u_bidx, u_cnt, u_ty)), Some((_, s_h, s_bidx, s_cnt, s_ty))) =
        (unres_ub, unres_sb)
    else {
        return (0, 0);
    };
    if u_h == s_h {
        return (0, 0);
    }

    let mut actions = vec![GlobalAction::Keep; module.global_variables.len()];
    let mut storage_folded = 0usize;
    let mut uniform_merged = 0usize;

    if over_ub {
        if u_cnt > s_cnt {
            module.global_variables[s_h].ty = u_ty;
        }
        if bindings[s_bidx].unresolved_reason.is_none() {
            bindings[s_bidx].unresolved_reason = bindings[u_bidx].unresolved_reason;
        }
        actions[u_h.index()] = GlobalAction::Redirect(s_h);
        uniform_merged = 1;
    } else if over_sb && s_cnt > 0 && s_cnt <= 4096 {
        if s_cnt > u_cnt {
            module.global_variables[u_h].ty = s_ty;
            bindings[u_bidx].min_binding_size_bytes = Some(s_cnt * 16);
            bindings[u_bidx].highest_vec4_offset = Some(s_cnt - 1);
        }
        if bindings[u_bidx].unresolved_reason.is_none() {
            bindings[u_bidx].unresolved_reason = bindings[s_bidx].unresolved_reason;
        }
        actions[s_h.index()] = GlobalAction::Redirect(u_h);
        storage_folded = 1;
    }

    if storage_folded > 0 || uniform_merged > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }

    (storage_folded, uniform_merged)
}

/// Losslessly collapse duplicate `source: None` (unresolved) read-only bindings when a shader
/// exceeds [`StageBindingLimits`].
///
/// Returns `(duplicate_bindings_folded, cbv_merged_into_storage)`.
pub(super) fn collapse_unresolved_readonly_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> (usize, usize) {
    if module.global_variables.len() < 2 || bindings.len() < 2 {
        return (0, 0);
    }
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let Some(pressure) = OverLimitPressure::from_counts(counts, limits) else {
        return (0, 0);
    };

    let mut total_folded = collapse_same_class_unresolved(module, bindings, pressure);
    let mut total_cbv_merged = 0usize;

    let post_a = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if let Some(pressure_b) = OverLimitPressure::from_counts(post_a, limits) {
        let (s_folded, u_merged) =
            fold_unresolved_cbv_into_unresolved_u32_sbuf(module, bindings, pressure_b);
        total_folded += s_folded;
        total_cbv_merged += u_merged;

        let post_b1 = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
        if !StageBindingLimitAudit::from_counts(post_b1, limits).within_limits() {
            let (xs_folded, xu_merged) =
                fold_unresolved_cbv_across_address_spaces(module, bindings, post_b1, limits);
            total_folded += xs_folded;
            total_cbv_merged += xu_merged;
        }
    }

    (total_folded, total_cbv_merged)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fmt::Write as _;

    use super::*;
    use crate::binding_pack::compact_module_bindings;
    use crate::rdna2_to_wgsl::{
        LaneIndexedHeapSource, WGPU_STORAGE_FORMAT_RGBA8_UNORM, WgslBindingSource,
    };
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate_and_roundtrip(module: &Module) -> String {
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        let info = validator
            .validate(module)
            .unwrap_or_else(|e| panic!("naga validate failed:\n{}", e.emit_to_string("")));
        let wgsl = naga::back::wgsl::write_string(
            module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("naga WGSL emit failed");
        let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
            panic!(
                "WGSL reparse failed:\n{}\nWGSL:\n{wgsl}",
                e.emit_to_string(&wgsl)
            )
        });
        let mut rev = Validator::new(ValidationFlags::all(), Capabilities::empty());
        rev.validate(&reparsed).unwrap_or_else(|e| {
            panic!(
                "WGSL revalidate failed:\n{}\nWGSL:\n{wgsl}",
                e.emit_to_string(&wgsl)
            )
        });
        wgsl
    }

    fn make_binding(
        group: u32,
        binding: u32,
        kind: &'static str,
        name: String,
        source: Option<WgslBindingSource>,
        unresolved_reason: Option<&'static str>,
    ) -> WgslBindingInfo {
        WgslBindingInfo {
            group,
            binding,
            kind,
            name,
            view_dimension: if kind == "storage-texture" || kind == "texture_2d" {
                Some("2d")
            } else {
                None
            },
            storage_format: if kind == "storage-texture" {
                Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM)
            } else {
                None
            },
            min_binding_size_bytes: if kind == "uniform" { Some(64) } else { None },
            highest_vec4_offset: if kind == "uniform" { Some(3) } else { None },
            source,
            unresolved_reason,
            sample_type: None,
        }
    }

    #[test]
    fn collapses_multiple_unresolved_readonly_storage_buffers_when_over_limit() {
        // 19 read-only storage buffers (8 unresolved `array<u32>` + 11 resolved) + 3 writable = 22 SB.
        // Collapsing the 8 unresolved RO-SBs to 1 brings SB from 22 -> 15 (<= 16).
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..19u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<storage, read> sbuf{i}: array<u32>;");
            let is_unres = i >= 11;
            bindings.push(make_binding(
                0,
                i,
                "read-only-storage",
                format!("sbuf{i}"),
                if is_unres {
                    None
                } else {
                    Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: i * 32,
                    })
                },
                is_unres.then_some("dynamic_offset_unbounded"),
            ));
        }
        for i in 0..3u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read_write> uav{i}: array<u32>;"
            );
            bindings.push(make_binding(
                0,
                b,
                "storage",
                format!("uav{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
        for i in 0..19u32 {
            let _ = writeln!(wgsl, "  acc = acc + sbuf{i}[0];");
        }
        for i in 0..3u32 {
            let _ = writeln!(wgsl, "  uav{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.duplicate_bindings_folded, 7);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.storage_buffers, 15);
        // Surviving unresolved primary is lowest unresolved slot `(0, 11)` with reason preserved.
        let unres: Vec<&WgslBindingInfo> = bindings.iter().filter(|b| b.source.is_none()).collect();
        assert_eq!(unres.len(), 1);
        assert_eq!((unres[0].group, unres[0].binding), (0, 11));
        assert_eq!(unres[0].unresolved_reason, Some("dynamic_offset_unbounded"));
        validate_and_roundtrip(&module);
    }

    #[test]
    fn unresolved_collapse_skips_within_limit_stages_and_never_merges_writable() {
        // 1) Within limits (4 unresolved RO-SBs, total SB = 4 <= 16): must stay untouched.
        let mut wgsl_ok = String::new();
        let mut bindings_ok = Vec::new();
        for i in 0..4u32 {
            let _ = writeln!(
                wgsl_ok,
                "@group(0) @binding({i}) var<storage, read> sbuf{i}: array<u32>;"
            );
            bindings_ok.push(make_binding(
                0,
                i,
                "read-only-storage",
                format!("sbuf{i}"),
                None,
                Some("dynamic_offset_unbounded"),
            ));
        }
        wgsl_ok.push_str("@group(0) @binding(10) var<storage, read_write> out: array<u32>;\n");
        bindings_ok.push(make_binding(
            0,
            10,
            "storage",
            "out".to_string(),
            Some(WgslBindingSource::Table {
                user_sgpr: 5,
                table_byte_offset: 0,
            }),
            None,
        ));
        wgsl_ok.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main() {\n  out[0] = sbuf0[0] + sbuf1[0] + sbuf2[0] + sbuf3[0];\n}\n",
        );

        let mut mod_ok = naga::front::wgsl::parse_str(&wgsl_ok).expect("parse ok");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats_ok = compact_module_bindings(
            &mut mod_ok,
            &mut bindings_ok,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );
        assert!(stats_ok.is_zero());
        assert_eq!(bindings_ok.len(), 5);

        // 2) Over limit with 2 unresolved writable buffers + 15 resolved buffers = 17 SB:
        //    writable unresolved buffers must NEVER be merged.
        let mut wgsl_rw = String::new();
        let mut bindings_rw = Vec::new();
        for i in 0..15u32 {
            let _ = writeln!(
                wgsl_rw,
                "@group(0) @binding({i}) var<storage, read> r{i}: array<u32>;"
            );
            bindings_rw.push(make_binding(
                0,
                i,
                "read-only-storage",
                format!("r{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        for i in 0..2u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl_rw,
                "@group(0) @binding({b}) var<storage, read_write> w{i}: array<u32>;"
            );
            bindings_rw.push(make_binding(0, b, "storage", format!("w{i}"), None, Some("unknown_origin")));
        }
        wgsl_rw.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var s: u32 = 0u;\n");
        for i in 0..15u32 {
            let _ = writeln!(wgsl_rw, "  s = s + r{i}[0];");
        }
        wgsl_rw.push_str("  w0[0] = s;\n  w1[0] = s;\n}\n");

        let mut mod_rw = naga::front::wgsl::parse_str(&wgsl_rw).expect("parse rw");
        let stats_rw = compact_module_bindings(
            &mut mod_rw,
            &mut bindings_rw,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );
        assert_eq!(stats_rw.duplicate_bindings_folded, 0);
        // Both unresolved writable buffers (`w0`, `w1`) must survive untouched (never merged or
        // packed), while Step 8 (`ro_pack`) compacts resolved read-only buffers down to 16 SB.
        assert_eq!(
            bindings_rw
                .iter()
                .filter(|b| b.kind == "storage" && b.source.is_none())
                .count(),
            2
        );
        // The ro_pack direct alternates fill the stage up to 16 (they live only in the module).
        assert_eq!(
            StageBindingCounts::from_naga_module(&mod_rw).storage_buffers,
            16
        );
        validate_and_roundtrip(&mod_rw);
    }

    #[test]
    fn unresolved_ro_sb_collapse_runs_before_uniform_spillover_fixing_15_ub_16_sb() {
        // Class 3 pass-order scenario: 15 UB + 16 SB (15 RO-SB including 4 unresolved + 1 RW-SB).
        // Step 4b collapses 4 unresolved RO-SBs -> 1 (16 -> 13 SB), freeing 3 SB slots so Step 5
        // immediately promotes 3 excess UBs (15 -> 12 UB, 13 -> 16 SB).
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(make_binding(
                0,
                i,
                "uniform",
                format!("cb{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        for i in 0..15u32 {
            let b = 20 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> sb{i}: array<u32>;");
            let is_unres = i >= 11; // 4 unresolved RO-SBs
            bindings.push(make_binding(
                0,
                b,
                "read-only-storage",
                format!("sb{i}"),
                if is_unres {
                    None
                } else {
                    Some(WgslBindingSource::Table {
                        user_sgpr: 5,
                        table_byte_offset: i * 32,
                    })
                },
                is_unres.then_some("dynamic_offset_unbounded"),
            ));
        }
        wgsl.push_str("@group(0) @binding(40) var<storage, read_write> uav0: array<u32>;\n");
        bindings.push(make_binding(
            0,
            40,
            "storage",
            "uav0".to_string(),
            Some(WgslBindingSource::Table {
                user_sgpr: 5,
                table_byte_offset: 640,
            }),
            None,
        ));
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
        }
        wgsl.push_str("  uav0[0] = acc;\n}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.duplicate_bindings_folded, 3);
        assert_eq!(stats.uniform_promoted_to_storage, 3);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        let mod_counts = StageBindingCounts::from_naga_module(&module);
        assert_eq!(mod_counts.uniform_buffers, 12);
        assert_eq!(mod_counts.storage_buffers, 16);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn cross_folds_unresolved_ub_into_unresolved_ro_sb_and_unlocks_reverse_spillover() {
        // 12 UBs (including 2 unresolved Rdna2Cbv) + 18 SBs (14 resolved dynamic array<u32>,
        // 1 unresolved array<u32>, 2 static-only cb_buf*, 1 writable uav0).
        // Step 4b collapses the 2 unresolved UBs -> 1 and folds that into the unresolved
        // array<u32> (12 -> 10 UB, freeing 2 UB slots), then Step 6 demotes the 2 static-only
        // cb_buf* -> uniform (18 -> 16 SB, 10 -> 12 UB).
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            let is_unres = i >= 10;
            bindings.push(make_binding(
                0,
                i,
                "uniform",
                format!("cb{i}"),
                if is_unres {
                    None
                } else {
                    Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: i * 32,
                    })
                },
                is_unres.then_some("dynamic_offset_unbounded"),
            ));
        }
        for i in 0..14u32 {
            let b = 20 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> sb{i}: array<u32>;");
            bindings.push(make_binding(
                0,
                b,
                "read-only-storage",
                format!("sb{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@group(0) @binding(35) var<storage, read> unres_sb: array<u32>;\n");
        bindings.push(make_binding(
            0,
            35,
            "read-only-storage",
            "unres_sb".to_string(),
            None,
            Some("dynamic_offset_unbounded"),
        ));
        for i in 0..2u32 {
            let b = 36 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read> cb_buf{i}: array<u32>;"
            );
            bindings.push(make_binding(
                0,
                b,
                "read-only-storage",
                format!("cb_buf{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: 512 + i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@group(0) @binding(40) var<storage, read_write> uav0: array<u32>;\n");
        bindings.push(make_binding(
            0,
            40,
            "storage",
            "uav0".to_string(),
            Some(WgslBindingSource::Table {
                user_sgpr: 5,
                table_byte_offset: 640,
            }),
            None,
        ));
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n  var acc: u32 = 0u;\n",
        );
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[gid.x];");
        }
        wgsl.push_str("  acc = acc + unres_sb[gid.x];\n");
        wgsl.push_str("  acc = acc + cb_buf0[0] + cb_buf1[3];\n");
        wgsl.push_str("  uav0[0] = acc;\n}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.duplicate_bindings_folded, 1); // 2 unresolved UBs -> 1
        assert_eq!(stats.cbv_merged_into_storage, 1); // 1 unresolved UB -> unres_sb
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn deduplicates_lane_indexed_heap_differing_only_in_max_count_and_folds_ub_when_over_sb() {
        // Two `lane_indexed_resource_heap` RO-SBs sharing `(shift=5, stride=32, window_base=None)`
        // with `max_count: 64` vs `256` must collapse into ONE with `max_count: 256`, while a
        // third with `shift: 0` stays distinct. Also verifies that a UB sharing that source folds
        // into the `array<u32>` storage buffer when `storage_buffers > 16` even if `ub <= 12`.
        let lane_64 = WgslBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
            max_count: 64,
            shift: 5,
            stride: 32,
            window_base: None,
        });
        let lane_256 = WgslBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
            max_count: 256,
            shift: 5,
            stride: 32,
            window_base: None,
        });
        let lane_shift0 = WgslBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
            max_count: 64,
            shift: 0,
            stride: 0,
            window_base: None,
        });

        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        wgsl.push_str("@group(0) @binding(0) var<uniform> cb0: Rdna2Cbv;\n");
        bindings.push(make_binding(0, 0, "uniform", "cb0".to_string(), Some(lane_64), None));
        for i in 0..14u32 {
            let b = 10 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> sb{i}: array<u32>;");
            bindings.push(make_binding(
                0,
                b,
                "read-only-storage",
                format!("sb{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@group(0) @binding(30) var<storage, read> lane_a: array<u32>;\n");
        bindings.push(make_binding(
            0,
            30,
            "read-only-storage",
            "lane_a".to_string(),
            Some(lane_64),
            None,
        ));
        wgsl.push_str("@group(0) @binding(31) var<storage, read> lane_b: array<u32>;\n");
        bindings.push(make_binding(
            0,
            31,
            "read-only-storage",
            "lane_b".to_string(),
            Some(lane_256),
            None,
        ));
        wgsl.push_str("@group(0) @binding(32) var<storage, read> lane_c: array<u32>;\n");
        bindings.push(make_binding(
            0,
            32,
            "read-only-storage",
            "lane_c".to_string(),
            Some(lane_shift0),
            None,
        ));
        wgsl.push_str("@group(0) @binding(33) var<storage, read_write> out: array<u32>;\n");
        bindings.push(make_binding(
            0,
            33,
            "storage",
            "out".to_string(),
            Some(WgslBindingSource::Table {
                user_sgpr: 5,
                table_byte_offset: 0,
            }),
            None,
        ));
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = cb0.data[0].x;\n");
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
        }
        wgsl.push_str("  acc = acc + lane_a[0] + lane_b[0] + lane_c[0];\n  out[0] = acc;\n}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (stats, ro_pack) = crate::binding_pack::compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );
        // Still over 16 SB, so this compute stage packs every read-only buffer into ro_pack.
        let ro_pack = ro_pack.expect("ro_pack fires");
        let lanes: Vec<_> = ro_pack
            .entries
            .iter()
            .filter_map(|e| match e.source {
                crate::reflect::SidecarBindingSource::LaneIndexedResourceHeap(h) => Some(h),
                _ => None,
            })
            .collect();

        // `lane_b` (max_count 256) folded into `lane_a` (slot 30) -> SB drops 18 -> 17.
        // Because SB is still 17 > 16, `cb0` (same lane_64 source!) also folds into `lane_a` (UB 1 -> 0).
        assert_eq!(stats.duplicate_bindings_folded, 1);
        assert_eq!(stats.cbv_merged_into_storage, 1);
        assert_eq!(lanes.len(), 2, "lane_a and the different-shift lane_c stay distinct");
        assert!(
            lanes.iter().any(|h| h.max_count == 256),
            "surviving primary must retain max(64, 256)"
        );
        validate_and_roundtrip(&module);
    }

    #[test]
    fn unresolved_sampled_texture_collapse_unlocks_readonly_storage_texture_demotion() {
        // 10 storage textures (8 written + 2 strictly read-only via textureLoad) +
        // 17 sampled textures (13 resolved + 4 unresolved texture_2d<f32>).
        // Step 4b collapses 4 unresolved sampled textures -> 1 (17 -> 14), opening 2 sampled
        // texture slots so Step 7 demotes both read-only storage textures (10 -> 8 ST, 14 -> 16 TEX).
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..17u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var tex{i}: texture_2d<f32>;");
            let is_unres = i >= 13; // 4 unresolved
            bindings.push(make_binding(
                0,
                i,
                "texture_2d",
                format!("tex{i}"),
                if is_unres {
                    None
                } else {
                    Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: i * 32,
                    })
                },
                is_unres.then_some("dynamic_offset_unbounded"),
            ));
        }
        for i in 0..10u32 {
            let b = 30 + i;
            let access = if i < 8 { "write" } else { "read" };
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var stex{i}: texture_storage_2d<rgba8unorm, {access}>;"
            );
            bindings.push(make_binding(
                0,
                b,
                "storage-texture",
                format!("stex{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc = vec4<f32>(0.0);\n",
        );
        for i in 0..17u32 {
            let _ = writeln!(wgsl, "  acc = acc + textureLoad(tex{i}, vec2<i32>(0, 0), 0);");
        }
        wgsl.push_str("  acc = acc + textureLoad(stex8, vec2<i32>(0, 0));\n");
        wgsl.push_str("  acc = acc + textureLoad(stex9, vec2<i32>(0, 0));\n");
        for i in 0..8u32 {
            let _ = writeln!(wgsl, "  textureStore(stex{i}, vec2<i32>(0, 0), acc);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.duplicate_bindings_folded, 3); // 4 unresolved tex -> 1
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 8);
        assert_eq!(audit.counts.sampled_textures, 16);
        let mod_counts = StageBindingCounts::from_naga_module(&module);
        assert_eq!(mod_counts.storage_textures, 8);
        assert_eq!(mod_counts.sampled_textures, 16);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn collapses_duplicate_unresolved_readonly_storage_textures_at_sampled_ceiling() {
        // 10 storage textures (7 written + 3 unresolved read-only) at 16 resolved sampled textures:
        // Phase A collapses 3 unresolved RO-STs -> 1 (10 -> 8 <= 8) without exceeding 16 TEX.
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var tex{i}: texture_2d<f32>;");
            bindings.push(make_binding(
                0,
                i,
                "texture_2d",
                format!("tex{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        for i in 0..10u32 {
            let b = 30 + i;
            let is_ro = i >= 7;
            let access = if is_ro { "read" } else { "write" };
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var stex{i}: texture_storage_2d<rgba8unorm, {access}>;"
            );
            bindings.push(make_binding(
                0,
                b,
                "storage-texture",
                format!("stex{i}"),
                if is_ro {
                    None
                } else {
                    Some(WgslBindingSource::Table {
                        user_sgpr: 5,
                        table_byte_offset: i * 32,
                    })
                },
                is_ro.then_some("dynamic_offset_unbounded"),
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc = vec4<f32>(0.0);\n",
        );
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "  acc = acc + textureLoad(tex{i}, vec2<i32>(0, 0), 0);");
        }
        for i in 7..10u32 {
            let _ = writeln!(wgsl, "  acc = acc + textureLoad(stex{i}, vec2<i32>(0, 0));");
        }
        for i in 0..7u32 {
            let _ = writeln!(wgsl, "  textureStore(stex{i}, vec2<i32>(0, 0), acc);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.duplicate_bindings_folded, 2); // 3 unresolved RO-STs -> 1
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 8);
        assert_eq!(audit.counts.sampled_textures, 16);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn cross_folds_unresolved_rdna2_cbv_across_uniform_and_storage_without_u32_sbuf() {
        // 13 UBs (12 resolved + 1 unresolved Rdna2Cbv) + 16 SBs (15 resolved + 1 unresolved
        // Rdna2Cbv, NO unresolved `array<u32>`). Phase B2 must fold the unresolved UB Rdna2Cbv
        // into the unresolved RO-SB Rdna2Cbv (upgrading struct size if needed): 13 -> 12 UB,
        // 16 -> 16 SB.
        let mut wgsl = String::from(
            "struct Rdna2CbvSmall { data: array<vec4<u32>, 2> }\n\
             struct Rdna2CbvBig { data: array<vec4<u32>, 8> }\n",
        );
        let mut bindings = Vec::new();
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2CbvSmall;");
            bindings.push(make_binding(
                0,
                i,
                "uniform",
                format!("cb{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@group(0) @binding(12) var<uniform> unres_cb: Rdna2CbvBig;\n");
        let mut unres_cb = make_binding(
            0,
            12,
            "uniform",
            "unres_cb".to_string(),
            None,
            Some("dynamic_offset_unbounded"),
        );
        unres_cb.min_binding_size_bytes = Some(128);
        unres_cb.highest_vec4_offset = Some(7);
        bindings.push(unres_cb);

        for i in 0..15u32 {
            let b = 20 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> sb{i}: array<u32>;");
            bindings.push(make_binding(
                0,
                b,
                "read-only-storage",
                format!("sb{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@group(0) @binding(35) var<storage, read> unres_sb_cbv: Rdna2CbvSmall;\n");
        bindings.push(make_binding(
            0,
            35,
            "read-only-storage",
            "unres_sb_cbv".to_string(),
            None,
            None,
        ));
        wgsl.push_str("@group(0) @binding(40) var<storage, read_write> out: array<u32>;\n");
        bindings.push(make_binding(
            0,
            40,
            "storage",
            "out".to_string(),
            Some(WgslBindingSource::Table {
                user_sgpr: 5,
                table_byte_offset: 640,
            }),
            None,
        ));
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        wgsl.push_str("  acc = acc + unres_cb.data[7].x;\n");
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
        }
        wgsl.push_str("  acc = acc + unres_sb_cbv.data[1].x;\n  out[0] = acc;\n}\n");

        // Note: 15 resolved RO-SB + 1 unres RO-SB + 1 RW-SB = 17 SB initially, 13 UB initially.
        // Wait: reduce resolved RO-SB to 14 so initial SB = 16, initial UB = 13.
        let wgsl = wgsl
            .replace("@group(0) @binding(34) var<storage, read> sb14: array<u32>;\n", "")
            .replace("  acc = acc + sb14[0];\n", "");
        bindings.retain(|b| !(b.group == 0 && b.binding == 34));

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.cbv_merged_into_storage, 1);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        let surviving = bindings
            .iter()
            .find(|b| b.group == 0 && b.binding == 35)
            .expect("unresolved RO-SB primary must survive");
        assert_eq!(surviving.unresolved_reason, Some("dynamic_offset_unbounded"));
        validate_and_roundtrip(&module);
    }
}
