#![forbid(unsafe_code)]

//! WebGPU/D3D12 per-stage binding-limit auditing and semantics-preserving WGSL binding
//! compaction/packing (`#2110`, Refs `#663`, `#482`).
//!
//! D3D12/Dawn hardware per-stage resource limits cannot be raised past:
//! * `maxUniformBuffersPerShaderStage`  = 12
//! * `maxStorageBuffersPerShaderStage`  = 16
//! * `maxStorageTexturesPerShaderStage` = 8
//! * `maxSampledTexturesPerShaderStage` = 16
//! * `maxSamplersPerShaderStage`        = 16
//!
//! This module coordinates:
//! 1. Per-stage binding counting & overflow auditing (`binding_pack_limits`).
//! 2. Canonical descriptor-source normalization (`binding_pack_canon`) and duplicate
//!    global deduplication (`binding_pack_dedup`).
//! 3. Post-lowering Naga IR reachability, dead-binding / dead-read pruning
//!    (`binding_pack_ir_globals`, `binding_pack_dead_prune`), CBV/storage folding &
//!    coalescing (`binding_pack_cbv_fold`, `binding_pack_ro_coalesce`), uniform/storage
//!    demotion (`binding_pack_demote`), unresolved collapse (`binding_pack_unresolved`),
//!    and over-limit `ro_pack` / `st_spill` arenas (`binding_pack_ro_pack`,
//!    `binding_pack_st_spill`, `binding_pack_trim_st`).

use std::collections::BTreeSet;

use naga::{AddressSpace, GlobalVariable, Handle, Module, StorageAccess};

use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};
use crate::reflect::{StageRoPack, StageStSpill};

#[path = "binding_pack_canon.rs"]
mod canon;
#[path = "binding_pack_cbv_fold.rs"]
mod cbv_fold;
#[path = "binding_pack_dead_prune.rs"]
mod dead_prune;
#[path = "binding_pack_dedup.rs"]
mod dedup;
#[path = "binding_pack_demote.rs"]
mod demote;
#[path = "binding_pack_ir_globals.rs"]
mod ir_globals;
#[path = "binding_pack_limits.rs"]
mod limits;
#[path = "binding_pack_ro_coalesce.rs"]
mod ro_coalesce;
#[path = "binding_pack_ro_direct.rs"]
mod ro_direct;
#[path = "binding_pack_ro_pack.rs"]
mod ro_pack;
#[path = "binding_pack_root_phase.rs"]
mod root_phase;
#[path = "binding_pack_sampler.rs"]
mod sampler;
#[path = "binding_pack_st_spill.rs"]
mod st_spill;
#[path = "binding_pack_trim_st.rs"]
mod trim_st;
#[path = "binding_pack_unresolved.rs"]
mod unresolved;

#[cfg(test)]
#[path = "binding_pack_tests.rs"]
mod tests;

pub use self::canon::{
    canonicalize_binding_source, canonicalize_cbv_indexed_heap, canonicalize_lane_indexed_heap,
    canonicalize_source_hint_key, collect_known_table_sgprs, insert_known_table_sgpr,
};
use self::canon::{KnownTableSgprs, dedup_alias_source, merge_lane_max_count};
use self::cbv_fold::{
    classify_cbv_chains_in_function, fold_cbv_into_existing_storage_buffers,
    fold_same_source_cbv_across_address_spaces, rewrite_folded_cbvs_in_function,
};
use self::dead_prune::{
    module_has_observable_output, prune_dead_read_chains_in_module, visit_expr_children_bp,
};
pub use self::dedup::deduplicate_module_bindings;
use self::dedup::{
    StorageElemKey, UniformElemKey, is_rdna2_cbv_vec4_u32_struct, is_runtime_u32_storage_array,
    is_runtime_u32_struct,
};
use self::demote::{
    demote_readonly_storage_textures, demote_static_cb_buf_to_uniform,
    demote_unwritten_storage_buffers_to_readonly, is_strict_uniform_compatible_type,
};
pub use self::ir_globals::{
    collect_referenced_globals, prune_unreferenced_naga_globals, prune_unused_module_bindings,
};
use self::ir_globals::{
    GlobalAction, SlotIndex, collect_array_length_globals, collect_call_arg_globals,
    collect_referenced_globals_bits, collect_written_image_globals, is_pre_emitted_expr,
    mark_expr_globals, module_has_local_pointer_in_space, pack_slot, rebuild_globals_with_remap,
    remap_block_with_emit, remap_expr_handles, sync_bindings_with_module,
    trace_root_global_in_func,
};
pub use self::limits::{
    BindingPackStats, MESH_OUTPUT_STORAGE_BUFFER_COUNT, NagaStageBindingCompactStats,
    PackBindingLimitSummary, RT_ARENA_STORAGE_BUFFER_COUNT, StageBindingCounts,
    StageBindingLimitAudit, StageBindingLimitKind, StageBindingLimitOverflow, StageBindingLimits,
    WEBGPU_D3D12_MAX_SAMPLED_TEXTURES_PER_STAGE, WEBGPU_D3D12_MAX_SAMPLERS_PER_STAGE,
    WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE, WEBGPU_D3D12_MAX_STORAGE_TEXTURES_PER_STAGE,
    WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE,
};
use self::limits::RUNTIME_OWNED_GROUP;
pub use self::ro_coalesce::coalesce_readonly_storage_buffers_with_offsets;
use self::ro_coalesce::coalesce_root_constant_readonly_storage_buffers;
pub use self::ro_direct::{RO_DIRECT_FLAG, RO_DIRECT_GLOBAL_PREFIX};
pub use self::root_phase::{ROOT_PHASE_WORD_MASK, decode_root_view_phase};
pub use self::ro_pack::{RO_PACK_FN_LEN, RO_PACK_FN_U32, RO_PACK_FN_VEC4, RO_PACK_GLOBAL_NAME};
pub use self::st_spill::{
    ST_SPILL_FN_DIMS_2D, ST_SPILL_FN_DIMS_3D, ST_SPILL_FN_STORE_RAW, ST_SPILL_GLOBAL_NAME,
    naga_storage_format_to_wgpu_code,
};
pub use self::trim_st::trim_speculative_bounded_storage_textures;

/// Losslessly compact per-stage resource bindings in a standalone [`naga::Module`] (e.g. SPIR-V /
/// WGSL lowered via `crate::lower`) ONLY when the module has entry points and exceeds `limits`:
/// 1. Prunes unreferenced `@group/@binding` globals (and transitively dead side-effect-free read
///    chains when still over limit).
/// 2. Promotes excess `var<uniform>` bindings (`> limits.max_uniform_buffers`) to
///    `var<storage, read>` when storage-buffer headroom exists and no pointer types conflict.
/// 3. Demotes excess fixed-size uniform-compatible `var<storage, read>` bindings
///    (`> limits.max_storage_buffers`, no `arrayLength`) to `var<uniform>` when uniform headroom
///    exists.
/// 4. Demotes excess strictly read-only storage textures (`> limits.max_storage_textures`, zero
///    writes) to sampled textures (`textureLoad(..., 0)`) when sampled-texture headroom exists.
pub fn compact_naga_stage_bindings(
    module: &mut Module,
    limits: StageBindingLimits,
) -> NagaStageBindingCompactStats {
    let mut stats = NagaStageBindingCompactStats::default();
    if module.entry_points.is_empty() {
        return stats;
    }
    let initial_audit = StageBindingLimitAudit::audit_naga_module(module, limits);
    if initial_audit.within_limits() {
        return stats;
    }

    // 1. Prune unreferenced resource globals across all classes.
    stats.dead_bindings_pruned += prune_unreferenced_naga_globals(module);
    if !StageBindingLimitAudit::audit_naga_module(module, limits).within_limits()
        && module_has_observable_output(module)
        && prune_dead_read_chains_in_module(module)
    {
        stats.dead_bindings_pruned += prune_unreferenced_naga_globals(module);
    }

    // 2. Uniform -> read-only-storage spillover when uniform_buffers > limit and storage headroom exists.
    let counts = StageBindingCounts::from_naga_module(module);
    if counts.uniform_buffers > limits.max_uniform_buffers
        && counts.storage_buffers < limits.max_storage_buffers
        && !module_has_local_pointer_in_space(module, |s| s == AddressSpace::Uniform)
    {
        let budget = (counts.uniform_buffers - limits.max_uniform_buffers)
            .min(limits.max_storage_buffers - counts.storage_buffers);
        let call_args = collect_call_arg_globals(module);
        let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
            .global_variables
            .iter()
            .filter_map(|(h, var)| {
                if var.space != AddressSpace::Uniform || call_args[h.index()] {
                    return None;
                }
                let rb = var.binding?;
                Some(((rb.group, rb.binding), h))
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, h) in candidates.into_iter().take(budget) {
            module.global_variables[h].space = AddressSpace::Storage {
                access: StorageAccess::LOAD,
            };
            stats.uniform_promoted_to_storage += 1;
        }
    }

    // 3. Fixed-size read-only-storage -> uniform reverse spillover when storage_buffers > limit
    //    and uniform headroom exists.
    let counts = StageBindingCounts::from_naga_module(module);
    if counts.storage_buffers > limits.max_storage_buffers
        && counts.uniform_buffers < limits.max_uniform_buffers
        && !module_has_local_pointer_in_space(module, |s| matches!(s, AddressSpace::Storage { .. }))
    {
        let budget = (counts.storage_buffers - limits.max_storage_buffers)
            .min(limits.max_uniform_buffers - counts.uniform_buffers);
        let call_args = collect_call_arg_globals(module);
        let array_len_globals = collect_array_length_globals(module);
        let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
            .global_variables
            .iter()
            .filter_map(|(h, var)| {
                let AddressSpace::Storage { access } = var.space else {
                    return None;
                };
                if access != StorageAccess::LOAD
                    || call_args[h.index()]
                    || array_len_globals[h.index()]
                {
                    return None;
                }
                let rb = var.binding?;
                let _ = is_strict_uniform_compatible_type(module, var.ty, 0)?;
                Some(((rb.group, rb.binding), h))
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, h) in candidates.into_iter().take(budget) {
            module.global_variables[h].space = AddressSpace::Uniform;
            stats.storage_demoted_to_uniform += 1;
        }
    }

    // 4. Strictly read-only storage texture -> sampled texture demotion when storage_textures > limit
    //    and sampled-texture headroom exists.
    stats.storage_texture_demoted_to_sampled +=
        demote_readonly_storage_textures(module, None, false, limits);

    stats
}

fn prune_unreferenced_and_preserved_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> usize {
    if module.global_variables.is_empty() {
        return 0;
    }
    let referenced = collect_referenced_globals_bits(module);
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut pruned_step2 = 0usize;

    for (h, var) in module.global_variables.iter() {
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP
            || preserve_when_within_limits.contains(&(rb.group, rb.binding))
        {
            continue;
        }
        if !referenced[h.index()] {
            if actions.is_empty() {
                actions.resize(module.global_variables.len(), GlobalAction::Keep);
            }
            actions[h.index()] = GlobalAction::Prune;
            pruned_step2 += 1;
        }
    }
    let mut total_pruned = pruned_step2;

    if !preserve_when_within_limits.is_empty() {
        // Compute exact post-Step-2 counts without rebuilding the module twice.
        let (counts, promotable_ub) = if pruned_step2 == 0 {
            let c = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
            let p = if c.uniform_buffers > limits.max_uniform_buffers {
                bindings
                    .iter()
                    .filter(|b| {
                        b.group != RUNTIME_OWNED_GROUP
                            && b.kind == "uniform"
                            && !matches!(b.source, Some(WgslBindingSource::RootConstants { .. } | WgslBindingSource::SbufStrideTable))
                    })
                    .count()
            } else {
                0
            };
            (c, p)
        } else {
            let mut surviving_slots: Vec<u64> =
                Vec::with_capacity(module.global_variables.len() - pruned_step2);
            for (h, var) in module.global_variables.iter() {
                if actions[h.index()] == GlobalAction::Keep
                    && let Some(rb) = var.binding
                {
                    surviving_slots.push(pack_slot(rb.group, rb.binding));
                }
            }
            let use_binary = surviving_slots.len() > 16;
            if use_binary {
                surviving_slots.sort_unstable();
            }
            let mut c = StageBindingCounts::default();
            let mut p = 0usize;
            for b in bindings.iter() {
                let key = pack_slot(b.group, b.binding);
                let live = if use_binary {
                    surviving_slots.binary_search(&key).is_ok()
                } else {
                    surviving_slots.contains(&key)
                };
                if !live {
                    continue;
                }
                match b.kind {
                    "uniform" => {
                        c.uniform_buffers += 1;
                        if b.group != RUNTIME_OWNED_GROUP
                            && !matches!(b.source, Some(WgslBindingSource::RootConstants { .. } | WgslBindingSource::SbufStrideTable))
                        {
                            p += 1;
                        }
                    }
                    "storage" | "read-only-storage" => c.storage_buffers += 1,
                    "storage-texture" => c.storage_textures += 1,
                    "texture_1d" | "texture_2d" | "texture_2d_array" | "texture_3d"
                    | "texture_cube" | "texture_cube_array" | "texture_depth_2d"
                    | "texture_depth_2d_array" | "texture_depth_cube"
                    | "texture_depth_cube_array" | "texture_multisampled_2d"
                    | "texture_depth_multisampled_2d" | "texture" => {
                        c.sampled_textures += 1;
                    }
                    "sampler" | "sampler_comparison" => c.samplers += 1,
                    _ => {}
                }
            }
            if rt_arena {
                c.storage_buffers += RT_ARENA_STORAGE_BUFFER_COUNT;
            }
            if has_mesh_output {
                c.storage_buffers += MESH_OUTPUT_STORAGE_BUFFER_COUNT;
            }
            (c, p)
        };

        let excess_sb = counts
            .storage_buffers
            .saturating_sub(limits.max_storage_buffers);
        let promotable_excess_ub = if counts.uniform_buffers > limits.max_uniform_buffers {
            (counts.uniform_buffers - limits.max_uniform_buffers).min(promotable_ub)
        } else {
            0
        };
        let needed_for_spill = counts
            .storage_buffers
            .saturating_add(promotable_excess_ub)
            .saturating_sub(limits.max_storage_buffers);
        let needed_prune = excess_sb.max(needed_for_spill);

        if needed_prune > 0 {
            let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
                .global_variables
                .iter()
                .filter_map(|(h, var)| {
                    if !matches!(var.space, AddressSpace::Storage { .. }) {
                        return None;
                    }
                    let rb = var.binding?;
                    let slot = (rb.group, rb.binding);
                    if preserve_when_within_limits.contains(&slot) && !referenced[h.index()] {
                        Some((slot, h))
                    } else {
                        None
                    }
                })
                .collect();
            // Prune highest binding indices first for determinism.
            candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (_, h) in candidates.into_iter().take(needed_prune) {
                if actions.is_empty() {
                    actions.resize(module.global_variables.len(), GlobalAction::Keep);
                }
                actions[h.index()] = GlobalAction::Prune;
                total_pruned += 1;
            }
        }
    }

    if !actions.is_empty() {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    total_pruned
}

/// Run the full post-lowering binding compaction pipeline on `module` and `bindings`:
/// 1. Deduplicate any bound globals sharing an identical canonical alias descriptor source and type.
/// 2. Prune unreferenced bound globals (excluding `preserve_when_within_limits` while within limits)
///    and, if the stage still exceeds `limits` while having observable outputs, eliminate
///    transitively dead side-effect-free read/sample/query chains and dead local stores to prune
///    any newly-dead uniform, storage, texture, or sampler bindings.
/// 3. If the stage still exceeds `limits.max_storage_buffers` (or needs headroom for UB spillover)
///    and has unreferenced bindings in `preserve_when_within_limits`, prune those unreferenced
///    placeholders from highest binding downward.
/// 4. Fold `Rdna2Cbv` globals (`var<storage, read>` always; excess non-`RootConstants`
///    `var<uniform>` when over `limits.max_uniform_buffers`) into any existing `array<u32>` or
///    `Rdna2Cbv` buffer sharing the exact same canonical alias source (0 extra slots), and
///    coalesce over-limit `RootConstants` read-only storage CBVs with constant offset addition.
/// 5. If the stage still exceeds `limits.max_uniform_buffers` and has storage-buffer headroom
///    (`counts.storage_buffers < limits.max_storage_buffers`), promote remaining excess
///    non-`RootConstants` `var<uniform>` bindings (highest binding downward) to
///    `var<storage, read>` across all stages (vertex, fragment, compute) without altering their
///    struct access syntax (`#2340`).
/// 6. If the stage still exceeds `limits.max_storage_buffers` and has uniform-buffer headroom,
///    demote eligible fixed-size uniform-compatible `var<storage, read>` bindings and static-only
///    promoted `cb_buf*: array<u32>` bindings back to `var<uniform>`.
/// 7. If the stage still exceeds `limits.max_storage_textures`, fold read-only storage textures
///    into matching sampled textures (0 extra slots) and demote remaining read-only storage
///    textures (zero writes) to sampled textures within headroom.
/// 8. If the stage still exceeds `limits.max_uniform_buffers` or `limits.max_storage_buffers`,
///    losslessly pack excess read-only buffers (`var<uniform> Rdna2Cbv` and `var<storage, read>`)
///    into `@group(3) @binding(5)` (`pg6_ro_pack`, `#2419`, `#663`).
/// 9. If the stage still exceeds `limits.max_storage_textures` and has at least one free storage
///    buffer slot (`counts.storage_buffers + 1 <= limits.max_storage_buffers`), losslessly spill
///    excess write-only `2d`/`3d` storage textures into `@group(3) @binding(6)` (`pg6_st_spill`,
///    `#2419`, `#663`).
pub fn compact_module_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> BindingPackStats {
    compact_module_bindings_with_packs(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        preserve_when_within_limits,
        limits,
    )
    .0
}

/// Same as [`compact_module_bindings`], additionally returning the optional [`StageRoPack`] table
/// produced by Step 8 when over-limit read-only buffers were packed into `@group(3) @binding(5)`.
pub fn compact_module_bindings_with_ro_pack(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> (BindingPackStats, Option<StageRoPack>) {
    let (stats, ro_pack, _st_spill) = compact_module_bindings_with_packs(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        preserve_when_within_limits,
        limits,
    );
    (stats, ro_pack)
}

/// Same as [`compact_module_bindings`], additionally returning both optional [`StageRoPack`]
/// (Step 8, `@group(3) @binding(5)`) and [`StageStSpill`] (Step 9, `@group(3) @binding(6)`) tables.
pub fn compact_module_bindings_with_packs(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> (BindingPackStats, Option<StageRoPack>, Option<StageStSpill>) {
    let mut stats = BindingPackStats::default();
    stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);

    // Steps 2 & 3: Prune unreferenced bound globals (and over-limit unreferenced preserved slots).
    stats.dead_bindings_pruned += prune_unreferenced_and_preserved_bindings(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        preserve_when_within_limits,
        limits,
    );

    // Step 3b: If any resource class still exceeds `limits` and the shader has observable outputs,
    // prune transitively dead side-effect-free read/sample/query chains and dead local stores,
    // then re-prune newly-unreferenced bindings across all classes.
    if !StageBindingLimitAudit::audit_wgsl_bindings(bindings, rt_arena, has_mesh_output, limits)
        .within_limits()
        && module_has_observable_output(module)
        && prune_dead_read_chains_in_module(module)
    {
        stats.dead_bindings_pruned += prune_unreferenced_and_preserved_bindings(
            module,
            bindings,
            rt_arena,
            has_mesh_output,
            preserve_when_within_limits,
            limits,
        );
    }

    // Step 4: Fold `Rdna2Cbv` globals into same-source `array<u32>` or cross-space `Rdna2Cbv`
    // buffers, and coalesce over-limit constant-offset `RootConstants` read-only storage CBVs.
    let (sbuf_folded, cbv_merged) =
        fold_cbv_into_existing_storage_buffers(module, bindings, rt_arena, has_mesh_output, limits);
    stats.duplicate_bindings_folded += sbuf_folded;
    stats.cbv_merged_into_storage += cbv_merged;

    let (x_sbuf_folded, x_cbv_merged) = fold_same_source_cbv_across_address_spaces(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );
    stats.duplicate_bindings_folded += x_sbuf_folded;
    stats.cbv_merged_into_storage += x_cbv_merged;

    stats.duplicate_bindings_folded += coalesce_root_constant_readonly_storage_buffers(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );

    // Step 4a: When over limits (including `ST > max_st && SB >= max_sb`), downgrade any
    // unwritten `var<storage, read_write>` buffers to `var<storage, read>` so Steps 4b, 6, and 8
    // can deduplicate, collapse, reverse-spill, or pack them via `ro_pack`.
    let unwritten_demoted = demote_unwritten_storage_buffers_to_readonly(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );
    if unwritten_demoted > 0 {
        stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);
    }

    // Step 4b: When still over limit (or needing storage/uniform/sampled headroom for spillover
    // or storage-texture demotion), collapse duplicate `source: None` (unresolved) read-only
    // bindings of compatible types onto one shared unresolved primary and cross-fold unresolved
    // `Rdna2Cbv` <-> `read-only-storage` bindings. Runs BEFORE Step 5/6/7 so freed slots
    // immediately unlock uniform spillover, reverse spillover, and storage-texture demotion.
    let (unres_folded, unres_cbv_merged) = unresolved::collapse_unresolved_readonly_bindings(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );
    stats.duplicate_bindings_folded += unres_folded;
    stats.cbv_merged_into_storage += unres_cbv_merged;

    // Step 4c: When samplers still exceed `limits.max_samplers` (WebGPU/D3D12 hard cap = 16),
    // losslessly compact equivalent/usage-invariant `InlineSampler` bindings (exact S# state,
    // cube-only address-mode invariance, integer-LOD mipmap-filter invariance, and WebGPU 1.0
    // effective descriptor equivalence).
    stats.duplicate_bindings_folded += sampler::compact_over_limit_inline_samplers(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );

    // Step 5: Post-compaction uniform -> read-only-storage spillover (#2340) across vertex,
    // fragment, and compute stages. Iterates when post-promotion deduplication frees more storage
    // headroom while uniform buffers remain over limit.
    if !module_has_local_pointer_in_space(module, |s| s == AddressSpace::Uniform) {
        for _ in 0..4 {
            let post_counts =
                StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
            if post_counts.uniform_buffers <= limits.max_uniform_buffers
                || post_counts.storage_buffers >= limits.max_storage_buffers
            {
                break;
            }
            let promote_budget = (post_counts.uniform_buffers - limits.max_uniform_buffers)
                .min(limits.max_storage_buffers - post_counts.storage_buffers);
            let call_args = collect_call_arg_globals(module);
            let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>, usize)> = {
                let slot_index = SlotIndex::new(bindings);
                module
                    .global_variables
                    .iter()
                    .filter_map(|(h, var)| {
                        if var.space != AddressSpace::Uniform || call_args[h.index()] {
                            return None;
                        }
                        let rb = var.binding?;
                        if rb.group == RUNTIME_OWNED_GROUP {
                            return None;
                        }
                        let b_idx = slot_index.get(rb.group, rb.binding)?;
                        if bindings[b_idx].kind != "uniform"
                            || matches!(
                                bindings[b_idx].source,
                                Some(WgslBindingSource::RootConstants { .. } | WgslBindingSource::SbufStrideTable)
                            )
                        {
                            return None;
                        }
                        Some(((rb.group, rb.binding), h, b_idx))
                    })
                    .collect()
            };
            if candidates.is_empty() {
                break;
            }
            // Promote highest binding indices first for deterministic layout.
            candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let mut promoted_here = 0usize;
            for (_, h, b_idx) in candidates.into_iter().take(promote_budget) {
                module.global_variables[h].space = AddressSpace::Storage {
                    access: StorageAccess::LOAD,
                };
                bindings[b_idx].kind = "read-only-storage";
                bindings[b_idx].min_binding_size_bytes = None;
                bindings[b_idx].highest_vec4_offset = None;
                stats.uniform_promoted_to_storage += 1;
                promoted_here += 1;
            }
            if promoted_here == 0 {
                break;
            }
            let folded = deduplicate_module_bindings(module, bindings);
            stats.duplicate_bindings_folded += folded;
            if folded == 0 {
                break;
            }
        }
    }

    // Step 6: Reverse spillover — if storage buffers still exceed `limits.max_storage_buffers`
    // (or are at the ceiling while over-limit spillable storage textures need 1 SB slot for
    // `st_spill`) and uniform buffers have headroom, demote fixed-size uniform-compatible
    // `var<storage, read>` globals (and static-only promoted `cb_buf*: array<u32>` globals) back
    // to `var<uniform>`.
    let mut demoted_to_uniform = 0usize;
    let post_counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let step6_limits = if post_counts.storage_textures > limits.max_storage_textures
        && limits.max_storage_buffers > 0
        && st_spill::has_spillable_storage_texture(module, bindings)
    {
        StageBindingLimits {
            max_storage_buffers: limits.max_storage_buffers - 1,
            ..limits
        }
    } else {
        limits
    };
    if post_counts.storage_buffers > step6_limits.max_storage_buffers
        && post_counts.uniform_buffers < step6_limits.max_uniform_buffers
        && !module_has_local_pointer_in_space(module, |s| matches!(s, AddressSpace::Storage { .. }))
    {
        let demote_budget = (post_counts.storage_buffers - step6_limits.max_storage_buffers)
            .min(step6_limits.max_uniform_buffers - post_counts.uniform_buffers);
        let call_args = collect_call_arg_globals(module);
        let array_len_globals = collect_array_length_globals(module);
        let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>, usize, u32)> = {
            let slot_index = SlotIndex::new(bindings);
            module
                .global_variables
                .iter()
                .filter_map(|(h, var)| {
                    let AddressSpace::Storage { access } = var.space else {
                        return None;
                    };
                    if access != StorageAccess::LOAD
                        || call_args[h.index()]
                        || array_len_globals[h.index()]
                    {
                        return None;
                    }
                    let rb = var.binding?;
                    if rb.group == RUNTIME_OWNED_GROUP {
                        return None;
                    }
                    let vec4_count = if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty)
                    {
                        cnt
                    } else {
                        let span = is_strict_uniform_compatible_type(module, var.ty, 0)?;
                        if span == 0 || !span.is_multiple_of(16) {
                            return None;
                        }
                        span / 16
                    };
                    if vec4_count == 0 || vec4_count > 4096 {
                        return None;
                    }
                    let b_idx = slot_index.get(rb.group, rb.binding)?;
                    if bindings[b_idx].kind != "read-only-storage" {
                        return None;
                    }
                    Some(((rb.group, rb.binding), h, b_idx, vec4_count))
                })
                .collect()
        };
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, h, b_idx, vec4_count) in candidates.into_iter().take(demote_budget) {
            module.global_variables[h].space = AddressSpace::Uniform;
            bindings[b_idx].kind = "uniform";
            bindings[b_idx].min_binding_size_bytes = Some(vec4_count * 16);
            bindings[b_idx].highest_vec4_offset = Some(vec4_count - 1);
            demoted_to_uniform += 1;
        }
    }
    demoted_to_uniform +=
        demote_static_cb_buf_to_uniform(module, bindings, rt_arena, has_mesh_output, step6_limits);
    if demoted_to_uniform > 0 {
        stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);
    }

    // Step 7: Fold read-only storage textures into matching sampled textures (0 extra slots) and
    // demote remaining strictly read-only storage textures (zero writes) to sampled textures.
    let st_reduced = demote_readonly_storage_textures(module, Some(bindings), true, limits);
    if st_reduced > 0 {
        stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);
    }

    // Step 8: Lossless over-limit read-only buffer compaction (`ro_pack`, `@group(3) @binding(5)`).
    // When over-limit spillable storage textures still remain after Step 7, reserve 1 SB slot so
    // Step 9 (`st_spill`, `+1 SB`) is not starved at the SB ceiling; fall back to `limits` if the
    // reserved-SB attempt cannot pack cleanly.
    let pre_ro_counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let mut ro_pack = if pre_ro_counts.storage_textures > limits.max_storage_textures
        && limits.max_storage_buffers > 0
        && st_spill::has_spillable_storage_texture(module, bindings)
    {
        let reserved_sb_limits = StageBindingLimits {
            max_storage_buffers: limits.max_storage_buffers - 1,
            ..limits
        };
        ro_pack::pack_over_limit_readonly_buffers(
            module,
            bindings,
            rt_arena,
            has_mesh_output,
            reserved_sb_limits,
        )
        .or_else(|| {
            ro_pack::pack_over_limit_readonly_buffers(
                module,
                bindings,
                rt_arena,
                has_mesh_output,
                limits,
            )
        })
    } else {
        ro_pack::pack_over_limit_readonly_buffers(
            module,
            bindings,
            rt_arena,
            has_mesh_output,
            limits,
        )
    };

    // Step 9: Lossless over-limit write-only storage-texture spill (`st_spill`, `@group(3) @binding(6)`).
    let st_spill = st_spill::spill_over_limit_storage_textures(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );

    // Step 10: spend the storage-buffer slots left over on `ro_pack` direct alternates
    // (`@group(3) @binding(40 + j)`), so the runtime can bind large packed views instead of copying.
    if let Some(rp) = ro_pack.as_mut() {
        ro_direct::add_ro_pack_direct_alternates(
            module,
            bindings,
            rt_arena,
            has_mesh_output,
            limits,
            rp,
        );
    }

    (stats, ro_pack, st_spill)
}
