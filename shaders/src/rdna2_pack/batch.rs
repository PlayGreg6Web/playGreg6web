//! Parallel RDNA2 -> WGSL translation harness and in-memory batch `WGPK` packing.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::binding_pack::{BindingPackStats, PackBindingLimitSummary, StageBindingLimits};
use crate::convert::{ShaderStage, fnv1a_64};
use crate::dxil_reflect::sanitize_source_path;
use crate::pack::{
    PACK_ENTRY_BYTES, PACK_ENTRY_BYTES_V2, PACK_HEADER_BYTES, PackEntry, PackError, PackVersion,
    resolve_pack_layout, write_pack_with_layout_versioned,
};
use crate::rdna2::{Rdna2InferredStage, analyze_program};
use crate::rdna2_to_wgsl::{
    FssmStageMetadata, MeshOutputLayout, MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions,
    Rdna2WgslOutput, WgslBindingInfo, WgslStageParamInfo, WgslVertexInputInfo,
    mesh_compute_pack_key,
};

use super::manifest::{
    collect_missing_vs_output_pairs, collect_missing_vs_output_params,
    describe_missing_vs_output_pairs, expand_manifest_only_hashes, failure_stage_from_error,
    filter_manifest_stages_by_hashes, infer_manifest_ps_mrt_types_filtered,
    infer_manifest_rect_list_vs_ids, manifest_stage_pack_key, parse_pipeline_dump_manifest,
    prepare_manifest_stages, reject_missing_vs_output_pairs, translate_manifest_stage,
};
use super::disk_cache::{StageTranslation, translate_stage_cached};
use super::scan::{
    collect_directory_blobs_filtered, load_priority_hashes_file, override_to_stage,
    parse_filename_hint, stage_override_key,
};
use super::summary::barrier_totals;
use super::types::{
    BudgetOrder, MIN_RDNA2_BLOB_BYTES, Rdna2BlobInput, Rdna2PackEntrySummary, Rdna2PackError,
    Rdna2PackFailureSummary, Rdna2PackOptions, Rdna2PackResult, Rdna2PackSummary,
};

struct PackBuildState {
    /// All translated, Naga-validated, non-oversize unique candidates keyed by 64-bit hash.
    /// Value is `(source_order, PackEntry, Rdna2PackEntrySummary)` where `source_order` records
    /// deterministic appearance order (`manifest.json` `native_stages` first, then directory/input order).
    candidates_by_hash: BTreeMap<u64, (usize, PackEntry, Rdna2PackEntrySummary)>,
    next_source_order: usize,
    total_blobs: usize,
    skipped_or_failed: usize,
    failed: usize,
    manifest_duplicates_skipped: usize,
    skipped_oversize: usize,
    skipped_budget: usize,
    failures: Vec<Rdna2PackFailureSummary>,
}

impl PackBuildState {
    fn new() -> Self {
        Self {
            candidates_by_hash: BTreeMap::new(),
            next_source_order: 0,
            total_blobs: 0,
            skipped_or_failed: 0,
            failed: 0,
            manifest_duplicates_skipped: 0,
            skipped_oversize: 0,
            skipped_budget: 0,
            failures: Vec::new(),
        }
    }

    fn insert_translated(
        &mut self,
        hash: u64,
        source_order: usize,
        entry: PackEntry,
        entry_summary: Rdna2PackEntrySummary,
        options: &Rdna2PackOptions,
    ) {
        let wgsl_byte_len = entry.wgsl.len();
        if let Some(max_wgsl) = options.max_wgsl_bytes
            && wgsl_byte_len > max_wgsl
        {
            self.skipped_oversize += 1;
            self.skipped_or_failed += 1;
            return;
        }

        self.candidates_by_hash
            .insert(hash, (source_order, entry, entry_summary));
    }
}

pub(super) fn validate_wgpk_v1_size(
    entry_count: usize,
    total_wgsl_bytes: u64,
    largest_wgsl_bytes: usize,
) -> Result<u64, Rdna2PackError> {
    let projected_total = u64::try_from(entry_count)
        .ok()
        .and_then(|count| count.checked_mul(PACK_ENTRY_BYTES as u64))
        .and_then(|table_bytes| (PACK_HEADER_BYTES as u64).checked_add(table_bytes))
        .and_then(|data_start| data_start.checked_add(total_wgsl_bytes));

    if let Some(total) = projected_total
        && u32::try_from(entry_count).is_ok()
        && total <= u64::from(u32::MAX)
    {
        return Ok(total);
    }

    let total_desc = projected_total
        .map(|n| format!("{n} bytes"))
        .unwrap_or_else(|| "> u64::MAX bytes".to_string());
    Err(Rdna2PackError::Pack(PackError::Overflow(format!(
        "WGPK v1 pack size ({total_desc} across {entry_count} stages; total_wgsl_bytes={total_wgsl_bytes}, largest_wgsl_bytes={largest_wgsl_bytes}) exceeds u32::MAX ({} bytes); re-run with --pack-version 2 (or auto), --max-wgsl-bytes <N>, and/or --max-pack-bytes <N>",
        u32::MAX
    ))))
}

pub(super) fn validate_wgpk_size(
    pack_version: PackVersion,
    entry_count: usize,
    total_wgsl_bytes: u64,
    largest_wgsl_bytes: usize,
) -> Result<u64, Rdna2PackError> {
    if pack_version == PackVersion::V1 {
        return validate_wgpk_v1_size(entry_count, total_wgsl_bytes, largest_wgsl_bytes);
    }
    let layout = resolve_pack_layout(pack_version, entry_count, total_wgsl_bytes)
        .map_err(Rdna2PackError::Pack)?;
    Ok(layout.total_size)
}

pub(super) fn lookup_priority_rank(
    priority_rank: &HashMap<u64, usize>,
    hash: u64,
    is_mesh_compute: bool,
) -> Option<usize> {
    let direct = priority_rank.get(&hash).copied();
    let unsalted = is_mesh_compute
        .then(|| priority_rank.get(&mesh_compute_pack_key(hash)).copied())
        .flatten();
    match (direct, unsalted) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn build_pack_result(
    mut state: PackBuildState,
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    let mut priority_rank: HashMap<u64, usize> =
        HashMap::with_capacity(options.priority_hashes.len());
    for &hash in &options.priority_hashes {
        let rank = priority_rank.len();
        priority_rank.entry(hash).or_insert(rank);
    }
    let priority_hashes_requested = priority_rank.len();

    let selected_by_hash: BTreeMap<u64, (PackEntry, Rdna2PackEntrySummary)> =
        if let Some(max_pack) = options.max_pack_bytes {
            let (effective_budget, entry_record_bytes) = match options.pack_version {
                PackVersion::V1 => (max_pack.min(u64::from(u32::MAX)), PACK_ENTRY_BYTES as u64),
                PackVersion::V2 => (max_pack, PACK_ENTRY_BYTES_V2 as u64),
                PackVersion::Auto => {
                    if max_pack <= u64::from(u32::MAX) {
                        (max_pack, PACK_ENTRY_BYTES as u64)
                    } else {
                        // Only pay 24-byte v2 TOC overhead when candidates cannot fit in v1.
                        let all_wgsl: u64 = state
                            .candidates_by_hash
                            .values()
                            .fold(0u64, |acc, (_, e, _)| acc.saturating_add(e.wgsl.len() as u64));
                        let all_v1_size = (PACK_HEADER_BYTES as u64)
                            .saturating_add(
                                (state.candidates_by_hash.len() as u64)
                                    .saturating_mul(PACK_ENTRY_BYTES as u64),
                            )
                            .saturating_add(all_wgsl);
                        if all_v1_size <= u64::from(u32::MAX) {
                            (max_pack, PACK_ENTRY_BYTES as u64)
                        } else {
                            (max_pack, PACK_ENTRY_BYTES_V2 as u64)
                        }
                    }
                }
            };
            let mut priority_candidates: Vec<(
                usize,
                u64,
                usize,
                PackEntry,
                Rdna2PackEntrySummary,
            )> = Vec::new();
            let mut regular_candidates: Vec<(u64, usize, PackEntry, Rdna2PackEntrySummary)> =
                Vec::with_capacity(state.candidates_by_hash.len());

            for (hash, (source_order, entry, summary)) in state.candidates_by_hash {
                if let Some(rank) =
                    lookup_priority_rank(&priority_rank, hash, summary.mesh_output.is_some())
                {
                    priority_candidates.push((rank, hash, source_order, entry, summary));
                } else {
                    regular_candidates.push((hash, source_order, entry, summary));
                }
            }

            // Priority shaders are always selected first in priority-file order.
            priority_candidates.sort_by_key(|(rank, ..)| *rank);

            // Remaining non-priority shaders follow the configured `budget_order`.
            match options.budget_order {
                BudgetOrder::HashOrder => {
                    // Already sorted by ascending 64-bit hash from `BTreeMap`.
                }
                BudgetOrder::SmallestFirst => {
                    regular_candidates.sort_by(|a, b| {
                        a.2.wgsl
                            .len()
                            .cmp(&b.2.wgsl.len())
                            .then_with(|| a.0.cmp(&b.0))
                    });
                }
                BudgetOrder::ManifestOrder => {
                    regular_candidates
                        .sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                }
            }

            let mut current_pack_bytes = PACK_HEADER_BYTES as u64;
            let mut selected: BTreeMap<u64, (PackEntry, Rdna2PackEntrySummary)> = BTreeMap::new();

            // Phase 1: pack priority-listed shaders first in priority-file order.
            // A priority shader that exceeds remaining budget is skipped without halting smaller
            // subsequent priority or non-priority shaders.
            for (_rank, hash, _source_order, entry, summary) in priority_candidates {
                let projected = entry_record_bytes
                    .checked_add(entry.wgsl.len() as u64)
                    .and_then(|cost| current_pack_bytes.checked_add(cost));
                if let Some(next_bytes) = projected
                    && next_bytes <= effective_budget
                {
                    current_pack_bytes = next_bytes;
                    selected.insert(hash, (entry, summary));
                } else {
                    state.skipped_budget += 1;
                    state.skipped_or_failed += 1;
                }
            }

            // Phase 2: fill remaining budget with non-priority shaders according to `budget_order`.
            let mut budget_exhausted = false;
            for (hash, _source_order, entry, summary) in regular_candidates {
                let projected = entry_record_bytes
                    .checked_add(entry.wgsl.len() as u64)
                    .and_then(|cost| current_pack_bytes.checked_add(cost));
                if !budget_exhausted
                    && let Some(next_bytes) = projected
                    && next_bytes <= effective_budget
                {
                    current_pack_bytes = next_bytes;
                    selected.insert(hash, (entry, summary));
                } else {
                    // `HashOrder` stops at the first candidate exceeding the budget to preserve
                    // legacy behavior 100%; `SmallestFirst` is ordered by ascending WGSL size so
                    // no later candidate can fit either. `ManifestOrder` continues scanning so a
                    // single large early stage does not block smaller early-manifest stages.
                    if matches!(
                        options.budget_order,
                        BudgetOrder::HashOrder | BudgetOrder::SmallestFirst
                    ) {
                        budget_exhausted = true;
                    }
                    state.skipped_budget += 1;
                    state.skipped_or_failed += 1;
                }
            }

            selected
        } else {
            let mut selected: BTreeMap<u64, (PackEntry, Rdna2PackEntrySummary)> = BTreeMap::new();
            for (hash, (_source_order, entry, summary)) in state.candidates_by_hash {
                selected.insert(hash, (entry, summary));
            }
            selected
        };

    let mut entries: Vec<PackEntry> = Vec::with_capacity(selected_by_hash.len());
    let mut entry_summaries: Vec<Rdna2PackEntrySummary> =
        Vec::with_capacity(selected_by_hash.len());
    for (entry, entry_summary) in selected_by_hash.into_values() {
        entries.push(entry);
        entry_summaries.push(entry_summary);
    }

    let priority_hashes_packed = if priority_rank.is_empty() {
        0
    } else {
        entry_summaries
            .iter()
            .filter(|es| {
                lookup_priority_rank(&priority_rank, es.hash_fnv1a64, es.mesh_output.is_some())
                    .is_some()
            })
            .count()
    };

    let mut vertex_count = 0usize;
    let mut pixel_count = 0usize;
    let mut compute_count = 0usize;
    let mut mesh_compute_packed = 0usize;
    let mut largest_wgsl_bytes = 0usize;
    let mut total_wgsl_bytes = 0u64;
    for (entry, es) in entries.iter().zip(entry_summaries.iter()) {
        match entry.stage {
            ShaderStage::Vertex => vertex_count += 1,
            ShaderStage::Fragment => pixel_count += 1,
            ShaderStage::Compute => {
                compute_count += 1;
                if es.mesh_output.is_some() {
                    mesh_compute_packed += 1;
                }
            }
        }
        let wgsl_len = entry.wgsl.len();
        if wgsl_len > largest_wgsl_bytes {
            largest_wgsl_bytes = wgsl_len;
        }
        total_wgsl_bytes = total_wgsl_bytes
            .checked_add(wgsl_len as u64)
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow(
                    "total WGSL payload bytes overflows u64".to_string(),
                ))
            })?;
    }

    let expected_pack_bytes = validate_wgpk_size(
        options.pack_version,
        entries.len(),
        total_wgsl_bytes,
        largest_wgsl_bytes,
    )?;

    let written =
        write_pack_with_layout_versioned(&entries, options.pack_flags, options.pack_version)
            .map_err(|err| match err {
                PackError::Overflow(_) if options.pack_version == PackVersion::V1 => {
                    Rdna2PackError::Pack(PackError::Overflow(format!(
                        "WGPK v1 pack size (total_wgsl_bytes={total_wgsl_bytes}, largest_wgsl_bytes={largest_wgsl_bytes}, entries={}) exceeds u32::MAX ({} bytes); re-run with --pack-version 2 (or auto), --max-wgsl-bytes <N>, and/or --max-pack-bytes <N>",
                        entries.len(),
                        u32::MAX
                    )))
                }
                other => Rdna2PackError::Pack(other),
            })?;
    debug_assert_eq!(expected_pack_bytes, written.bytes.len() as u64);

    let mut binding_limits = PackBindingLimitSummary::default();
    let d3d12_limits = StageBindingLimits::webgpu_d3d12();
    for es in &entry_summaries {
        binding_limits.record_wgsl_stage(
            &es.bindings,
            es.rt_arena,
            es.mesh_output.is_some(),
            es.binding_pack,
            d3d12_limits,
        );
    }

    let (barrier_split_stages, barrier_unproven_stages, barriers_dropped) =
        barrier_totals(&entry_summaries);
    let summary = Rdna2PackSummary {
        pack_version: written.version,
        total_blobs: state.total_blobs,
        translated_ok: entries.len(),
        skipped_or_failed: state.skipped_or_failed,
        failed: state.failed,
        manifest_duplicates_skipped: state.manifest_duplicates_skipped,
        budget_order: options.budget_order,
        skipped_oversize: state.skipped_oversize,
        skipped_budget: state.skipped_budget,
        omitted_by_budget: state.skipped_budget,
        priority_hashes_requested,
        priority_hashes_packed,
        largest_wgsl_bytes,
        total_wgsl_bytes,
        vertex_count,
        pixel_count,
        compute_count,
        vertex_packed: vertex_count,
        fragment_packed: pixel_count,
        compute_packed: compute_count,
        mesh_compute_packed,
        barrier_split_stages,
        barrier_unproven_stages,
        barriers_dropped,
        pack_bytes: written.bytes.len(),
        binding_limits,
        entries: entry_summaries,
        failures: state.failures,
    };

    Ok(Rdna2PackResult {
        pack_bytes: written.bytes,
        entries,
        summary,
    })
}

fn write_pack_bytes_to_file(out_path: &Path, pack_bytes: &[u8]) -> Result<(), Rdna2PackError> {
    let out_label = sanitize_source_path(out_path, None);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            Rdna2PackError::Io(format!(
                "failed to create output directory for '{out_label}': {}",
                err.kind()
            ))
        })?;
    }
    fs::write(out_path, pack_bytes).map_err(|err| {
        Rdna2PackError::Io(format!(
            "failed to write WGPK pack '{out_label}': {}",
            err.kind()
        ))
    })?;
    Ok(())
}

#[derive(Debug, Clone)]
pub(super) struct TranslatedStageData {
    pub(super) stage: ShaderStage,
    pub(super) wgsl: String,
    pub(super) entry_point: String,
    pub(super) naga_validated: bool,
    pub(super) translated_op_count: usize,
    pub(super) unsupported_op_count: usize,
    pub(super) vertex_input_mode: String,
    pub(super) bindings: Vec<WgslBindingInfo>,
    pub(super) vertex_inputs: Vec<WgslVertexInputInfo>,
    pub(super) input_locations: Vec<u32>,
    pub(super) active_input_locations: Vec<u32>,
    pub(super) output_locations: Vec<u32>,
    pub(super) vs_outputs: Vec<WgslStageParamInfo>,
    pub(super) ps_inputs: Vec<WgslStageParamInfo>,
    pub(super) mesh_output: Option<MeshOutputLayout>,
    pub(super) rt_arena: bool,
    pub(super) address_sources: Vec<crate::reflect::RtAddressSource>,
    pub(super) ro_pack: Option<crate::reflect::StageRoPack>,
    pub(super) st_spill: Option<crate::reflect::StageStSpill>,
    pub(super) sbuf_strides: Option<crate::reflect::StageSbufStrides>,
    pub(super) dyn_heap: Option<crate::rdna2_to_wgsl::StageDynHeap>,
    pub(super) rt_prelude_version: Option<u32>,
    pub(super) bvh_ops: u32,
    pub(super) raw_address: bool,
    pub(super) atomic64: bool,
    pub(super) rect_list_expanded: bool,
    pub(super) binding_pack: BindingPackStats,
    pub(super) barriers_split: usize,
    pub(super) barriers_dropped: usize,
}

impl TranslatedStageData {
    pub(super) fn from_output(output: Rdna2WgslOutput) -> Self {
        Self {
            stage: output.stage,
            wgsl: output.wgsl,
            entry_point: output.entry_point,
            naga_validated: output.naga_validated,
            translated_op_count: output.translated_op_count,
            unsupported_op_count: output.unsupported_op_count,
            vertex_input_mode: output.binding_summary.vertex_input_mode,
            bindings: output.bindings,
            vertex_inputs: output.vertex_inputs,
            input_locations: output.binding_summary.fragment_input_locations,
            active_input_locations: output.active_fragment_input_locations,
            output_locations: output.binding_summary.output_locations,
            vs_outputs: output.vs_outputs,
            ps_inputs: output.ps_inputs,
            mesh_output: output.mesh_output,
            rt_arena: output.rt_arena,
            address_sources: output.address_sources,
            ro_pack: output.ro_pack,
            st_spill: output.st_spill,
            sbuf_strides: output.sbuf_strides,
            dyn_heap: output.dyn_heap,
            rt_prelude_version: output.rt_prelude_version,
            bvh_ops: output.bvh_ops,
            raw_address: output.raw_address,
            atomic64: output.atomic64,
            rect_list_expanded: output.rect_list_expanded,
            binding_pack: output.binding_pack,
            barriers_split: output.barriers_split,
            barriers_dropped: output.barriers_dropped,
        }
    }

    pub(super) fn into_pack_parts(self, hash: u64) -> (PackEntry, Rdna2PackEntrySummary) {
        let wgsl_byte_len = self.wgsl.len();
        let entry = PackEntry {
            hash,
            stage: self.stage,
            wgsl: self.wgsl,
        };
        let summary = Rdna2PackEntrySummary {
            hash_fnv1a64: hash,
            stage: self.stage,
            entry_point: self.entry_point,
            naga_validated: self.naga_validated,
            translated_op_count: self.translated_op_count,
            unsupported_op_count: self.unsupported_op_count,
            wgsl_byte_len,
            vertex_input_mode: self.vertex_input_mode,
            bindings: self.bindings,
            vertex_inputs: self.vertex_inputs,
            vs_outputs: self.vs_outputs,
            ps_inputs: self.ps_inputs,
            mesh_output: self.mesh_output,
            rt_arena: self.rt_arena,
            address_sources: self.address_sources,
            ro_pack: self.ro_pack,
            st_spill: self.st_spill,
            sbuf_strides: self.sbuf_strides,
            dyn_heap: self.dyn_heap,
            rt_prelude_version: self.rt_prelude_version,
            bvh_ops: self.bvh_ops,
            raw_address: self.raw_address,
            atomic64: self.atomic64,
            rect_list_expanded: self.rect_list_expanded,
            binding_pack: self.binding_pack,
            barriers_split: self.barriers_split,
            barriers_dropped: self.barriers_dropped,
        };
        (entry, summary)
    }

    /// Build a sanitized entry summary by cloning only small reflection metadata fields
    /// (never clones the potentially multi-MiB `wgsl` payload `String`).
    pub(super) fn to_entry_summary(&self, hash: u64) -> Rdna2PackEntrySummary {
        Rdna2PackEntrySummary {
            hash_fnv1a64: hash,
            stage: self.stage,
            entry_point: self.entry_point.clone(),
            naga_validated: self.naga_validated,
            translated_op_count: self.translated_op_count,
            unsupported_op_count: self.unsupported_op_count,
            wgsl_byte_len: self.wgsl.len(),
            vertex_input_mode: self.vertex_input_mode.clone(),
            bindings: self.bindings.clone(),
            vertex_inputs: self.vertex_inputs.clone(),
            vs_outputs: self.vs_outputs.clone(),
            ps_inputs: self.ps_inputs.clone(),
            mesh_output: self.mesh_output,
            rt_arena: self.rt_arena,
            address_sources: self.address_sources.clone(),
            ro_pack: self.ro_pack.clone(),
            st_spill: self.st_spill.clone(),
            sbuf_strides: self.sbuf_strides.clone(),
            dyn_heap: self.dyn_heap.clone(),
            rt_prelude_version: self.rt_prelude_version,
            bvh_ops: self.bvh_ops,
            raw_address: self.raw_address,
            atomic64: self.atomic64,
            rect_list_expanded: self.rect_list_expanded,
            binding_pack: self.binding_pack,
            barriers_split: self.barriers_split,
            barriers_dropped: self.barriers_dropped,
        }
    }
}

pub(super) enum TranslatedStageOutcome {
    Translated(Box<TranslatedStageData>),
    Oversize {
        is_mesh: bool,
    },
    Failed {
        error: Option<Rdna2PackError>,
        reason: String,
    },
}

/// Execute `translate_one` across up to `jobs` worker threads using dynamic `AtomicUsize`
/// work-stealing and collect outcomes into a pre-allocated indexed `Vec<Option<R>>` so callers
/// can aggregate results in exact deterministic input order.
///
/// When `should_abort(&outcome)` returns `true` at index `k`, workers stop picking up indices
/// `>= k` while guaranteeing every index `< k` (and `k` itself) still completes.
pub(super) fn run_parallel_indexed<T, R, F, P>(
    items: &[T],
    jobs: usize,
    translate_one: F,
    should_abort: P,
) -> Vec<Option<R>>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
    P: Fn(&R) -> bool + Sync,
{
    let count = items.len();
    if count == 0 {
        return Vec::new();
    }

    let worker_count = jobs.clamp(1, count);
    let mut slots: Vec<Option<R>> = std::iter::repeat_with(|| None).take(count).collect();
    if worker_count <= 1 {
        for (idx, item) in items.iter().enumerate() {
            let outcome = translate_one(idx, item);
            let abort = should_abort(&outcome);
            slots[idx] = Some(outcome);
            if abort {
                break;
            }
        }
        return slots;
    }

    let next_idx = AtomicUsize::new(0);
    let abort_index = AtomicUsize::new(usize::MAX);

    let per_worker_cap = count.div_ceil(worker_count);
    let all_batches: Vec<Vec<(usize, R)>> = thread::scope(|scope| {
        let worker = || {
            let mut local = Vec::with_capacity(per_worker_cap);
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= count || idx >= abort_index.load(Ordering::Relaxed) {
                    break;
                }
                let outcome = translate_one(idx, &items[idx]);
                if should_abort(&outcome) {
                    abort_index.fetch_min(idx, Ordering::Relaxed);
                }
                local.push((idx, outcome));
            }
            local
        };

        let mut handles = Vec::with_capacity(worker_count - 1);
        for _ in 0..(worker_count - 1) {
            handles.push(scope.spawn(worker));
        }

        // Calling thread participates as worker #0 to avoid leaving it idle.
        let main_batch = worker();

        let mut batches = Vec::with_capacity(worker_count);
        batches.push(main_batch);
        for handle in handles {
            match handle.join() {
                Ok(batch) => batches.push(batch),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        batches
    });

    for batch in all_batches {
        for (idx, outcome) in batch {
            slots[idx] = Some(outcome);
        }
    }

    slots
}

pub(super) struct BlobCandidate<'a> {
    pub(super) blob: &'a Rdna2BlobInput,
    pub(super) source_order: usize,
    pub(super) stage: Rdna2StageOverride,
    pub(super) explicit_hash: Option<u64>,
    pub(super) base_hash: u64,
}

impl BlobCandidate<'_> {
    pub(super) fn pack_key(&self, translated_is_mesh: bool) -> u64 {
        if self.stage == Rdna2StageOverride::Mesh || translated_is_mesh {
            mesh_compute_pack_key(self.base_hash)
        } else {
            self.base_hash
        }
    }
}

pub(super) struct BlobTranslateTask<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) stage: Rdna2StageOverride,
    pub(super) fssm_meta: Option<&'a FssmStageMetadata>,
    pub(super) ps_mrt_types: &'a BTreeMap<u8, MrtOutputType>,
    pub(super) extra_vs_output_params: &'a BTreeSet<u8>,
}

pub(super) fn translate_blob_task(
    task: &BlobTranslateTask<'_>,
    options: &Rdna2PackOptions,
) -> TranslatedStageOutcome {
    let ps_mrt_types = if !task.ps_mrt_types.is_empty() {
        task.ps_mrt_types.clone()
    } else {
        options.translate.ps_mrt_types.clone()
    };
    let extra_vs_output_params = if !task.extra_vs_output_params.is_empty() {
        task.extra_vs_output_params.clone()
    } else {
        options.translate.extra_vs_output_params.clone()
    };
    let translate_opts = Rdna2TranslateOptions {
        stage: task.stage,
        entry_point: options.translate.entry_point.clone(),
        min_cbv_vec4_count: options.translate.min_cbv_vec4_count,
        workgroup_size: options.translate.workgroup_size,
        workgroup_id_sgpr_base: options.translate.workgroup_id_sgpr_base,
        preserve_fragment_interpolation: options.translate.preserve_fragment_interpolation,
        fssm_meta: task
            .fssm_meta
            .cloned()
            .or_else(|| options.translate.fssm_meta.clone()),
        wave_emul_mode: options.translate.wave_emul_mode,
        strict_barrier_uniformity: options.translate.strict_barrier_uniformity,
        tint_robust_indexing: options.translate.tint_robust_indexing,
        bisect: options.translate.bisect.clone(),
        expand_rect_list: options.translate.expand_rect_list,
        dyn_heap: options.translate.dyn_heap,
        ps_mrt_types,
        tex_component_types: options.translate.tex_component_types.clone(),
        tex_component_types_by_source: options.translate.tex_component_types_by_source.clone(),
        storage_tex_formats: options.translate.storage_tex_formats.clone(),
        storage_tex_formats_by_source: options.translate.storage_tex_formats_by_source.clone(),
        srv_swizzles: options.translate.srv_swizzles.clone(),
        extra_vs_output_params,
    };
    let content_hash = (!options.sample_type_hints.is_empty()
        || !options.storage_format_hints.is_empty()
        || !options.swizzle_hints.is_empty())
    .then(|| fnv1a_64(task.bytes));
    let sample_hinted = content_hash.and_then(|h| options.sample_type_hints.for_hash(h));
    let storage_hinted = content_hash.and_then(|h| options.storage_format_hints.for_hash(h));
    let swizzle_hinted = content_hash.and_then(|h| options.swizzle_hints.get(&h));

    match translate_stage_cached(
        options.shader_cache.as_deref(),
        task.bytes,
        &translate_opts,
        sample_hinted,
        storage_hinted,
        swizzle_hinted,
        options.hint_tracker.as_deref(),
        options.strict_hints,
    ) {
        StageTranslation::Validated(data) => {
            if let Some(max_wgsl) = options.max_wgsl_bytes
                && data.wgsl.len() > max_wgsl
            {
                TranslatedStageOutcome::Oversize {
                    is_mesh: data.mesh_output.is_some(),
                }
            } else {
                TranslatedStageOutcome::Translated(data)
            }
        }
        StageTranslation::NotValidated => TranslatedStageOutcome::Failed {
            error: None,
            reason: "translated WGSL did not pass Naga validation".to_string(),
        },
        StageTranslation::Error(err) => TranslatedStageOutcome::Failed {
            error: None,
            reason: format!("RDNA2->WGSL translation failed: {err}"),
        },
    }
}

/// Read and parse an `--only-hashes-file` allowlist from disk using the same sanitized
/// hex-hash syntax as `--priority-hashes` (optional `0x` prefix, 16 hex digits, `#` comments).
pub fn load_only_hashes_file(path: &Path) -> Result<BTreeSet<u64>, Rdna2PackError> {
    load_priority_hashes_file(path).map(|hashes| hashes.into_iter().collect())
}

pub(super) fn matches_only_hashes(
    only: &BTreeSet<u64>,
    base_hash: u64,
    stage: Rdna2StageOverride,
) -> bool {
    if only.contains(&base_hash) {
        return true;
    }
    if stage != Rdna2StageOverride::Pixel {
        return only.contains(&mesh_compute_pack_key(base_hash));
    }
    false
}

pub(super) fn find_already_packed_key<V>(
    candidates_by_hash: &BTreeMap<u64, V>,
    bytes: &[u8],
    stage: Rdna2StageOverride,
    base_hash: u64,
) -> Option<u64> {
    if candidates_by_hash.is_empty() {
        return None;
    }
    match stage {
        Rdna2StageOverride::Mesh => {
            let key = mesh_compute_pack_key(base_hash);
            candidates_by_hash.contains_key(&key).then_some(key)
        }
        Rdna2StageOverride::Vertex | Rdna2StageOverride::Pixel | Rdna2StageOverride::Compute => {
            candidates_by_hash
                .contains_key(&base_hash)
                .then_some(base_hash)
        }
        Rdna2StageOverride::Auto => {
            let mesh_key = mesh_compute_pack_key(base_hash);
            let has_base = candidates_by_hash.contains_key(&base_hash);
            let has_mesh = candidates_by_hash.contains_key(&mesh_key);
            if !has_base && !has_mesh {
                return None;
            }
            if analyze_program(bytes).inferred_stage == Rdna2InferredStage::Mesh {
                has_mesh.then_some(mesh_key)
            } else {
                has_base.then_some(base_hash)
            }
        }
    }
}

pub(super) enum BlobWorkKind {
    TooShort,
    AlreadyPacked(u64),
    Translate(usize),
}

/// Filter `blobs` against `options.only_hashes` (without hashing blobs that already carry an
/// explicit/filename hash) and sort the surviving indices deterministically by
/// `(name, bytes.len(), bytes)`.
pub(super) fn collect_sorted_matching_blob_indices(
    blobs: &[Rdna2BlobInput],
    options: &Rdna2PackOptions,
) -> Vec<usize> {
    let mut order: Vec<usize> = match options.only_hashes.as_ref() {
        Some(only) if only.is_empty() => return Vec::new(),
        Some(only) => (0..blobs.len())
            .filter(|&idx| {
                let blob = &blobs[idx];
                let hint = parse_filename_hint(&blob.name);
                let stage = if blob.stage_override != Rdna2StageOverride::Auto {
                    blob.stage_override
                } else if hint.stage != Rdna2StageOverride::Auto {
                    hint.stage
                } else {
                    options.translate.stage
                };
                let base_hash = blob
                    .hash_override
                    .or(hint.hash)
                    .unwrap_or_else(|| fnv1a_64(&blob.bytes));
                matches_only_hashes(only, base_hash, stage)
            })
            .collect(),
        None => (0..blobs.len()).collect(),
    };
    order.sort_unstable_by(|&a, &b| {
        blobs[a]
            .name
            .cmp(&blobs[b].name)
            .then_with(|| blobs[a].bytes.len().cmp(&blobs[b].bytes.len()))
            .then_with(|| blobs[a].bytes.cmp(&blobs[b].bytes))
    });
    order
}

fn pack_blobs_into_map(
    blobs: &[Rdna2BlobInput],
    options: &Rdna2PackOptions,
    state: &mut PackBuildState,
) {
    let source_order_base = state.next_source_order;
    state.next_source_order = state.next_source_order.saturating_add(blobs.len());

    // Filter against `--only-hashes-file` before sorting so non-matching blobs skip sorting and
    // redundant FNV-1a hashing while keeping deterministic tie-breaking and `source_order`.
    let order = collect_sorted_matching_blob_indices(blobs, options);
    if order.is_empty() {
        return;
    }

    // Collect candidates in deterministic order and deduplicate identical `(bytes, stage)`
    // translation inputs so duplicate shader blobs are translated at most once.
    let mut candidates: Vec<(BlobCandidate<'_>, BlobWorkKind)> = Vec::with_capacity(order.len());
    let mut unique_tasks: Vec<BlobTranslateTask<'_>> = Vec::new();
    let mut task_uses: Vec<usize> = Vec::new();
    let mut dedup_map: HashMap<(u64, u8), Vec<usize>> = HashMap::with_capacity(order.len());

    for idx in order {
        let blob = &blobs[idx];
        let hint = parse_filename_hint(&blob.name);
        let stage = if blob.stage_override != Rdna2StageOverride::Auto {
            blob.stage_override
        } else if hint.stage != Rdna2StageOverride::Auto {
            hint.stage
        } else {
            options.translate.stage
        };
        let explicit_hash = blob.hash_override.or(hint.hash);
        let mut cached_content_hash: Option<u64> = None;
        let base_hash = match explicit_hash {
            Some(h) => h,
            None => {
                let h = fnv1a_64(&blob.bytes);
                cached_content_hash = Some(h);
                h
            }
        };

        let work = if blob.bytes.len() < MIN_RDNA2_BLOB_BYTES {
            BlobWorkKind::TooShort
        } else if let Some(existing_key) =
            find_already_packed_key(&state.candidates_by_hash, &blob.bytes, stage, base_hash)
        {
            // Already translated and packed with manifest precedence: avoid redundant re-translation.
            BlobWorkKind::AlreadyPacked(existing_key)
        } else {
            let content_hash = cached_content_hash.unwrap_or_else(|| fnv1a_64(&blob.bytes));
            let key = (content_hash, stage_override_key(stage));
            let bucket = dedup_map.entry(key).or_default();
            let existing = bucket.iter().copied().find(|&task_idx| {
                unique_tasks[task_idx].bytes == blob.bytes.as_slice()
                    && unique_tasks[task_idx].fssm_meta == blob.fssm_meta.as_ref()
                    && unique_tasks[task_idx].ps_mrt_types == &blob.ps_mrt_types
                    && unique_tasks[task_idx].extra_vs_output_params
                        == &blob.extra_vs_output_params
            });
            let assigned = match existing {
                Some(task_idx) => task_idx,
                None => {
                    let task_idx = unique_tasks.len();
                    unique_tasks.push(BlobTranslateTask {
                        bytes: &blob.bytes,
                        stage,
                        fssm_meta: blob.fssm_meta.as_ref(),
                        ps_mrt_types: &blob.ps_mrt_types,
                        extra_vs_output_params: &blob.extra_vs_output_params,
                    });
                    task_uses.push(0);
                    bucket.push(task_idx);
                    task_idx
                }
            };
            task_uses[assigned] += 1;
            BlobWorkKind::Translate(assigned)
        };

        candidates.push((
            BlobCandidate {
                blob,
                source_order: source_order_base.saturating_add(idx),
                stage,
                explicit_hash,
                base_hash,
            },
            work,
        ));
    }

    state.total_blobs += candidates.len();

    let mut outcomes: Vec<Option<TranslatedStageOutcome>> = run_parallel_indexed(
        &unique_tasks,
        options.effective_jobs(),
        |_idx, task| translate_blob_task(task, options),
        |_| false,
    );

    for (candidate, work) in candidates {
        let work_idx = match work {
            BlobWorkKind::TooShort => {
                state.skipped_or_failed += 1;
                state.failed += 1;
                state.failures.push(Rdna2PackFailureSummary {
                    code_identity: candidate.explicit_hash,
                    stage: override_to_stage(candidate.stage),
                    reason: format!(
                        "RDNA2 blob too short ({} bytes, minimum {MIN_RDNA2_BLOB_BYTES})",
                        candidate.blob.bytes.len()
                    ),
                });
                continue;
            }
            BlobWorkKind::AlreadyPacked(final_hash) => {
                if let Some(existing) = state.candidates_by_hash.get_mut(&final_hash) {
                    existing.0 = existing.0.min(candidate.source_order);
                }
                state.skipped_or_failed += 1;
                continue;
            }
            BlobWorkKind::Translate(i) => i,
        };

        task_uses[work_idx] = task_uses[work_idx].saturating_sub(1);
        let remaining_uses = task_uses[work_idx];

        match outcomes[work_idx].as_ref() {
            Some(TranslatedStageOutcome::Failed { reason, .. }) => {
                state.skipped_or_failed += 1;
                state.failed += 1;
                state.failures.push(Rdna2PackFailureSummary {
                    code_identity: Some(candidate.pack_key(false)),
                    stage: override_to_stage(candidate.stage),
                    reason: reason.clone(),
                });
            }
            Some(TranslatedStageOutcome::Oversize { is_mesh }) => {
                let final_hash = candidate.pack_key(*is_mesh);
                if state.candidates_by_hash.contains_key(&final_hash) {
                    state.skipped_or_failed += 1;
                } else {
                    state.skipped_oversize += 1;
                    state.skipped_or_failed += 1;
                }
            }
            Some(TranslatedStageOutcome::Translated(peek)) => {
                let final_hash = candidate.pack_key(peek.mesh_output.is_some());
                if let Some(existing) = state.candidates_by_hash.get_mut(&final_hash) {
                    existing.0 = existing.0.min(candidate.source_order);
                    state.skipped_or_failed += 1;
                    continue;
                }
                let data = if remaining_uses == 0 {
                    match outcomes[work_idx].take() {
                        Some(TranslatedStageOutcome::Translated(d)) => *d,
                        _ => unreachable!(),
                    }
                } else {
                    match outcomes[work_idx].as_ref() {
                        Some(TranslatedStageOutcome::Translated(d)) => (**d).clone(),
                        _ => unreachable!(),
                    }
                };
                let (entry, entry_summary) = data.into_pack_parts(final_hash);
                state.insert_translated(
                    final_hash,
                    candidate.source_order,
                    entry,
                    entry_summary,
                    options,
                );
            }
            None => unreachable!("all blob translation tasks must produce an outcome"),
        }
    }
}

/// Translate and deterministically pack an in-memory slice of raw RDNA2 shader blobs into a
/// `WGPK` v1 `.wgsl.pack` archive.
///
/// Every shader is unconditionally translated and validated by Naga via
/// [`translate_rdna2_to_wgsl`](crate::rdna2_to_wgsl::translate_rdna2_to_wgsl). Blobs shorter than [`MIN_RDNA2_BLOB_BYTES`], blobs whose
/// translation fails, or blobs colliding on an already-packed hash are counted in
/// `summary.skipped_or_failed` without panicking.
///
/// Entries in the resulting `WGPK` binary are deterministically sorted by ascending `u64` hash.
pub fn pack_rdna2_blobs(
    blobs: &[Rdna2BlobInput],
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    let mut state = PackBuildState::new();
    pack_blobs_into_map(blobs, options, &mut state);
    build_pack_result(state, options)
}

/// Scan `input_dir` for raw RDNA2 shader blobs (`*.bin`, `*.rdna2`, `*.shader`),
/// translate every blob via [`translate_rdna2_to_wgsl`](crate::rdna2_to_wgsl::translate_rdna2_to_wgsl), and build a deterministic
/// `WGPK` v1 `.wgsl.pack` archive in memory.
///
/// Non-files and symlinks resolving outside `input_dir` are safely ignored.
pub fn pack_rdna2_directory(
    input_dir: &Path,
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    let (blobs, read_failures) = collect_directory_blobs_filtered(
        input_dir,
        options.only_hashes.as_ref(),
        options.translate.stage,
    )?;

    let mut result = pack_rdna2_blobs(&blobs, options)?;
    if read_failures > 0 {
        result.summary.total_blobs += read_failures;
        result.summary.skipped_or_failed += read_failures;
        result.summary.failed += read_failures;
    }
    Ok(result)
}

/// Convenience helper that runs [`pack_rdna2_directory`] and writes the resulting
/// `WGPK` v1 `.wgsl.pack` bytes to `out_path` (creating parent directories if needed).
pub fn pack_rdna2_directory_to_file(
    input_dir: &Path,
    out_path: &Path,
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    let result = pack_rdna2_directory(input_dir, options)?;
    write_pack_bytes_to_file(out_path, &result.pack_bytes)?;
    Ok(result)
}

fn pack_manifest_into_map(
    manifest_path: &Path,
    options: &Rdna2PackOptions,
    state: &mut PackBuildState,
) -> Result<(), Rdna2PackError> {
    let manifest_label = sanitize_source_path(manifest_path, None);
    let meta = fs::metadata(manifest_path).map_err(|_| {
        Rdna2PackError::InvalidManifest(format!(
            "manifest '{}' does not exist or is unreadable",
            manifest_label
        ))
    })?;
    if !meta.is_file() {
        return Err(Rdna2PackError::InvalidManifest(format!(
            "'{}' is not a regular file",
            manifest_label
        )));
    }

    let json_text = fs::read_to_string(manifest_path).map_err(|err| {
        Rdna2PackError::Io(format!(
            "failed to read manifest '{manifest_label}': {}",
            err.kind()
        ))
    })?;
    let manifest = parse_pipeline_dump_manifest(&json_text)?;

    let parent_dir = match manifest_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let canonical_parent = fs::canonicalize(parent_dir).map_err(|_| {
        Rdna2PackError::Io(format!(
            "failed to resolve parent directory of manifest '{manifest_label}'"
        ))
    })?;

    let expanded_only = options
        .only_hashes
        .as_ref()
        .map(|requested| expand_manifest_only_hashes(&manifest, requested));

    let inferred_ps_mrt_map =
        infer_manifest_ps_mrt_types_filtered(&manifest, &canonical_parent, expanded_only.as_ref());
    let rect_list_vs_ids = infer_manifest_rect_list_vs_ids(&manifest);

    let (mut unique_stages, duplicates_skipped) =
        prepare_manifest_stages(&manifest, &mut state.next_source_order);
    if let Some(ref allowed) = expanded_only {
        unique_stages = filter_manifest_stages_by_hashes(unique_stages, allowed);
    }
    state.manifest_duplicates_skipped += duplicates_skipped;
    state.total_blobs += unique_stages.len();

    let mut outcomes: Vec<Option<TranslatedStageOutcome>> = run_parallel_indexed(
        &unique_stages,
        options.effective_jobs(),
        |_idx, prepared| {
            let ps_mrt = if prepared.entry.stage == ShaderStage::Fragment {
                inferred_ps_mrt_map.get(&prepared.entry.code_identity)
            } else {
                None
            };
            let expand_rect_list = prepared.entry.stage == ShaderStage::Vertex
                && !prepared.entry.is_mesh
                && rect_list_vs_ids.contains(&prepared.entry.code_identity);
            translate_manifest_stage(
                &prepared.entry,
                &canonical_parent,
                options,
                ps_mrt,
                None,
                prepared.allow_mesh_auto_promote,
                expand_rect_list,
            )
        },
        |outcome| {
            !options.best_effort && matches!(outcome, TranslatedStageOutcome::Failed { .. })
        },
    );

    // Live missing values cannot be reconstructed by synthesizing zero-filled outputs. Strict mode
    // rejects the manifest listing every offending pair; best-effort records each offending VS as
    // a failed stage and keeps packing.
    let required_pairs =
        collect_missing_vs_output_pairs(&manifest, &unique_stages, &outcomes, true);
    if options.best_effort {
        let reasons = describe_missing_vs_output_pairs(&required_pairs);
        for (idx, prepared) in unique_stages.iter().enumerate() {
            let Some(reason) = reasons.get(&prepared.entry.code_identity) else {
                continue;
            };
            if matches!(
                outcomes[idx].as_ref(),
                Some(TranslatedStageOutcome::Translated(d))
                    if d.stage == ShaderStage::Vertex && d.mesh_output.is_none()
            ) {
                outcomes[idx] = Some(TranslatedStageOutcome::Failed {
                    error: Some(Rdna2PackError::ShaderFailed {
                        code_identity: Some(prepared.entry.code_identity),
                        stage: Some(ShaderStage::Vertex),
                        reason: reason.clone(),
                    }),
                    reason: reason.clone(),
                });
            }
        }
    } else {
        reject_missing_vs_output_pairs(&required_pairs)?;
    }

    // Keep the upstream interface-only filler path for declared but statically unused inputs.
    // WebGPU still requires matching declarations even when the fragment never reads a member.
    let missing_vs_params =
        collect_missing_vs_output_params(&manifest, &unique_stages, &outcomes, false);
    if !missing_vs_params.is_empty() {
        let patch_targets: Vec<(usize, &super::manifest::PreparedManifestStage, &BTreeSet<u8>)> =
            unique_stages
                .iter()
                .enumerate()
                .filter_map(|(idx, prepared)| {
                    if !matches!(
                        outcomes[idx].as_ref(),
                        Some(TranslatedStageOutcome::Translated(d))
                            if d.stage == ShaderStage::Vertex && d.mesh_output.is_none()
                    ) {
                        return None;
                    }
                    missing_vs_params
                        .get(&prepared.entry.code_identity)
                        .map(|extra| (idx, prepared, extra))
                })
                .collect();

        let patched_outcomes = run_parallel_indexed(
            &patch_targets,
            options.effective_jobs(),
            |_i, &(_, prepared, extra_params)| {
                let expand_rect_list = prepared.entry.stage == ShaderStage::Vertex
                    && !prepared.entry.is_mesh
                    && rect_list_vs_ids.contains(&prepared.entry.code_identity);
                translate_manifest_stage(
                    &prepared.entry,
                    &canonical_parent,
                    options,
                    None,
                    Some(extra_params),
                    false,
                    expand_rect_list,
                )
            },
            |_| false,
        );
        for (&(idx, _, _), patched_opt) in patch_targets.iter().zip(patched_outcomes.into_iter()) {
            if let Some(patched @ TranslatedStageOutcome::Translated(_)) = patched_opt {
                outcomes[idx] = Some(patched);
            }
        }
    }

    for (prepared, outcome_opt) in unique_stages.into_iter().zip(outcomes.into_iter()) {
        let source_order = prepared.source_order;
        let entry = prepared.entry;
        match outcome_opt.expect("manifest stage before strict abort must have an outcome") {
            TranslatedStageOutcome::Failed { error, reason } => {
                if options.best_effort {
                    state.skipped_or_failed += 1;
                    state.failed += 1;
                    state.failures.push(Rdna2PackFailureSummary {
                        code_identity: Some(entry.code_identity),
                        stage: Some(failure_stage_from_error(error.as_ref(), entry.stage)),
                        reason,
                    });
                } else {
                    return Err(
                        error.expect("manifest stage failure must include Rdna2PackError")
                    );
                }
            }
            TranslatedStageOutcome::Oversize { is_mesh } => {
                let pack_key = manifest_stage_pack_key(&entry, is_mesh);
                if state.candidates_by_hash.contains_key(&pack_key) {
                    state.manifest_duplicates_skipped += 1;
                } else {
                    state.skipped_oversize += 1;
                    state.skipped_or_failed += 1;
                }
            }
            TranslatedStageOutcome::Translated(data) => {
                let pack_key = manifest_stage_pack_key(&entry, data.mesh_output.is_some());
                if let Some(existing) = state.candidates_by_hash.get_mut(&pack_key) {
                    existing.0 = existing.0.min(source_order);
                    state.manifest_duplicates_skipped += 1;
                    continue;
                }
                let (pack_entry, entry_summary) = data.into_pack_parts(pack_key);
                state.insert_translated(
                    pack_key,
                    source_order,
                    pack_entry,
                    entry_summary,
                    options,
                );
            }
        }
    }

    Ok(())
}

/// Pack RDNA2 shaders directly from a `playgta6-pipeline-dump` `manifest.json` (`native_stages`).
///
/// Deduplicates entries by `code_identity`, verifies whole-file FNV-1a 64 hashes against
/// `code_identity`, passes explicit `ShaderStage` (`Vertex` / `Fragment` / `Compute`) into
/// [`translate_rdna2_to_wgsl`](crate::rdna2_to_wgsl::translate_rdna2_to_wgsl), and builds a deterministic `WGPK` v1 `.wgsl.pack` archive.
///
/// In strict mode (`options.best_effort == false`), any missing file, escaping symlink, FNV-1a
/// mismatch, short blob, or translation/Naga failure returns an error. When
/// `options.best_effort == true`, individual failing shaders are skipped and recorded in
/// `summary.failures`. A vertex shader that lacks outputs read by a statically accessed input of a
/// paired fragment shader fails the whole manifest in strict mode (the error lists every
/// offending pair) and is recorded as a failed vertex stage in best-effort mode; unused interface
/// declarations retain compatibility filler.
pub fn pack_rdna2_manifest(
    manifest_path: &Path,
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    pack_rdna2_sources(None, Some(manifest_path), options)
}

/// Convenience helper that runs [`pack_rdna2_manifest`] and writes the resulting
/// `WGPK` v1 `.wgsl.pack` bytes to `out_path` (creating parent directories if needed).
pub fn pack_rdna2_manifest_to_file(
    manifest_path: &Path,
    out_path: &Path,
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    pack_rdna2_sources_to_file(None, Some(manifest_path), out_path, options)
}

/// Pack RDNA2 shaders from an optional `playgta6-pipeline-dump` `manifest.json`, an optional
/// raw blob directory, or both combined (manifest entries take precedence on matching hashes).
pub fn pack_rdna2_sources(
    input_dir: Option<&Path>,
    manifest_path: Option<&Path>,
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    if input_dir.is_none() && manifest_path.is_none() {
        return Err(Rdna2PackError::InvalidInputDir(
            "at least one input directory or manifest is required".to_string(),
        ));
    }

    let mut state = PackBuildState::new();

    if let Some(manifest) = manifest_path {
        pack_manifest_into_map(manifest, options, &mut state)?;
    }

    if let Some(dir) = input_dir {
        let (blobs, read_failures) = collect_directory_blobs_filtered(
            dir,
            options.only_hashes.as_ref(),
            options.translate.stage,
        )?;
        state.total_blobs += read_failures;
        state.skipped_or_failed += read_failures;
        state.failed += read_failures;
        pack_blobs_into_map(&blobs, options, &mut state);
    }

    build_pack_result(state, options)
}

/// Convenience helper that runs [`pack_rdna2_sources`] and writes the resulting
/// `WGPK` v1 `.wgsl.pack` bytes to `out_path` (creating parent directories if needed).
pub fn pack_rdna2_sources_to_file(
    input_dir: Option<&Path>,
    manifest_path: Option<&Path>,
    out_path: &Path,
    options: &Rdna2PackOptions,
) -> Result<Rdna2PackResult, Rdna2PackError> {
    let result = pack_rdna2_sources(input_dir, manifest_path, options)?;
    write_pack_bytes_to_file(out_path, &result.pack_bytes)?;
    Ok(result)
}
