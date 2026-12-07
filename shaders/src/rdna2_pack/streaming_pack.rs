//! Zero-OOM spill-and-stream batch RDNA2 -> WGSL -> WGPK v1/v2 archive packer.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::binding_pack::{PackBindingLimitSummary, StageBindingLimits};
use crate::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use crate::dxil_reflect::sanitize_source_path;
use crate::pack::{
    PACK_ENTRY_BYTES, PACK_ENTRY_BYTES_V2, PACK_HEADER_BYTES, PACK_VERSION_V2, PackError,
    PackVersion, TocEntry,
};
use crate::rdna2_to_wgsl::Rdna2StageOverride;

use super::batch::{
    BlobCandidate, BlobTranslateTask, BlobWorkKind, TranslatedStageData, TranslatedStageOutcome,
    collect_sorted_matching_blob_indices, find_already_packed_key, lookup_priority_rank,
    translate_blob_task,
};
use super::manifest::{
    StageInterstageMeta, collect_missing_vs_output_pairs_from_meta,
    collect_missing_vs_output_params_from_meta, describe_missing_vs_output_pairs,
    expand_manifest_only_hashes, failure_stage_from_error, filter_manifest_stages_by_hashes,
    infer_manifest_ps_mrt_types_filtered, infer_manifest_rect_list_vs_ids,
    manifest_stage_pack_key, parse_pipeline_dump_manifest, prepare_manifest_stages,
    reject_missing_vs_output_pairs, translate_manifest_stage,
};
use super::scan::{
    collect_directory_blobs_filtered, override_to_stage, parse_filename_hint, stage_override_key,
};
use super::summary::barrier_totals;
use super::types::{
    BudgetOrder, MIN_RDNA2_BLOB_BYTES, Rdna2BlobInput, Rdna2PackEntrySummary, Rdna2PackError,
    Rdna2PackFailureSummary, Rdna2PackOptions, Rdna2PackSummary,
};
use super::wgpk_stream::{
    AutoVersionPolicy, STREAMING_COPY_BUF_BYTES, StreamingWgpkWriter, resolve_auto_pack_layout,
};

/// Default maximum number of shaders translated concurrently in one streaming batch before
/// spilling WGSL payloads to the temporary data file and freeing RAM.
pub const DEFAULT_STREAMING_BATCH_SIZE: usize = 64;

/// Options controlling zero-OOM streaming batch packing (`pack_rdna2_*_streaming_to_file`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2StreamingOptions {
    pub pack: Rdna2PackOptions,
    /// Policy for automatic WGPK v1 -> v2 upgrade when `pack.pack_version == PackVersion::Auto`.
    pub auto_version_policy: AutoVersionPolicy,
    /// Maximum shaders translated per memory-bounded batch before spilling WGSL to disk.
    pub batch_size: usize,
}

impl Default for Rdna2StreamingOptions {
    fn default() -> Self {
        Self {
            pack: Rdna2PackOptions::default(),
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: DEFAULT_STREAMING_BATCH_SIZE,
        }
    }
}

/// Result of zero-OOM streaming batch packing to disk (holds ZERO WGSL payload bytes in RAM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2StreamingPackSummary {
    pub summary: Rdna2PackSummary,
    /// Exact written `.wgsl.pack` file size in bytes (64-bit safe even on >4 GiB archives).
    pub pack_bytes_u64: u64,
    /// Finalized TOC entries written to the archive in canonical ascending hash order.
    pub toc_entries: Vec<TocEntry>,
    /// `true` when `PackVersion::Auto` upgraded this archive from WGPK v1 to WGPK v2.
    pub auto_upgraded_to_v2: bool,
    /// Peak WGSL bytes held in RAM during any single translation batch.
    pub peak_batch_wgsl_bytes: usize,
}

/// RAII cleanup guard ensuring temporary payload spill files are always deleted on exit.
struct TempSpillGuard {
    path: PathBuf,
}

impl Drop for TempSpillGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct SpilledCandidate {
    source_order: usize,
    stage: ShaderStage,
    spill_offset: u64,
    wgsl_len: u32,
    entry_summary: Rdna2PackEntrySummary,
}

struct StreamingSpillState {
    spill_writer: BufWriter<File>,
    spill_cursor: u64,
    candidates_by_hash: BTreeMap<u64, SpilledCandidate>,
    next_source_order: usize,
    total_blobs: usize,
    skipped_or_failed: usize,
    failed: usize,
    manifest_duplicates_skipped: usize,
    skipped_oversize: usize,
    skipped_budget: usize,
    peak_batch_wgsl_bytes: usize,
    failures: Vec<Rdna2PackFailureSummary>,
}

impl StreamingSpillState {
    fn new(spill_file: File) -> Self {
        Self {
            spill_writer: BufWriter::with_capacity(STREAMING_COPY_BUF_BYTES, spill_file),
            spill_cursor: 0,
            candidates_by_hash: BTreeMap::new(),
            next_source_order: 0,
            total_blobs: 0,
            skipped_or_failed: 0,
            failed: 0,
            manifest_duplicates_skipped: 0,
            skipped_oversize: 0,
            skipped_budget: 0,
            peak_batch_wgsl_bytes: 0,
            failures: Vec::new(),
        }
    }

    /// Drop a previously spilled candidate (its payload bytes stay unreferenced in the spill file).
    fn discard_spilled(&mut self, hash: u64) -> bool {
        self.candidates_by_hash.remove(&hash).is_some()
    }

    fn spill_wgsl_bytes(
        &mut self,
        hash: u64,
        wgsl_bytes: &[u8],
        options: &Rdna2PackOptions,
    ) -> Result<Option<(u64, u32)>, Rdna2PackError> {
        let wgsl_len_usize = wgsl_bytes.len();
        if let Some(max_wgsl) = options.max_wgsl_bytes
            && wgsl_len_usize > max_wgsl
        {
            self.skipped_oversize += 1;
            self.skipped_or_failed += 1;
            return Ok(None);
        }
        let wgsl_len = u32::try_from(wgsl_len_usize).map_err(|_| {
            Rdna2PackError::Pack(PackError::Overflow(format!(
                "shader {} WGSL length {wgsl_len_usize} exceeds u32::MAX",
                format_shader_hash(hash)
            )))
        })?;
        let spill_offset = self.spill_cursor;
        self.spill_writer.write_all(wgsl_bytes).map_err(|e| {
            Rdna2PackError::Io(format!("failed to write temporary spill file: {}", e.kind()))
        })?;
        self.spill_cursor = self
            .spill_cursor
            .checked_add(u64::from(wgsl_len))
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow("spill offset overflow".to_string()))
            })?;
        Ok(Some((spill_offset, wgsl_len)))
    }

    fn record_spilled(
        &mut self,
        hash: u64,
        source_order: usize,
        data: TranslatedStageData,
        options: &Rdna2PackOptions,
    ) -> Result<(), Rdna2PackError> {
        let Some((spill_offset, wgsl_len)) =
            self.spill_wgsl_bytes(hash, data.wgsl.as_bytes(), options)?
        else {
            return Ok(());
        };
        let (_entry, entry_summary) = data.into_pack_parts(hash);
        // `PackEntry` (and its `String` payload) is dropped immediately here -> zero payload RAM!
        self.candidates_by_hash.insert(
            hash,
            SpilledCandidate {
                source_order,
                stage: entry_summary.stage,
                spill_offset,
                wgsl_len,
                entry_summary,
            },
        );
        Ok(())
    }

    /// Spill an aliased blob's WGSL payload directly by reference without cloning the
    /// potentially multi-MiB WGSL `String`.
    fn record_spilled_ref(
        &mut self,
        hash: u64,
        source_order: usize,
        data: &TranslatedStageData,
        options: &Rdna2PackOptions,
    ) -> Result<(), Rdna2PackError> {
        let Some((spill_offset, wgsl_len)) =
            self.spill_wgsl_bytes(hash, data.wgsl.as_bytes(), options)?
        else {
            return Ok(());
        };
        let entry_summary = data.to_entry_summary(hash);
        self.candidates_by_hash.insert(
            hash,
            SpilledCandidate {
                source_order,
                stage: entry_summary.stage,
                spill_offset,
                wgsl_len,
                entry_summary,
            },
        );
        Ok(())
    }
}

fn finalize_streaming_pack(
    mut state: StreamingSpillState,
    spill_path: &Path,
    out_path: &Path,
    streaming_opts: &Rdna2StreamingOptions,
) -> Result<Rdna2StreamingPackSummary, Rdna2PackError> {
    state.spill_writer.flush().map_err(|e| {
        Rdna2PackError::Io(format!("failed to flush temporary spill file: {}", e.kind()))
    })?;
    drop(state.spill_writer);

    let options = &streaming_opts.pack;
    let policy = streaming_opts.auto_version_policy;

    let mut priority_rank: HashMap<u64, usize> =
        HashMap::with_capacity(options.priority_hashes.len());
    for &hash in &options.priority_hashes {
        let rank = priority_rank.len();
        priority_rank.entry(hash).or_insert(rank);
    }
    let priority_hashes_requested = priority_rank.len();

    let selected_by_hash: BTreeMap<u64, SpilledCandidate> =
        if let Some(max_pack) = options.max_pack_bytes {
            let (effective_budget, entry_record_bytes) = match options.pack_version {
                PackVersion::V1 => (max_pack.min(u64::from(u32::MAX)), PACK_ENTRY_BYTES as u64),
                PackVersion::V2 => (max_pack, PACK_ENTRY_BYTES_V2 as u64),
                PackVersion::Auto => {
                    let v1_limit = policy.effective_v1_limit();
                    if max_pack <= v1_limit {
                        (max_pack, PACK_ENTRY_BYTES as u64)
                    } else {
                        let all_wgsl: u64 = state
                            .candidates_by_hash
                            .values()
                            .fold(0u64, |acc, c| acc.saturating_add(u64::from(c.wgsl_len)));
                        let all_v1_size = (PACK_HEADER_BYTES as u64)
                            .saturating_add(
                                (state.candidates_by_hash.len() as u64)
                                    .saturating_mul(PACK_ENTRY_BYTES as u64),
                            )
                            .saturating_add(all_wgsl);
                        if all_v1_size <= v1_limit {
                            (max_pack, PACK_ENTRY_BYTES as u64)
                        } else {
                            (max_pack, PACK_ENTRY_BYTES_V2 as u64)
                        }
                    }
                }
            };

            let mut priority_candidates: Vec<(usize, u64, SpilledCandidate)> = Vec::new();
            let mut regular_candidates: Vec<(u64, SpilledCandidate)> =
                Vec::with_capacity(state.candidates_by_hash.len());
            for (hash, cand) in state.candidates_by_hash {
                if let Some(rank) = lookup_priority_rank(
                    &priority_rank,
                    hash,
                    cand.entry_summary.mesh_output.is_some(),
                ) {
                    priority_candidates.push((rank, hash, cand));
                } else {
                    regular_candidates.push((hash, cand));
                }
            }

            priority_candidates.sort_by_key(|(rank, ..)| *rank);
            match options.budget_order {
                BudgetOrder::HashOrder => {}
                BudgetOrder::SmallestFirst => {
                    regular_candidates
                        .sort_by(|a, b| a.1.wgsl_len.cmp(&b.1.wgsl_len).then_with(|| a.0.cmp(&b.0)));
                }
                BudgetOrder::ManifestOrder => {
                    regular_candidates.sort_by(|a, b| {
                        a.1.source_order
                            .cmp(&b.1.source_order)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                }
            }

            let mut current_pack_bytes = PACK_HEADER_BYTES as u64;
            let mut selected: BTreeMap<u64, SpilledCandidate> = BTreeMap::new();
            for (_rank, hash, cand) in priority_candidates {
                let projected = entry_record_bytes
                    .checked_add(u64::from(cand.wgsl_len))
                    .and_then(|cost| current_pack_bytes.checked_add(cost));
                if let Some(next_bytes) = projected
                    && next_bytes <= effective_budget
                {
                    current_pack_bytes = next_bytes;
                    selected.insert(hash, cand);
                } else {
                    state.skipped_budget += 1;
                    state.skipped_or_failed += 1;
                }
            }

            let mut budget_exhausted = false;
            for (hash, cand) in regular_candidates {
                let projected = entry_record_bytes
                    .checked_add(u64::from(cand.wgsl_len))
                    .and_then(|cost| current_pack_bytes.checked_add(cost));
                if !budget_exhausted
                    && let Some(next_bytes) = projected
                    && next_bytes <= effective_budget
                {
                    current_pack_bytes = next_bytes;
                    selected.insert(hash, cand);
                } else {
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
            state.candidates_by_hash
        };

    struct PayloadCopyItem {
        hash: u64,
        stage: ShaderStage,
        spill_offset: u64,
        wgsl_len: u32,
        priority_rank: Option<usize>,
    }

    let mut vertex_count = 0usize;
    let mut pixel_count = 0usize;
    let mut compute_count = 0usize;
    let mut mesh_compute_packed = 0usize;
    let mut largest_wgsl_bytes = 0usize;
    let mut total_wgsl_bytes = 0u64;
    let mut priority_hashes_packed = 0usize;

    let mut entry_summaries = Vec::with_capacity(selected_by_hash.len());
    let mut copy_items = Vec::with_capacity(selected_by_hash.len());

    for (hash, cand) in selected_by_hash {
        let prio_rank = lookup_priority_rank(
            &priority_rank,
            hash,
            cand.entry_summary.mesh_output.is_some(),
        );
        if prio_rank.is_some() {
            priority_hashes_packed += 1;
        }
        match cand.stage {
            ShaderStage::Vertex => vertex_count += 1,
            ShaderStage::Fragment => pixel_count += 1,
            ShaderStage::Compute => {
                compute_count += 1;
                if cand.entry_summary.mesh_output.is_some() {
                    mesh_compute_packed += 1;
                }
            }
        }
        let len = cand.wgsl_len as usize;
        largest_wgsl_bytes = largest_wgsl_bytes.max(len);
        total_wgsl_bytes = total_wgsl_bytes
            .checked_add(u64::from(cand.wgsl_len))
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow(
                    "total WGSL payload bytes overflows u64".to_string(),
                ))
            })?;
        copy_items.push(PayloadCopyItem {
            hash,
            stage: cand.stage,
            spill_offset: cand.spill_offset,
            wgsl_len: cand.wgsl_len,
            priority_rank: prio_rank,
        });
        entry_summaries.push(cand.entry_summary);
    }

    let layout = resolve_auto_pack_layout(
        options.pack_version,
        copy_items.len(),
        total_wgsl_bytes,
        policy,
    )
    .map_err(Rdna2PackError::Pack)?;
    let auto_upgraded_to_v2 =
        options.pack_version == PackVersion::Auto && layout.version == PACK_VERSION_V2;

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
    let out_file = File::create(out_path).map_err(|err| {
        Rdna2PackError::Io(format!(
            "failed to create WGPK pack '{out_label}': {}",
            err.kind()
        ))
    })?;
    let out_writer = BufWriter::with_capacity(STREAMING_COPY_BUF_BYTES, out_file);
    let mut spill_reader = BufReader::with_capacity(
        STREAMING_COPY_BUF_BYTES,
        File::open(spill_path).map_err(|err| {
            Rdna2PackError::Io(format!(
                "failed to reopen temporary spill file: {}",
                err.kind()
            ))
        })?,
    );

    let use_priority_layout = priority_hashes_packed > 0;
    let mut stream = StreamingWgpkWriter::begin_with_layout(
        out_writer,
        options.pack_flags,
        layout,
        copy_items.len(),
    )?;
    if use_priority_layout {
        stream.set_allow_unordered_payloads(true);
        let mut priority_items = Vec::with_capacity(priority_hashes_packed);
        let mut regular_items = Vec::with_capacity(copy_items.len() - priority_hashes_packed);
        for item in copy_items {
            if let Some(rank) = item.priority_rank {
                priority_items.push((rank, item));
            } else {
                regular_items.push(item);
            }
        }
        priority_items
            .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.hash.cmp(&b.1.hash)));
        copy_items = priority_items
            .into_iter()
            .map(|(_, item)| item)
            .chain(regular_items)
            .collect();
    }

    let mut spill_pos: u64 = 0;
    for item in copy_items {
        if item.spill_offset != spill_pos {
            let delta = i128::from(item.spill_offset) - i128::from(spill_pos);
            if let Ok(rel) = i64::try_from(delta) {
                spill_reader.seek_relative(rel).map_err(|e| {
                    Rdna2PackError::Io(format!("failed to seek spill payload: {}", e.kind()))
                })?;
            } else {
                spill_reader
                    .seek(SeekFrom::Start(item.spill_offset))
                    .map_err(|e| {
                        Rdna2PackError::Io(format!("failed to seek spill payload: {}", e.kind()))
                    })?;
            }
        }
        stream.write_entry_from_trusted_utf8_reader(
            item.hash,
            item.stage,
            item.wgsl_len,
            &mut spill_reader,
        )?;
        spill_pos = item
            .spill_offset
            .checked_add(u64::from(item.wgsl_len))
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow("spill reader offset overflow".to_string()))
            })?;
    }

    let write_summary = stream.finish()?;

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
        pack_version: write_summary.version,
        total_blobs: state.total_blobs,
        translated_ok: entry_summaries.len(),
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
        pack_bytes: usize::try_from(write_summary.total_bytes).unwrap_or(usize::MAX),
        binding_limits,
        entries: entry_summaries,
        failures: state.failures,
    };

    Ok(Rdna2StreamingPackSummary {
        summary,
        pack_bytes_u64: write_summary.total_bytes,
        toc_entries: write_summary.toc_entries,
        auto_upgraded_to_v2,
        peak_batch_wgsl_bytes: state.peak_batch_wgsl_bytes,
    })
}

static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn create_spill_file(out_path: &Path) -> Result<(PathBuf, File, TempSpillGuard), Rdna2PackError> {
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
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pack");
    let pid = std::process::id();
    for _ in 0..16 {
        let seq = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let spill_name = format!(".{file_name}.{pid}.{nanos}.{seq}.wgpk_spill.tmp");
        let spill_path = match out_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(spill_name),
            _ => PathBuf::from(spill_name),
        };
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&spill_path)
        {
            Ok(spill_file) => {
                let guard = TempSpillGuard {
                    path: spill_path.clone(),
                };
                return Ok((spill_path, spill_file, guard));
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(Rdna2PackError::Io(format!(
                    "failed to create temporary spill file: {}",
                    err.kind()
                )));
            }
        }
    }
    Err(Rdna2PackError::Io(
        "failed to create unique temporary spill file: AlreadyExists".to_string(),
    ))
}

struct LptBatchJob<T> {
    items: Vec<T>,
    dispatch_order: Vec<usize>,
    next_dispatch: AtomicUsize,
    abort_orig_idx: AtomicUsize,
}

struct LptPoolState<T, R> {
    generation: u64,
    shutdown: bool,
    current_job: Option<Arc<LptBatchJob<T>>>,
    pending_bg_workers: usize,
    bg_results: Vec<Vec<(usize, R)>>,
}

struct BgWorkerDoneGuard<'a, T, R> {
    state_mutex: &'a Mutex<LptPoolState<T, R>>,
    work_cv: &'a Condvar,
    done_cv: &'a Condvar,
    job: Option<Arc<LptBatchJob<T>>>,
    results: Vec<(usize, R)>,
    completed: bool,
}

impl<T, R> BgWorkerDoneGuard<'_, T, R> {
    fn finish(mut self) {
        self.job = None;
        let mut guard = self.state_mutex.lock().unwrap_or_else(|e| e.into_inner());
        guard.bg_results.push(std::mem::take(&mut self.results));
        guard.pending_bg_workers = guard.pending_bg_workers.saturating_sub(1);
        if guard.pending_bg_workers == 0 {
            self.done_cv.notify_one();
        }
        self.completed = true;
    }
}

impl<T, R> Drop for BgWorkerDoneGuard<'_, T, R> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        self.job = None;
        let mut guard = self.state_mutex.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        guard.pending_bg_workers = guard.pending_bg_workers.saturating_sub(1);
        self.done_cv.notify_all();
        self.work_cv.notify_all();
    }
}

struct PoolShutdownGuard<'a, T, R> {
    state_mutex: &'a Mutex<LptPoolState<T, R>>,
    work_cv: &'a Condvar,
}

impl<T, R> Drop for PoolShutdownGuard<'_, T, R> {
    fn drop(&mut self) {
        let mut guard = self.state_mutex.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        guard.current_job = None;
        self.work_cv.notify_all();
    }
}

fn execute_lpt_worker<T, R, F, P>(
    job: &LptBatchJob<T>,
    translate_one: &F,
    should_abort: &P,
    local: &mut Vec<(usize, R)>,
) where
    F: Fn(usize, &T) -> R + Sync,
    P: Fn(&R) -> bool + Sync,
{
    let count = job.dispatch_order.len();
    loop {
        let slot = job.next_dispatch.fetch_add(1, Ordering::Relaxed);
        if slot >= count {
            break;
        }
        let orig_idx = job.dispatch_order[slot];
        if orig_idx >= job.abort_orig_idx.load(Ordering::Relaxed) {
            continue;
        }
        let outcome = translate_one(orig_idx, &job.items[orig_idx]);
        if should_abort(&outcome) {
            job.abort_orig_idx.fetch_min(orig_idx, Ordering::Relaxed);
        }
        local.push((orig_idx, outcome));
    }
}

/// Run multiple streaming translation chunks over a single persistent scoped thread pool using
/// Longest-Job-First (LPT, descending input byte size) dispatch while scattering outcomes back
/// into deterministic `slots[orig_idx]` order.
fn with_persistent_lpt_pool<T, R, F, P, Body, Out>(
    jobs: usize,
    max_batch_items: usize,
    translate_one: F,
    should_abort: P,
    body: Body,
) -> Out
where
    T: Send + Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
    P: Fn(&R) -> bool + Sync,
    Body: FnOnce(&mut dyn FnMut(Vec<T>, &dyn Fn(&T) -> u64) -> Vec<Option<R>>) -> Out,
{
    let worker_count = jobs.clamp(1, max_batch_items.max(1));
    if worker_count <= 1 {
        let mut run_seq = |items: Vec<T>, _weight: &dyn Fn(&T) -> u64| -> Vec<Option<R>> {
            let count = items.len();
            let mut slots: Vec<Option<R>> = std::iter::repeat_with(|| None).take(count).collect();
            for (idx, item) in items.iter().enumerate() {
                let outcome = translate_one(idx, item);
                let abort = should_abort(&outcome);
                slots[idx] = Some(outcome);
                if abort {
                    break;
                }
            }
            slots
        };
        return body(&mut run_seq);
    }

    let bg_workers = worker_count - 1;
    let state_mutex = Mutex::new(LptPoolState::<T, R> {
        generation: 0,
        shutdown: false,
        current_job: None,
        pending_bg_workers: 0,
        bg_results: Vec::with_capacity(bg_workers),
    });
    let work_cv = Condvar::new();
    let done_cv = Condvar::new();

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bg_workers);
        for _ in 0..bg_workers {
            let state_ref = &state_mutex;
            let work_cv_ref = &work_cv;
            let done_cv_ref = &done_cv;
            let translate_ref = &translate_one;
            let abort_ref = &should_abort;
            handles.push(scope.spawn(move || {
                let mut last_gen = 0u64;
                loop {
                    let (job, batch_gen) = {
                        let mut guard = match state_ref.lock() {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                        while !guard.shutdown
                            && (guard.generation == last_gen || guard.current_job.is_none())
                        {
                            guard = match work_cv_ref.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        if guard.shutdown {
                            return;
                        }
                        (
                            Arc::clone(guard.current_job.as_ref().expect("active LPT batch job")),
                            guard.generation,
                        )
                    };
                    last_gen = batch_gen;
                    let cap = job.dispatch_order.len().div_ceil(worker_count);
                    let mut done_guard = BgWorkerDoneGuard {
                        state_mutex: state_ref,
                        work_cv: work_cv_ref,
                        done_cv: done_cv_ref,
                        job: Some(job),
                        results: Vec::with_capacity(cap),
                        completed: false,
                    };
                    execute_lpt_worker(
                        done_guard.job.as_ref().expect("worker holds active job"),
                        translate_ref,
                        abort_ref,
                        &mut done_guard.results,
                    );
                    done_guard.finish();
                }
            }));
        }

        let shutdown_guard = PoolShutdownGuard {
            state_mutex: &state_mutex,
            work_cv: &work_cv,
        };
        let mut run_batch = |items: Vec<T>, weight: &dyn Fn(&T) -> u64| -> Vec<Option<R>> {
            let count = items.len();
            if count == 0 {
                return Vec::new();
            }
            if count == 1 {
                return vec![Some(translate_one(0, &items[0]))];
            }

            let mut dispatch_order: Vec<usize> = (0..count).collect();
            dispatch_order.sort_unstable_by(|&a, &b| {
                weight(&items[b])
                    .cmp(&weight(&items[a]))
                    .then_with(|| a.cmp(&b))
            });
            let job = Arc::new(LptBatchJob {
                items,
                dispatch_order,
                next_dispatch: AtomicUsize::new(0),
                abort_orig_idx: AtomicUsize::new(usize::MAX),
            });

            {
                let mut guard = state_mutex.lock().unwrap_or_else(|e| e.into_inner());
                if guard.shutdown {
                    panic!("persistent LPT worker pool shut down unexpectedly");
                }
                guard.generation += 1;
                guard.current_job = Some(Arc::clone(&job));
                guard.pending_bg_workers = bg_workers;
                guard.bg_results.clear();
                work_cv.notify_all();
            }

            let mut main_results = Vec::with_capacity(count.div_ceil(worker_count));
            execute_lpt_worker(&job, &translate_one, &should_abort, &mut main_results);

            let (bg_results, worker_panicked) = {
                let mut guard = state_mutex.lock().unwrap_or_else(|e| e.into_inner());
                while guard.pending_bg_workers > 0 {
                    guard = done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                guard.current_job = None;
                (std::mem::take(&mut guard.bg_results), guard.shutdown)
            };
            if worker_panicked {
                panic!("persistent LPT worker thread panicked");
            }

            let mut slots: Vec<Option<R>> = std::iter::repeat_with(|| None).take(count).collect();
            for (orig_idx, outcome) in main_results {
                slots[orig_idx] = Some(outcome);
            }
            for batch in bg_results {
                for (orig_idx, outcome) in batch {
                    slots[orig_idx] = Some(outcome);
                }
            }
            slots
        };

        let out = body(&mut run_batch);
        drop(shutdown_guard);
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
        out
    })
}

fn stream_blobs_into_spill(
    blobs: &[Rdna2BlobInput],
    options: &Rdna2PackOptions,
    batch_size: usize,
    state: &mut StreamingSpillState,
) -> Result<(), Rdna2PackError> {
    let source_order_base = state.next_source_order;
    state.next_source_order = state.next_source_order.saturating_add(blobs.len());

    let order = collect_sorted_matching_blob_indices(blobs, options);
    state.total_blobs += order.len();
    if order.is_empty() {
        return Ok(());
    }

    let chunk_size = batch_size.max(1);
    let max_batch_items = order.len().min(chunk_size);
    with_persistent_lpt_pool(
        options.effective_jobs(),
        max_batch_items,
        |_idx, task: &BlobTranslateTask<'_>| translate_blob_task(task, options),
        |_| false,
        |run_batch| -> Result<(), Rdna2PackError> {
            for chunk in order.chunks(chunk_size) {
                let mut chunk_candidates: Vec<(BlobCandidate<'_>, BlobWorkKind)> =
                    Vec::with_capacity(chunk.len());
                let mut unique_tasks: Vec<BlobTranslateTask<'_>> = Vec::new();
                let mut task_uses: Vec<usize> = Vec::new();
                let mut dedup_map: HashMap<(u64, u8), Vec<usize>> =
                    HashMap::with_capacity(chunk.len());

                for &idx in chunk {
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
                    } else if let Some(existing_key) = find_already_packed_key(
                        &state.candidates_by_hash,
                        &blob.bytes,
                        stage,
                        base_hash,
                    ) {
                        BlobWorkKind::AlreadyPacked(existing_key)
                    } else {
                        let content_hash =
                            cached_content_hash.unwrap_or_else(|| fnv1a_64(&blob.bytes));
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

                    chunk_candidates.push((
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

                let mut outcomes: Vec<Option<TranslatedStageOutcome>> =
                    run_batch(unique_tasks, &|task| task.bytes.len() as u64);

                let batch_wgsl_bytes: usize = outcomes
                    .iter()
                    .filter_map(|o| match o {
                        Some(TranslatedStageOutcome::Translated(d)) => Some(d.wgsl.len()),
                        _ => None,
                    })
                    .sum();
                state.peak_batch_wgsl_bytes = state.peak_batch_wgsl_bytes.max(batch_wgsl_bytes);

                for (candidate, work) in chunk_candidates {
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
                                existing.source_order =
                                    existing.source_order.min(candidate.source_order);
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
                                existing.source_order =
                                    existing.source_order.min(candidate.source_order);
                                state.skipped_or_failed += 1;
                                continue;
                            }
                            if remaining_uses == 0 {
                                let data = match outcomes[work_idx].take() {
                                    Some(TranslatedStageOutcome::Translated(d)) => *d,
                                    _ => unreachable!(),
                                };
                                state.record_spilled(
                                    final_hash,
                                    candidate.source_order,
                                    data,
                                    options,
                                )?;
                            } else {
                                let data_ref = match outcomes[work_idx].as_ref() {
                                    Some(TranslatedStageOutcome::Translated(d)) => d.as_ref(),
                                    _ => unreachable!(),
                                };
                                state.record_spilled_ref(
                                    final_hash,
                                    candidate.source_order,
                                    data_ref,
                                    options,
                                )?;
                            }
                        }
                        None => unreachable!("all blob translation tasks must produce an outcome"),
                    }
                }
            }
            Ok(())
        },
    )
}

fn stream_manifest_into_spill(
    manifest_path: &Path,
    options: &Rdna2PackOptions,
    batch_size: usize,
    state: &mut StreamingSpillState,
) -> Result<(), Rdna2PackError> {
    let manifest_label = sanitize_source_path(manifest_path, None);
    let meta = fs::metadata(manifest_path).map_err(|_| {
        Rdna2PackError::InvalidManifest(format!(
            "manifest '{manifest_label}' does not exist or is unreadable"
        ))
    })?;
    if !meta.is_file() {
        return Err(Rdna2PackError::InvalidManifest(format!(
            "'{manifest_label}' is not a regular file"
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

    let track_interstage = !manifest.pipelines.is_empty();
    let mut vs_interstage: HashMap<u64, StageInterstageMeta> = HashMap::new();
    let mut vs_stage_indices: HashMap<u64, usize> = HashMap::new();
    let mut ps_interstage: HashMap<u64, StageInterstageMeta> = HashMap::new();
    let mut active_ps_interstage: HashMap<u64, StageInterstageMeta> = HashMap::new();
    let mut manifest_failures: Vec<(usize, Rdna2PackFailureSummary)> = Vec::new();

    let chunk_size = batch_size.max(1);
    let max_stage_batch = unique_stages.len().min(chunk_size);
    with_persistent_lpt_pool(
        options.effective_jobs(),
        max_stage_batch,
        |_idx, prepared: &&super::manifest::PreparedManifestStage| {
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
        |outcome| !options.best_effort && matches!(outcome, TranslatedStageOutcome::Failed { .. }),
        |run_batch| -> Result<(), Rdna2PackError> {
            for (chunk_idx, chunk) in unique_stages.chunks(chunk_size).enumerate() {
                let chunk_base = chunk_idx * chunk_size;
                let items: Vec<&super::manifest::PreparedManifestStage> = chunk.iter().collect();
                let outcomes = run_batch(items, &|prepared| prepared.entry.code_bytes.unwrap_or(0));

                let batch_wgsl_bytes: usize = outcomes
                    .iter()
                    .filter_map(|o| match o {
                        Some(TranslatedStageOutcome::Translated(d)) => Some(d.wgsl.len()),
                        _ => None,
                    })
                    .sum();
                state.peak_batch_wgsl_bytes = state.peak_batch_wgsl_bytes.max(batch_wgsl_bytes);

                for (offset_in_chunk, (prepared, outcome_opt)) in
                    chunk.iter().zip(outcomes.into_iter()).enumerate()
                {
                    let stage_idx = chunk_base + offset_in_chunk;
                    let source_order = prepared.source_order;
                    let entry = &prepared.entry;
                    match outcome_opt
                        .expect("manifest stage before strict abort must have an outcome")
                    {
                        TranslatedStageOutcome::Failed { error, reason } => {
                            if options.best_effort {
                                state.skipped_or_failed += 1;
                                state.failed += 1;
                                manifest_failures.push((
                                    stage_idx,
                                    Rdna2PackFailureSummary {
                                        code_identity: Some(entry.code_identity),
                                        stage: Some(failure_stage_from_error(
                                            error.as_ref(),
                                            entry.stage,
                                        )),
                                        reason,
                                    },
                                ));
                            } else {
                                return Err(error
                                    .expect("manifest stage failure must include Rdna2PackError"));
                            }
                        }
                        TranslatedStageOutcome::Oversize { is_mesh } => {
                            let pack_key = manifest_stage_pack_key(entry, is_mesh);
                            if state.candidates_by_hash.contains_key(&pack_key) {
                                state.manifest_duplicates_skipped += 1;
                            } else {
                                state.skipped_oversize += 1;
                                state.skipped_or_failed += 1;
                            }
                        }
                        TranslatedStageOutcome::Translated(data) => {
                            if track_interstage {
                                match data.stage {
                                    ShaderStage::Vertex if data.mesh_output.is_none() => {
                                        vs_stage_indices.insert(entry.code_identity, stage_idx);
                                        vs_interstage.insert(
                                            entry.code_identity,
                                            StageInterstageMeta {
                                                locations: data.output_locations.clone(),
                                                params: data.vs_outputs.clone(),
                                            },
                                        );
                                    }
                                    ShaderStage::Fragment => {
                                        active_ps_interstage.insert(
                                            entry.code_identity,
                                            StageInterstageMeta {
                                                locations: data.active_input_locations.clone(),
                                                params: data.ps_inputs.clone(),
                                            },
                                        );
                                        ps_interstage.insert(
                                            entry.code_identity,
                                            StageInterstageMeta {
                                                locations: data.input_locations.clone(),
                                                params: data.ps_inputs.clone(),
                                            },
                                        );
                                    }
                                    _ => {}
                                }
                            }
                            let pack_key =
                                manifest_stage_pack_key(entry, data.mesh_output.is_some());
                            if let Some(existing) = state.candidates_by_hash.get_mut(&pack_key) {
                                existing.source_order = existing.source_order.min(source_order);
                                state.manifest_duplicates_skipped += 1;
                                continue;
                            }
                            state.record_spilled(pack_key, source_order, *data, options)?;
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    if track_interstage {
        let required_pairs = collect_missing_vs_output_pairs_from_meta(
            &manifest,
            &vs_interstage,
            &active_ps_interstage,
        );
        if options.best_effort {
            // The offending VS were already spilled; drop them and record them as failed stages
            // in exact canonical `unique_stages` order (matching in-memory `batch.rs`).
            for (vs_id, reason) in describe_missing_vs_output_pairs(&required_pairs) {
                if state.discard_spilled(vs_id) {
                    state.skipped_or_failed += 1;
                    state.failed += 1;
                    let stage_idx = vs_stage_indices.get(&vs_id).copied().unwrap_or(usize::MAX);
                    manifest_failures.push((
                        stage_idx,
                        Rdna2PackFailureSummary {
                            code_identity: Some(vs_id),
                            stage: Some(ShaderStage::Vertex),
                            reason,
                        },
                    ));
                    vs_interstage.remove(&vs_id);
                }
            }
        } else {
            reject_missing_vs_output_pairs(&required_pairs)?;
        }
        // Only declared, statically unused inputs can need filler after the active check.
        let missing_vs_params =
            collect_missing_vs_output_params_from_meta(&manifest, &vs_interstage, &ps_interstage);
        if !missing_vs_params.is_empty() {
            let patch_targets: Vec<(&super::manifest::PreparedManifestStage, &std::collections::BTreeSet<u8>)> =
                unique_stages
                    .iter()
                    .filter_map(|prepared| {
                        let entry = &prepared.entry;
                        if entry.stage != ShaderStage::Vertex
                            || entry.is_mesh
                            || !vs_interstage.contains_key(&entry.code_identity)
                        {
                            return None;
                        }
                        missing_vs_params
                            .get(&entry.code_identity)
                            .map(|extra| (prepared, extra))
                    })
                    .collect();

            let max_patch_batch = patch_targets.len().min(chunk_size);
            with_persistent_lpt_pool(
                options.effective_jobs(),
                max_patch_batch,
                |_idx, &(prepared, extra_params): &(&super::manifest::PreparedManifestStage, &std::collections::BTreeSet<u8>)| {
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
                |run_batch| -> Result<(), Rdna2PackError> {
                    for patch_chunk in patch_targets.chunks(chunk_size) {
                        let patched_outcomes = run_batch(patch_chunk.to_vec(), &|(prepared, _)| {
                            prepared.entry.code_bytes.unwrap_or(0)
                        });
                        let batch_wgsl_bytes: usize = patched_outcomes
                            .iter()
                            .filter_map(|o| match o {
                                Some(TranslatedStageOutcome::Translated(d)) => Some(d.wgsl.len()),
                                _ => None,
                            })
                            .sum();
                        state.peak_batch_wgsl_bytes =
                            state.peak_batch_wgsl_bytes.max(batch_wgsl_bytes);
                        for (&(prepared, _), outcome_opt) in
                            patch_chunk.iter().zip(patched_outcomes.into_iter())
                        {
                            if let Some(TranslatedStageOutcome::Translated(data)) = outcome_opt {
                                state.record_spilled(
                                    prepared.entry.code_identity,
                                    prepared.source_order,
                                    *data,
                                    options,
                                )?;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        }
    }

    if !manifest_failures.is_empty() {
        manifest_failures.sort_by_key(|(stage_idx, _)| *stage_idx);
        state
            .failures
            .extend(manifest_failures.into_iter().map(|(_, f)| f));
    }

    Ok(())
}

/// Zero-OOM streaming batch packer for in-memory RDNA2 blobs, writing directly to `out_path` with
/// automatic WGPK v1 -> v2 upgrade controlled by `options.auto_version_policy`.
pub fn pack_rdna2_blobs_streaming_to_file(
    blobs: &[Rdna2BlobInput],
    out_path: &Path,
    options: &Rdna2StreamingOptions,
) -> Result<Rdna2StreamingPackSummary, Rdna2PackError> {
    let (spill_path, spill_file, _guard) = create_spill_file(out_path)?;
    let mut state = StreamingSpillState::new(spill_file);
    stream_blobs_into_spill(blobs, &options.pack, options.batch_size, &mut state)?;
    finalize_streaming_pack(state, &spill_path, out_path, options)
}

/// Zero-OOM streaming batch packer for RDNA2 directories and/or `playgta6-pipeline-dump`
/// manifests, translating in bounded batches, spilling WGSL to a temporary file, and streaming
/// the finalized WGPK v1/v2 archive directly to `out_path`.
pub fn pack_rdna2_sources_streaming_to_file(
    input_dir: Option<&Path>,
    manifest_path: Option<&Path>,
    out_path: &Path,
    options: &Rdna2StreamingOptions,
) -> Result<Rdna2StreamingPackSummary, Rdna2PackError> {
    if input_dir.is_none() && manifest_path.is_none() {
        return Err(Rdna2PackError::InvalidInputDir(
            "at least one input directory or manifest is required".to_string(),
        ));
    }

    let (spill_path, spill_file, _guard) = create_spill_file(out_path)?;
    let mut state = StreamingSpillState::new(spill_file);

    if let Some(manifest) = manifest_path {
        stream_manifest_into_spill(manifest, &options.pack, options.batch_size, &mut state)?;
    }

    if let Some(dir) = input_dir {
        let (blobs, read_failures) = collect_directory_blobs_filtered(
            dir,
            options.pack.only_hashes.as_ref(),
            options.pack.translate.stage,
        )?;
        state.total_blobs += read_failures;
        state.skipped_or_failed += read_failures;
        state.failed += read_failures;
        stream_blobs_into_spill(&blobs, &options.pack, options.batch_size, &mut state)?;
    }

    finalize_streaming_pack(state, &spill_path, out_path, options)
}

/// Zero-OOM streaming convenience wrapper for packing a directory directly to `out_path`.
pub fn pack_rdna2_directory_streaming_to_file(
    input_dir: &Path,
    out_path: &Path,
    options: &Rdna2StreamingOptions,
) -> Result<Rdna2StreamingPackSummary, Rdna2PackError> {
    pack_rdna2_sources_streaming_to_file(Some(input_dir), None, out_path, options)
}

/// Zero-OOM streaming convenience wrapper for packing a `playgta6-pipeline-dump` manifest directly
/// to `out_path`.
pub fn pack_rdna2_manifest_streaming_to_file(
    manifest_path: &Path,
    out_path: &Path,
    options: &Rdna2StreamingOptions,
) -> Result<Rdna2StreamingPackSummary, Rdna2PackError> {
    pack_rdna2_sources_streaming_to_file(None, Some(manifest_path), out_path, options)
}
