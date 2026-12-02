//! Zero-OOM spill-and-stream batch RDNA2 -> WGSL -> WGPK v1/v2 archive packer.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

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
    run_parallel_indexed, translate_blob_task,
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

    let mut vertex_count = 0usize;
    let mut pixel_count = 0usize;
    let mut compute_count = 0usize;
    let mut mesh_compute_packed = 0usize;
    let mut largest_wgsl_bytes = 0usize;
    let mut total_wgsl_bytes = 0u64;
    let mut priority_hashes_packed = 0usize;

    for (&hash, cand) in &selected_by_hash {
        if lookup_priority_rank(
            &priority_rank,
            hash,
            cand.entry_summary.mesh_output.is_some(),
        )
        .is_some()
        {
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
    }

    let layout = resolve_auto_pack_layout(
        options.pack_version,
        selected_by_hash.len(),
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

    let mut stream = StreamingWgpkWriter::begin_with_layout(
        out_writer,
        options.pack_flags,
        layout,
        selected_by_hash.len(),
    )?;

    let mut entry_summaries = Vec::with_capacity(selected_by_hash.len());
    let mut spill_pos: u64 = 0;
    for (hash, cand) in selected_by_hash {
        if cand.spill_offset != spill_pos {
            let delta = i128::from(cand.spill_offset) - i128::from(spill_pos);
            if let Ok(rel) = i64::try_from(delta) {
                spill_reader.seek_relative(rel).map_err(|e| {
                    Rdna2PackError::Io(format!("failed to seek spill payload: {}", e.kind()))
                })?;
            } else {
                spill_reader
                    .seek(SeekFrom::Start(cand.spill_offset))
                    .map_err(|e| {
                        Rdna2PackError::Io(format!("failed to seek spill payload: {}", e.kind()))
                    })?;
            }
        }
        stream.write_entry_from_reader(hash, cand.stage, cand.wgsl_len, &mut spill_reader)?;
        spill_pos = cand
            .spill_offset
            .checked_add(u64::from(cand.wgsl_len))
            .ok_or_else(|| {
                Rdna2PackError::Pack(PackError::Overflow("spill reader offset overflow".to_string()))
            })?;
        entry_summaries.push(cand.entry_summary);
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
    for chunk in order.chunks(chunk_size) {
        let mut chunk_candidates: Vec<(BlobCandidate<'_>, BlobWorkKind)> =
            Vec::with_capacity(chunk.len());
        let mut unique_tasks: Vec<BlobTranslateTask<'_>> = Vec::new();
        let mut task_uses: Vec<usize> = Vec::new();
        let mut dedup_map: HashMap<(u64, u8), Vec<usize>> = HashMap::with_capacity(chunk.len());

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
            } else if let Some(existing_key) =
                find_already_packed_key(&state.candidates_by_hash, &blob.bytes, stage, base_hash)
            {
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

        let mut outcomes: Vec<Option<TranslatedStageOutcome>> = run_parallel_indexed(
            &unique_tasks,
            options.effective_jobs(),
            |_idx, task| translate_blob_task(task, options),
            |_| false,
        );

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
                        existing.source_order = existing.source_order.min(candidate.source_order);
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
                        existing.source_order = existing.source_order.min(candidate.source_order);
                        state.skipped_or_failed += 1;
                        continue;
                    }
                    if remaining_uses == 0 {
                        let data = match outcomes[work_idx].take() {
                            Some(TranslatedStageOutcome::Translated(d)) => *d,
                            _ => unreachable!(),
                        };
                        state.record_spilled(final_hash, candidate.source_order, data, options)?;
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
    for (chunk_idx, chunk) in unique_stages.chunks(chunk_size).enumerate() {
        let chunk_base = chunk_idx * chunk_size;
        let outcomes: Vec<Option<TranslatedStageOutcome>> = run_parallel_indexed(
            chunk,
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
            match outcome_opt.expect("manifest stage before strict abort must have an outcome") {
                TranslatedStageOutcome::Failed { error, reason } => {
                    if options.best_effort {
                        state.skipped_or_failed += 1;
                        state.failed += 1;
                        manifest_failures.push((
                            stage_idx,
                            Rdna2PackFailureSummary {
                                code_identity: Some(entry.code_identity),
                                stage: Some(failure_stage_from_error(error.as_ref(), entry.stage)),
                                reason,
                            },
                        ));
                    } else {
                        return Err(
                            error.expect("manifest stage failure must include Rdna2PackError")
                        );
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
                    let pack_key = manifest_stage_pack_key(entry, data.mesh_output.is_some());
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

            for patch_chunk in patch_targets.chunks(chunk_size) {
                let patched_outcomes = run_parallel_indexed(
                    patch_chunk,
                    options.effective_jobs(),
                    |_idx, &(prepared, extra_params)| {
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
                let batch_wgsl_bytes: usize = patched_outcomes
                    .iter()
                    .filter_map(|o| match o {
                        Some(TranslatedStageOutcome::Translated(d)) => Some(d.wgsl.len()),
                        _ => None,
                    })
                    .sum();
                state.peak_batch_wgsl_bytes = state.peak_batch_wgsl_bytes.max(batch_wgsl_bytes);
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
