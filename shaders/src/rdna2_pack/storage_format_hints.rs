//! `--storage-format-hints`: storage texture UAV formats recorded by the runtime.
//!
//! Without runtime format hints, the translator declares every `image_store` storage texture
//! `texture_storage_*<rgba8unorm, write>`, which prevents binding `r32uint` / `r32float` /
//! `rgba16float` / etc. UAV views (such as depth-twin material classification and tile-mask UAVs).
//! The runtime records each `(stage hash, group, binding)` with its actual WebGPU storage format
//! in `storage_format_hints.json`:
//!
//! ```json
//! {
//!   "version": 1,
//!   "hints": [
//!     { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 3, "format": "r32uint" }
//!   ]
//! }
//! ```
//!
//! A hinted stage is translated once in Pass 1 to discover which descriptor-table or
//! root-descriptor slot `(user_sgpr, table_byte_offset)` backs `(group, binding)`. Any matched
//! sample-type and storage-format hints are then merged into a single Pass-2 re-translation via
//! [`translate_with_hints`], keeping the re-translated module only if it passes Naga validation.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use naga::StorageFormat;

use crate::binding_pack::{canonicalize_source_hint_key, naga_storage_format_to_wgpu_code};
use crate::convert::format_shader_hash;
use crate::dxil_reflect::sanitize_source_path;
use crate::rdna2_to_wgsl::{
    MrtOutputType, Rdna2TranslateError, Rdna2TranslateOptions, Rdna2WgslOutput,
    SrvComponentMapping, WgslBindingSource, translate_rdna2_to_wgsl,
};
use crate::reflect::SidecarBindingSource;

use super::json::{JsonParser, JsonValue};
use super::sample_type_hints::hinted_sample_slots;
use super::swizzle_hints::hinted_swizzle_slots;
use super::types::Rdna2PackError;

/// Maximum number of sanitized Pass-2 hint failure samples retained in [`HintApplyTracker`].
pub const MAX_HINT_FAILURE_SAMPLES: usize = 20;

/// Sanitized diagnostic for a single hinted stage whose Pass-2 re-translation failed validation.
/// Contains zero WGSL source and zero host paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HintFailureSample {
    pub hash_fnv1a64: u64,
    pub stage: String,
    pub storage_slots: usize,
    pub sample_slots: usize,
    pub swizzle_slots: usize,
    pub partial_recovered: bool,
    pub reason: String,
}

/// Aggregated Pass-2 hint application statistics across a pack build.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HintApplyStats {
    pub stages_attempted: u64,
    pub stages_applied: u64,
    pub stages_partial_applied: u64,
    pub stages_failed_validation: u64,
    pub stages_cached: u64,
    pub storage_hints_matched: u64,
    pub storage_hints_already_matched: u64,
    pub storage_hints_unmatched: u64,
    pub sample_hints_matched: u64,
    pub swizzle_hints_matched: u64,
    pub failures: Vec<HintFailureSample>,
}

/// Thread-safe accumulator tracking every Pass-2 hint application and failure during `pack-rdna2`.
#[derive(Debug, Default)]
pub struct HintApplyTracker {
    stages_attempted: AtomicU64,
    stages_applied: AtomicU64,
    stages_partial_applied: AtomicU64,
    stages_failed_validation: AtomicU64,
    stages_cached: AtomicU64,
    storage_hints_matched: AtomicU64,
    storage_hints_already_matched: AtomicU64,
    storage_hints_unmatched: AtomicU64,
    sample_hints_matched: AtomicU64,
    swizzle_hints_matched: AtomicU64,
    failures: Mutex<Vec<HintFailureSample>>,
}

impl PartialEq for HintApplyTracker {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for HintApplyTracker {}

impl HintApplyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_cache_hit(&self) {
        self.stages_cached.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_storage_counts(&self, matched: u64, already_matched: u64, unmatched: u64) {
        if matched > 0 {
            self.storage_hints_matched
                .fetch_add(matched, Ordering::Relaxed);
        }
        if already_matched > 0 {
            self.storage_hints_already_matched
                .fetch_add(already_matched, Ordering::Relaxed);
        }
        if unmatched > 0 {
            self.storage_hints_unmatched
                .fetch_add(unmatched, Ordering::Relaxed);
        }
    }

    pub fn record_failure(&self, sample: HintFailureSample) {
        if sample.partial_recovered {
            self.stages_partial_applied.fetch_add(1, Ordering::Relaxed);
        } else {
            self.stages_failed_validation
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut guard) = self.failures.lock()
            && guard.len() < MAX_HINT_FAILURE_SAMPLES
        {
            guard.push(sample);
        }
    }

    pub fn snapshot(&self) -> HintApplyStats {
        let failures = self
            .failures
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        HintApplyStats {
            stages_attempted: self.stages_attempted.load(Ordering::Relaxed),
            stages_applied: self.stages_applied.load(Ordering::Relaxed),
            stages_partial_applied: self.stages_partial_applied.load(Ordering::Relaxed),
            stages_failed_validation: self.stages_failed_validation.load(Ordering::Relaxed),
            stages_cached: self.stages_cached.load(Ordering::Relaxed),
            storage_hints_matched: self.storage_hints_matched.load(Ordering::Relaxed),
            storage_hints_already_matched: self
                .storage_hints_already_matched
                .load(Ordering::Relaxed),
            storage_hints_unmatched: self.storage_hints_unmatched.load(Ordering::Relaxed),
            sample_hints_matched: self.sample_hints_matched.load(Ordering::Relaxed),
            swizzle_hints_matched: self.swizzle_hints_matched.load(Ordering::Relaxed),
            failures,
        }
    }
}

/// Sanitize a Pass-2 translation/validation error into a single compact line with zero source/paths.
fn sanitize_hint_error_reason(raw: &str) -> String {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("validation failed");
    let clean: String = first_line
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(160)
        .collect();
    if clean.is_empty() {
        "validation failed".to_string()
    } else {
        clean
    }
}

/// Render a sanitized `[hints]` stderr summary report for `pack-rdna2`.
pub fn render_hint_apply_report(stats: &HintApplyStats) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "[hints] attempted={} applied={} partial={} failed={} cached={} | storage(matched={} already_ok={} unmatched={}) sample(matched={}) swizzle(matched={})",
        stats.stages_attempted,
        stats.stages_applied,
        stats.stages_partial_applied,
        stats.stages_failed_validation,
        stats.stages_cached,
        stats.storage_hints_matched,
        stats.storage_hints_already_matched,
        stats.storage_hints_unmatched,
        stats.sample_hints_matched,
        stats.swizzle_hints_matched,
    );
    if stats.stages_failed_validation > 0 || stats.stages_partial_applied > 0 {
        let _ = writeln!(
            out,
            "[hints] WARNING: {} hinted stage(s) failed Pass-2 validation ({} fell back to Pass 1, {} partially recovered with storage-only hints); re-run with --strict-hints to fail fast",
            stats.stages_failed_validation + stats.stages_partial_applied,
            stats.stages_failed_validation,
            stats.stages_partial_applied,
        );
        for sample in stats.failures.iter().take(10) {
            let status = if sample.partial_recovered {
                "partial"
            } else {
                "fallback"
            };
            let _ = writeln!(
                out,
                "[hints]   {} {} ({}, storage={} sample={} swizzle={}): {}",
                status,
                format_shader_hash(sample.hash_fnv1a64),
                sample.stage,
                sample.storage_slots,
                sample.sample_slots,
                sample.swizzle_slots,
                sample.reason,
            );
        }
        if stats.failures.len() > 10 {
            let _ = writeln!(
                out,
                "[hints]   ... and {} more sample(s)",
                stats.failures.len() - 10
            );
        }
    }
    out
}

/// Explicit [`StorageFormat`] per `(group, binding)` of each hinted stage hash.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StorageFormatHints {
    by_hash: BTreeMap<u64, BTreeMap<(u32, u32), StorageFormat>>,
}

impl StorageFormatHints {
    pub fn is_empty(&self) -> bool {
        self.by_hash.is_empty()
    }

    /// Number of hinted `(hash, group, binding)` slots.
    pub fn len(&self) -> usize {
        self.by_hash.values().map(BTreeMap::len).sum()
    }

    pub fn insert(&mut self, hash: u64, group: u32, binding: u32, format: StorageFormat) {
        self.by_hash
            .entry(hash)
            .or_default()
            .entry((group, binding))
            .or_insert(format);
    }

    /// The hinted storage-texture slots of the stage packed under `hash`.
    pub fn for_hash(&self, hash: u64) -> Option<&BTreeMap<(u32, u32), StorageFormat>> {
        self.by_hash.get(&hash)
    }
}

/// Map a canonical lowercase WebGPU texture/storage format name to its lossless core WebGPU
/// [`naga::StorageFormat`].
///
/// Matches `runtime/gpu/depth_twin_helpers.h` (`recommended_storage_hint_format`) and
/// `runtime/gpu/int_storage_redirect.h` (`preferred_int_storage_intermediate_format`):
/// - Narrow integer formats (`r8uint`, `r16uint`, `rg8uint`, `rg16uint`, `rgb10a2uint`, and signed
///   variants) widen losslessly to core 32-bit integer storage formats (`r32uint`/`rg32uint`/
///   `rgba32uint`/`r32sint`/`rg32sint`).
/// - Non-core HDR / 16-bit float / 10-bit / 16-bit normalized color formats (`r16float`,
///   `rg16float`, `rg11b10ufloat`, `rgb10a2unorm`, `r16unorm`/`rg16unorm`/`rgba16unorm`,
///   `r16snorm`/`rg16snorm`/`rgba16snorm`) redirect losslessly to `rgba16float`.
/// - Non-core 8-bit normalized formats redirect losslessly to `rgba8unorm` / `rgba8snorm` /
///   `bgra8unorm`.
pub fn parse_storage_format_name(name: &str) -> Option<StorageFormat> {
    match name {
        "r8uint" | "r16uint" | "r32uint" => Some(StorageFormat::R32Uint),
        "r8sint" | "r16sint" | "r32sint" => Some(StorageFormat::R32Sint),
        "r32float" => Some(StorageFormat::R32Float),
        "rg8uint" | "rg16uint" | "rg32uint" => Some(StorageFormat::Rg32Uint),
        "rg8sint" | "rg16sint" | "rg32sint" => Some(StorageFormat::Rg32Sint),
        "rg32float" => Some(StorageFormat::Rg32Float),
        "r8unorm" | "rg8unorm" | "rgba8unorm" | "rgba8unorm-srgb" => {
            Some(StorageFormat::Rgba8Unorm)
        }
        "r8snorm" | "rg8snorm" | "rgba8snorm" => Some(StorageFormat::Rgba8Snorm),
        "rgba8uint" => Some(StorageFormat::Rgba8Uint),
        "rgba8sint" => Some(StorageFormat::Rgba8Sint),
        "rgba16uint" => Some(StorageFormat::Rgba16Uint),
        "rgba16sint" => Some(StorageFormat::Rgba16Sint),
        "r16float"
        | "rg16float"
        | "rg11b10ufloat"
        | "rgb10a2unorm"
        | "r16unorm"
        | "rg16unorm"
        | "rgba16unorm"
        | "r16snorm"
        | "rg16snorm"
        | "rgba16snorm"
        | "rgba16float" => Some(StorageFormat::Rgba16Float),
        "rgb10a2uint" | "rgba32uint" => Some(StorageFormat::Rgba32Uint),
        "rgba32sint" => Some(StorageFormat::Rgba32Sint),
        "rgba32float" => Some(StorageFormat::Rgba32Float),
        "bgra8unorm" | "bgra8unorm-srgb" => Some(StorageFormat::Bgra8Unorm),
        _ => None,
    }
}

/// Parse a `storage_format_hints.json` document. Hints with an unknown/unsupported `format` are
/// skipped cleanly with a warning; a malformed document or invalid hash/group/binding is an error.
pub fn parse_storage_format_hints(text: &str) -> Result<StorageFormatHints, Rdna2PackError> {
    let bad = |msg: &str| Rdna2PackError::InvalidStorageFormatHints(msg.to_string());
    let root = JsonParser::new(text).parse_root().map_err(|e| bad(&e))?;
    if root.get("version").and_then(JsonValue::as_u64) != Some(1) {
        return Err(bad("expected \"version\": 1"));
    }
    let list = root
        .get("hints")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| bad("expected a \"hints\" array"))?;
    let mut hints = StorageFormatHints::default();
    for (i, item) in list.iter().enumerate() {
        let hash = item
            .get("hash")
            .and_then(JsonValue::as_str)
            .and_then(|s| {
                let hex = s.strip_prefix("0x").unwrap_or(s);
                (hex.len() == 16).then(|| u64::from_str_radix(hex, 16).ok())?
            })
            .ok_or_else(|| bad(&format!("hints[{i}].hash must be 16 hex digits")))?;
        let field = |key: &str| {
            item.get(key)
                .and_then(JsonValue::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| bad(&format!("hints[{i}].{key} must be a uint32")))
        };
        let (group, binding) = (field("group")?, field("binding")?);
        let Some(fmt_str) = item.get("format").and_then(JsonValue::as_str) else {
            eprintln!("warning: skipping storage format hint without string format at hints[{i}]");
            continue;
        };
        let Some(fmt) = parse_storage_format_name(fmt_str) else {
            eprintln!(
                "warning: skipping unsupported storage format hint '{fmt_str}' at hints[{i}]"
            );
            continue;
        };
        hints.insert(hash, group, binding, fmt);
    }
    Ok(hints)
}

/// Read and parse a `--storage-format-hints` file via [`parse_storage_format_hints`].
pub fn load_storage_format_hints_file(path: &Path) -> Result<StorageFormatHints, Rdna2PackError> {
    let label = sanitize_source_path(path, None);
    let text = fs::read_to_string(path).map_err(|err| {
        Rdna2PackError::Io(format!(
            "failed to read storage format hints file '{label}': {}",
            err.kind()
        ))
    })?;
    parse_storage_format_hints(&text)
}

/// Matched storage-format hint slots split by descriptor-table `(user_sgpr, byte_offset)` and
/// canonicalized non-table resource-heap [`WgslBindingSource`] (e.g. `cbv_indexed_resource_heap`).
#[derive(Default)]
pub(super) struct HintedStorageSlots {
    pub table_slots: BTreeMap<(u32, u32), StorageFormat>,
    pub source_slots: BTreeMap<WgslBindingSource, StorageFormat>,
}

impl HintedStorageSlots {
    pub fn is_empty(&self) -> bool {
        self.table_slots.is_empty() && self.source_slots.is_empty()
    }

    pub fn len(&self) -> usize {
        self.table_slots.len() + self.source_slots.len()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct StorageSlotMatchCounts {
    pub matched: u64,
    pub already_matched: u64,
    pub unmatched: u64,
}

fn insert_hinted_wgsl_source(
    matched: &mut HintedStorageSlots,
    src: WgslBindingSource,
    fmt: StorageFormat,
) {
    match src {
        WgslBindingSource::Table {
            user_sgpr,
            table_byte_offset,
        } => {
            matched
                .table_slots
                .insert((user_sgpr, table_byte_offset), fmt);
        }
        WgslBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset,
        } => {
            matched
                .table_slots
                .insert((user_sgpr, table_byte_offset.unwrap_or(0)), fmt);
        }
        other => {
            if let Some(canon) = canonicalize_source_hint_key(other) {
                matched.source_slots.insert(canon, fmt);
            }
        }
    }
}

fn sidecar_source_to_wgsl(src: &SidecarBindingSource) -> Option<WgslBindingSource> {
    match *src {
        SidecarBindingSource::Table {
            user_sgpr,
            table_byte_offset,
        } => Some(WgslBindingSource::Table {
            user_sgpr,
            table_byte_offset,
        }),
        SidecarBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset,
        } => Some(WgslBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset,
        }),
        SidecarBindingSource::ResourceHeap {
            base_user_sgpr,
            stride,
            index_user_sgpr,
            index_shift,
        } => Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr,
            stride,
            index_user_sgpr,
            index_shift,
        }),
        SidecarBindingSource::CbvIndexedResourceHeap(h) => {
            Some(WgslBindingSource::CbvIndexedResourceHeap(h))
        }
        SidecarBindingSource::Cbv2IndexedResourceHeap {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => Some(WgslBindingSource::Cbv2IndexedResourceHeap {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        }),
        SidecarBindingSource::LaneIndexedResourceHeap(h) => {
            Some(WgslBindingSource::LaneIndexedResourceHeap(h))
        }
        SidecarBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => Some(WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        }),
        _ => None,
    }
}

/// The descriptor-table / root-descriptor / resource-heap slots of `out`'s storage-texture
/// bindings (both direct bindings and `@group(3)` `st_spill` entries keyed as `(st_spill.group,
/// entry.slot)`) named by `slots` whose Pass-1 `storage_format` differs from the hinted format,
/// together with matched / already-matched / unmatched counts.
pub(super) fn hinted_storage_slots_with_counts(
    out: &Rdna2WgslOutput,
    slots: &BTreeMap<(u32, u32), StorageFormat>,
) -> (HintedStorageSlots, StorageSlotMatchCounts) {
    let mut matched = HintedStorageSlots::default();
    let mut counts = StorageSlotMatchCounts::default();
    let mut seen_keys = std::collections::BTreeSet::new();
    for b in out.bindings.iter().filter(|b| b.kind == "storage-texture") {
        let key = (b.group, b.binding);
        let Some(&fmt) = slots.get(&key) else {
            continue;
        };
        seen_keys.insert(key);
        if b.storage_format == Some(naga_storage_format_to_wgpu_code(fmt)) {
            counts.already_matched += 1;
            continue;
        }
        let Some(src) = b.source else {
            counts.unmatched += 1;
            continue;
        };
        insert_hinted_wgsl_source(&mut matched, src, fmt);
        counts.matched += 1;
    }
    if let Some(st_spill) = out.st_spill.as_ref() {
        for entry in &st_spill.entries {
            let key = (st_spill.group, entry.slot);
            let Some(&fmt) = slots.get(&key) else {
                continue;
            };
            seen_keys.insert(key);
            if entry.storage_format == naga_storage_format_to_wgpu_code(fmt) {
                counts.already_matched += 1;
                continue;
            }
            let Some(src) = entry.source.as_ref().and_then(sidecar_source_to_wgsl) else {
                counts.unmatched += 1;
                continue;
            };
            insert_hinted_wgsl_source(&mut matched, src, fmt);
            counts.matched += 1;
        }
    }
    for key in slots.keys() {
        if !seen_keys.contains(key) {
            counts.unmatched += 1;
        }
    }
    (matched, counts)
}

/// [`translate_rdna2_to_wgsl`], applying `sample_slots` (`--sample-type-hints`) and
/// `storage_slots` (`--storage-format-hints`) in at most one Pass-2 re-translation.
#[allow(dead_code)]
pub(super) fn translate_with_hints(
    bytes: &[u8],
    options: &Rdna2TranslateOptions,
    sample_slots: Option<&BTreeMap<(u32, u32), MrtOutputType>>,
    storage_slots: Option<&BTreeMap<(u32, u32), StorageFormat>>,
) -> Result<Rdna2WgslOutput, Rdna2TranslateError> {
    translate_with_all_hints(bytes, options, sample_slots, storage_slots, None)
}

/// [`translate_rdna2_to_wgsl`], applying `sample_slots` (`--sample-type-hints`),
/// `storage_slots` (`--storage-format-hints`), and `swizzle_slots` (`--swizzle-hints`) in at most
/// one Pass-2 re-translation.
#[allow(dead_code)]
pub(super) fn translate_with_all_hints(
    bytes: &[u8],
    options: &Rdna2TranslateOptions,
    sample_slots: Option<&BTreeMap<(u32, u32), MrtOutputType>>,
    storage_slots: Option<&BTreeMap<(u32, u32), StorageFormat>>,
    swizzle_slots: Option<&BTreeMap<(u32, u32), SrvComponentMapping>>,
) -> Result<Rdna2WgslOutput, Rdna2TranslateError> {
    translate_with_all_hints_tracked(
        bytes,
        options,
        sample_slots,
        storage_slots,
        swizzle_slots,
        None,
        false,
    )
}

/// [`translate_rdna2_to_wgsl`] with Pass-2 hint application, partial storage-only recovery on
/// combined-hint validation failure, explicit [`HintApplyTracker`] telemetry, and `--strict-hints`
/// fail-fast enforcement.
pub(super) fn translate_with_all_hints_tracked(
    bytes: &[u8],
    options: &Rdna2TranslateOptions,
    sample_slots: Option<&BTreeMap<(u32, u32), MrtOutputType>>,
    storage_slots: Option<&BTreeMap<(u32, u32), StorageFormat>>,
    swizzle_slots: Option<&BTreeMap<(u32, u32), SrvComponentMapping>>,
    tracker: Option<&HintApplyTracker>,
    strict_hints: bool,
) -> Result<Rdna2WgslOutput, Rdna2TranslateError> {
    let out = translate_rdna2_to_wgsl(bytes, options)?;
    let has_sample = sample_slots.is_some_and(|s| !s.is_empty());
    let has_storage = storage_slots.is_some_and(|s| !s.is_empty());
    let has_swizzle = swizzle_slots.is_some_and(|s| !s.is_empty());
    if (!has_sample && !has_storage && !has_swizzle) || !out.naga_validated {
        return Ok(out);
    }
    let sample_matched = sample_slots
        .filter(|s| !s.is_empty())
        .map(|s| hinted_sample_slots(&out, s))
        .unwrap_or_default();
    let (storage_matched, storage_counts) = storage_slots
        .filter(|s| !s.is_empty())
        .map(|s| hinted_storage_slots_with_counts(&out, s))
        .unwrap_or_default();
    let swizzle_matched = swizzle_slots
        .filter(|s| !s.is_empty())
        .map(|s| hinted_swizzle_slots(&out, s))
        .unwrap_or_default();
    let sample_count = sample_matched.table_slots.len() + sample_matched.source_slots.len();
    let storage_count = storage_matched.len();
    let swizzle_count = swizzle_matched.by_table.len() + swizzle_matched.by_source.len();
    if let Some(t) = tracker {
        t.record_storage_counts(
            storage_counts.matched,
            storage_counts.already_matched,
            storage_counts.unmatched,
        );
        if sample_count > 0 {
            t.sample_hints_matched
                .fetch_add(sample_count as u64, Ordering::Relaxed);
        }
        if swizzle_count > 0 {
            t.swizzle_hints_matched
                .fetch_add(swizzle_count as u64, Ordering::Relaxed);
        }
    }
    if sample_matched.is_empty() && storage_matched.is_empty() && swizzle_matched.is_empty() {
        return Ok(out);
    }
    if let Some(t) = tracker {
        t.stages_attempted.fetch_add(1, Ordering::Relaxed);
    }
    let mut hinted = options.clone();
    for (key, ty) in &sample_matched.table_slots {
        hinted.tex_component_types.entry(*key).or_insert(*ty);
    }
    for (src, ty) in &sample_matched.source_slots {
        hinted
            .tex_component_types_by_source
            .entry(*src)
            .or_insert(*ty);
    }
    for (key, fmt) in &storage_matched.table_slots {
        hinted.storage_tex_formats.entry(*key).or_insert(*fmt);
    }
    for (src, fmt) in &storage_matched.source_slots {
        hinted
            .storage_tex_formats_by_source
            .entry(*src)
            .or_insert(*fmt);
    }
    for (key, sw) in &swizzle_matched.by_table {
        hinted.srv_swizzles.by_table.entry(*key).or_insert(*sw);
    }
    for (src, sw) in &swizzle_matched.by_source {
        hinted.srv_swizzles.by_source.entry(*src).or_insert(*sw);
    }
    let failure_reason = match translate_rdna2_to_wgsl(bytes, &hinted) {
        Ok(retyped) if retyped.naga_validated => {
            if let Some(t) = tracker {
                t.stages_applied.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(retyped);
        }
        Ok(_) => "hinted Pass-2 output did not pass Naga validation".to_string(),
        Err(err) => sanitize_hint_error_reason(&err.to_string()),
    };

    // Never silently drop valid storage-format hints because an unrelated sample/swizzle hint
    // failed combined Pass-2 validation: attempt isolated storage-only recovery first.
    let mut recovered: Option<Rdna2WgslOutput> = None;
    if !strict_hints
        && !storage_matched.is_empty()
        && (!sample_matched.is_empty() || !swizzle_matched.is_empty())
    {
        let mut storage_only = options.clone();
        for (key, fmt) in &storage_matched.table_slots {
            storage_only.storage_tex_formats.entry(*key).or_insert(*fmt);
        }
        for (src, fmt) in &storage_matched.source_slots {
            storage_only
                .storage_tex_formats_by_source
                .entry(*src)
                .or_insert(*fmt);
        }
        if let Ok(retyped) = translate_rdna2_to_wgsl(bytes, &storage_only)
            && retyped.naga_validated
        {
            recovered = Some(retyped);
        }
    }

    let partial_recovered = recovered.is_some();
    if let Some(t) = tracker {
        t.record_failure(HintFailureSample {
            hash_fnv1a64: out.hash_fnv1a64,
            stage: out.stage.as_str().to_string(),
            storage_slots: storage_count,
            sample_slots: sample_count,
            swizzle_slots: swizzle_count,
            partial_recovered,
            reason: failure_reason.clone(),
        });
    } else {
        eprintln!(
            "warning: [hints] Pass-2 validation failed for {} ({}, storage={} sample={} swizzle={}): {}",
            format_shader_hash(out.hash_fnv1a64),
            out.stage.as_str(),
            storage_count,
            sample_count,
            swizzle_count,
            failure_reason,
        );
    }

    if strict_hints {
        return Err(Rdna2TranslateError::NagaValidation(format!(
            "--strict-hints: hinted Pass-2 re-translation failed for {} ({}): {}",
            format_shader_hash(out.hash_fnv1a64),
            out.stage.as_str(),
            failure_reason
        )));
    }
    Ok(recovered.unwrap_or(out))
}
