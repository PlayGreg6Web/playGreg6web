#![forbid(unsafe_code)]

//! Batch AMD RDNA2 (GFX10.3 / Xbox Series Scarlett) -> Naga-validated WGSL -> `WGPK` v1/v2
//! `.wgsl.pack` archive builder.
//!
//! Reads raw RDNA2 shader blobs (`*.bin`, `*.rdna2`, `*.shader`), parses optional filename
//! stage/hash hints (e.g. `vs_<16hex>.rdna2`, `ps_<16hex>.rdna2`, `cs_<16hex>.rdna2`, or
//! `<16hex>.bin`), translates every shader unconditionally through
//! [`crate::rdna2_to_wgsl::translate_rdna2_to_wgsl`] (Naga-validated against baseline WebGPU),
//! and packs all translated shaders deterministically (sorted by ascending `u64` hash) into a
//! binary `WGPK` v1/v2 `.wgsl.pack` via [`crate::pack::write_pack`] or [`StreamingWgpkWriter`].
//!
//! Guarantees:
//! * Zero `unsafe` code.
//! * Panic-free across empty, truncated, corrupt, or non-matching directory contents.
//! * Ignores non-files and symlinks that resolve outside the input directory.
//! * Strictly sanitized JSON and text summaries (zero host paths, zero usernames, zero raw bytes).

mod batch;
mod disk_cache;
mod disk_cache_codec;
mod fssm_link;
mod json;
mod manifest;
mod sample_type_hints;
mod scan;
mod storage_format_hints;
mod streaming_pack;
mod summary;
mod swizzle_hints;
mod types;
mod wgpk_stream;
mod wgsl_check_report;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod disk_cache_tests;

pub use crate::rdna2_to_wgsl::{MESH_COMPUTE_KEY_SALT, MeshOutputLayout, mesh_compute_pack_key};

pub use self::batch::{
    load_only_hashes_file, pack_rdna2_blobs, pack_rdna2_directory, pack_rdna2_directory_to_file,
    pack_rdna2_manifest, pack_rdna2_manifest_to_file, pack_rdna2_sources,
    pack_rdna2_sources_to_file,
};
pub use self::disk_cache::{ShaderCacheStats, ShaderDiskCache, TRANSLATOR_FINGERPRINT};
pub use self::manifest::parse_pipeline_dump_manifest;
pub use self::sample_type_hints::{
    SampleTypeHints, load_sample_type_hints_file, parse_sample_type_hints,
};
pub use self::storage_format_hints::{
    HintApplyStats, HintApplyTracker, HintFailureSample, MAX_HINT_FAILURE_SAMPLES,
    StorageFormatHints, load_storage_format_hints_file, parse_storage_format_hints,
    parse_storage_format_name, render_hint_apply_report,
};
pub use self::swizzle_hints::{
    SrvSwizzleHints, load_swizzle_hints_file, parse_swizzle_hints_json,
};
pub use self::scan::{
    is_supported_rdna2_extension, load_priority_hashes_file, parse_filename_hint,
    parse_priority_hashes,
};
pub use self::streaming_pack::{
    DEFAULT_STREAMING_BATCH_SIZE, Rdna2StreamingOptions, Rdna2StreamingPackSummary,
    pack_rdna2_blobs_streaming_to_file, pack_rdna2_directory_streaming_to_file,
    pack_rdna2_manifest_streaming_to_file, pack_rdna2_sources_streaming_to_file,
};
pub use self::types::{
    BudgetOrder, MIN_RDNA2_BLOB_BYTES, PIPELINE_DUMP_SCHEMA, PIPELINE_DUMP_SCHEMA_VERSION,
    PipelineDumpComputePipeline, PipelineDumpDxilEntry, PipelineDumpGraphicsPipeline,
    PipelineDumpManifest, PipelineDumpNativeStage, PipelineDumpStageRef, Rdna2BlobInput,
    Rdna2FilenameHint, Rdna2PackEntrySummary, Rdna2PackError, Rdna2PackFailureSummary,
    Rdna2PackOptions, Rdna2PackResult, Rdna2PackSummary, SUPPORTED_RDNA2_EXTENSIONS,
};
pub use self::wgsl_check_report::{
    PackFailureClass, WGSL_CHECK_REPORT_MAX_LINES, WgslCheckCounts, render_wgsl_check_report,
};
pub use self::wgpk_stream::{
    AutoVersionPolicy, DEFAULT_AUTO_V2_SAFETY_MARGIN_BYTES, DEFAULT_AUTO_V2_THRESHOLD_BYTES,
    StreamingWgpkWriter, StreamingWriteSummary, resolve_auto_pack_layout,
    write_wgpk_entries_streaming,
};
