use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::thread;

use crate::binding_pack::{BindingPackStats, PackBindingLimitSummary};
use crate::convert::{ShaderStage, format_shader_hash};
use crate::pack::{PackEntry, PackError, PackVersion};
use crate::rdna2_to_wgsl::{
    FssmStageMetadata, MeshOutputLayout, MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions,
    WgslBindingInfo, WgslStageParamInfo, WgslVertexInputInfo,
};

/// File extensions recognized as raw RDNA2 shader blobs (ASCII case-insensitive).
pub const SUPPORTED_RDNA2_EXTENSIONS: &[&str] = &["bin", "rdna2", "shader"];

/// Minimum byte length of a valid RDNA2 shader blob (one 32-bit instruction dword).
pub const MIN_RDNA2_BLOB_BYTES: usize = 4;

/// Expected `"schema"` identifier in a `playgta6-pipeline-dump` `manifest.json`.
pub const PIPELINE_DUMP_SCHEMA: &str = "playgta6-pipeline-dump";

/// Supported `"schema_version"` in a `playgta6-pipeline-dump` `manifest.json`.
pub const PIPELINE_DUMP_SCHEMA_VERSION: u64 = 1;

/// One entry in `manifest.json`'s `"native_stages"` array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineDumpNativeStage {
    pub code_identity: u64,
    pub identity: Option<u64>,
    pub stage: ShaderStage,
    /// `true` when the manifest declared `"stage": "mesh"` / `"ms"` (packed as `ShaderStage::Compute`
    /// under `code_identity ^ MESH_COMPUTE_KEY_SALT`).
    pub is_mesh: bool,
    pub code_file: String,
    pub code_bytes: Option<u64>,
    /// Optional relative path to an Xbox Series `FSSM` `.meta` sidecar blob.
    pub metadata_file: Option<String>,
    /// Compute stages only: the `.meta` of the native stage the same DXIL container carries
    /// (`compute_pipelines[].cs.embedded_code_identity`). Its `FSSM` compute record supplies
    /// `COMPUTE_PGM_RSRC2` / `COMPUTE_NUM_THREAD_*` when this stage's own metadata has none.
    pub register_metadata_file: Option<String>,
}

/// One entry in `manifest.json`'s optional `"dxil"` array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineDumpDxilEntry {
    pub identity: u64,
    pub file: String,
}

/// Optional stage join reference inside a `manifest.json` `"pipelines"` (`vs` / `ms` / `as` / `ps`)
/// or `"compute_pipelines"` (`cs`) entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PipelineDumpStageRef {
    pub dxil_identity: Option<u64>,
    pub native_code_identity: Option<u64>,
    pub native_identity: Option<u64>,
    pub embedded_code_identity: Option<u64>,
}

/// One graphics or mesh pipeline entry in `manifest.json`'s optional `"pipelines"` array.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipelineDumpGraphicsPipeline {
    pub vs: Option<PipelineDumpStageRef>,
    /// Optional mesh shader stage reference (`"ms"` / `"mesh"`).
    pub ms: Option<PipelineDumpStageRef>,
    /// Optional amplification shader stage reference (`"as"` / `"amplification"`).
    pub as_stage: Option<PipelineDumpStageRef>,
    pub ps: Option<PipelineDumpStageRef>,
    /// Public `DXGI_FORMAT` enum values for color targets `0..8`.
    pub rtv_formats: Vec<u32>,
    /// `true` when the dumped PSO uses Xbox `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` (`"rect_list": true`).
    pub rect_list: bool,
    /// `true` when `"input_layout"` contains at least one per-vertex element (`per_instance != true`).
    pub has_per_vertex_input_layout: bool,
}

/// One compute pipeline entry in `manifest.json`'s optional `"compute_pipelines"` array.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipelineDumpComputePipeline {
    pub cs: Option<PipelineDumpStageRef>,
}

/// Parsed `playgta6-pipeline-dump` `manifest.json` (fields needed for RDNA2 packing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineDumpManifest {
    pub schema: String,
    pub schema_version: u64,
    pub native_stages: Vec<PipelineDumpNativeStage>,
    pub dxil: Vec<PipelineDumpDxilEntry>,
    pub pipelines: Vec<PipelineDumpGraphicsPipeline>,
    pub compute_pipelines: Vec<PipelineDumpComputePipeline>,
}

/// Optional stage and 64-bit hash hints extracted from a shader blob filename.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rdna2FilenameHint {
    pub stage: Rdna2StageOverride,
    pub hash: Option<u64>,
}

/// A single in-memory raw RDNA2 shader blob passed to [`super::pack_rdna2_blobs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2BlobInput {
    /// Sanitized label/filename used solely for optional stage/hash hints.
    pub name: String,
    /// Raw little-endian RDNA2 (GFX10.3) machine-code bytes.
    pub bytes: Vec<u8>,
    /// Explicit stage override; when `Auto`, filename hints and ISA inference apply.
    pub stage_override: Rdna2StageOverride,
    /// Explicit 64-bit hash override; when `None`, filename hash hints or FNV-1a apply.
    pub hash_override: Option<u64>,
    /// Optional parsed Xbox Series `FSSM` stage metadata (from a sibling `.meta` file).
    pub fssm_meta: Option<FssmStageMetadata>,
    /// Optional per-MRT fragment output scalar types (`mrt_index -> Float/Uint/Sint`).
    pub ps_mrt_types: BTreeMap<u8, MrtOutputType>,
    /// Additional zero-initialized `@location(N)` vertex outputs for paired PS compatibility.
    pub extra_vs_output_params: BTreeSet<u8>,
}

impl Rdna2BlobInput {
    /// Create a blob input with default `Auto` stage and hash resolution from filename/bytes.
    pub fn new(name: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            bytes,
            stage_override: Rdna2StageOverride::Auto,
            hash_override: None,
            fssm_meta: None,
            ps_mrt_types: BTreeMap::new(),
            extra_vs_output_params: BTreeSet::new(),
        }
    }

    /// Set an explicit stage override on this blob input.
    pub fn with_stage(mut self, stage: Rdna2StageOverride) -> Self {
        self.stage_override = stage;
        self
    }

    /// Set an explicit 64-bit hash override on this blob input.
    pub fn with_hash(mut self, hash: u64) -> Self {
        self.hash_override = Some(hash);
        self
    }

    /// Attach parsed Xbox Series `FSSM` stage metadata to this blob input.
    pub fn with_fssm_meta(mut self, fssm_meta: FssmStageMetadata) -> Self {
        self.fssm_meta = Some(fssm_meta);
        self
    }

    /// Attach per-MRT fragment output component types to this blob input.
    pub fn with_ps_mrt_types(mut self, ps_mrt_types: BTreeMap<u8, MrtOutputType>) -> Self {
        self.ps_mrt_types = ps_mrt_types;
        self
    }

    /// Attach additional zero-initialized VS output param locations to this blob input.
    pub fn with_extra_vs_output_params(mut self, extra_vs_output_params: BTreeSet<u8>) -> Self {
        self.extra_vs_output_params = extra_vs_output_params;
        self
    }
}

/// Candidate selection order when `max_pack_bytes` limits how many translated shaders fit
/// inside a single `WGPK` v1 archive.
///
/// Regardless of selection order, the written `WGPK` v1 directory table and `summary.entries`
/// are always canonically sorted by ascending 64-bit hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BudgetOrder {
    /// Legacy ascending 64-bit hash order (default for full backwards compatibility).
    #[default]
    HashOrder,
    /// Select smallest translated WGSL entries first (`(wgsl_byte_len asc, hash asc)`),
    /// maximizing packed shader count across the full `0x0000..0xffff` hash space.
    SmallestFirst,
    /// Preserve source discovery order (`manifest.json` `native_stages` appearance order first,
    /// then directory/input order), prioritizing early boot/frame shaders regardless of hash.
    ManifestOrder,
}

impl BudgetOrder {
    /// Canonical lowercase CLI/JSON identifier for this budget ordering.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HashOrder => "hash-order",
            Self::SmallestFirst => "smallest-first",
            Self::ManifestOrder => "manifest-order",
        }
    }

    /// Parse a CLI `--budget-order` value (`hash-order`, `smallest-first`, or `manifest-order`).
    pub fn parse_str(value: &str) -> Result<Self, String> {
        if value.eq_ignore_ascii_case("hash-order") {
            Ok(Self::HashOrder)
        } else if value.eq_ignore_ascii_case("smallest-first") {
            Ok(Self::SmallestFirst)
        } else if value.eq_ignore_ascii_case("manifest-order") {
            Ok(Self::ManifestOrder)
        } else {
            Err(format!(
                "invalid value for --budget-order: '{value}' (expected 'hash-order', 'smallest-first', or 'manifest-order')"
            ))
        }
    }
}

impl fmt::Display for BudgetOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Options controlling batch RDNA2 -> WGSL -> `WGPK` packing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Rdna2PackOptions {
    /// Default RDNA2 -> WGSL translation options (per-blob overrides/hints take precedence over `Auto`).
    pub translate: Rdna2TranslateOptions,
    /// `WGPK` header flags word (default `0`).
    pub pack_flags: u32,
    /// Target `WGPK` binary container version policy (`Auto` selects v1 when the archive fits in
    /// `u32::MAX` bytes and automatically upgrades to v2 when >4 GiB; `V1` forces v1; `V2` forces v2).
    pub pack_version: PackVersion,
    /// When `true`, skip individual shaders that fail I/O, hash verification, size checks, or
    /// translation/Naga validation and record them in `summary.failures` instead of aborting.
    /// Missing outputs required by active fragment inputs reject the whole manifest.
    /// Declared but unused inputs retain zero-filled interface compatibility outputs.
    pub best_effort: bool,
    /// Optional per-stage WGSL UTF-8 byte limit. When `Some(limit)`, any translated stage whose
    /// WGSL UTF-8 byte length exceeds `limit` is skipped cleanly instead of packed and counted in
    /// `summary.skipped_oversize`.
    pub max_wgsl_bytes: Option<usize>,
    /// Optional total `.wgsl.pack` byte budget (capped at `u32::MAX` when `pack_version == V1`;
    /// unrestricted 64-bit budget for `Auto` / `V2`). When `Some(limit)`, select translated stages
    /// according to `budget_order` so total output file size (header + entry table + payloads)
    /// stays within the effective budget, counting omitted stages in `summary.skipped_budget` /
    /// `summary.omitted_by_budget`.
    pub max_pack_bytes: Option<u64>,
    /// Candidate selection ordering applied when `max_pack_bytes` limits how many translated
    /// stages fit in the `WGPK` archive. Defaults to [`BudgetOrder::HashOrder`].
    pub budget_order: BudgetOrder,
    /// Optional ordered list of 64-bit shader hashes (`hash_fnv1a64`) that are always prioritized
    /// ahead of `budget_order` when `max_pack_bytes` limits how many translated stages fit in the
    /// `WGPK` archive. Duplicate hashes preserve their first-seen priority order.
    pub priority_hashes: Vec<u64>,
    /// Optional allowlist of 64-bit shader hashes (`code_identity`, `hash_fnv1a64`, or salted
    /// mesh-compute pack key). When `Some(set)`, stages outside the allowlist are filtered out
    /// BEFORE RDNA2 -> WGSL translation (while keeping paired VS/PS/MS stages together in
    /// `manifest.json` pipelines so inter-stage output validation and patching remain exact).
    /// When `None` (default), all discovered stages are translated and packed.
    pub only_hashes: Option<BTreeSet<u64>>,
    /// Optional worker thread count for parallel RDNA2 -> WGSL stage translation.
    /// When `None`, defaults to `std::thread::available_parallelism()` (falling back to `1`).
    /// Values `< 1` are clamped to `1`. Use `Some(1)` for single-threaded execution.
    pub jobs: Option<usize>,
    /// Integer texture slots the runtime recorded (`--sample-type-hints`, Refs `#663`): a hinted
    /// stage's texture at that `(group, binding)` is declared `texture_*<u32|i32>`.
    pub sample_type_hints: super::sample_type_hints::SampleTypeHints,
    /// Storage texture UAV formats the runtime recorded (`--storage-format-hints`): a hinted
    /// stage's storage texture at that `(group, binding)` is declared with its exact WebGPU format.
    pub storage_format_hints: super::storage_format_hints::StorageFormatHints,
    /// SRV `Shader4ComponentMapping` swizzles the runtime recorded (`--swizzle-hints`, `#2419`):
    /// a hinted stage's sampled texture at that `(group, binding)` applies the exact swizzle.
    pub swizzle_hints: super::swizzle_hints::SrvSwizzleHints,
    /// Per-shader disk cache (`--shader-cache <dir>`, ROADMAP B1): stages whose code, options and
    /// hints match a cached translation from this translator build skip translation.
    pub shader_cache: Option<std::sync::Arc<super::disk_cache::ShaderDiskCache>>,
    /// `--strict-hints`: fail any stage whose Pass-2 hinted re-translation fails Naga validation
    /// instead of falling back to Pass 1.
    pub strict_hints: bool,
    /// Optional shared accumulator recording Pass-2 hint match/applied/failure diagnostics.
    pub hint_tracker: Option<std::sync::Arc<super::storage_format_hints::HintApplyTracker>>,
}

impl Rdna2PackOptions {
    /// Resolve the effective worker thread count (`>= 1`).
    pub fn effective_jobs(&self) -> usize {
        self.jobs
            .unwrap_or_else(|| {
                thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            })
            .max(1)
    }
}

/// Strictly sanitized per-shader entry summary for [`Rdna2PackSummary`]
/// (zero host paths, zero filenames, zero raw bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2PackEntrySummary {
    pub hash_fnv1a64: u64,
    pub stage: ShaderStage,
    pub entry_point: String,
    pub naga_validated: bool,
    pub translated_op_count: usize,
    pub unsupported_op_count: usize,
    pub wgsl_byte_len: usize,
    pub vertex_input_mode: String,
    pub bindings: Vec<WgslBindingInfo>,
    pub vertex_inputs: Vec<WgslVertexInputInfo>,
    pub vs_outputs: Vec<WgslStageParamInfo>,
    pub ps_inputs: Vec<WgslStageParamInfo>,
    pub mesh_output: Option<MeshOutputLayout>,
    pub rt_arena: bool,
    pub address_sources: Vec<crate::reflect::RtAddressSource>,
    pub ro_pack: Option<crate::reflect::StageRoPack>,
    pub st_spill: Option<crate::reflect::StageStSpill>,
    pub sbuf_strides: Option<crate::reflect::StageSbufStrides>,
    /// Dynamic descriptor heap view block (#2419, native packs).
    pub dyn_heap: Option<crate::rdna2_to_wgsl::StageDynHeap>,
    pub rt_prelude_version: Option<u32>,
    pub bvh_ops: u32,
    pub raw_address: bool,
    pub atomic64: bool,
    pub rect_list_expanded: bool,
    pub binding_pack: BindingPackStats,
    /// See [`crate::rdna2_to_wgsl::Rdna2WgslOutput::barriers_split`].
    pub barriers_split: usize,
    /// See [`crate::rdna2_to_wgsl::Rdna2WgslOutput::barriers_dropped`].
    pub barriers_dropped: usize,
}

/// Strictly sanitized record of an individual shader that failed packing (zero host paths,
/// zero usernames, zero raw bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2PackFailureSummary {
    pub code_identity: Option<u64>,
    pub stage: Option<ShaderStage>,
    pub reason: String,
}

/// Strictly sanitized summary of a batch RDNA2 -> WGSL -> `WGPK` pack operation.
///
/// Contains only deterministic aggregate and per-entry metrics: zero host paths,
/// zero usernames, zero filenames, and zero raw shader bytes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Rdna2PackSummary {
    pub pack_version: u32,
    pub total_blobs: usize,
    pub translated_ok: usize,
    pub skipped_or_failed: usize,
    pub failed: usize,
    pub manifest_duplicates_skipped: usize,
    pub budget_order: BudgetOrder,
    pub skipped_oversize: usize,
    pub skipped_budget: usize,
    pub omitted_by_budget: usize,
    pub priority_hashes_requested: usize,
    pub priority_hashes_packed: usize,
    pub largest_wgsl_bytes: usize,
    pub total_wgsl_bytes: u64,
    pub vertex_count: usize,
    pub pixel_count: usize,
    pub compute_count: usize,
    pub vertex_packed: usize,
    pub fragment_packed: usize,
    pub compute_packed: usize,
    /// Subset of `compute_packed` entries that are mesh-to-compute translations (`mesh_output.is_some()`).
    pub mesh_compute_packed: usize,
    /// Packed stages with at least one branch-paired `s_barrier` hoisted out of divergent flow.
    pub barrier_split_stages: usize,
    /// Packed stages that skipped at least one `s_barrier` not proven workgroup-uniform
    /// (warning; `--strict-barriers` rejects these stages instead).
    pub barrier_unproven_stages: usize,
    /// Total `s_barrier`s skipped across `barrier_unproven_stages`.
    pub barriers_dropped: usize,
    pub pack_bytes: usize,
    pub binding_limits: PackBindingLimitSummary,
    pub entries: Vec<Rdna2PackEntrySummary>,
    pub failures: Vec<Rdna2PackFailureSummary>,
}

/// Complete output of [`super::pack_rdna2_blobs`], [`super::pack_rdna2_directory`], or
/// [`super::pack_rdna2_manifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rdna2PackResult {
    /// Serialized `WGPK` v1 binary `.wgsl.pack` bytes.
    pub pack_bytes: Vec<u8>,
    /// Packed WGSL entries in deterministic ascending hash order.
    pub entries: Vec<PackEntry>,
    /// Strictly sanitized summary metrics.
    pub summary: Rdna2PackSummary,
}

/// Errors produced when packing RDNA2 shader directories, manifests, or blobs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rdna2PackError {
    InvalidInputDir(String),
    InvalidManifest(String),
    InvalidPriorityHashes(String),
    InvalidSampleTypeHints(String),
    InvalidStorageFormatHints(String),
    InvalidSwizzleHints(String),
    HashMismatch {
        expected: u64,
        actual: u64,
        stage: ShaderStage,
    },
    ShaderFailed {
        code_identity: Option<u64>,
        stage: Option<ShaderStage>,
        reason: String,
    },
    Io(String),
    Pack(PackError),
}

impl fmt::Display for Rdna2PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInputDir(msg) => write!(f, "invalid RDNA2 input directory: {msg}"),
            Self::InvalidManifest(msg) => write!(f, "invalid pipeline-dump manifest: {msg}"),
            Self::InvalidPriorityHashes(msg) => write!(f, "invalid priority hashes list: {msg}"),
            Self::InvalidSampleTypeHints(msg) => write!(f, "invalid sample type hints: {msg}"),
            Self::InvalidStorageFormatHints(msg) => {
                write!(f, "invalid storage format hints: {msg}")
            }
            Self::InvalidSwizzleHints(msg) => write!(f, "invalid swizzle hints: {msg}"),
            Self::HashMismatch {
                expected,
                actual,
                stage,
            } => write!(
                f,
                "RDNA2 {} shader FNV-1a 64 hash mismatch: expected {}, actual {}",
                stage.as_str(),
                format_shader_hash(*expected),
                format_shader_hash(*actual)
            ),
            Self::ShaderFailed {
                code_identity,
                stage,
                reason,
            } => {
                let id_str = code_identity
                    .map(format_shader_hash)
                    .unwrap_or_else(|| "<unknown>".to_string());
                let stage_str = stage.map(ShaderStage::as_str).unwrap_or("unknown");
                write!(f, "RDNA2 shader {id_str} ({stage_str}) failed: {reason}")
            }
            Self::Io(msg) => write!(f, "I/O error while packing RDNA2 shaders: {msg}"),
            Self::Pack(err) => write!(f, "failed to serialize WGPK pack: {err}"),
        }
    }
}

impl std::error::Error for Rdna2PackError {}
