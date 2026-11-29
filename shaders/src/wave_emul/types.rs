//! Core wave emulation data types, strategies, options, and lowering reports.

use std::fmt;

use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use naga::{CollectiveOperation, SubgroupOperation};

use crate::compat::{CompatAudit, CompatIssue, CompatIssueKind, CompatSeverity};

use super::spirv_scan::{
    GROUP_OP_CLUSTERED_REDUCE, GROUP_OP_EXCLUSIVE_SCAN, GROUP_OP_INCLUSIVE_SCAN, GROUP_OP_REDUCE,
};
/// Lane count for RDNA2 Wave32 mode.
pub const WAVE32_LANE_COUNT: u32 = 32;

/// Lane count assumed by `--wave64-emulate` (RDNA2 Wave64).
pub const WAVE64_LANE_COUNT: u32 = 64;

/// RDNA2 wave width emulated by [`WaveStrategy::WorkgroupEmulation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum WaveSize {
    Wave32,
    #[default]
    Wave64,
}

impl WaveSize {
    pub const fn lane_count(self) -> u32 {
        match self {
            Self::Wave32 => WAVE32_LANE_COUNT,
            Self::Wave64 => WAVE64_LANE_COUNT,
        }
    }

    /// Bitmask clamping a lane index to `0..31` (Wave32) or `0..63` (Wave64).
    pub const fn lane_mask(self) -> u32 {
        self.lane_count() - 1
    }

    /// Bit shift dividing `local_invocation_index` into its wave index (`5` or `6`).
    pub const fn wave_shift(self) -> u32 {
        match self {
            Self::Wave32 => 5,
            Self::Wave64 => 6,
        }
    }

    /// Bitmask rounding `local_invocation_index` down to the start of its wave.
    pub const fn wave_base_mask(self) -> u32 {
        !self.lane_mask()
    }
}

/// Default identifier prefix for generated helper functions, globals, and WGSL declarations.
pub const DEFAULT_HELPER_PREFIX: &str = "pg6w_";

/// WebGPU baseline default `maxComputeWorkgroupStorageSize`.
pub const WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE: u32 = 16384;

/// WebGPU baseline default `maxComputeWorkgroupsPerDimension`.
pub const WEBGPU_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION: u32 = 65535;

/// WGSL directive required in front of a module lowered with [`WaveStrategy::NativeSubgroups`].
pub const WGSL_SUBGROUPS_ENABLE: &str = "enable subgroups;\n";

// ---------------------------------------------------------------------------
// Wave intrinsic model
// ---------------------------------------------------------------------------

/// Combining operation of a wave reduction or scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaveOp {
    All,
    Any,
    Add,
    Mul,
    Min,
    Max,
    And,
    Or,
    Xor,
}

impl WaveOp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Any => "any",
            Self::Add => "add",
            Self::Mul => "mul",
            Self::Min => "min",
            Self::Max => "max",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
        }
    }

    pub(super) const fn from_naga(op: SubgroupOperation) -> Self {
        match op {
            SubgroupOperation::All => Self::All,
            SubgroupOperation::Any => Self::Any,
            SubgroupOperation::Add => Self::Add,
            SubgroupOperation::Mul => Self::Mul,
            SubgroupOperation::Min => Self::Min,
            SubgroupOperation::Max => Self::Max,
            SubgroupOperation::And => Self::And,
            SubgroupOperation::Or => Self::Or,
            SubgroupOperation::Xor => Self::Xor,
        }
    }

    /// `true` if combining identical lane values yields that value (`x op x == x`).
    pub const fn is_idempotent(self) -> bool {
        matches!(
            self,
            Self::All | Self::Any | Self::Min | Self::Max | Self::And | Self::Or
        )
    }
}

impl fmt::Display for WaveOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// SPIR-V `GroupOperation` of a wave reduction, scan, or ballot bit count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaveGroupOp {
    Reduce,
    InclusiveScan,
    ExclusiveScan,
    ClusteredReduce,
    /// `PartitionedReduceNV` / `PartitionedInclusiveScanNV` / `PartitionedExclusiveScanNV`.
    Partitioned,
    Other(u32),
}

impl WaveGroupOp {
    pub(super) const fn from_spirv(value: u32) -> Self {
        match value {
            GROUP_OP_REDUCE => Self::Reduce,
            GROUP_OP_INCLUSIVE_SCAN => Self::InclusiveScan,
            GROUP_OP_EXCLUSIVE_SCAN => Self::ExclusiveScan,
            GROUP_OP_CLUSTERED_REDUCE => Self::ClusteredReduce,
            6..=8 => Self::Partitioned,
            other => Self::Other(other),
        }
    }

    pub(super) const fn from_naga(op: CollectiveOperation) -> Self {
        match op {
            CollectiveOperation::Reduce => Self::Reduce,
            CollectiveOperation::InclusiveScan => Self::InclusiveScan,
            CollectiveOperation::ExclusiveScan => Self::ExclusiveScan,
        }
    }

    pub(super) const fn is_basic(self) -> bool {
        matches!(
            self,
            Self::Reduce | Self::InclusiveScan | Self::ExclusiveScan
        )
    }
}

impl fmt::Display for WaveGroupOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reduce => f.write_str("Reduce"),
            Self::InclusiveScan => f.write_str("InclusiveScan"),
            Self::ExclusiveScan => f.write_str("ExclusiveScan"),
            Self::ClusteredReduce => f.write_str("ClusteredReduce"),
            Self::Partitioned => f.write_str("Partitioned"),
            Self::Other(value) => write!(f, "GroupOperation({value})"),
        }
    }
}

/// Whether an intrinsic's result depends only on the calling lane or on other lanes' data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LaneDependency {
    /// Computed from the calling lane's own inputs (lane index, wave size, a mask value).
    LaneLocal,
    /// Reads data from other lanes of the wave.
    CrossLane,
}

impl LaneDependency {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LaneLocal => "lane-local",
            Self::CrossLane => "cross-lane",
        }
    }
}

/// A wave/subgroup intrinsic, independent of its SPIR-V or naga IR spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaveIntrinsic {
    /// `SubgroupSize` built-in (`WaveGetLaneCount`).
    LaneCount,
    /// `SubgroupLocalInvocationId` built-in (`WaveGetLaneIndex`).
    LaneIndex,
    /// `Subgroup{Eq,Ge,Gt,Le,Lt}Mask` built-ins.
    LaneMask,
    /// `NumSubgroups` built-in.
    NumWaves,
    /// `SubgroupId` built-in.
    WaveIndex,
    IsFirstLane,
    AllEqual,
    Ballot,
    InverseBallot,
    BallotBitExtract,
    BallotBitCount(WaveGroupOp),
    BallotFindLsb,
    BallotFindMsb,
    Collective(WaveOp, WaveGroupOp),
    ReadFirstLane,
    ReadLaneAt,
    Shuffle,
    ShuffleXor,
    ShuffleUp,
    ShuffleDown,
    QuadBroadcast,
    QuadSwap,
    QuadVote,
    Rotate,
    Partition,
}

impl WaveIntrinsic {
    /// The HLSL Shader Model 6 intrinsic this construct is generated from, when there is one.
    pub const fn hlsl_name(self) -> &'static str {
        match self {
            Self::LaneCount => "WaveGetLaneCount",
            Self::LaneIndex => "WaveGetLaneIndex",
            Self::IsFirstLane => "WaveIsFirstLane",
            Self::AllEqual => "WaveActiveAllEqual",
            Self::Ballot => "WaveActiveBallot",
            Self::BallotBitCount(WaveGroupOp::Reduce) => "WaveActiveCountBits",
            Self::BallotBitCount(WaveGroupOp::ExclusiveScan) => "WavePrefixCountBits",
            Self::Collective(WaveOp::All, WaveGroupOp::Reduce) => "WaveActiveAllTrue",
            Self::Collective(WaveOp::Any, WaveGroupOp::Reduce) => "WaveActiveAnyTrue",
            Self::Collective(WaveOp::Add, WaveGroupOp::Reduce) => "WaveActiveSum",
            Self::Collective(WaveOp::Mul, WaveGroupOp::Reduce) => "WaveActiveProduct",
            Self::Collective(WaveOp::Min, WaveGroupOp::Reduce) => "WaveActiveMin",
            Self::Collective(WaveOp::Max, WaveGroupOp::Reduce) => "WaveActiveMax",
            Self::Collective(WaveOp::And, WaveGroupOp::Reduce) => "WaveActiveBitAnd",
            Self::Collective(WaveOp::Or, WaveGroupOp::Reduce) => "WaveActiveBitOr",
            Self::Collective(WaveOp::Xor, WaveGroupOp::Reduce) => "WaveActiveBitXor",
            Self::Collective(WaveOp::Add, WaveGroupOp::ExclusiveScan) => "WavePrefixSum",
            Self::Collective(WaveOp::Mul, WaveGroupOp::ExclusiveScan) => "WavePrefixProduct",
            Self::Collective(_, WaveGroupOp::Partitioned) => "WaveMultiPrefix*",
            Self::ReadFirstLane => "WaveReadLaneFirst",
            Self::ReadLaneAt | Self::Shuffle => "WaveReadLaneAt",
            Self::QuadBroadcast => "QuadReadLaneAt",
            Self::QuadSwap => "QuadReadAcrossX/Y/Diagonal",
            Self::QuadVote => "QuadAny/QuadAll",
            Self::Partition => "WaveMatch",
            _ => "(no direct HLSL intrinsic)",
        }
    }

    /// Whether the result reads other lanes' data.
    pub const fn lane_dependency(self) -> LaneDependency {
        match self {
            Self::LaneCount
            | Self::LaneIndex
            | Self::LaneMask
            | Self::NumWaves
            | Self::WaveIndex
            | Self::InverseBallot
            | Self::BallotBitExtract
            | Self::BallotBitCount(_)
            | Self::BallotFindLsb
            | Self::BallotFindMsb => LaneDependency::LaneLocal,
            _ => LaneDependency::CrossLane,
        }
    }

    pub(super) const fn is_quad(self) -> bool {
        matches!(self, Self::QuadBroadcast | Self::QuadSwap | Self::QuadVote)
    }
}

impl fmt::Display for WaveIntrinsic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BallotBitCount(group) => write!(f, "BallotBitCount({group})"),
            Self::Collective(op, group) => write!(f, "Collective({op}, {group})"),
            other => write!(f, "{other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// naga IR lowering: public API
// ---------------------------------------------------------------------------

/// Wave64 lowering strategy applied by [`lower_wave_ops`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaveStrategy {
    /// Lane-free lowering: uniform-operand identities, plus the wave-of-1 model when allowed.
    SingleLane,
    /// Keep the operations as WGSL `subgroups` built-ins (optional WebGPU feature).
    NativeSubgroups,
    /// Emulate Wave64 inside compute workgroups with `var<workgroup>` scratch and barriers.
    WorkgroupEmulation,
}

/// RDNA2 wave lowering mode (`#2178`).
///
/// Defaults to [`WaveEmulMode::WorkgroupLds`] so baseline WebGPU adapters without the optional
/// `subgroups` feature remain 100% supported with zero behavior change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum WaveEmulMode {
    /// Baseline WebGPU lowering via `var<workgroup> pg6_wave_lds` and `workgroupBarrier()`.
    #[default]
    WorkgroupLds,
    /// Hardware WebGPU `subgroups` (`enable subgroups;`) fast path using 1-cycle subgroup
    /// builtins (`subgroupBroadcastFirst`, `subgroupBallot`, `subgroupShuffle`,
    /// `subgroupShuffleXor`, `subgroupAdd`/`Min`/`Max`/`And`/`Or`/`Xor`,
    /// `subgroupExclusiveAdd`), falling back to `pg6_wave_lds` only for ops that cannot be
    /// expressed with hardware subgroup intrinsics (such as forward scatter `ds_permute_b32`).
    Subgroups,
}

impl WaveEmulMode {
    /// Canonical lowercase CLI/JSON identifier for this wave lowering mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WorkgroupLds => "lds",
            Self::Subgroups => "subgroups",
        }
    }

    /// Parse a CLI `--wave-mode` value (`lds` / `workgroup-lds` or `subgroups`).
    pub fn parse_str(value: &str) -> Result<Self, String> {
        if value.eq_ignore_ascii_case("lds")
            || value.eq_ignore_ascii_case("workgroup-lds")
            || value.eq_ignore_ascii_case("workgroup_lds")
        {
            Ok(Self::WorkgroupLds)
        } else if value.eq_ignore_ascii_case("subgroups") || value.eq_ignore_ascii_case("subgroup")
        {
            Ok(Self::Subgroups)
        } else {
            Err(format!(
                "invalid value for --wave-mode: '{value}' (expected 'lds' or 'subgroups')"
            ))
        }
    }

    /// Map this mode to the corresponding SPIR-V/Naga IR [`WaveStrategy`].
    pub const fn to_wave_strategy(self) -> WaveStrategy {
        match self {
            Self::WorkgroupLds => WaveStrategy::WorkgroupEmulation,
            Self::Subgroups => WaveStrategy::NativeSubgroups,
        }
    }

    /// WGSL directive preamble required when hardware subgroup ops are emitted in this mode.
    pub const fn wgsl_preamble(self) -> &'static str {
        match self {
            Self::WorkgroupLds => "",
            Self::Subgroups => WGSL_SUBGROUPS_ENABLE,
        }
    }
}

impl fmt::Display for WaveEmulMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl WaveStrategy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleLane => "SingleLane",
            Self::NativeSubgroups => "NativeSubgroups",
            Self::WorkgroupEmulation => "WorkgroupEmulation",
        }
    }
}

impl fmt::Display for WaveStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a lowered wave operation is correct (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoweringCondition {
    Exact,
    UniformOperand,
    WorkgroupUniformControlFlow,
    RuntimeSubgroupSize64,
    Wave1Model,
}

impl LoweringCondition {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "Exact",
            Self::UniformOperand => "UniformOperand",
            Self::WorkgroupUniformControlFlow => "WorkgroupUniformControlFlow",
            Self::RuntimeSubgroupSize64 => "RuntimeSubgroupSize64",
            Self::Wave1Model => "Wave1Model",
        }
    }

    /// `true` when the result can differ from Wave64 hardware (`Wave1Model` always,
    /// `RuntimeSubgroupSize64` unless the runtime verified a fixed 64-lane subgroup size).
    pub const fn may_differ_from_wave64(self) -> bool {
        matches!(self, Self::Wave1Model | Self::RuntimeSubgroupSize64)
    }
}

impl fmt::Display for LoweringCondition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Options for [`lower_wave_ops`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveLoweringOptions {
    pub strategy: WaveStrategy,
    /// Emulated wave width (`Wave64` by default, or `Wave32` for RDNA2 Wave32 shaders).
    pub wave_size: WaveSize,
    /// Accept [`LoweringCondition::Wave1Model`] approximations under [`WaveStrategy::SingleLane`].
    pub allow_wave1_model: bool,
    /// Prefix for generated identifiers; made unique against the module's names.
    pub helper_prefix: String,
    /// Workgroup storage budget for [`WaveStrategy::WorkgroupEmulation`] scratch arrays
    /// (including the module's own `var<workgroup>` variables).
    pub max_workgroup_storage_bytes: u32,
}

impl WaveLoweringOptions {
    pub fn new(strategy: WaveStrategy) -> Self {
        Self {
            strategy,
            wave_size: WaveSize::Wave64,
            allow_wave1_model: false,
            helper_prefix: DEFAULT_HELPER_PREFIX.to_string(),
            max_workgroup_storage_bytes: WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE,
        }
    }

    /// Build [`WaveLoweringOptions`] directly from a [`WaveEmulMode`].
    pub fn from_emul_mode(mode: WaveEmulMode) -> Self {
        Self::new(mode.to_wave_strategy())
    }
}

/// One wave operation lowered by [`lower_wave_ops`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoweredWaveOp {
    /// `entry point 'name'`, `function 'name'`, optionally with the argument index.
    pub location: String,
    pub intrinsic: WaveIntrinsic,
    pub strategy: WaveStrategy,
    pub condition: LoweringCondition,
    /// Generated helper function called in place of the operation, if any.
    pub helper: Option<String>,
}

/// A wave operation [`lower_wave_ops`] refused to lower, with the precise reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveBlocker {
    pub location: String,
    pub intrinsic: Option<WaveIntrinsic>,
    pub reason: String,
}

/// Result of [`lower_wave_ops`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WaveLoweringReport {
    /// The module was rewritten (no blockers, post-lowering validation passed).
    pub applied: bool,
    pub lowered: Vec<LoweredWaveOp>,
    pub blockers: Vec<WaveBlocker>,
    /// Generated helper functions, in module order.
    pub helper_functions: Vec<String>,
    /// The lowered module still contains subgroup operations (native strategy).
    pub requires_subgroups_feature: bool,
    /// Bytes of `var<workgroup>` scratch added by the emulation helpers.
    pub workgroup_scratch_bytes: u32,
}

impl WaveLoweringReport {
    /// No wave operation was found.
    pub fn is_empty(&self) -> bool {
        self.lowered.is_empty() && self.blockers.is_empty()
    }

    pub fn has_blockers(&self) -> bool {
        !self.blockers.is_empty()
    }

    /// Directives that must precede the WGSL written from the lowered module.
    pub const fn wgsl_preamble(&self) -> &'static str {
        if self.requires_subgroups_feature {
            WGSL_SUBGROUPS_ENABLE
        } else {
            ""
        }
    }

    /// Validator configured for the lowered module: WebGPU baseline, plus the `subgroups`
    /// capability (compute and fragment stages) when the native strategy kept operations.
    pub fn validator(&self) -> Validator {
        if self.requires_subgroups_feature {
            let mut validator = Validator::new(ValidationFlags::all(), Capabilities::SUBGROUP);
            validator
                .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
                .subgroup_operations(SubgroupOperationSet::all());
            validator
        } else {
            Validator::new(ValidationFlags::all(), Capabilities::empty())
        }
    }

    /// Render blockers (and approximations) as [`CompatAudit`] findings.
    pub fn to_compat_audit(&self) -> CompatAudit {
        let mut audit = CompatAudit::default();
        for blocker in &self.blockers {
            let what = blocker
                .intrinsic
                .map(|i| format!("{i} [{}]", i.hlsl_name()))
                .unwrap_or_else(|| "wave lowering".to_string());
            audit.push_unique(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::SubgroupWave64,
                message: format!("{what} in {}: {}", blocker.location, blocker.reason),
                hint: Some(
                    "choose another WaveStrategy or restructure the wave use upstream".to_string(),
                ),
            });
        }
        for op in &self.lowered {
            let severity = if op.condition.may_differ_from_wave64() {
                CompatSeverity::Warning
            } else {
                CompatSeverity::Rewritten
            };
            audit.push_unique(CompatIssue {
                severity,
                kind: CompatIssueKind::SubgroupWave64,
                message: format!(
                    "{} [{}] in {} lowered by {} ({})",
                    op.intrinsic,
                    op.intrinsic.hlsl_name(),
                    op.location,
                    op.strategy,
                    op.condition
                ),
                hint: None,
            });
        }
        audit
    }
}
