//! SPIR-V word framing, entry-point call graph, and wave/mesh usage detection.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use crate::compat::{CompatAudit, CompatIssue, CompatIssueKind, CompatSeverity, SpirvStreamError};
use crate::convert::SPIRV_MAGIC;

use super::mesh_compute::MeshTopology;
use super::types::{LaneDependency, WaveGroupOp, WaveIntrinsic, WaveOp};
// ---------------------------------------------------------------------------
// SPIR-V constants (Khronos SPIR-V Unified Registry)
// ---------------------------------------------------------------------------

pub(super) const SPIRV_HEADER_WORDS: usize = 5;

pub(super) const OP_ENTRY_POINT: u16 = 15;
pub(super) const OP_EXECUTION_MODE: u16 = 16;
pub(super) const OP_TYPE_BOOL: u16 = 20;
pub(super) const OP_TYPE_INT: u16 = 21;
pub(super) const OP_TYPE_POINTER: u16 = 32;
pub(super) const OP_CONSTANT: u16 = 43;
pub(super) const OP_FUNCTION: u16 = 54;
pub(super) const OP_FUNCTION_END: u16 = 56;
pub(super) const OP_FUNCTION_CALL: u16 = 57;
pub(super) const OP_VARIABLE: u16 = 59;
pub(super) const OP_LOAD: u16 = 61;
pub(super) const OP_DECORATE: u16 = 71;
pub(super) const OP_MEMBER_DECORATE: u16 = 72;
pub(super) const OP_DECORATION_GROUP: u16 = 73;
pub(super) const OP_GROUP_DECORATE: u16 = 74;
pub(super) const OP_GROUP_MEMBER_DECORATE: u16 = 75;
pub(super) const OP_COMPOSITE_EXTRACT: u16 = 81;
pub(super) const OP_IADD: u16 = 128;
pub(super) const OP_ISUB: u16 = 130;
pub(super) const OP_SELECT: u16 = 169;
pub(super) const OP_IEQUAL: u16 = 170;
pub(super) const OP_UGREATER_THAN_EQUAL: u16 = 174;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub(super) const OP_BITWISE_AND: u16 = 199;
pub(super) const OP_BIT_COUNT: u16 = 205;
pub(super) const OP_DECORATE_ID: u16 = 332;
pub(super) const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
pub(super) const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
pub(super) const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub(super) const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
pub(super) const OP_SUBGROUP_BALLOT_KHR: u16 = 4421;
pub(super) const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
pub(super) const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
pub(super) const OP_DECORATE_STRING: u16 = 5632;
pub(super) const OP_MEMBER_DECORATE_STRING: u16 = 5633;

pub(super) const DECORATION_BUILTIN: u32 = 11;
pub(super) const STORAGE_CLASS_INPUT: u32 = 1;
pub(super) const STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

pub(super) const BUILTIN_SUBGROUP_SIZE: u32 = 36;
pub(super) const BUILTIN_NUM_SUBGROUPS: u32 = 38;
pub(super) const BUILTIN_SUBGROUP_ID: u32 = 40;
pub(super) const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub(super) const BUILTIN_SUBGROUP_EQ_MASK: u32 = 4416;
pub(super) const BUILTIN_SUBGROUP_LT_MASK: u32 = 4420;

pub(super) const EXEC_MODEL_VERTEX: u32 = 0;
pub(super) const EXEC_MODEL_FRAGMENT: u32 = 4;
pub(super) const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub(super) const EXEC_MODEL_TASK_NV: u32 = 5267;
pub(super) const EXEC_MODEL_MESH_NV: u32 = 5268;
pub(super) const EXEC_MODEL_TASK_EXT: u32 = 5364;
pub(super) const EXEC_MODEL_MESH_EXT: u32 = 5365;

pub(super) const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub(super) const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
pub(super) const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
pub(super) const EXEC_MODE_SUBGROUP_SIZE: u32 = 35;
pub(super) const EXEC_MODE_OUTPUT_LINES_EXT: u32 = 5269;
pub(super) const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
pub(super) const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

pub(super) const GROUP_OP_REDUCE: u32 = 0;
pub(super) const GROUP_OP_INCLUSIVE_SCAN: u32 = 1;
pub(super) const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
pub(super) const GROUP_OP_CLUSTERED_REDUCE: u32 = 3;

// ---------------------------------------------------------------------------
// SPIR-V framing helpers
// ---------------------------------------------------------------------------

pub(super) fn spirv_instructions(words: &[u32]) -> Result<Vec<&[u32]>, SpirvStreamError> {
    if words.len() < SPIRV_HEADER_WORDS {
        return Err(SpirvStreamError::TooShort {
            actual_words: words.len(),
            min_words: SPIRV_HEADER_WORDS,
        });
    }
    if words[0] != SPIRV_MAGIC {
        return Err(SpirvStreamError::InvalidMagic {
            magic: words[0],
            is_big_endian: words[0] == SPIRV_MAGIC.swap_bytes(),
        });
    }

    let mut instructions = Vec::new();
    let mut offset = SPIRV_HEADER_WORDS;
    while offset < words.len() {
        let header = words[offset];
        let word_count = (header >> 16) as usize;
        let opcode = (header & 0xffff) as u16;
        if word_count == 0 {
            return Err(SpirvStreamError::InvalidWordCount {
                word_offset: offset,
                opcode,
            });
        }
        let end = offset + word_count;
        if end > words.len() {
            return Err(SpirvStreamError::TruncatedInstruction {
                word_offset: offset,
                opcode,
                declared_words: word_count,
                available_words: words.len() - offset,
            });
        }
        instructions.push(&words[offset..end]);
        offset = end;
    }
    Ok(instructions)
}

pub(super) fn inst_opcode(inst: &[u32]) -> u16 {
    (inst[0] & 0xffff) as u16
}

pub(super) fn make_inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
    let mut inst = Vec::with_capacity(operands.len() + 1);
    inst.push((((operands.len() + 1) as u32) << 16) | u32::from(opcode));
    inst.extend_from_slice(operands);
    inst
}

/// Decode a literal string operand; returns the string and the number of words it occupies.
pub(super) fn decode_literal_string(operands: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (index, word) in operands.iter().enumerate() {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), index + 1);
            }
            bytes.push(byte);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), operands.len())
}

pub(super) struct SpirvEntryPoint {
    pub(super) inst_index: usize,
    pub(super) model: u32,
    pub(super) function: u32,
    pub(super) name: String,
    pub(super) interface: Vec<u32>,
}

/// Entry points and the `OpFunctionCall` graph of a SPIR-V module.
pub(super) struct SpirvCallGraph {
    pub(super) entry_points: Vec<SpirvEntryPoint>,
    pub(super) calls: HashMap<u32, BTreeSet<u32>>,
}

impl SpirvCallGraph {
    pub(super) fn build(instructions: &[&[u32]]) -> Self {
        let mut entry_points = Vec::new();
        let mut calls: HashMap<u32, BTreeSet<u32>> = HashMap::new();
        let mut current_function = None;
        for (inst_index, inst) in instructions.iter().enumerate() {
            match inst_opcode(inst) {
                OP_ENTRY_POINT if inst.len() >= 4 => {
                    let (name, consumed) = decode_literal_string(&inst[3..]);
                    entry_points.push(SpirvEntryPoint {
                        inst_index,
                        model: inst[1],
                        function: inst[2],
                        name,
                        interface: inst[(3 + consumed).min(inst.len())..].to_vec(),
                    });
                }
                OP_FUNCTION if inst.len() >= 3 => current_function = Some(inst[2]),
                OP_FUNCTION_END => current_function = None,
                OP_FUNCTION_CALL if inst.len() >= 4 => {
                    if let Some(caller) = current_function {
                        calls.entry(caller).or_default().insert(inst[3]);
                    }
                }
                _ => {}
            }
        }
        Self {
            entry_points,
            calls,
        }
    }

    pub(super) fn reachable_from(&self, root: u32) -> BTreeSet<u32> {
        let mut seen = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(function) = pending.pop() {
            if seen.insert(function)
                && let Some(callees) = self.calls.get(&function)
            {
                pending.extend(callees.iter().copied());
            }
        }
        seen
    }
}

// ---------------------------------------------------------------------------
// Detection & classification (SPIR-V level)
// ---------------------------------------------------------------------------

/// Shader stage of a SPIR-V entry point, as seen by the wave/mesh scanner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaveShaderStage {
    Vertex,
    Fragment,
    Compute,
    Task,
    Mesh,
    /// Any other SPIR-V execution model (raw value).
    Other(u32),
}

impl WaveShaderStage {
    const fn from_execution_model(model: u32) -> Self {
        match model {
            EXEC_MODEL_VERTEX => Self::Vertex,
            EXEC_MODEL_FRAGMENT => Self::Fragment,
            EXEC_MODEL_GL_COMPUTE => Self::Compute,
            EXEC_MODEL_TASK_NV | EXEC_MODEL_TASK_EXT => Self::Task,
            EXEC_MODEL_MESH_NV | EXEC_MODEL_MESH_EXT => Self::Mesh,
            other => Self::Other(other),
        }
    }
}

impl fmt::Display for WaveShaderStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vertex => f.write_str("vertex"),
            Self::Fragment => f.write_str("fragment"),
            Self::Compute => f.write_str("compute"),
            Self::Task => f.write_str("task"),
            Self::Mesh => f.write_str("mesh"),
            Self::Other(model) => write!(f, "ExecutionModel({model})"),
        }
    }
}

/// Aggregated uses of one wave intrinsic (one SPIR-V spelling) in a module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveUse {
    pub intrinsic: WaveIntrinsic,
    /// SPIR-V opcode of the instruction, or `None` for a built-in variable load.
    pub spirv_opcode: Option<u16>,
    pub occurrences: usize,
    /// Entry points whose static call graph reaches a use (declaration order).
    pub entry_points: Vec<String>,
    pub stages: Vec<WaveShaderStage>,
    /// naga 30's SPIR-V front end parses this spelling into naga IR.
    pub naga_front_end: bool,
    /// [`canonicalize_wave_spirv`] rewrites this spelling into naga-parseable SPIR-V.
    pub canonicalizable: bool,
}

impl WaveUse {
    pub const fn lane_dependency(&self) -> LaneDependency {
        self.intrinsic.lane_dependency()
    }

    /// `true` if the use can reach [`lower_wave_ops`] (directly or after canonicalization).
    pub const fn reaches_ir_lowering(&self) -> bool {
        self.naga_front_end || self.canonicalizable
    }
}

/// Mesh / amplification (task) entry point found by [`scan_wave_usage_spirv`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshUsage {
    pub entry_point: String,
    pub stage: WaveShaderStage,
    pub max_vertices: Option<u32>,
    pub max_primitives: Option<u32>,
    pub topology: Option<MeshTopology>,
    pub workgroup_size: Option<[u32; 3]>,
    /// The entry point's call graph contains `OpSetMeshOutputsEXT`.
    pub sets_mesh_outputs: bool,
    /// The entry point's call graph contains `OpEmitMeshTasksEXT`.
    pub emits_mesh_tasks: bool,
}

/// Structured wave/subgroup and mesh usage report for one SPIR-V module.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WaveUsageReport {
    pub uses: Vec<WaveUse>,
    pub mesh: Vec<MeshUsage>,
    /// `OpExecutionMode SubgroupSize` request, if any.
    pub requested_subgroup_size: Option<u32>,
    /// The module declares a `TaskPayloadWorkgroupEXT` variable.
    pub uses_task_payload: bool,
}

impl WaveUsageReport {
    pub fn is_empty(&self) -> bool {
        self.uses.is_empty()
            && self.mesh.is_empty()
            && self.requested_subgroup_size.is_none()
            && !self.uses_task_payload
    }

    pub fn has_cross_lane(&self) -> bool {
        self.uses
            .iter()
            .any(|u| u.lane_dependency() == LaneDependency::CrossLane)
    }

    /// Render the usage as compatibility findings in the existing [`CompatAudit`] style:
    /// a `Warning` for wave uses that reach [`lower_wave_ops`], a `Blocker` for uses no strategy
    /// can lower and for mesh/task entry points.
    pub fn to_compat_audit(&self) -> CompatAudit {
        let mut audit = CompatAudit::default();
        for wave_use in &self.uses {
            let spelling = match wave_use.spirv_opcode {
                Some(opcode) => format!("opcode {opcode}"),
                None => "built-in".to_string(),
            };
            let scope = if wave_use.entry_points.is_empty() {
                "no entry point".to_string()
            } else {
                wave_use.entry_points.join(", ")
            };
            let headline = format!(
                "{} [{}] ({spelling}, {}) x{} in {scope}",
                wave_use.intrinsic,
                wave_use.intrinsic.hlsl_name(),
                wave_use.lane_dependency().as_str(),
                wave_use.occurrences,
            );
            if wave_use.reaches_ir_lowering() {
                audit.push_unique(CompatIssue {
                    severity: CompatSeverity::Warning,
                    kind: CompatIssueKind::SubgroupWave64,
                    message: format!("{headline} requires wave lowering"),
                    hint: Some(
                        "lower with wave_emul::lower_wave_ops (SingleLane / NativeSubgroups / WorkgroupEmulation)"
                            .to_string(),
                    ),
                });
            } else {
                audit.push_unique(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::SubgroupWave64,
                    message: format!(
                        "{headline} has no WebGPU lowering: naga's SPIR-V front end rejects it and wave_emul does not canonicalize it"
                    ),
                    hint: Some(
                        "rewrite upstream to supported wave intrinsics or extend wave_emul canonicalization"
                            .to_string(),
                    ),
                });
            }
        }
        if let Some(size) = self.requested_subgroup_size {
            audit.push_unique(CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::SubgroupWave64,
                message: format!("module requests OpExecutionMode SubgroupSize({size})"),
                hint: Some(
                    "WebGPU cannot request a subgroup size; WorkgroupEmulation fixes the wave at 64 lanes"
                        .to_string(),
                ),
            });
        }
        for mesh in &self.mesh {
            let mut detail = Vec::new();
            if let Some(v) = mesh.max_vertices {
                detail.push(format!("max_vertices={v}"));
            }
            if let Some(p) = mesh.max_primitives {
                detail.push(format!("max_primitives={p}"));
            }
            if let Some(t) = mesh.topology {
                detail.push(format!("topology={}", t.webgpu_topology()));
            }
            audit.push_unique(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::MeshShader,
                message: format!(
                    "entry point '{}' is a {} shader ({})",
                    mesh.entry_point,
                    mesh.stage,
                    if detail.is_empty() {
                        "no output limits declared".to_string()
                    } else {
                        detail.join(", ")
                    }
                ),
                hint: Some(
                    "lower to compute (--mesh-compute) and declare outputs with wave_emul::mesh_output_wgsl"
                        .to_string(),
                ),
            });
        }
        audit
    }
}

fn builtin_intrinsic(builtin: u32) -> Option<WaveIntrinsic> {
    match builtin {
        BUILTIN_SUBGROUP_SIZE => Some(WaveIntrinsic::LaneCount),
        BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID => Some(WaveIntrinsic::LaneIndex),
        BUILTIN_NUM_SUBGROUPS => Some(WaveIntrinsic::NumWaves),
        BUILTIN_SUBGROUP_ID => Some(WaveIntrinsic::WaveIndex),
        BUILTIN_SUBGROUP_EQ_MASK..=BUILTIN_SUBGROUP_LT_MASK => Some(WaveIntrinsic::LaneMask),
        _ => None,
    }
}

/// Classify a SPIR-V instruction as a wave intrinsic.
fn classify_wave_instruction(inst: &[u32]) -> Option<WaveIntrinsic> {
    let group = || WaveGroupOp::from_spirv(inst.get(4).copied().unwrap_or(GROUP_OP_REDUCE));
    let intrinsic = match inst_opcode(inst) {
        OP_GROUP_NON_UNIFORM_ELECT => WaveIntrinsic::IsFirstLane,
        334 | 4428 => WaveIntrinsic::Collective(WaveOp::All, WaveGroupOp::Reduce),
        335 | 4429 => WaveIntrinsic::Collective(WaveOp::Any, WaveGroupOp::Reduce),
        336 | 4430 => WaveIntrinsic::AllEqual,
        337 | 4432 => WaveIntrinsic::ReadLaneAt,
        OP_GROUP_NON_UNIFORM_BROADCAST_FIRST | 4422 => WaveIntrinsic::ReadFirstLane,
        OP_GROUP_NON_UNIFORM_BALLOT | OP_SUBGROUP_BALLOT_KHR => WaveIntrinsic::Ballot,
        340 => WaveIntrinsic::InverseBallot,
        341 => WaveIntrinsic::BallotBitExtract,
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => WaveIntrinsic::BallotBitCount(group()),
        343 => WaveIntrinsic::BallotFindLsb,
        344 => WaveIntrinsic::BallotFindMsb,
        345 => WaveIntrinsic::Shuffle,
        346 => WaveIntrinsic::ShuffleXor,
        347 => WaveIntrinsic::ShuffleUp,
        348 => WaveIntrinsic::ShuffleDown,
        349 | 350 => WaveIntrinsic::Collective(WaveOp::Add, group()),
        351 | 352 => WaveIntrinsic::Collective(WaveOp::Mul, group()),
        353..=355 => WaveIntrinsic::Collective(WaveOp::Min, group()),
        356..=358 => WaveIntrinsic::Collective(WaveOp::Max, group()),
        359 | 362 => WaveIntrinsic::Collective(WaveOp::And, group()),
        360 | 363 => WaveIntrinsic::Collective(WaveOp::Or, group()),
        361 | 364 => WaveIntrinsic::Collective(WaveOp::Xor, group()),
        365 => WaveIntrinsic::QuadBroadcast,
        366 => WaveIntrinsic::QuadSwap,
        4431 => WaveIntrinsic::Rotate,
        5110 | 5111 => WaveIntrinsic::QuadVote,
        5296 => WaveIntrinsic::Partition,
        _ => return None,
    };
    Some(intrinsic)
}

/// Whether naga 30's SPIR-V front end (`next_block.rs` / `convert.rs::map_builtin`) parses it.
const fn naga_spv_front_end_supports(intrinsic: WaveIntrinsic, opcode: Option<u16>) -> bool {
    match opcode {
        None => matches!(
            intrinsic,
            WaveIntrinsic::LaneCount
                | WaveIntrinsic::LaneIndex
                | WaveIntrinsic::NumWaves
                | WaveIntrinsic::WaveIndex
        ),
        Some(334 | 335 | 337 | 338 | 339 | 345..=348 | 365 | 366) => true,
        Some(349..=364) => match intrinsic {
            WaveIntrinsic::Collective(_, group) => group.is_basic(),
            _ => false,
        },
        Some(_) => false,
    }
}

const fn canonicalization_supports(intrinsic: WaveIntrinsic, opcode: Option<u16>) -> bool {
    match (intrinsic, opcode) {
        (WaveIntrinsic::IsFirstLane, Some(OP_GROUP_NON_UNIFORM_ELECT)) => true,
        (WaveIntrinsic::BallotBitCount(group), Some(OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT)) => {
            group.is_basic()
        }
        _ => false,
    }
}

/// Scan a SPIR-V word stream for wave/subgroup intrinsics and mesh/task constructs.
///
/// Uses are attributed to entry points through the static `OpFunctionCall` graph; built-ins are
/// counted per `OpLoad` of the decorated variable.
pub fn scan_wave_usage_spirv(words: &[u32]) -> Result<WaveUsageReport, SpirvStreamError> {
    let instructions = spirv_instructions(words)?;
    let graph = SpirvCallGraph::build(&instructions);

    let mut builtin_vars: HashMap<u32, u32> = HashMap::new();
    let mut exec_modes: HashMap<u32, Vec<&[u32]>> = HashMap::new();
    let mut raw_uses: Vec<(u32, WaveIntrinsic, Option<u16>)> = Vec::new();
    let mut mesh_ops: HashMap<u32, (bool, bool)> = HashMap::new();
    let mut report = WaveUsageReport::default();
    let mut current_function = None;

    for inst in &instructions {
        let opcode = inst_opcode(inst);
        match opcode {
            OP_EXECUTION_MODE if inst.len() >= 3 => {
                exec_modes.entry(inst[1]).or_default().push(inst);
                if inst[2] == EXEC_MODE_SUBGROUP_SIZE {
                    report.requested_subgroup_size = inst.get(3).copied();
                }
            }
            OP_DECORATE if inst.len() >= 4 && inst[2] == DECORATION_BUILTIN => {
                builtin_vars.insert(inst[1], inst[3]);
            }
            OP_VARIABLE
                if inst.len() >= 4 && inst[3] == STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT =>
            {
                report.uses_task_payload = true;
            }
            OP_FUNCTION if inst.len() >= 3 => current_function = Some(inst[2]),
            OP_FUNCTION_END => current_function = None,
            _ => {}
        }
        let Some(function) = current_function else {
            continue;
        };
        if opcode == OP_LOAD && inst.len() >= 4 {
            if let Some(intrinsic) = builtin_vars
                .get(&inst[3])
                .copied()
                .and_then(builtin_intrinsic)
            {
                raw_uses.push((function, intrinsic, None));
            }
        } else if opcode == OP_SET_MESH_OUTPUTS_EXT {
            mesh_ops.entry(function).or_default().0 = true;
        } else if opcode == OP_EMIT_MESH_TASKS_EXT {
            mesh_ops.entry(function).or_default().1 = true;
        } else if let Some(intrinsic) = classify_wave_instruction(inst) {
            raw_uses.push((function, intrinsic, Some(opcode)));
        }
    }

    let reach: Vec<BTreeSet<u32>> = graph
        .entry_points
        .iter()
        .map(|ep| graph.reachable_from(ep.function))
        .collect();

    let mut aggregated: BTreeMap<(WaveIntrinsic, Option<u16>), (usize, BTreeSet<usize>)> =
        BTreeMap::new();
    for (function, intrinsic, opcode) in raw_uses {
        let entry = aggregated.entry((intrinsic, opcode)).or_default();
        entry.0 += 1;
        for (index, reached) in reach.iter().enumerate() {
            if reached.contains(&function) {
                entry.1.insert(index);
            }
        }
    }
    for ((intrinsic, opcode), (occurrences, eps)) in aggregated {
        let stages: BTreeSet<WaveShaderStage> = eps
            .iter()
            .map(|&i| WaveShaderStage::from_execution_model(graph.entry_points[i].model))
            .collect();
        report.uses.push(WaveUse {
            intrinsic,
            spirv_opcode: opcode,
            occurrences,
            entry_points: eps
                .iter()
                .map(|&i| graph.entry_points[i].name.clone())
                .collect(),
            stages: stages.into_iter().collect(),
            naga_front_end: naga_spv_front_end_supports(intrinsic, opcode),
            canonicalizable: canonicalization_supports(intrinsic, opcode),
        });
    }

    for (index, ep) in graph.entry_points.iter().enumerate() {
        let stage = WaveShaderStage::from_execution_model(ep.model);
        if !matches!(stage, WaveShaderStage::Mesh | WaveShaderStage::Task) {
            continue;
        }
        let mut usage = MeshUsage {
            entry_point: ep.name.clone(),
            stage,
            max_vertices: None,
            max_primitives: None,
            topology: None,
            workgroup_size: None,
            sets_mesh_outputs: false,
            emits_mesh_tasks: false,
        };
        for mode in exec_modes.get(&ep.function).into_iter().flatten() {
            match mode[2] {
                EXEC_MODE_OUTPUT_VERTICES => usage.max_vertices = mode.get(3).copied(),
                EXEC_MODE_OUTPUT_PRIMITIVES_EXT => usage.max_primitives = mode.get(3).copied(),
                EXEC_MODE_OUTPUT_POINTS => usage.topology = Some(MeshTopology::Points),
                EXEC_MODE_OUTPUT_LINES_EXT => usage.topology = Some(MeshTopology::Lines),
                EXEC_MODE_OUTPUT_TRIANGLES_EXT => usage.topology = Some(MeshTopology::Triangles),
                EXEC_MODE_LOCAL_SIZE if mode.len() >= 6 => {
                    usage.workgroup_size = Some([mode[3], mode[4], mode[5]]);
                }
                _ => {}
            }
        }
        for function in &reach[index] {
            if let Some(&(sets, emits)) = mesh_ops.get(function) {
                usage.sets_mesh_outputs |= sets;
                usage.emits_mesh_tasks |= emits;
            }
        }
        report.mesh.push(usage);
    }

    Ok(report)
}
