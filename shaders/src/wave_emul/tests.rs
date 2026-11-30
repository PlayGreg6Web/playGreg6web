use std::collections::BTreeMap;

use naga::back::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{AddressSpace, Module, Statement, SubgroupOperation};

use crate::compat::{CompatIssueKind, SpirvStreamError};
use crate::convert::test_spirv::{SpirvBuilder, build_minimal_compute_spv};

use super::interp::{Memory, Val, call_function, first_global_in, run_compute};
use super::spirv_scan::{
    BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, BUILTIN_SUBGROUP_SIZE, DECORATION_BUILTIN,
    EXEC_MODE_LOCAL_SIZE, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, EXEC_MODE_OUTPUT_TRIANGLES_EXT,
    EXEC_MODE_OUTPUT_VERTICES, EXEC_MODEL_FRAGMENT, EXEC_MODEL_GL_COMPUTE, EXEC_MODEL_MESH_EXT,
    EXEC_MODEL_TASK_EXT, GROUP_OP_EXCLUSIVE_SCAN, GROUP_OP_INCLUSIVE_SCAN, GROUP_OP_REDUCE,
    OP_CONSTANT, OP_DECORATE, OP_EMIT_MESH_TASKS_EXT, OP_ENTRY_POINT, OP_EXECUTION_MODE,
    OP_FUNCTION, OP_FUNCTION_CALL, OP_FUNCTION_END, OP_GROUP_NON_UNIFORM_BALLOT,
    OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, OP_GROUP_NON_UNIFORM_ELECT, OP_IADD, OP_IEQUAL, OP_LOAD,
    OP_MEMBER_DECORATE, OP_SELECT, OP_SET_MESH_OUTPUTS_EXT, OP_TYPE_BOOL, OP_TYPE_INT,
    OP_TYPE_POINTER, OP_VARIABLE, STORAGE_CLASS_INPUT, STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT,
    inst_opcode, spirv_instructions,
};
use super::*;

#[path = "tests_wgsl_mesh.rs"]
mod wgsl_mesh;

// ----- shared helpers ---------------------------------------------------------------------

pub(super) fn parse_wgsl(source: &str) -> Module {
    naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\n{source}", e.emit_to_string(source)))
}

/// Parse and validate WGSL against the WebGPU baseline (no capabilities).
pub(super) fn validate_wgsl_baseline(source: &str) -> Module {
    let module = parse_wgsl(source);
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    if let Err(e) = validator.validate(&module) {
        panic!(
            "baseline validation failed: {}\n{source}",
            e.emit_to_string(source)
        );
    }
    module
}

/// Validate a lowered module with the report's validator, write WGSL, re-parse and
/// re-validate it; returns the WGSL and the re-parsed module.
pub(super) fn emit_and_reparse(module: &Module, report: &WaveLoweringReport) -> (String, Module) {
    let info = report
        .validator()
        .validate(module)
        .unwrap_or_else(|e| panic!("lowered module invalid: {}", e.emit_to_string("")));
    let source =
        wgsl::write_string(module, &info, wgsl::WriterFlags::empty()).expect("WGSL writer failed");
    let reparsed = parse_wgsl(&source);
    if let Err(e) = report.validator().validate(&reparsed) {
        panic!(
            "re-parsed WGSL invalid: {}\n{source}",
            e.emit_to_string(&source)
        );
    }
    (source, reparsed)
}

pub(super) fn lower(source: &str, options: &WaveLoweringOptions) -> (Module, WaveLoweringReport) {
    let mut module = parse_wgsl(source);
    let report = lower_wave_ops(&mut module, options);
    (module, report)
}

pub(super) fn emulation() -> WaveLoweringOptions {
    WaveLoweringOptions::new(WaveStrategy::WorkgroupEmulation)
}

pub(super) fn single_lane(allow_wave1_model: bool) -> WaveLoweringOptions {
    WaveLoweringOptions {
        allow_wave1_model,
        ..WaveLoweringOptions::new(WaveStrategy::SingleLane)
    }
}

pub(super) fn words_of(memory: &Memory, module: &Module, name: &str) -> Vec<u32> {
    memory
        .get(module, name)
        .comps()
        .iter()
        .map(Val::u)
        .collect()
}

/// Lanes of the Wave64 wave containing invocation `index` of a `total`-invocation group.
pub(super) fn wave_lanes(index: u32, total: u32) -> std::ops::Range<u32> {
    let base = index & !63;
    base..(base + 64).min(total)
}

pub(super) fn assert_unchanged(before: &Module, after: &Module) {
    assert_eq!(
        format!("{before:?}"),
        format!("{after:?}"),
        "a blocked lowering must leave the module untouched"
    );
}

// ----- SPIR-V fixtures --------------------------------------------------------------------

const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IMUL: u16 = 132;
const OP_UMOD: u16 = 137;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const CAP_SHADER: u32 = 1;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_MESH_SHADING_EXT: u32 = 5283;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;
const SCOPE_SUBGROUP: u32 = 3;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;

pub(super) fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    crate::compat::spirv_bytes_to_words(bytes).expect("aligned SPIR-V")
}

pub(super) fn parse_spv(words: &[u32]) -> Result<Module, naga::front::spv::Error> {
    let bytes = crate::compat::spirv_words_to_bytes(words);
    naga::front::spv::parse_u8_slice(
        &bytes,
        &naga::front::spv::Options {
            adjust_coordinate_space: true,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        },
    )
}

/// Compute shader storing, for invocation `i`, four words at `4 * i`:
/// `WaveIsFirstLane()`, `WaveActiveCountBits(i % 3 == 0)`, `WavePrefixCountBits(i % 3 == 0)`
/// and the inclusive count -- spelled with `OpGroupNonUniformElect` / `...BallotBitCount`,
/// which naga 30 cannot parse. `predeclare_lane_index` adds a `SubgroupLocalInvocationId`
/// input up front (listed in the entry point interface).
pub(super) fn build_ballot_count_spv(workgroup: u32, predeclare_lane_index: bool) -> Vec<u32> {
    let mut b = SpirvBuilder::new();
    let void = b.id();
    let fn_ty = b.id();
    let uint = b.id();
    let boolean = b.id();
    let v4uint = b.id();
    let consts: Vec<u32> = (0..5).map(|_| b.id()).collect();
    let c_len = b.id();
    let arr = b.id();
    let block = b.id();
    let ptr_block = b.id();
    let ptr_uint_sb = b.id();
    let ptr_in_uint = b.id();
    let buffer = b.id();
    let lid = b.id();
    let lane_var = b.id();
    let main = b.id();
    let label = b.id();
    let (c0, c1, c2, c3, c4) = (consts[0], consts[1], consts[2], consts[3], consts[4]);

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
    b.inst(OP_MEMORY_MODEL, &[0, 1]);
    let mut interface = vec![lid];
    if predeclare_lane_index {
        interface.push(lane_var);
    }
    b.inst_with_string(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, main],
        "main",
        &interface,
    );
    b.inst(
        OP_EXECUTION_MODE,
        &[main, EXEC_MODE_LOCAL_SIZE, workgroup, 1, 1],
    );
    b.inst(
        OP_DECORATE,
        &[lid, DECORATION_BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX],
    );
    if predeclare_lane_index {
        b.inst(
            OP_DECORATE,
            &[
                lane_var,
                DECORATION_BUILTIN,
                BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID,
            ],
        );
    }
    b.inst(OP_DECORATE, &[arr, DECORATION_ARRAY_STRIDE, 4]);
    b.inst(OP_DECORATE, &[block, DECORATION_BLOCK]);
    b.inst(OP_MEMBER_DECORATE, &[block, 0, DECORATION_OFFSET, 0]);
    b.inst(OP_DECORATE, &[buffer, DECORATION_DESCRIPTOR_SET, 0]);
    b.inst(OP_DECORATE, &[buffer, DECORATION_BINDING, 0]);
    b.inst(OP_TYPE_VOID, &[void]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void]);
    b.inst(OP_TYPE_INT, &[uint, 32, 0]);
    b.inst(OP_TYPE_BOOL, &[boolean]);
    b.inst(OP_TYPE_VECTOR, &[v4uint, uint, 4]);
    for (value, &id) in consts.iter().enumerate() {
        b.inst(OP_CONSTANT, &[uint, id, value as u32]);
    }
    b.inst(OP_CONSTANT, &[uint, c_len, 4 * 256]);
    b.inst(OP_TYPE_ARRAY, &[arr, uint, c_len]);
    b.inst(OP_TYPE_STRUCT, &[block, arr]);
    b.inst(
        OP_TYPE_POINTER,
        &[ptr_block, STORAGE_CLASS_STORAGE_BUFFER, block],
    );
    b.inst(
        OP_TYPE_POINTER,
        &[ptr_uint_sb, STORAGE_CLASS_STORAGE_BUFFER, uint],
    );
    b.inst(OP_TYPE_POINTER, &[ptr_in_uint, STORAGE_CLASS_INPUT, uint]);
    b.inst(
        OP_VARIABLE,
        &[ptr_block, buffer, STORAGE_CLASS_STORAGE_BUFFER],
    );
    b.inst(OP_VARIABLE, &[ptr_in_uint, lid, STORAGE_CLASS_INPUT]);
    if predeclare_lane_index {
        b.inst(OP_VARIABLE, &[ptr_in_uint, lane_var, STORAGE_CLASS_INPUT]);
    }
    b.inst(OP_FUNCTION, &[void, main, 0, fn_ty]);
    b.inst(OP_LABEL, &[label]);
    let li = b.id();
    b.inst(OP_LOAD, &[uint, li, lid]);
    let base = b.id();
    b.inst(OP_IMUL, &[uint, base, li, c4]);
    let modulo = b.id();
    b.inst(OP_UMOD, &[uint, modulo, li, c3]);
    let predicate = b.id();
    b.inst(OP_IEQUAL, &[boolean, predicate, modulo, c0]);
    let elect = b.id();
    b.inst(OP_GROUP_NON_UNIFORM_ELECT, &[boolean, elect, c3]);
    let ballot = b.id();
    b.inst(
        OP_GROUP_NON_UNIFORM_BALLOT,
        &[v4uint, ballot, c3, predicate],
    );
    let elect_word = b.id();
    b.inst(OP_SELECT, &[uint, elect_word, elect, c1, c0]);
    let mut results = vec![elect_word];
    for group in [
        GROUP_OP_REDUCE,
        GROUP_OP_EXCLUSIVE_SCAN,
        GROUP_OP_INCLUSIVE_SCAN,
    ] {
        let count = b.id();
        b.inst(
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
            &[uint, count, c3, group, ballot],
        );
        results.push(count);
    }
    for (k, value) in results.into_iter().enumerate() {
        let index = b.id();
        b.inst(OP_IADD, &[uint, index, base, consts[k]]);
        let ptr = b.id();
        b.inst(OP_ACCESS_CHAIN, &[ptr_uint_sb, ptr, buffer, c0, index]);
        b.inst(OP_STORE, &[ptr, value]);
    }
    let _ = c2;
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);
    bytes_to_words(&b.finish_bytes())
}

// ----- detection --------------------------------------------------------------------------

#[test]
fn scan_attributes_wave_ops_to_entry_points_through_the_call_graph() {
    let mut b = SpirvBuilder::new();
    let void = b.id();
    let fn_ty = b.id();
    let uint = b.id();
    let boolean = b.id();
    let v4uint = b.id();
    let c3 = b.id();
    let c_true = b.id();
    let ptr_in_uint = b.id();
    let size_var = b.id();
    let helper = b.id();
    let cs = b.id();
    let fs = b.id();

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_VOTE]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
    b.inst(OP_MEMORY_MODEL, &[0, 1]);
    b.inst_with_string(OP_ENTRY_POINT, &[EXEC_MODEL_GL_COMPUTE, cs], "cs", &[]);
    b.inst_with_string(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_FRAGMENT, fs],
        "fs",
        &[size_var],
    );
    b.inst(OP_EXECUTION_MODE, &[cs, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);
    b.inst(OP_EXECUTION_MODE, &[fs, EXEC_MODE_ORIGIN_UPPER_LEFT]);
    b.inst(
        OP_DECORATE,
        &[size_var, DECORATION_BUILTIN, BUILTIN_SUBGROUP_SIZE],
    );
    b.inst(OP_TYPE_VOID, &[void]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void]);
    b.inst(OP_TYPE_INT, &[uint, 32, 0]);
    b.inst(OP_TYPE_BOOL, &[boolean]);
    b.inst(OP_TYPE_VECTOR, &[v4uint, uint, 4]);
    b.inst(OP_CONSTANT, &[uint, c3, SCOPE_SUBGROUP]);
    b.inst(OP_CONSTANT_TRUE, &[boolean, c_true]);
    b.inst(OP_TYPE_POINTER, &[ptr_in_uint, STORAGE_CLASS_INPUT, uint]);
    b.inst(OP_VARIABLE, &[ptr_in_uint, size_var, STORAGE_CLASS_INPUT]);
    for (function, body) in [(helper, 0), (cs, 1), (fs, 2)] {
        b.inst(OP_FUNCTION, &[void, function, 0, fn_ty]);
        let label = b.id();
        b.inst(OP_LABEL, &[label]);
        match body {
            0 => {
                let ballot = b.id();
                b.inst(OP_GROUP_NON_UNIFORM_BALLOT, &[v4uint, ballot, c3, c_true]);
                let equal = b.id();
                b.inst(OP_GROUP_NON_UNIFORM_ALL_EQUAL, &[boolean, equal, c3, c3]);
            }
            1 => {
                let call = b.id();
                b.inst(OP_FUNCTION_CALL, &[void, call, helper]);
            }
            _ => {
                for _ in 0..2 {
                    let size = b.id();
                    b.inst(OP_LOAD, &[uint, size, size_var]);
                }
            }
        }
        b.inst(OP_RETURN, &[]);
        b.inst(OP_FUNCTION_END, &[]);
    }
    let words = bytes_to_words(&b.finish_bytes());
    let report = scan_wave_usage_spirv(&words).expect("well-formed SPIR-V");

    let find = |intrinsic: WaveIntrinsic| {
        report
            .uses
            .iter()
            .find(|u| u.intrinsic == intrinsic)
            .unwrap_or_else(|| panic!("missing {intrinsic}: {report:?}"))
    };
    let lane_count = find(WaveIntrinsic::LaneCount);
    assert_eq!(lane_count.occurrences, 2);
    assert_eq!(lane_count.entry_points, vec!["fs".to_string()]);
    assert_eq!(lane_count.stages, vec![WaveShaderStage::Fragment]);
    assert_eq!(lane_count.spirv_opcode, None);
    assert_eq!(lane_count.lane_dependency(), LaneDependency::LaneLocal);
    assert!(lane_count.naga_front_end);

    let ballot = find(WaveIntrinsic::Ballot);
    assert_eq!(ballot.entry_points, vec!["cs".to_string()]);
    assert_eq!(ballot.stages, vec![WaveShaderStage::Compute]);
    assert_eq!(ballot.lane_dependency(), LaneDependency::CrossLane);
    assert!(ballot.naga_front_end && ballot.reaches_ir_lowering());
    assert_eq!(ballot.intrinsic.hlsl_name(), "WaveActiveBallot");

    let all_equal = find(WaveIntrinsic::AllEqual);
    assert!(!all_equal.naga_front_end && !all_equal.canonicalizable);
    assert!(report.has_cross_lane());

    let audit = report.to_compat_audit();
    assert_eq!(audit.blocker_count(), 1, "{audit:?}");
    assert_eq!(audit.warning_count(), 2, "{audit:?}");
    let blocker = audit.blockers().next().expect("blocker");
    assert_eq!(blocker.kind, CompatIssueKind::SubgroupWave64);
    assert!(
        blocker.message.contains("WaveActiveAllEqual"),
        "{blocker:?}"
    );
}

#[test]
fn scan_reports_mesh_and_task_entry_points_with_output_limits() {
    let mut b = SpirvBuilder::new();
    let void = b.id();
    let fn_ty = b.id();
    let uint = b.id();
    let c1 = b.id();
    let ptr_payload = b.id();
    let payload = b.id();
    let ms = b.id();
    let ts = b.id();

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
    b.inst(OP_MEMORY_MODEL, &[0, 1]);
    b.inst_with_string(OP_ENTRY_POINT, &[EXEC_MODEL_MESH_EXT, ms], "ms", &[]);
    b.inst_with_string(OP_ENTRY_POINT, &[EXEC_MODEL_TASK_EXT, ts], "ts", &[payload]);
    b.inst(OP_EXECUTION_MODE, &[ms, EXEC_MODE_OUTPUT_VERTICES, 64]);
    b.inst(
        OP_EXECUTION_MODE,
        &[ms, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, 126],
    );
    b.inst(OP_EXECUTION_MODE, &[ms, EXEC_MODE_OUTPUT_TRIANGLES_EXT]);
    b.inst(OP_EXECUTION_MODE, &[ms, EXEC_MODE_LOCAL_SIZE, 32, 1, 1]);
    b.inst(OP_EXECUTION_MODE, &[ts, EXEC_MODE_LOCAL_SIZE, 32, 1, 1]);
    b.inst(OP_TYPE_VOID, &[void]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void]);
    b.inst(OP_TYPE_INT, &[uint, 32, 0]);
    b.inst(OP_CONSTANT, &[uint, c1, 1]);
    b.inst(
        OP_TYPE_POINTER,
        &[ptr_payload, STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT, uint],
    );
    b.inst(
        OP_VARIABLE,
        &[
            ptr_payload,
            payload,
            STORAGE_CLASS_TASK_PAYLOAD_WORKGROUP_EXT,
        ],
    );
    b.inst(OP_FUNCTION, &[void, ms, 0, fn_ty]);
    let label = b.id();
    b.inst(OP_LABEL, &[label]);
    b.inst(OP_SET_MESH_OUTPUTS_EXT, &[c1, c1]);
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);
    b.inst(OP_FUNCTION, &[void, ts, 0, fn_ty]);
    let label = b.id();
    b.inst(OP_LABEL, &[label]);
    b.inst(OP_EMIT_MESH_TASKS_EXT, &[c1, c1, c1, payload]);
    b.inst(OP_FUNCTION_END, &[]);

    let words = bytes_to_words(&b.finish_bytes());
    let report = scan_wave_usage_spirv(&words).expect("well-formed SPIR-V");
    assert!(report.uses.is_empty());
    assert!(report.uses_task_payload);
    assert_eq!(
        report.mesh,
        vec![
            MeshUsage {
                entry_point: "ms".to_string(),
                stage: WaveShaderStage::Mesh,
                max_vertices: Some(64),
                max_primitives: Some(126),
                topology: Some(MeshTopology::Triangles),
                workgroup_size: Some([32, 1, 1]),
                sets_mesh_outputs: true,
                emits_mesh_tasks: false,
            },
            MeshUsage {
                entry_point: "ts".to_string(),
                stage: WaveShaderStage::Task,
                max_vertices: None,
                max_primitives: None,
                topology: None,
                workgroup_size: Some([32, 1, 1]),
                sets_mesh_outputs: false,
                emits_mesh_tasks: true,
            },
        ]
    );
    let audit = report.to_compat_audit();
    assert_eq!(audit.blocker_count(), 2);
    assert!(
        audit
            .blockers()
            .all(|i| i.kind == CompatIssueKind::MeshShader)
    );
    assert!(
        audit
            .blockers()
            .any(|i| i.message.contains("max_vertices=64") && i.message.contains("triangle-list"))
    );
}

#[test]
fn scan_of_wave_free_shader_is_empty_and_malformed_streams_are_errors() {
    let words = bytes_to_words(&build_minimal_compute_spv());
    let report = scan_wave_usage_spirv(&words).expect("well-formed SPIR-V");
    assert!(report.is_empty() && !report.has_cross_lane());
    assert!(report.to_compat_audit().issues.is_empty());

    assert!(matches!(
        scan_wave_usage_spirv(&[0x1234_5678, 0, 0, 0, 0]),
        Err(SpirvStreamError::InvalidMagic { .. })
    ));
    // An instruction header announcing 5 words with none following.
    let mut truncated = words.clone();
    truncated.push((5 << 16) | u32::from(OP_CAPABILITY));
    assert!(scan_wave_usage_spirv(&truncated).is_err());
    assert!(canonicalize_wave_spirv(&truncated).is_err());
}

// ----- canonicalization -------------------------------------------------------------------

#[test]
fn canonicalization_is_the_identity_without_target_instructions() {
    let words = bytes_to_words(&build_minimal_compute_spv());
    let result = canonicalize_wave_spirv(&words).expect("well-formed SPIR-V");
    assert_eq!(result.words, words);
    assert!(result.rewritten.is_empty() && result.skipped.is_empty());
}

/// Reference Wave64 results of `build_ballot_count_spv` for invocation `i`.
fn ballot_count_reference(i: u32, total: u32) -> [u32; 4] {
    let lanes = wave_lanes(i, total);
    let predicate = |l: &u32| l.is_multiple_of(3);
    [
        u32::from(i == lanes.start),
        lanes.clone().filter(predicate).count() as u32,
        (lanes.start..i).filter(predicate).count() as u32,
        (lanes.start..=i).filter(predicate).count() as u32,
    ]
}

#[test]
fn canonicalized_elect_and_ballot_counts_parse_lower_and_execute_exactly() {
    const TOTAL: u32 = 100;
    let words = build_ballot_count_spv(TOTAL, false);
    assert!(
        parse_spv(&words).is_err(),
        "naga 30 is expected to reject OpGroupNonUniformElect / BallotBitCount"
    );
    let canonical = canonicalize_wave_spirv(&words).expect("well-formed SPIR-V");
    assert_eq!(
        canonical.rewritten,
        BTreeMap::from([
            (WaveIntrinsic::IsFirstLane, 1),
            (WaveIntrinsic::BallotBitCount(WaveGroupOp::Reduce), 1),
            (WaveIntrinsic::BallotBitCount(WaveGroupOp::InclusiveScan), 1),
            (WaveIntrinsic::BallotBitCount(WaveGroupOp::ExclusiveScan), 1),
        ])
    );
    assert!(canonical.skipped.is_empty());
    let usage = scan_wave_usage_spirv(&canonical.words).expect("well-formed SPIR-V");
    assert!(usage.uses.iter().all(|u| u.naga_front_end), "{usage:?}");
    assert!(
        usage
            .uses
            .iter()
            .any(|u| u.intrinsic == WaveIntrinsic::LaneIndex)
    );

    // Exact under workgroup emulation (wave = 64 consecutive invocations, partial last wave).
    let mut module = parse_spv(&canonical.words).expect("canonical SPIR-V parses");
    let report = lower_wave_ops(&mut module, &emulation());
    assert!(report.applied, "{:?}", report.blockers);
    assert!(
        report
            .lowered
            .iter()
            .all(|op| !op.condition.may_differ_from_wave64()),
        "{:?}",
        report.lowered
    );
    let (_, module) = emit_and_reparse(&module, &report);
    let memory = Memory::new(&module);
    run_compute(&module, &memory, "main", [1, 1, 1]);
    let out: Vec<u32> = first_global_in(
        &memory,
        &module,
        AddressSpace::Storage {
            access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
        },
    )
    .comps()[0]
        .comps()
        .iter()
        .map(Val::u)
        .collect();
    for i in 0..TOTAL {
        let got = &out[(4 * i) as usize..(4 * i + 4) as usize];
        assert_eq!(got, ballot_count_reference(i, TOTAL), "invocation {i}");
    }

    // The wave-of-1 model gives the self-consistent 1-lane answers.
    let mut module = parse_spv(&canonical.words).expect("canonical SPIR-V parses");
    let report = lower_wave_ops(&mut module, &single_lane(true));
    assert!(report.applied, "{:?}", report.blockers);
    let (_, module) = emit_and_reparse(&module, &report);
    let memory = Memory::new(&module);
    run_compute(&module, &memory, "main", [1, 1, 1]);
    let out: Vec<u32> = first_global_in(
        &memory,
        &module,
        AddressSpace::Storage {
            access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
        },
    )
    .comps()[0]
        .comps()
        .iter()
        .map(Val::u)
        .collect();
    for i in 0..TOTAL {
        let own = u32::from(i.is_multiple_of(3));
        assert_eq!(
            &out[(4 * i) as usize..(4 * i + 4) as usize],
            [1, own, 0, own]
        );
    }
}

#[test]
fn canonicalization_reuses_a_declared_lane_index_and_is_deterministic() {
    let words = build_ballot_count_spv(64, true);
    let first = canonicalize_wave_spirv(&words).expect("well-formed SPIR-V");
    let second = canonicalize_wave_spirv(&words).expect("well-formed SPIR-V");
    assert_eq!(first, second);
    let instructions = spirv_instructions(&first.words).expect("well-formed output");
    let lane_decorations = instructions
        .iter()
        .filter(|inst| {
            inst_opcode(inst) == OP_DECORATE
                && inst.get(2) == Some(&DECORATION_BUILTIN)
                && inst.get(3) == Some(&BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID)
        })
        .count();
    assert_eq!(lane_decorations, 1, "the declared input must be reused");
    let entry = instructions
        .iter()
        .find(|inst| inst_opcode(inst) == OP_ENTRY_POINT)
        .expect("entry point");
    let original_entry = spirv_instructions(&words)
        .expect("well-formed input")
        .into_iter()
        .find(|inst| inst_opcode(inst) == OP_ENTRY_POINT)
        .expect("entry point");
    assert_eq!(*entry, original_entry, "interface already lists the input");
    parse_spv(&first.words).expect("canonical SPIR-V parses");
}

#[test]
fn canonicalization_skips_bit_counts_of_values_that_are_not_ballots() {
    let mut b = SpirvBuilder::new();
    let void = b.id();
    let fn_ty = b.id();
    let uint = b.id();
    let v4uint = b.id();
    let c3 = b.id();
    let mask = b.id();
    let main = b.id();
    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
    b.inst(OP_MEMORY_MODEL, &[0, 1]);
    b.inst_with_string(OP_ENTRY_POINT, &[EXEC_MODEL_GL_COMPUTE, main], "main", &[]);
    b.inst(OP_EXECUTION_MODE, &[main, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);
    b.inst(OP_TYPE_VOID, &[void]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void]);
    b.inst(OP_TYPE_INT, &[uint, 32, 0]);
    b.inst(OP_TYPE_VECTOR, &[v4uint, uint, 4]);
    b.inst(OP_CONSTANT, &[uint, c3, SCOPE_SUBGROUP]);
    b.inst(OP_CONSTANT_COMPOSITE, &[v4uint, mask, c3, c3, c3, c3]);
    b.inst(OP_FUNCTION, &[void, main, 0, fn_ty]);
    let label = b.id();
    b.inst(OP_LABEL, &[label]);
    let count = b.id();
    b.inst(
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
        &[uint, count, c3, GROUP_OP_REDUCE, mask],
    );
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);
    let words = bytes_to_words(&b.finish_bytes());

    let result = canonicalize_wave_spirv(&words).expect("well-formed SPIR-V");
    assert!(result.rewritten.is_empty());
    assert_eq!(result.skipped.len(), 1);
    assert!(result.skipped[0].contains("not an OpGroupNonUniformBallot result"));
    assert!(
        parse_spv(&result.words).is_err(),
        "the instruction must stay a blocker"
    );
}

// ----- naga IR lowering -------------------------------------------------------------------

const PROBE_SLOTS: u32 = 26;

/// Compute shader exercising every emulated wave operation; `WG` is the workgroup size.
pub(super) fn emulation_probe(workgroup: u32) -> String {
    r#"
struct Params {
value: u32,
flag: u32,
}

@group(0) @binding(0) var<storage, read_write> out: array<u32, OUT_LEN>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(WG)
fn main(
@builtin(local_invocation_index) li: u32,
@builtin(subgroup_invocation_id) lane: u32,
@builtin(subgroup_size) size: u32,
) {
let x = (li * 2654435761u) >> 20u;
let o = li * SLOTSu;
out[o + 0u] = subgroupAdd(x);
out[o + 1u] = subgroupExclusiveAdd(x);
out[o + 2u] = subgroupInclusiveAdd(x);
out[o + 3u] = subgroupMul(x | 1u);
out[o + 4u] = subgroupMin(x);
out[o + 5u] = subgroupMax(x);
out[o + 6u] = subgroupAnd(x | 0xf0u);
out[o + 7u] = subgroupOr(x);
out[o + 8u] = subgroupXor(x);
let ballot = subgroupBallot((x & 3u) == 0u);
out[o + 9u] = ballot.x;
out[o + 10u] = ballot.y;
out[o + 11u] = select(0u, 1u, subgroupAll(x < 3000u));
out[o + 12u] = select(0u, 1u, subgroupAny(x == 7u));
out[o + 13u] = subgroupBroadcastFirst(x);
out[o + 14u] = subgroupBroadcast(x, 37u);
out[o + 15u] = subgroupShuffle(x, (lane * 5u + 3u) & 63u);
out[o + 16u] = subgroupShuffleXor(x, 5u);
out[o + 17u] = subgroupShuffleUp(x, 3u);
out[o + 18u] = subgroupShuffleDown(x, 2u);
out[o + 19u] = lane;
out[o + 20u] = size;
out[o + 21u] = bitcast<u32>(subgroupAdd(f32(x) * 0.5));
out[o + 22u] = bitcast<u32>(subgroupMin(i32(x) - 2000));
let v = subgroupInclusiveAdd(vec2<u32>(x, 1u));
out[o + 23u] = v.x ^ (v.y << 16u);
out[o + 24u] = subgroupMax(params.value);
if (params.flag != 0u) {
    out[o + 25u] = subgroupOr(x);
}
}
"#
    .replace("OUT_LEN", &(workgroup * PROBE_SLOTS).to_string())
    .replace("SLOTS", &PROBE_SLOTS.to_string())
    .replace("WG", &workgroup.to_string())
}

pub(super) fn probe_value(index: u32) -> u32 {
    index.wrapping_mul(2_654_435_761) >> 20
}

/// Reference Wave64 result of every probe slot for invocation `i`.
pub(super) fn probe_reference(i: u32, total: u32, uniform_value: u32) -> Vec<u32> {
    let lanes = wave_lanes(i, total);
    let lane = i - lanes.start;
    let xs: Vec<u32> = lanes.clone().map(probe_value).collect();
    let own = xs[lane as usize];
    let read = |source: u32| -> Option<u32> {
        (source < 64 && lanes.start + source < lanes.end).then(|| xs[source as usize])
    };
    let sum = |values: &[u32]| values.iter().fold(0u32, |a, v| a.wrapping_add(*v));
    let ballot: u64 = xs
        .iter()
        .enumerate()
        .filter(|(_, v)| *v & 3 == 0)
        .fold(0, |mask, (l, _)| mask | (1u64 << l));
    let mut float_sum = xs[0] as f32 * 0.5;
    for v in &xs[1..] {
        float_sum += *v as f32 * 0.5;
    }
    let inclusive = sum(&xs[..=lane as usize]);
    vec![
        sum(&xs),
        sum(&xs[..lane as usize]),
        inclusive,
        xs.iter().fold(1u32, |a, v| a.wrapping_mul(v | 1)),
        *xs.iter().min().expect("non-empty wave"),
        *xs.iter().max().expect("non-empty wave"),
        xs.iter().fold(u32::MAX, |a, v| a & (v | 0xf0)),
        xs.iter().fold(0, |a, v| a | v),
        xs.iter().fold(0, |a, v| a ^ v),
        ballot as u32,
        (ballot >> 32) as u32,
        u32::from(xs.iter().all(|v| *v < 3000)),
        u32::from(xs.contains(&7)),
        xs[0],
        read(37).unwrap_or(own),
        read((lane * 5 + 3) & 63).unwrap_or(own),
        read(lane ^ 5).unwrap_or(own),
        lane.checked_sub(3).and_then(read).unwrap_or(own),
        read(lane + 2).unwrap_or(own),
        lane,
        WAVE64_LANE_COUNT,
        float_sum.to_bits(),
        xs.iter()
            .map(|v| *v as i32 - 2000)
            .min()
            .expect("non-empty") as u32,
        inclusive ^ ((lane + 1) << 16),
        uniform_value,
        xs.iter().fold(0, |a, v| a | v),
    ]
}

#[test]
fn workgroup_emulation_executes_every_wave_op_exactly_for_full_and_partial_waves() {
    for total in [128u32, 100] {
        let (module, report) = lower(&emulation_probe(total), &emulation());
        assert!(report.applied, "{:?}", report.blockers);
        assert!(!report.requires_subgroups_feature);
        assert_eq!(report.wgsl_preamble(), "");
        let conditions: BTreeMap<LoweringCondition, usize> =
            report.lowered.iter().fold(BTreeMap::new(), |mut m, op| {
                *m.entry(op.condition).or_default() += 1;
                m
            });
        assert_eq!(conditions[&LoweringCondition::UniformOperand], 1);
        assert_eq!(
            conditions[&LoweringCondition::Exact],
            2,
            "lane index + lane count"
        );
        assert_eq!(
            conditions[&LoweringCondition::WorkgroupUniformControlFlow],
            22,
            "{:?}",
            report.lowered
        );
        assert!(
            report
                .helper_functions
                .iter()
                .all(|name| name.starts_with(DEFAULT_HELPER_PREFIX))
        );
        // u32/bool/f32/i32 share one unified u32 scratch array via bitcast; vec2<u32> gets its own.
        assert_eq!(report.workgroup_scratch_bytes, total * (4 + 8));

        let (source, module) = emit_and_reparse(&module, &report);
        assert!(!source.contains("subgroup"), "{source}");
        assert!(source.contains("workgroupBarrier()"));

        let memory = Memory::new(&module);
        memory.set(&module, "params", Val::C(vec![Val::U(0xabcd), Val::U(1)]));
        run_compute(&module, &memory, "main", [1, 1, 1]);
        let out = words_of(&memory, &module, "out");
        for i in 0..total {
            let start = (i * PROBE_SLOTS) as usize;
            let got = &out[start..start + PROBE_SLOTS as usize];
            let expected = probe_reference(i, total, 0xabcd);
            for (slot, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(g, e, "workgroup {total}, invocation {i}, slot {slot}");
            }
        }
    }
}

#[test]
fn single_lane_is_exact_for_uniform_operands_and_otherwise_needs_the_wave1_model() {
    let source = r#"
struct Params {
value: u32,
flag: u32,
}

@group(0) @binding(0) var<storage, read_write> out: array<u32, 40>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(4)
fn main(
@builtin(local_invocation_index) li: u32,
@builtin(subgroup_invocation_id) lane: u32,
@builtin(subgroup_size) size: u32,
) {
let x = li + 1u;
let o = li * 10u;
out[o + 0u] = subgroupAdd(x);
out[o + 1u] = subgroupExclusiveAdd(x);
out[o + 2u] = subgroupExclusiveMul(x);
let ballot = subgroupBallot(li == 2u);
out[o + 3u] = ballot.x;
out[o + 4u] = ballot.y;
out[o + 5u] = lane;
out[o + 6u] = size;
out[o + 7u] = subgroupBroadcastFirst(x);
out[o + 8u] = subgroupMax(params.value);
out[o + 9u] = select(0u, 1u, subgroupAll(li < 2u));
}
"#;
    // Without the approximation only the uniform-operand use could be lowered.
    let original = parse_wgsl(source);
    let (module, report) = lower(source, &single_lane(false));
    assert!(!report.applied);
    assert_unchanged(&original, &module);
    assert_eq!(report.blockers.len(), 8, "{:?}", report.blockers);
    assert!(
        report
            .blockers
            .iter()
            .any(|b| b.reason.contains("allow_wave1_model"))
    );
    assert_eq!(
        report.lowered.len(),
        1,
        "the uniform-operand use is lowerable"
    );
    assert_eq!(
        report.lowered[0].condition,
        LoweringCondition::UniformOperand
    );
    let audit = report.to_compat_audit();
    assert_eq!(audit.blocker_count(), 8);

    let (module, report) = lower(source, &single_lane(true));
    assert!(report.applied, "{:?}", report.blockers);
    assert!(
        report
            .lowered
            .iter()
            .filter(|op| op.condition != LoweringCondition::UniformOperand)
            .all(|op| op.condition == LoweringCondition::Wave1Model)
    );
    assert!(report.to_compat_audit().warning_count() > 0);
    let (source, module) = emit_and_reparse(&module, &report);
    assert!(!source.contains("subgroup") && !source.contains("workgroupBarrier"));
    let memory = Memory::new(&module);
    memory.set(&module, "params", Val::C(vec![Val::U(77), Val::U(0)]));
    run_compute(&module, &memory, "main", [1, 1, 1]);
    let out = words_of(&memory, &module, "out");
    for li in 0..4u32 {
        let x = li + 1;
        let start = (li * 10) as usize;
        assert_eq!(
            &out[start..start + 10],
            [
                x,
                0,
                1,
                u32::from(li == 2),
                0,
                0,
                1,
                x,
                77,
                u32::from(li < 2)
            ],
            "invocation {li}"
        );
    }
}

#[test]
fn native_strategy_keeps_subgroup_ops_and_requires_the_feature() {
    let (module, report) = lower(
        &emulation_probe(64),
        &WaveLoweringOptions::new(WaveStrategy::NativeSubgroups),
    );
    assert!(report.applied, "{:?}", report.blockers);
    assert!(report.requires_subgroups_feature);
    assert_eq!(report.wgsl_preamble(), WGSL_SUBGROUPS_ENABLE);
    assert!(
        report
            .lowered
            .iter()
            .filter(|op| op.condition != LoweringCondition::UniformOperand)
            .all(|op| op.condition == LoweringCondition::RuntimeSubgroupSize64)
    );
    // naga's WGSL front end parses subgroup built-ins but rejects `enable subgroups;`, so
    // the body is re-validated without the directive.
    let (source, _) = emit_and_reparse(&module, &report);
    assert!(source.contains("subgroupAdd(") && source.contains("subgroupBallot("));
    assert!(report.validator().validate(&module).is_ok());
    assert!(
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .is_err(),
        "the native module must not pass baseline validation"
    );

    let vertex = r#"
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
let s = subgroupAdd(f32(vi));
return vec4<f32>(s, 0.0, 0.0, 1.0);
}
"#;
    let original = parse_wgsl(vertex);
    let (module, report) = lower(
        vertex,
        &WaveLoweringOptions::new(WaveStrategy::NativeSubgroups),
    );
    assert!(!report.applied);
    assert!(report.blockers[0].reason.contains("compute and fragment"));
    assert_unchanged(&original, &module);
}

#[test]
fn quad_ops_are_exact_natively_in_fragment_shaders_and_blocked_elsewhere() {
    let fragment = r#"
@fragment
fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
let q = quadSwapX(p.x);
return vec4<f32>(q, 0.0, 0.0, 1.0);
}
"#;
    let (module, report) = lower(
        fragment,
        &WaveLoweringOptions::new(WaveStrategy::NativeSubgroups),
    );
    assert!(report.applied);
    assert_eq!(report.lowered[0].intrinsic, WaveIntrinsic::QuadSwap);
    assert_eq!(report.lowered[0].condition, LoweringCondition::Exact);
    emit_and_reparse(&module, &report);

    let (_, report) = lower(fragment, &emulation());
    assert!(report.blockers[0].reason.contains("compute stage"));
    let (_, report) = lower(fragment, &single_lane(true));
    assert!(report.blockers[0].reason.contains("quad"));
}

fn compute_with_body(body: &str) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 64>;

fn wave_sum(v: u32) -> u32 {{
return subgroupAdd(v);
}}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {{
{body}
}}
"#
    )
}

#[test]
fn workgroup_emulation_blocks_potentially_non_uniform_control_flow() {
    let cases = [
        "    if (li < 10u) { out[li] = subgroupAdd(li); }",
        "    for (var i = 0u; i < 2u; i = i + 1u) { out[li] = subgroupAdd(li + i); }",
        "    if (li == 3u) { return; }\n    out[li] = subgroupAdd(li);",
        "    for (var i = 0u; i < 2u; i = i + 1u) { out[li] = wave_sum(li + i); }",
    ];
    for body in cases {
        let source = compute_with_body(body);
        let original = parse_wgsl(&source);
        let (module, report) = lower(&source, &emulation());
        assert!(!report.applied, "{body}");
        assert!(
            report
                .blockers
                .iter()
                .any(|b| b.reason.contains("non-uniform control flow")),
            "{body}: {:?}",
            report.blockers
        );
        assert_unchanged(&original, &module);
    }
}

#[test]
fn workgroup_emulation_lowers_calls_from_uniform_positions_with_helpers_first() {
    let source = compute_with_body("    out[li] = wave_sum(li);");
    let (module, report) = lower(&source, &emulation());
    assert!(report.applied, "{:?}", report.blockers);
    let first = module.functions.iter().next().map(|(_, f)| f.name.clone());
    assert_eq!(
        first.flatten().as_deref(),
        Some("pg6w_wave_add_reduce_u32"),
        "helpers must precede their callers"
    );
    let (_, module) = emit_and_reparse(&module, &report);
    let memory = Memory::new(&module);
    run_compute(&module, &memory, "main", [1, 1, 1]);
    assert!(words_of(&memory, &module, "out").iter().all(|&v| v == 2016));
}

#[test]
fn workgroup_emulation_reports_overrides_budget_and_missing_identities() {
    let overridden = r#"
override wg: u32 = 64u;
@group(0) @binding(0) var<storage, read_write> out: array<u32, 64>;

@compute @workgroup_size(wg)
fn main(@builtin(local_invocation_index) li: u32) {
out[li] = subgroupAdd(li);
}
"#;
    let (_, report) = lower(overridden, &emulation());
    assert!(
        report.blockers[0].reason.contains("pipeline-overridable"),
        "{:?}",
        report.blockers
    );

    let source = compute_with_body("    out[li] = subgroupAdd(li);");
    let tight = WaveLoweringOptions {
        max_workgroup_storage_bytes: 64,
        ..emulation()
    };
    let original = parse_wgsl(&source);
    let (module, report) = lower(&source, &tight);
    assert!(report.blockers.iter().any(|b| b.reason.contains("budget")));
    assert_unchanged(&original, &module);

    // A min exclusive scan (legal SPIR-V, not expressible in WGSL) is rejected by naga's
    // validator before planning; the module-level blocker keeps the module untouched.
    let source = compute_with_body("    out[li] = bitcast<u32>(subgroupExclusiveAdd(f32(li)));");
    let mut module = parse_wgsl(&source);
    for statement in module.entry_points[0].function.body.iter_mut() {
        if let Statement::SubgroupCollectiveOperation { op, .. } = statement {
            *op = SubgroupOperation::Min;
        }
    }
    let original = module.clone();
    let report = lower_wave_ops(&mut module, &emulation());
    assert!(
        report.blockers[0].reason.contains("does not validate"),
        "{:?}",
        report.blockers
    );
    assert_unchanged(&original, &module);

    // 16-bit operands: no emulation scratch type and no representable wave-of-1 identity.
    let half = format!(
        "enable f16;\n{}",
        compute_with_body("    out[li] = u32(subgroupExclusiveAdd(f16(li)));")
    );
    let (_, report) = lower(&half, &emulation());
    assert!(report.blockers.iter().any(|b| b.reason.contains("32-bit")));
    let (_, report) = lower(&half, &single_lane(true));
    assert!(
        report
            .blockers
            .iter()
            .any(|b| b.reason.contains("identity")),
        "{:?}",
        report.blockers
    );
}

#[test]
fn subgroup_builtins_follow_the_strategy_and_stage_rules() {
    let fragment = r#"
@fragment
fn fs(@builtin(subgroup_size) size: u32) -> @location(0) vec4<f32> {
return vec4<f32>(f32(size), 0.0, 0.0, 1.0);
}
"#;
    let (module, report) = lower(fragment, &emulation());
    assert!(report.applied, "{:?}", report.blockers);
    assert_eq!(report.lowered[0].intrinsic, WaveIntrinsic::LaneCount);
    assert_eq!(report.lowered[0].condition, LoweringCondition::Exact);
    let (source, _) = emit_and_reparse(&module, &report);
    assert!(!source.contains("subgroup_size") && source.contains("64"));

    let lane_index = r#"
@fragment
fn fs(@builtin(subgroup_invocation_id) lane: u32) -> @location(0) vec4<f32> {
return vec4<f32>(f32(lane), 0.0, 0.0, 1.0);
}
"#;
    let (_, report) = lower(lane_index, &emulation());
    assert!(report.blockers[0].reason.contains("compute stage"));
    let (module, report) = lower(lane_index, &single_lane(true));
    assert!(report.applied);
    emit_and_reparse(&module, &report);

    let waves = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 200>;

@compute @workgroup_size(100)
fn main(
@builtin(local_invocation_index) li: u32,
@builtin(num_subgroups) waves: u32,
@builtin(subgroup_id) wave: u32,
) {
out[li * 2u] = waves;
out[li * 2u + 1u] = wave;
}
"#;
    let (module, report) = lower(waves, &emulation());
    assert!(report.applied, "{:?}", report.blockers);
    let (_, module) = emit_and_reparse(&module, &report);
    let memory = Memory::new(&module);
    run_compute(&module, &memory, "main", [1, 1, 1]);
    let out = words_of(&memory, &module, "out");
    for li in 0..100u32 {
        assert_eq!(out[(li * 2) as usize], 2);
        assert_eq!(out[(li * 2 + 1) as usize], li / 64);
    }
    let (_, report) = lower(waves, &single_lane(true));
    assert_eq!(report.blockers.len(), 2);
}

#[test]
fn unreachable_wave_code_is_lowered_exactly_and_wave_free_modules_are_untouched() {
    let source = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 4>;

fn unused(v: u32) -> u32 {
return subgroupAdd(v);
}

@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) li: u32) {
out[li] = li;
}
"#;
    let (module, report) = lower(source, &single_lane(false));
    assert!(report.applied, "{:?}", report.blockers);
    assert_eq!(report.lowered[0].condition, LoweringCondition::Exact);
    assert!(report.lowered[0].location.contains("unreachable"));
    emit_and_reparse(&module, &report);

    let plain = "@compute @workgroup_size(1)\nfn main() {}\n";
    let original = parse_wgsl(plain);
    let (module, report) = lower(plain, &emulation());
    assert!(report.is_empty() && !report.applied && !report.has_blockers());
    assert_unchanged(&original, &module);
}

#[test]
fn lowering_is_deterministic_and_avoids_prefix_collisions() {
    let probe = emulation_probe(64);
    let emit = |source: &str| {
        let (module, report) = lower(source, &emulation());
        emit_and_reparse(&module, &report).0
    };
    assert_eq!(emit(&probe), emit(&probe));

    let colliding = compute_with_body("    out[li] = pg6w_user(li) + subgroupAdd(li);").replace(
        "fn wave_sum",
        "fn pg6w_user(v: u32) -> u32 {\n    return v;\n}\n\nfn wave_sum",
    );
    let (module, report) = lower(&colliding, &emulation());
    assert!(report.applied, "{:?}", report.blockers);
    assert!(
        report
            .helper_functions
            .iter()
            .all(|name| name.starts_with("pg6w1_")),
        "{:?}",
        report.helper_functions
    );
    assert!(
        report
            .lowered
            .iter()
            .filter_map(|op| op.helper.as_deref())
            .all(|name| name.starts_with("pg6w1_"))
    );
    let (source, _) = emit_and_reparse(&module, &report);
    assert!(source.contains("fn pg6w_user("));
}
