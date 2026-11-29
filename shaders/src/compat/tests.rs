use std::collections::BTreeSet;

use crate::convert::SPIRV_MAGIC;

use super::spirv::{
    CAP_CLIP_DISTANCE, CAP_DENORM_FLUSH_TO_ZERO, CAP_DENORM_PRESERVE, CAP_FLOAT16, CAP_FLOAT64,
    CAP_GEOMETRY, CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_BALLOT, CAP_INT64,
    CAP_MESH_SHADING_EXT, CAP_RAY_TRACING_KHR, CAP_RUNTIME_DESCRIPTOR_ARRAY,
    CAP_SIGNED_ZERO_INF_NAN_PRESERVE, CAP_TESSELLATION, DECORATION_DESCRIPTOR_SET,
    EXEC_MODE_DENORM_FLUSH_TO_ZERO, EXEC_MODE_DENORM_PRESERVE, EXEC_MODE_LOCAL_SIZE,
    EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, EXEC_MODE_SUBGROUP_SIZE, EXEC_MODEL_MESH_EXT,
    OP_CAPABILITY, OP_DECORATE, OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXT_INST,
    OP_EXT_INST_IMPORT, OP_EXTENSION, OP_TYPE_FLOAT, OP_TYPE_INT, OP_TYPE_POINTER, OP_VARIABLE,
    SPIRV_HEADER_WORDS, STORAGE_CLASS_PUSH_CONSTANT, decode_spirv_string,
};
use super::*;
use crate::convert::{
    ConvertOptions, audit_spirv_file, convert_spirv_bytes_with_options,
    test_spirv::SpirvBuilder,
};

const OP_MEMORY_MODEL: u16 = 14;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;

const CAP_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_OFFSET: u32 = 35;
const DECORATION_BINDING: u32 = 33;

fn build_float_controls_compute_spv(
    cap: u32,
    exec_mode: u32,
    include_extension: bool,
) -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let main_fn = b.id();
    let entry_label = b.id();

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_CAPABILITY, &[cap]);
    if include_extension {
        b.inst_with_string(OP_EXTENSION, &[], "SPV_KHR_float_controls", &[]);
    }
    b.inst(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    b.inst_with_string(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, main_fn],
        "main",
        &[],
    );
    b.inst(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    // Float-control execution modes take a target bit-width operand (32).
    b.inst(OP_EXECUTION_MODE, &[main_fn, exec_mode, 32]);
    b.inst(OP_TYPE_VOID, &[void_ty]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.inst(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.inst(OP_LABEL, &[entry_label]);
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);
    b.finish_bytes()
}

fn build_non_semantic_debug_compute_spv(ext_set_name: &str) -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let glsl_set = b.id();
    let ns_set = b.id();
    let void_ty = b.id();
    let fn_ty = b.id();
    let main_fn = b.id();
    let entry_label = b.id();
    let dbg_call_1 = b.id();
    let dbg_call_2 = b.id();

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst_with_string(OP_EXTENSION, &[], "SPV_KHR_non_semantic_info", &[]);
    b.inst_with_string(OP_EXT_INST_IMPORT, &[glsl_set], "GLSL.std.450", &[]);
    b.inst_with_string(OP_EXT_INST_IMPORT, &[ns_set], ext_set_name, &[]);
    b.inst(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    b.inst_with_string(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, main_fn],
        "main",
        &[],
    );
    b.inst(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
    b.inst(OP_TYPE_VOID, &[void_ty]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.inst(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.inst(OP_LABEL, &[entry_label]);
    // Two non-semantic debug OpExtInst calls inside the function body
    b.inst(OP_EXT_INST, &[void_ty, dbg_call_1, ns_set, 1]);
    b.inst(OP_EXT_INST, &[void_ty, dbg_call_2, ns_set, 2]);
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);
    b.finish_bytes()
}

fn build_compute_with_workgroup_size(x: u32, y: u32, z: u32) -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let main_fn = b.id();
    let entry_label = b.id();

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    b.inst_with_string(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, main_fn],
        "main",
        &[],
    );
    b.inst(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, x, y, z]);
    b.inst(OP_TYPE_VOID, &[void_ty]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.inst(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.inst(OP_LABEL, &[entry_label]);
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);
    b.finish_bytes()
}

fn build_compute_with_storage_buffers(count: u32, descriptor_set: u32) -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let u32_ty = b.id();
    let struct_ty = b.id();
    let ptr_ssbo = b.id();
    let main_fn = b.id();
    let entry_label = b.id();
    let mut var_ids = Vec::new();
    for _ in 0..count {
        var_ids.push(b.id());
    }

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst_with_string(
        OP_EXTENSION,
        &[],
        "SPV_KHR_storage_buffer_storage_class",
        &[],
    );
    b.inst(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    b.inst_with_string(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, main_fn],
        "main",
        &[],
    );
    b.inst(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);

    b.inst(OP_DECORATE, &[struct_ty, DECORATION_BLOCK]);
    b.inst(OP_MEMBER_DECORATE, &[struct_ty, 0, DECORATION_OFFSET, 0]);
    for (idx, &var_id) in var_ids.iter().enumerate() {
        b.inst(OP_DECORATE, &[var_id, DECORATION_DESCRIPTOR_SET, descriptor_set]);
        b.inst(OP_DECORATE, &[var_id, DECORATION_BINDING, idx as u32]);
    }

    b.inst(OP_TYPE_VOID, &[void_ty]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.inst(OP_TYPE_INT, &[u32_ty, 32, 0]);
    b.inst(OP_TYPE_STRUCT, &[struct_ty, u32_ty]);
    b.inst(
        OP_TYPE_POINTER,
        &[ptr_ssbo, STORAGE_CLASS_STORAGE_BUFFER, struct_ty],
    );
    for &var_id in &var_ids {
        b.inst(OP_VARIABLE, &[ptr_ssbo, var_id, STORAGE_CLASS_STORAGE_BUFFER]);
    }

    b.inst(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.inst(OP_LABEL, &[entry_label]);
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);
    b.finish_bytes()
}

#[test]
fn float_controls_fail_raw_baseline_and_lower_cleanly_after_sanitization() {
    for (cap, mode) in [
        (
            CAP_SIGNED_ZERO_INF_NAN_PRESERVE,
            EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE,
        ),
        (CAP_DENORM_FLUSH_TO_ZERO, EXEC_MODE_DENORM_FLUSH_TO_ZERO),
        (CAP_DENORM_PRESERVE, EXEC_MODE_DENORM_PRESERVE),
    ] {
        let spv_bytes = build_float_controls_compute_spv(cap, mode, true);

        // 1. Raw WebGPU baseline without sanitization MUST fail in Naga and be flagged by audit.
        let raw_err = convert_spirv_bytes_with_options(
            &spv_bytes,
            &ConvertOptions::without_sanitization(),
        )
        .expect_err("raw SPIR-V with SPV_KHR_float_controls should fail baseline lowering");
        assert_eq!(
            raw_err.kind,
            crate::convert::ConversionErrorKind::SpirvParseError
        );

        let raw_words = spirv_bytes_to_words(&spv_bytes).unwrap();
        let raw_audit = sanitize_spirv_words(&raw_words, &SanitizeOptions::disabled())
            .unwrap()
            .audit;
        assert!(
            raw_audit
                .issues
                .iter()
                .any(|i| i.kind == CompatIssueKind::FloatControlsUnsupported
                    && i.severity == CompatSeverity::Blocker),
            "expected FloatControlsUnsupported blocker when sanitization is disabled: {:?}",
            raw_audit.issues
        );

        // 2. Sanitizer rewrites the 3 float-control instructions cleanly.
        let sanitized = sanitize_spirv_words(&raw_words, &SanitizeOptions::default())
            .expect("sanitization should succeed");
        assert_eq!(sanitized.audit.rewritten_instructions, 3);
        assert!(!sanitized.audit.has_blockers());
        assert!(sanitized.words.len() < raw_words.len());
        assert!(
            sanitized
                .audit
                .rewrites()
                .all(|i| i.kind == CompatIssueKind::FloatControlsStripped)
        );

        // 3. Full Naga lowering succeeds and produces valid WGSL!
        let converted =
            convert_spirv_bytes_with_options(&spv_bytes, &ConvertOptions::default())
                .expect("sanitized float-controls SPIR-V should lower to valid WGSL");
        assert!(converted.wgsl.contains("@compute"));
        assert!(converted.wgsl.contains("@workgroup_size(1, 1, 1)"));
        assert_eq!(converted.audit.rewritten_instructions, 3);
        assert!(!converted.audit.has_blockers());
    }
}

#[test]
fn non_semantic_debug_extension_and_calls_are_stripped_while_preserving_glsl() {
    // NonSemantic.DebugPrintf is rejected by Naga unless stripped!
    let spv_bytes = build_non_semantic_debug_compute_spv("NonSemantic.DebugPrintf");

    // Raw lowering fails because Naga only knows NonSemantic.Shader.DebugInfo.100.
    let raw_err = convert_spirv_bytes_with_options(
        &spv_bytes,
        &ConvertOptions::without_sanitization(),
    )
    .expect_err("raw NonSemantic.DebugPrintf should fail Naga without sanitization");
    assert!(
        raw_err
            .keywords
            .iter()
            .any(|k| k == "NonSemantic.DebugPrintf"),
        "expected NonSemantic.DebugPrintf in error: {raw_err:?}"
    );

    let words = spirv_bytes_to_words(&spv_bytes).unwrap();
    let sanitized = sanitize_spirv_words(&words, &SanitizeOptions::default()).unwrap();
    // Stripped: OpExtension + OpExtInstImport(NonSemantic) + 2 OpExtInst calls = 4 instructions.
    assert_eq!(sanitized.audit.rewritten_instructions, 4);
    assert!(!sanitized.audit.has_blockers());
    assert!(
        sanitized
            .audit
            .rewrites()
            .any(|i| i.kind == CompatIssueKind::NonSemanticStripped
                && i.message.contains("2 NonSemantic OpExtInst"))
    );

    // Verify GLSL.std.450 OpExtInstImport was NOT stripped!
    let mut saw_glsl_import = false;
    let mut offset = SPIRV_HEADER_WORDS;
    while offset < sanitized.words.len() {
        let hdr = sanitized.words[offset];
        let wc = (hdr >> 16) as usize;
        let op = (hdr & 0xffff) as u16;
        if op == OP_EXT_INST_IMPORT
            && let Some(name) = decode_spirv_string(&sanitized.words[offset + 2..offset + wc])
            && name == "GLSL.std.450"
        {
            saw_glsl_import = true;
        }
        offset += wc;
    }
    assert!(
        saw_glsl_import,
        "GLSL.std.450 OpExtInstImport must be preserved"
    );

    // Lowering with default sanitization produces valid WGSL!
    let converted = convert_spirv_bytes_with_options(&spv_bytes, &ConvertOptions::default())
        .expect("sanitized NonSemantic shader should lower to WGSL");
    assert!(converted.wgsl.contains("@compute"));
    assert_eq!(converted.audit.rewritten_instructions, 4);

    // Also test NonSemantic.Shader.DebugInfo.100 stripping cleanly.
    let dbg100 = build_non_semantic_debug_compute_spv("NonSemantic.Shader.DebugInfo.100");
    let dbg100_words = spirv_bytes_to_words(&dbg100).unwrap();
    let dbg100_sanitized =
        sanitize_spirv_words(&dbg100_words, &SanitizeOptions::default()).unwrap();
    assert_eq!(dbg100_sanitized.audit.rewritten_instructions, 4);
}

#[test]
fn detects_hard_webgpu_blockers_in_spirv_stream() {
    // 1. RayTracingKHR + MeshShadingEXT + Float64 + Int64 + SubgroupWave64 +
    //    BindlessDescriptorIndexing + PushConstants + Geometry + Tessellation
    let mut b = SpirvBuilder::new();
    let void_ty = b.id();
    let f64_ty = b.id();
    let i64_ty = b.id();
    let pc_ptr = b.id();
    let pc_var = b.id();
    let fn_ty = b.id();
    let main_fn = b.id();
    let entry_label = b.id();

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_CAPABILITY, &[CAP_RAY_TRACING_KHR]);
    b.inst(OP_CAPABILITY, &[CAP_MESH_SHADING_EXT]);
    b.inst(OP_CAPABILITY, &[CAP_FLOAT64]);
    b.inst(OP_CAPABILITY, &[CAP_INT64]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
    b.inst(OP_CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    b.inst(OP_CAPABILITY, &[CAP_GEOMETRY]);
    b.inst(OP_CAPABILITY, &[CAP_TESSELLATION]);
    b.inst_with_string(OP_EXTENSION, &[], "SPV_KHR_ray_tracing", &[]);
    b.inst_with_string(OP_EXTENSION, &[], "SPV_EXT_mesh_shader", &[]);
    b.inst_with_string(OP_EXTENSION, &[], "SPV_EXT_descriptor_indexing", &[]);
    b.inst(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    b.inst_with_string(OP_ENTRY_POINT, &[EXEC_MODEL_MESH_EXT, main_fn], "ms_main", &[]);
    b.inst(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_SUBGROUP_SIZE, 64]);
    b.inst(OP_TYPE_VOID, &[void_ty]);
    b.inst(OP_TYPE_FLOAT, &[f64_ty, 64]);
    b.inst(OP_TYPE_INT, &[i64_ty, 64, 1]);
    b.inst(OP_TYPE_POINTER, &[pc_ptr, STORAGE_CLASS_PUSH_CONSTANT, i64_ty]);
    b.inst(OP_VARIABLE, &[pc_ptr, pc_var, STORAGE_CLASS_PUSH_CONSTANT]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.inst(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.inst(OP_LABEL, &[entry_label]);
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);

    let words = spirv_bytes_to_words(&b.finish_bytes()).unwrap();
    let sanitized = sanitize_spirv_words(&words, &SanitizeOptions::default()).unwrap();
    assert!(sanitized.audit.has_blockers());

    let blocker_kinds: BTreeSet<CompatIssueKind> =
        sanitized.audit.blockers().map(|i| i.kind).collect();
    for expected in [
        CompatIssueKind::RayTracing,
        CompatIssueKind::MeshShader,
        CompatIssueKind::Float64,
        CompatIssueKind::Int64,
        CompatIssueKind::SubgroupWave64,
        CompatIssueKind::BindlessDescriptorIndexing,
        CompatIssueKind::PushConstants,
        CompatIssueKind::GeometryShader,
        CompatIssueKind::Tessellation,
    ] {
        assert!(
            blocker_kinds.contains(&expected),
            "expected blocker {expected:?} in {blocker_kinds:?}"
        );
    }
}

#[test]
fn detects_oversized_workgroup_in_spirv_and_naga_audit() {
    // 512x1x1 exceeds maxComputeWorkgroupSizeX (256) and maxComputeInvocationsPerWorkgroup (256)
    let spv_512 = build_compute_with_workgroup_size(512, 1, 1);
    let words = spirv_bytes_to_words(&spv_512).unwrap();
    let pre_audit = sanitize_spirv_words(&words, &SanitizeOptions::default())
        .unwrap()
        .audit;
    assert!(
        pre_audit.blockers().any(|i| {
            i.kind == CompatIssueKind::WorkgroupSizeLimitExceeded
                && i.message.contains("512, 1, 1")
        }),
        "expected WorkgroupSizeLimitExceeded in SPIR-V pre-pass: {:?}",
        pre_audit.issues
    );

    // Parse with Naga and verify audit_naga_module independently catches it too.
    let module = naga::front::spv::parse_u8_slice(
        &spv_512,
        &naga::front::spv::Options {
            adjust_coordinate_space: true,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        },
    )
    .expect("512x1x1 compute shader parses in Naga");
    let naga_audit = audit_naga_module(&module);
    assert!(
        naga_audit.blockers().any(|i| {
            i.kind == CompatIssueKind::WorkgroupSizeLimitExceeded
                && i.message.contains("main")
                && i.message.contains("512, 1, 1")
        }),
        "expected WorkgroupSizeLimitExceeded in Naga audit: {:?}",
        naga_audit.issues
    );

    // Also check 16x16x2 (each dim <= 256/256/64, but product 512 > 256 invocations)
    // and 1x1x128 (total 128 <= 256, but Z=128 > maxComputeWorkgroupSizeZ=64).
    for (x, y, z) in [(16, 16, 2), (1, 1, 128)] {
        let spv_over = build_compute_with_workgroup_size(x, y, z);
        let rec = audit_spirv_file("over.spv", &spv_over, &ConvertOptions::default());
        assert!(
            rec.audit
                .blockers()
                .any(|i| i.kind == CompatIssueKind::WorkgroupSizeLimitExceeded),
            "expected WorkgroupSizeLimitExceeded for ({x}, {y}, {z}): {:?}",
            rec.audit.issues
        );
    }

    // Valid baseline 16x16x1 = 256 invocations lowers cleanly with zero blockers or warnings.
    let spv_ok = build_compute_with_workgroup_size(16, 16, 1);
    let ok_rec = audit_spirv_file("ok.spv", &spv_ok, &ConvertOptions::default());
    assert!(ok_rec.lowered_to_wgsl);
    assert!(!ok_rec.audit.has_blockers());
    assert_eq!(ok_rec.audit.warning_count(), 0);
}

#[test]
fn audit_naga_module_checks_bind_groups_immediates_and_storage_buffer_limits() {
    // 1. 9 storage buffers in @group(4) triggers both BindGroupLimitExceeded (Blocker)
    //    and StorageBufferLimitExceeded (Warning).
    let spv = build_compute_with_storage_buffers(9, 4);
    let module = naga::front::spv::parse_u8_slice(
        &spv,
        &naga::front::spv::Options {
            adjust_coordinate_space: true,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        },
    )
    .expect("storage buffer compute shader parses in Naga");
    let audit = audit_naga_module(&module);
    assert!(
        audit
            .blockers()
            .any(|i| i.kind == CompatIssueKind::BindGroupLimitExceeded),
        "expected BindGroupLimitExceeded for @group(4): {:?}",
        audit.issues
    );
    assert!(
        audit
            .warnings()
            .any(|i| i.kind == CompatIssueKind::StorageBufferLimitExceeded),
        "expected StorageBufferLimitExceeded for 9 storage buffers: {:?}",
        audit.issues
    );

    // Clean 4 storage buffers in @group(0) has zero blockers and zero warnings.
    let spv_clean = build_compute_with_storage_buffers(4, 0);
    let clean_rec = audit_spirv_file("clean.spv", &spv_clean, &ConvertOptions::default());
    assert!(clean_rec.lowered_to_wgsl);
    assert!(!clean_rec.audit.has_blockers());
    assert_eq!(clean_rec.audit.warning_count(), 0);

    // 2. Programmatic Naga module with AddressSpace::Immediate (push constants).
    let mut imm_module = naga::Module::default();
    let u32_ty = imm_module.types.insert(
        naga::Type {
            name: None,
            inner: naga::TypeInner::Scalar(naga::Scalar::U32),
        },
        naga::Span::UNDEFINED,
    );
    imm_module.global_variables.append(
        naga::GlobalVariable {
            name: Some("pc".to_string()),
            space: naga::AddressSpace::Immediate,
            binding: None,
            ty: u32_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        naga::Span::UNDEFINED,
    );
    let imm_audit = audit_naga_module(&imm_module);
    assert!(
        imm_audit
            .blockers()
            .any(|i| i.kind == CompatIssueKind::PushConstants),
        "expected PushConstants blocker for AddressSpace::Immediate: {:?}",
        imm_audit.issues
    );
}

#[test]
fn malformed_and_truncated_spirv_returns_clean_errors_without_panicking() {
    // Empty and truncated headers
    assert!(matches!(
        sanitize_spirv_words(&[], &SanitizeOptions::default()),
        Err(SpirvStreamError::TooShort { .. })
    ));
    assert!(matches!(
        sanitize_spirv_words(&[SPIRV_MAGIC, 0x0001_0300, 0], &SanitizeOptions::default()),
        Err(SpirvStreamError::TooShort { .. })
    ));

    // Unaligned byte buffer
    assert!(matches!(
        sanitize_spirv_bytes(&[0u8; 22], &SanitizeOptions::default()),
        Err(SpirvStreamError::UnalignedByteLength { byte_len: 22 })
    ));

    // Bad magic and big-endian magic
    assert!(matches!(
        sanitize_spirv_words(&[0xdead_beef, 0, 0, 1, 0], &SanitizeOptions::default()),
        Err(SpirvStreamError::InvalidMagic {
            is_big_endian: false,
            ..
        })
    ));
    assert!(matches!(
        sanitize_spirv_words(
            &[SPIRV_MAGIC.swap_bytes(), 0, 0, 1, 0],
            &SanitizeOptions::default()
        ),
        Err(SpirvStreamError::InvalidMagic {
            is_big_endian: true,
            ..
        })
    ));

    // Zero word_count instruction (would infinite-loop without validation)
    let zero_wc = [SPIRV_MAGIC, 0x0001_0300, 0, 1, 0, 0x0000_0011];
    assert!(matches!(
        sanitize_spirv_words(&zero_wc, &SanitizeOptions::default()),
        Err(SpirvStreamError::InvalidWordCount {
            word_offset: 5,
            opcode: 17
        })
    ));

    // Instruction declaring more words than remain in the stream
    let truncated_inst = [
        SPIRV_MAGIC,
        0x0001_0300,
        0,
        5,
        0,
        (6 << 16) | u32::from(OP_EXECUTION_MODE),
        3,
        EXEC_MODE_LOCAL_SIZE,
    ];
    assert!(matches!(
        sanitize_spirv_words(&truncated_inst, &SanitizeOptions::default()),
        Err(SpirvStreamError::TruncatedInstruction {
            word_offset: 5,
            opcode: OP_EXECUTION_MODE,
            declared_words: 6,
            available_words: 3
        })
    ));

    // Unterminated OpExtension string & short OpCapability do not panic
    let odd_operands = [
        SPIRV_MAGIC,
        0x0001_0300,
        0,
        5,
        0,
        (1 << 16) | u32::from(OP_CAPABILITY),
        (2 << 16) | u32::from(OP_EXTENSION),
        0x4141_4141, // "AAAA" without NUL terminator
    ];
    let res = sanitize_spirv_words(&odd_operands, &SanitizeOptions::default());
    assert!(res.is_ok(), "framed stream with odd operands must not panic");
}

#[test]
fn compat_audit_report_renders_summary_and_grouped_findings() {
    let mut fc_audit = CompatAudit {
        rewritten_instructions: 3,
        original_word_count: 50,
        sanitized_word_count: 42,
        ..CompatAudit::default()
    };
    fc_audit.push_unique(CompatIssue {
        severity: CompatSeverity::Rewritten,
        kind: CompatIssueKind::FloatControlsStripped,
        message: "stripped OpExtension \"SPV_KHR_float_controls\"".to_string(),
        hint: None,
    });

    let mut rt_audit = CompatAudit::default();
    rt_audit.push_unique(CompatIssue {
        severity: CompatSeverity::Blocker,
        kind: CompatIssueKind::RayTracing,
        message: "SPIR-V declares unsupported ray tracing capability RayTracingKHR".to_string(),
        hint: Some("WebGPU baseline lacks ray tracing".to_string()),
    });

    let md = render_compat_audit_report_md(&[
        ShaderAuditRecord {
            source_path: "cs_float.spv".to_string(),
            stage: Some("compute".to_string()),
            lowered_to_wgsl: true,
            stream_error: None,
            naga_error: None,
            audit: fc_audit,
        },
        ShaderAuditRecord {
            source_path: "rt_miss.spv".to_string(),
            stage: None,
            lowered_to_wgsl: false,
            stream_error: None,
            naga_error: Some("UnsupportedCapability(RayTracingKHR)".to_string()),
            audit: rt_audit,
        },
    ]);

    assert!(md.contains("# SPIR-V WebGPU Compatibility Audit Report"));
    assert!(md.contains("FloatControlsStripped"));
    assert!(md.contains("RayTracing"));
    assert!(md.contains("cs_float.spv"));
    assert!(md.contains("rt_miss.spv"));
}

// -----------------------------------------------------------------------
// S54: WebGPU Feature-Compatibility, Limit Guards & Deterministic Ordering
// -----------------------------------------------------------------------

#[test]
fn webgpu_feature_catalog_is_canonically_ordered_and_roundtrips() {
    for window in WebGpuFeature::ALL.windows(2) {
        assert!(
            window[0] < window[1],
            "WebGpuFeature enum order must be strictly ascending: {:?} vs {:?}",
            window[0],
            window[1]
        );
        assert!(
            window[0].as_str() < window[1].as_str(),
            "WebGpuFeature::as_str() order must match enum Ord: {} vs {}",
            window[0].as_str(),
            window[1].as_str()
        );
    }

    for &feature in WebGpuFeature::ALL {
        assert_eq!(WebGpuFeature::from_name(feature.as_str()), Some(feature));
        assert_eq!(
            WebGpuFeature::from_name(&format!("  {}  ", feature.as_str().to_ascii_uppercase())),
            Some(feature)
        );
    }

    assert_eq!(WebGpuFeature::from_name(""), None);
    assert_eq!(WebGpuFeature::from_name("   "), None);
    assert_eq!(WebGpuFeature::from_name("unknown-feature"), None);
}

#[test]
fn texture_and_attachment_format_feature_detection_covers_bc1_to_bc7_and_depth32s8() {
    // All BC1-BC7 formats map to texture-compression-bc.
    for bc_fmt in [
        "bc1-rgba-unorm",
        "bc1-rgba-unorm-srgb",
        "bc2-rgba-unorm",
        "bc2-rgba-unorm-srgb",
        "bc3-rgba-unorm",
        "bc3-rgba-unorm-srgb",
        "bc4-r-unorm",
        "bc4-r-snorm",
        "bc5-rg-unorm",
        "bc5-rg-snorm",
        "bc6h-rgb-ufloat",
        "bc6h-rgb-float",
        "bc7-rgba-unorm",
        "BC7-RGBA-UNORM-SRGB",
    ] {
        assert_eq!(
            WebGpuFeature::required_for_texture_format(bc_fmt),
            Some(WebGpuFeature::TextureCompressionBc),
            "expected texture-compression-bc for {bc_fmt}"
        );
    }

    assert_eq!(
        WebGpuFeature::required_for_texture_format("depth32float-stencil8"),
        Some(WebGpuFeature::Depth32FloatStencil8)
    );
    assert_eq!(
        WebGpuFeature::required_for_render_attachment_format("depth32float-stencil8"),
        Some(WebGpuFeature::Depth32FloatStencil8)
    );
    assert_eq!(
        WebGpuFeature::required_for_render_attachment_format("rg11b10ufloat"),
        Some(WebGpuFeature::Rg11b10UfloatRenderable)
    );
    assert_eq!(
        WebGpuFeature::required_for_storage_texture_format("bgra8unorm"),
        Some(WebGpuFeature::Bgra8UnormStorage)
    );
    assert_eq!(
        WebGpuFeature::required_for_texture_format("etc2-rgba8unorm"),
        Some(WebGpuFeature::TextureCompressionEtc2)
    );
    assert_eq!(
        WebGpuFeature::required_for_texture_format("astc-4x4-unorm-srgb"),
        Some(WebGpuFeature::TextureCompressionAstc)
    );

    // Baseline, empty, whitespace, and malformed formats return None cleanly.
    for core_or_empty in [
        "",
        "   ",
        "rgba8unorm",
        "bgra8unorm",
        "rgba16float",
        "depth24plus",
        "depth32float",
        "astc-99x99-unorm",
    ] {
        assert_eq!(
            WebGpuFeature::required_for_texture_format(core_or_empty),
            None,
            "unexpected feature for {core_or_empty:?}"
        );
    }
}

#[test]
fn wgsl_feature_scanner_detects_features_and_ignores_comments_and_empty_input() {
    assert!(WebGpuFeature::required_for_wgsl_source("").is_empty());
    assert!(WebGpuFeature::required_for_wgsl_source("   \n\t  ").is_empty());

    // Comments (including nested block comments) and lookalike identifiers must NOT trigger.
    let commented_only = r#"
        // enable f16;
        /* enable subgroups; /* nested enable clip_distances; */
           @blend_src(0) texture_storage_2d<bgra8unorm, write> */
        struct MyF16Helper { my_f16_val: f32, subgroup_emul: u32 };
        @compute @workgroup_size(8, 8, 1)
        fn main() { let x: f32 = 1.0; }
    "#;
    assert!(
        WebGpuFeature::required_for_wgsl_source(commented_only).is_empty(),
        "comments and lookalike identifiers must not produce false positives"
    );

    // Combined optional features in unsorted order return canonically sorted BTreeSet.
    let full_wgsl = r#"
        enable subgroups, f16;
        enable dual_source_blending;
        enable clip_distances;
        @group(0) @binding(0) var out_tex: texture_storage_2d<bgra8unorm, write>;
        struct FsOut {
            @location(0) @blend_src(0) c0: vec4<f16>,
            @location(0) @blend_src(1) c1: vec4<f16>,
        };
        @compute @workgroup_size(64, 1, 1)
        fn cs_main(@builtin(subgroup_invocation_id) lane: u32) {
            let b = subgroupBallot(lane == 0u);
            _ = b;
        }
    "#;
    let detected: Vec<&'static str> = WebGpuFeature::required_for_wgsl_source(full_wgsl)
        .into_iter()
        .map(|f| f.as_str())
        .collect();
    assert_eq!(
        detected,
        vec![
            "bgra8unorm-storage",
            "clip-distances",
            "dual-source-blending",
            "shader-f16",
            "subgroups",
        ]
    );
}

#[test]
fn spirv_and_naga_feature_detection_handles_f16_subgroups_bgra8_and_malformed_inputs() {
    // 1. SPIR-V with Float16 + Subgroup + ClipDistance capabilities.
    let mut b = SpirvBuilder::new();
    let void_ty = b.id();
    let f16_ty = b.id();
    let fn_ty = b.id();
    let main_fn = b.id();
    let entry_label = b.id();

    b.inst(OP_CAPABILITY, &[CAP_SHADER]);
    b.inst(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
    b.inst(OP_CAPABILITY, &[CAP_FLOAT16]);
    b.inst(OP_CAPABILITY, &[CAP_CLIP_DISTANCE]);
    b.inst(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
    b.inst_with_string(
        OP_ENTRY_POINT,
        &[EXEC_MODEL_GL_COMPUTE, main_fn],
        "main",
        &[],
    );
    b.inst(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);
    b.inst(OP_TYPE_VOID, &[void_ty]);
    b.inst(OP_TYPE_FLOAT, &[f16_ty, 16]);
    b.inst(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    b.inst(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
    b.inst(OP_LABEL, &[entry_label]);
    b.inst(OP_RETURN, &[]);
    b.inst(OP_FUNCTION_END, &[]);

    let words = spirv_bytes_to_words(&b.finish_bytes()).unwrap();
    let spv_features: Vec<&'static str> = WebGpuFeature::required_for_spirv_words(&words)
        .unwrap()
        .into_iter()
        .map(|f| f.as_str())
        .collect();
    assert_eq!(spv_features, vec!["clip-distances", "shader-f16", "subgroups"]);

    // Empty/malformed SPIR-V returns clean error without panicking.
    assert!(matches!(
        WebGpuFeature::required_for_spirv_words(&[]),
        Err(SpirvStreamError::TooShort { .. })
    ));

    // 2. Programmatic Naga module with f16, Bgra8Unorm storage texture, ClipDistance,
    //    dual-source blending, and SubgroupSize built-in.
    let mut module = naga::Module::default();
    let f16_handle = module.types.insert(
        naga::Type {
            name: None,
            inner: naga::TypeInner::Scalar(naga::Scalar {
                kind: naga::ScalarKind::Float,
                width: 2,
            }),
        },
        naga::Span::UNDEFINED,
    );
    let _bgra_storage = module.types.insert(
        naga::Type {
            name: None,
            inner: naga::TypeInner::Image {
                dim: naga::ImageDimension::D2,
                arrayed: false,
                class: naga::ImageClass::Storage {
                    format: naga::StorageFormat::Bgra8Unorm,
                    access: naga::StorageAccess::STORE,
                },
            },
        },
        naga::Span::UNDEFINED,
    );
    let u32_ty = module.types.insert(
        naga::Type {
            name: None,
            inner: naga::TypeInner::Scalar(naga::Scalar::U32),
        },
        naga::Span::UNDEFINED,
    );
    let _struct_ty = module.types.insert(
        naga::Type {
            name: Some("Out".to_string()),
            inner: naga::TypeInner::Struct {
                members: vec![
                    naga::StructMember {
                        name: Some("clip".to_string()),
                        ty: f16_handle,
                        binding: Some(naga::Binding::BuiltIn(naga::BuiltIn::ClipDistances)),
                        offset: 0,
                    },
                    naga::StructMember {
                        name: Some("blend1".to_string()),
                        ty: f16_handle,
                        binding: Some(naga::Binding::Location {
                            location: 0,
                            interpolation: None,
                            sampling: None,
                            blend_src: Some(1),
                            per_primitive: false,
                        }),
                        offset: 4,
                    },
                ],
                span: 8,
            },
        },
        naga::Span::UNDEFINED,
    );
    let mut func = naga::Function::default();
    func.arguments.push(naga::FunctionArgument {
        name: Some("sg_size".to_string()),
        ty: u32_ty,
        binding: Some(naga::Binding::BuiltIn(naga::BuiltIn::SubgroupSize)),
    });
    module.entry_points.push(naga::EntryPoint {
        name: "cs_main".to_string(),
        stage: naga::ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [64, 1, 1],
        workgroup_size_overrides: None,
        function: func,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    let naga_features: Vec<&'static str> = WebGpuFeature::required_for_naga_module(&module)
        .into_iter()
        .map(|f| f.as_str())
        .collect();
    assert_eq!(
        naga_features,
        vec![
            "bgra8unorm-storage",
            "clip-distances",
            "dual-source-blending",
            "shader-f16",
            "subgroups",
        ]
    );
}

#[test]
fn limit_boundary_checks_enforce_exact_webgpu_thresholds() {
    let profile = WebGpuDeviceProfile::baseline();

    // Exact-at-limit configuration MUST pass with zero violations.
    let mut at_limit = ShaderCompatRequirements::default();
    at_limit.bind_group_indices.insert(3); // group 3 => 4 bind groups (limit 4)
    at_limit
        .bindings_per_group
        .insert(0, WEBGPU_MAX_BINDINGS_PER_BIND_GROUP);
    at_limit.dynamic_uniform_buffers = WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT;
    at_limit.dynamic_storage_buffers = WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT;
    at_limit.storage_buffers_per_stage = WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE;
    at_limit.uniform_buffers_per_stage = WEBGPU_MAX_UNIFORM_BUFFERS_PER_SHADER_STAGE;
    at_limit.sampled_textures_per_stage = WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE;
    at_limit.samplers_per_stage = WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE;
    at_limit.storage_textures_per_stage = WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE;
    at_limit.compute_workgroup_size = Some([16, 16, 1]); // 256 invocations
    at_limit.compute_workgroup_storage_bytes = WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE;

    let ok = evaluate_webgpu_compat(&at_limit, &profile);
    assert!(ok.is_compatible(), "at-limit requirements must pass: {ok:?}");
    assert!(ok.limit_violations.is_empty());
    assert!(ok.audit.issues.is_empty());

    // Single-axis boundaries [256,1,1], [1,256,1], [1,1,64] also pass.
    for valid_wg in [[256, 1, 1], [1, 256, 1], [1, 1, 64], [1, 1, 1]] {
        let req = ShaderCompatRequirements {
            compute_workgroup_size: Some(valid_wg),
            ..ShaderCompatRequirements::default()
        };
        let rep = evaluate_webgpu_compat(&req, &profile);
        assert!(rep.is_compatible(), "workgroup {valid_wg:?} must pass: {rep:?}");
    }

    // Limit + 1 for every single limit category MUST trigger a structured LimitViolation.
    let mut over = at_limit.clone();
    over.bind_group_indices.insert(4);
    over.bindings_per_group
        .insert(0, WEBGPU_MAX_BINDINGS_PER_BIND_GROUP + 1);
    over.dynamic_uniform_buffers += 1;
    over.dynamic_storage_buffers += 1;
    over.storage_buffers_per_stage += 1;
    over.uniform_buffers_per_stage += 1;
    over.sampled_textures_per_stage += 1;
    over.samplers_per_stage += 1;
    over.storage_textures_per_stage += 1;
    over.compute_workgroup_size = Some([257, 1, 1]);
    over.compute_workgroup_storage_bytes += 1;

    let rep = evaluate_webgpu_compat(&over, &profile);
    assert!(!rep.is_compatible());

    let violated_limits: BTreeSet<&'static str> =
        rep.limit_violations.iter().map(|v| v.limit_name).collect();
    for expected in [
        "maxBindGroups",
        "maxBindingsPerBindGroup",
        "maxDynamicUniformBuffersPerPipelineLayout",
        "maxDynamicStorageBuffersPerPipelineLayout",
        "maxStorageBuffersPerShaderStage",
        "maxUniformBuffersPerShaderStage",
        "maxSampledTexturesPerShaderStage",
        "maxSamplersPerShaderStage",
        "maxStorageTexturesPerShaderStage",
        "maxComputeWorkgroupSizeX",
        "maxComputeInvocationsPerWorkgroup",
        "maxComputeWorkgroupStorageSize",
    ] {
        assert!(
            violated_limits.contains(expected),
            "expected limit violation {expected} in {violated_limits:?}"
        );
    }

    // Z-axis boundary (65 > 64) and invocation-product boundary (16*16*2 = 512 > 256).
    let over_z = ShaderCompatRequirements {
        compute_workgroup_size: Some([1, 1, 65]),
        ..ShaderCompatRequirements::default()
    };
    let rep_z = evaluate_webgpu_compat(&over_z, &profile);
    assert!(!rep_z.is_compatible());
    assert!(
        rep_z
            .limit_violations
            .iter()
            .any(|v| v.limit_name == "maxComputeWorkgroupSizeZ" && v.actual == 65 && v.limit == 64)
    );
}

#[test]
fn overflow_and_empty_or_zero_inputs_are_guarded_cleanly() {
    // 1. Empty inputs across public entry points.
    let empty_req = ShaderCompatRequirements::default();
    assert_eq!(empty_req.required_bind_groups(), 0);
    assert!(evaluate_webgpu_compat(&empty_req, &WebGpuDeviceProfile::baseline()).is_compatible());
    assert!(spirv_words_to_bytes(&[]).is_empty());
    assert!(audit_naga_module(&naga::Module::default()).issues.is_empty());
    let empty_md = render_compat_audit_report_md(&[]);
    assert!(empty_md.contains("| Total `.spv` files audited | 0 |"));
    assert!(empty_md.contains("No compatibility issues or rewrites recorded."));

    // 2. Zero-limit profile: empty bind groups pass; group 0 fails cleanly without underflow.
    let mut zero_group_profile = WebGpuDeviceProfile::baseline();
    zero_group_profile.limits.max_bind_groups = 0;
    assert!(evaluate_webgpu_compat(&empty_req, &zero_group_profile).is_compatible());
    let mut group0_req = ShaderCompatRequirements::default();
    group0_req.bind_group_indices.insert(0);
    let group0_rep = evaluate_webgpu_compat(&group0_req, &zero_group_profile);
    assert!(!group0_rep.is_compatible());
    assert_eq!(group0_rep.limit_violations[0].actual, 1);
    assert_eq!(group0_rep.limit_violations[0].limit, 0);

    // 3. Zero compute workgroup dimensions fail cleanly with explicit diagnostic.
    for zero_wg in [[0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]] {
        let req = ShaderCompatRequirements {
            compute_workgroup_size: Some(zero_wg),
            ..ShaderCompatRequirements::default()
        };
        let rep = evaluate_webgpu_compat(&req, &WebGpuDeviceProfile::baseline());
        assert!(!rep.is_compatible(), "zero workgroup {zero_wg:?} must fail");
        assert!(rep.audit.blockers().any(|i| {
            i.kind == CompatIssueKind::WorkgroupSizeLimitExceeded
                && i.message.contains("zero dimension")
        }));
    }

    // 4. Extreme u32::MAX values never overflow u32/u64 multiplication or +1 arithmetic.
    let mut extreme = ShaderCompatRequirements::default();
    extreme.bind_group_indices.insert(u32::MAX);
    extreme.compute_workgroup_size = Some([u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(extreme.required_bind_groups(), u64::from(u32::MAX) + 1);

    let extreme_rep = evaluate_webgpu_compat(&extreme, &WebGpuDeviceProfile::baseline());
    assert!(!extreme_rep.is_compatible());
    let expected_inv = u128::from(u32::MAX) * u128::from(u32::MAX) * u128::from(u32::MAX);
    assert!(extreme_rep.limit_violations.iter().any(|v| {
        v.limit_name == "maxComputeInvocationsPerWorkgroup" && v.actual == expected_inv
    }));
    assert!(extreme_rep.limit_violations.iter().any(|v| {
        v.limit_name == "maxBindGroups" && v.actual == u128::from(u32::MAX) + 1
    }));

    // 5. Saturating merge for usize::MAX counters in ShaderCompatRequirements and CompatAudit.
    let mut req_a = ShaderCompatRequirements {
        dynamic_uniform_buffers: usize::MAX,
        dynamic_storage_buffers: usize::MAX,
        ..ShaderCompatRequirements::default()
    };
    let req_b = ShaderCompatRequirements {
        dynamic_uniform_buffers: 10,
        dynamic_storage_buffers: 10,
        ..ShaderCompatRequirements::default()
    };
    req_a.merge(&req_b);
    assert_eq!(req_a.dynamic_uniform_buffers, usize::MAX);
    assert_eq!(req_a.dynamic_storage_buffers, usize::MAX);

    let mut audit_a = CompatAudit {
        rewritten_instructions: usize::MAX,
        ..CompatAudit::default()
    };
    let audit_b = CompatAudit {
        rewritten_instructions: 42,
        ..CompatAudit::default()
    };
    audit_a.merge(audit_b);
    assert_eq!(audit_a.rewritten_instructions, usize::MAX);
}

#[test]
fn deterministic_diagnostic_and_feature_ordering_across_input_permutations() {
    // 1. Main Menu target satisfies BC + depth32float-stencil8, while missing shader-f16 & subgroups
    //    are reported in identical canonical order regardless of format/feature insertion order.
    let wgsl = "enable subgroups, f16; @compute @workgroup_size(64, 1, 1) fn main() {}";
    let req_order_1 = ShaderCompatRequirements::from_wgsl_and_formats(
        wgsl,
        &["bc7-rgba-unorm", "depth32float-stencil8", "bc1-rgba-unorm"],
    );
    let req_order_2 = ShaderCompatRequirements::from_wgsl_and_formats(
        wgsl,
        &["depth32float-stencil8", "bc1-rgba-unorm", "bc7-rgba-unorm"],
    );

    let menu_profile = WebGpuDeviceProfile::main_menu_target();
    let rep_1 = evaluate_webgpu_compat(&req_order_1, &menu_profile);
    let rep_2 = evaluate_webgpu_compat(&req_order_2, &menu_profile);
    assert_eq!(rep_1, rep_2);
    assert_eq!(
        rep_1.required_feature_names(),
        vec![
            "depth32float-stencil8",
            "shader-f16",
            "subgroups",
            "texture-compression-bc",
        ]
    );
    assert_eq!(rep_1.missing_feature_names(), vec!["shader-f16", "subgroups"]);

    // With all four features enabled, the report becomes fully compatible.
    let full_profile = WebGpuDeviceProfile::with_features(
        [
            WebGpuFeature::TextureCompressionBc,
            WebGpuFeature::Depth32FloatStencil8,
            WebGpuFeature::ShaderF16,
            WebGpuFeature::Subgroups,
        ],
        WebGpuLimits::webgpu_baseline(),
    );
    assert!(evaluate_webgpu_compat(&req_order_1, &full_profile).is_compatible());

    // 2. Permuting SPIR-V capability declaration order yields identical CompatAudit issue order.
    let build_caps = |caps: &[u32]| -> Vec<u32> {
        let mut b = SpirvBuilder::new();
        let void_ty = b.id();
        let fn_ty = b.id();
        let main_fn = b.id();
        let entry_label = b.id();
        b.inst(OP_CAPABILITY, &[CAP_SHADER]);
        for &cap in caps {
            b.inst(OP_CAPABILITY, &[cap]);
        }
        b.inst(OP_MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL450]);
        b.inst_with_string(
            OP_ENTRY_POINT,
            &[EXEC_MODEL_GL_COMPUTE, main_fn],
            "main",
            &[],
        );
        b.inst(OP_EXECUTION_MODE, &[main_fn, EXEC_MODE_LOCAL_SIZE, 1, 1, 1]);
        b.inst(OP_TYPE_VOID, &[void_ty]);
        b.inst(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
        b.inst(OP_FUNCTION, &[void_ty, main_fn, 0, fn_ty]);
        b.inst(OP_LABEL, &[entry_label]);
        b.inst(OP_RETURN, &[]);
        b.inst(OP_FUNCTION_END, &[]);
        spirv_bytes_to_words(&b.finish_bytes()).unwrap()
    };

    let spv_a = build_caps(&[CAP_TESSELLATION, CAP_INT64, CAP_FLOAT64, CAP_GEOMETRY]);
    let spv_b = build_caps(&[CAP_GEOMETRY, CAP_FLOAT64, CAP_TESSELLATION, CAP_INT64]);
    let audit_a = sanitize_spirv_words(&spv_a, &SanitizeOptions::default())
        .unwrap()
        .audit;
    let audit_b = sanitize_spirv_words(&spv_b, &SanitizeOptions::default())
        .unwrap()
        .audit;
    assert_eq!(audit_a.issues, audit_b.issues);

    // 3. Permuting ShaderAuditRecord order yields byte-for-byte identical Markdown reports.
    let rec_z = ShaderAuditRecord {
        source_path: "z_shader.spv".to_string(),
        stage: Some("compute".to_string()),
        lowered_to_wgsl: false,
        stream_error: None,
        naga_error: Some("err_z".to_string()),
        audit: audit_a.clone(),
    };
    let rec_a = ShaderAuditRecord {
        source_path: "a_shader.spv".to_string(),
        stage: Some("fragment".to_string()),
        lowered_to_wgsl: false,
        stream_error: None,
        naga_error: Some("err_a".to_string()),
        audit: audit_b,
    };
    let md_1 = render_compat_audit_report_md(&[rec_z.clone(), rec_a.clone()]);
    let md_2 = render_compat_audit_report_md(&[rec_a, rec_z]);
    assert_eq!(md_1, md_2);

    // 4. evaluate_naga_module_compat combines Naga structural blockers + missing features deterministically.
    let mut naga_mod = naga::Module::default();
    let _f64_ty = naga_mod.types.insert(
        naga::Type {
            name: None,
            inner: naga::TypeInner::Scalar(naga::Scalar::F64),
        },
        naga::Span::UNDEFINED,
    );
    let combined = evaluate_naga_module_compat(
        &naga_mod,
        &["bc7-rgba-unorm", "depth32float-stencil8"],
        &WebGpuDeviceProfile::baseline(),
    );
    assert!(!combined.is_compatible());
    assert_eq!(
        combined.missing_feature_names(),
        vec!["depth32float-stencil8", "texture-compression-bc"]
    );
    assert!(
        combined
            .audit
            .blockers()
            .any(|i| i.kind == CompatIssueKind::Float64)
    );
    assert_eq!(
        combined
            .audit
            .blockers()
            .filter(|i| i.kind == CompatIssueKind::RequiredFeatureMissing)
            .count(),
        2
    );
}
