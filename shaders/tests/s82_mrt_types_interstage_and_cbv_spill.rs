//! S82 (#2340, Refs #663) Integration Tests:
//! - Typed fragment MRT outputs (`Float`, `Uint`, `Sint`) for both uncompressed 32-bit exports
//!   (`R32Uint`/`RG32Uint`/`RGBA32Uint`/`R32Sint`) and compressed 16-bit exports
//!   (`R16Uint`/`UINT16_ABGR`/`SINT16_ABGR`).
//! - Automatic inference of per-MRT output types from `playgta6-pipeline-dump` `manifest.json`
//!   `pipelines[].rtv_formats` with DXIL `OSG1` `SV_TargetN` fallback (both in-memory and streaming).
//! - Automatic emission of zero-initialized missing VS inter-stage `@location(N)` outputs when a
//!   `manifest.json` graphics pipeline pairs a position-only VS with a PS reading `@location(0)`
//!   (respecting FSSM `vs_outputs` <-> `ps_inputs` remapping, both in-memory and streaming).
//! - Post-compaction uniform-to-storage spillover in `compact_module_bindings` once dead/duplicate
//!   storage bindings are pruned.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use naga::front::wgsl as wgsl_in;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, Block, EntryPoint, Expression, Function, GlobalVariable,
    MemoryDecorations, Module, ResourceBinding, Scalar, ShaderStage as NagaStage, Span, Statement,
    StorageAccess, StructMember, Type, TypeInner, VectorSize,
};

use playgta6_shaders::binding_pack::{
    StageBindingCounts, StageBindingLimits, compact_module_bindings,
};
use playgta6_shaders::convert::{fnv1a_64, format_shader_hash};
use playgta6_shaders::pack::read_pack;
use playgta6_shaders::rdna2_pack::{
    Rdna2PackOptions, Rdna2StreamingOptions, pack_rdna2_manifest,
    pack_rdna2_sources_streaming_to_file, parse_pipeline_dump_manifest,
};
use playgta6_shaders::rdna2_to_wgsl::{
    MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingInfo, WgslBindingSource,
    dxgi_format_mrt_output_type, translate_rdna2_to_wgsl,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("playgta6_s81_{prefix}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_vop1_mov_imm(vdst: u8, imm_u32: u32) -> [u32; 2] {
    // v_mov_b32_e32 vdst, literal (src0 = 0xFF)
    let w0 = (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (0x01u32 << 9) | 0xFF;
    [w0, imm_u32]
}

fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
}

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

fn assert_wgsl_valid(wgsl: &str) {
    let module = wgsl_in::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
    let caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32 | Capabilities::CUBE_ARRAY_TEXTURES;
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
}

/// Build a minimal valid DXBC container with a single `OSG1` chunk declaring one `SV_Target` entry.
fn build_minimal_dxbc_with_osg1(semantic_index: u32, component_type: u32, mask: u8) -> Vec<u8> {
    // OSG1 header: count (u32), unknown (u32), then 1 entry (32 bytes), then "SV_Target\0"
    let name_bytes = b"SV_Target\0";
    let name_offset: u32 = 8 + 32;
    let mut osg1 = Vec::new();
    osg1.extend_from_slice(&1u32.to_le_bytes()); // element_count
    osg1.extend_from_slice(&8u32.to_le_bytes()); // param_offset / unknown
    osg1.extend_from_slice(&0u32.to_le_bytes()); // stream
    osg1.extend_from_slice(&name_offset.to_le_bytes()); // semantic_name_offset
    osg1.extend_from_slice(&semantic_index.to_le_bytes()); // semantic_index
    osg1.extend_from_slice(&0u32.to_le_bytes()); // system_value_type
    osg1.extend_from_slice(&component_type.to_le_bytes()); // component_type (1=Uint32, 2=Sint32, 3=Float32)
    osg1.extend_from_slice(&semantic_index.to_le_bytes()); // register
    osg1.push(mask);
    osg1.push(mask);
    osg1.push(0);
    osg1.push(0);
    osg1.extend_from_slice(&0u32.to_le_bytes()); // min_precision
    osg1.extend_from_slice(name_bytes);
    while osg1.len() % 4 != 0 {
        osg1.push(0);
    }

    // DXBC header (32 bytes) + 1 chunk offset (4 bytes) + chunk header (8 bytes) + payload
    let chunk_offset: u32 = 32 + 4;
    let total_size: u32 = chunk_offset + 8 + osg1.len() as u32;
    let mut dxbc = Vec::with_capacity(total_size as usize);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]); // digest
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // version
    dxbc.extend_from_slice(&total_size.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // chunk_count
    dxbc.extend_from_slice(&chunk_offset.to_le_bytes());
    dxbc.extend_from_slice(b"OSG1");
    dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&osg1);
    dxbc
}

#[test]
fn dxgi_format_mrt_output_type_classifies_public_uint_sint_float_and_unknown() {
    assert_eq!(dxgi_format_mrt_output_type(0), None); // DXGI_FORMAT_UNKNOWN
    for uint_fmt in [3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62] {
        assert_eq!(
            dxgi_format_mrt_output_type(uint_fmt),
            Some(MrtOutputType::Uint),
            "format {uint_fmt} must map to Uint"
        );
    }
    for sint_fmt in [4, 8, 14, 18, 32, 38, 43, 52, 59, 64] {
        assert_eq!(
            dxgi_format_mrt_output_type(sint_fmt),
            Some(MrtOutputType::Sint),
            "format {sint_fmt} must map to Sint"
        );
    }
    for float_fmt in [2, 10, 11, 28, 29, 41, 87] {
        assert_eq!(
            dxgi_format_mrt_output_type(float_fmt),
            Some(MrtOutputType::Float),
            "format {float_fmt} must map to Float"
        );
    }
}

#[test]
fn multi_mrt_fragment_emits_typed_uint_sint_and_float_uncompressed_exports() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop1_mov_imm(0, 0x0000_002A)); // 42u
    words.extend_from_slice(&enc_vop1_mov_imm(1, 0xFFFF_FFFB)); // -5i
    words.extend_from_slice(&enc_vop1_mov_imm(2, 0x3F80_0000)); // 1.0f
    words.extend_from_slice(&enc_exp(0, 0x3, false, false, false, [0, 1, 0, 0])); // mrt0 (RG32Uint)
    words.extend_from_slice(&enc_exp(1, 0x1, false, false, false, [1, 0, 0, 0])); // mrt1 (R32Sint)
    words.extend_from_slice(&enc_exp(2, 0xF, false, true, true, [2, 2, 2, 2])); // mrt2 (RGBA8Unorm)
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let mut ps_mrt_types = BTreeMap::new();
    ps_mrt_types.insert(0, MrtOutputType::Uint);
    ps_mrt_types.insert(1, MrtOutputType::Sint);
    ps_mrt_types.insert(2, MrtOutputType::Float);

    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ps_mrt_types,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("typed multi-MRT PS should translate");

    assert!(out.wgsl.contains("@location(0) mrt_0_: vec4<u32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(1) mrt_1_: vec4<i32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(2) mrt_2_: vec4<f32>"), "WGSL:\n{}", out.wgsl);
    assert_wgsl_valid(&out.wgsl);
}

#[test]
fn compressed_16bit_uint_and_sint_mrt_exports_unpack_integer_lanes_without_f16() {
    // R16Uint / RG16Uint compressed export (`compr = true`, `en = 0x5`)
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop1_mov_imm(4, 0x0002_0001)); // (R=1, G=2)
    words.extend_from_slice(&enc_vop1_mov_imm(5, 0xFFFE_0003)); // (B=3, A=65534 or -2)
    words.extend_from_slice(&enc_exp(0, 0x5, true, true, true, [4, 5, 0, 0]));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    for (mrt_ty, expected_decl) in [
        (MrtOutputType::Uint, "@location(0) mrt_0_: vec4<u32>"),
        (MrtOutputType::Sint, "@location(0) mrt_0_: vec4<i32>"),
    ] {
        let mut ps_mrt_types = BTreeMap::new();
        ps_mrt_types.insert(0, mrt_ty);
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ps_mrt_types,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("compressed integer MRT PS must translate");
        assert!(out.wgsl.contains(expected_decl), "WGSL:\n{}", out.wgsl);
        assert!(
            !out.wgsl.contains("unpack2x16float"),
            "integer MRT compressed export must not unpack as float16:\n{}",
            out.wgsl
        );
        assert_wgsl_valid(&out.wgsl);
    }
}

#[test]
fn manifest_pack_infers_uint_mrt_types_and_patches_missing_vs_output_params_in_memory_and_streaming()
{
    let tmp = TempDirGuard::new("manifest_mrt_interstage");
    let native_dir = tmp.path.join("native");
    let dxil_dir = tmp.path.join("dxil");
    fs::create_dir_all(&native_dir).unwrap();
    fs::create_dir_all(&dxil_dir).unwrap();

    // 1. Position-only VS (paired with a PS reading @location(0)) -> must gain zero-filled param_0.
    let mut vs_paired_words = Vec::new();
    vs_paired_words.extend_from_slice(&enc_vop1_mov_imm(0, 0x3F80_0000));
    vs_paired_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [0, 0, 0, 0])); // pos0 only
    vs_paired_words.push(enc_sopp(0x01, 0));
    let vs_paired_bytes = words_to_bytes(&vs_paired_words);
    let vs_paired_id = fnv1a_64(&vs_paired_bytes);
    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(vs_paired_id))),
        &vs_paired_bytes,
    )
    .unwrap();

    // 2. Unpaired position-only VS (distinct bytecode) -> must remain position-only (no extra param_0).
    let mut vs_unpaired_words = Vec::new();
    vs_unpaired_words.extend_from_slice(&enc_vop1_mov_imm(1, 0x3F00_0000));
    vs_unpaired_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 1, 1, 1]));
    vs_unpaired_words.push(enc_sopp(0x01, 0));
    let vs_unpaired_bytes = words_to_bytes(&vs_unpaired_words);
    let vs_unpaired_id = fnv1a_64(&vs_unpaired_bytes);
    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(vs_unpaired_id))),
        &vs_unpaired_bytes,
    )
    .unwrap();

    // 3. PS reading @location(0) and writing mrt0 (R32_UINT via rtv_formats = [42], plus another pipeline with [0]).
    let mut ps_uint_words = Vec::new();
    ps_uint_words.push(enc_vintrp(0, 4, 0, 0, 0)); // attr0.x
    ps_uint_words.push(enc_vintrp(1, 4, 0, 0, 1));
    ps_uint_words.extend_from_slice(&enc_exp(0, 0x1, false, true, true, [4, 0, 0, 0]));
    ps_uint_words.push(enc_sopp(0x01, 0));
    let ps_uint_bytes = words_to_bytes(&ps_uint_words);
    let ps_uint_id = fnv1a_64(&ps_uint_bytes);
    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(ps_uint_id))),
        &ps_uint_bytes,
    )
    .unwrap();

    // 4. PS whose rtv_formats is absent, paired with a DXBC container whose OSG1 declares SV_Target0 as Uint32.
    let mut ps_dxil_words = Vec::new();
    ps_dxil_words.extend_from_slice(&enc_vop1_mov_imm(2, 7));
    ps_dxil_words.extend_from_slice(&enc_exp(0, 0x1, false, true, true, [2, 0, 0, 0]));
    ps_dxil_words.push(enc_sopp(0x01, 0));
    let ps_dxil_bytes = words_to_bytes(&ps_dxil_words);
    let ps_dxil_id = fnv1a_64(&ps_dxil_bytes);
    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(ps_dxil_id))),
        &ps_dxil_bytes,
    )
    .unwrap();

    let dxbc_bytes = build_minimal_dxbc_with_osg1(0, 1, 0xF); // SV_Target0, Uint32
    let dxbc_id = fnv1a_64(&dxbc_bytes);
    fs::write(
        dxil_dir.join(format!("{}.dxbc", format_shader_hash(dxbc_id))),
        &dxbc_bytes,
    )
    .unwrap();

    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{ "code_identity": "{vs_p}", "stage": "vertex", "code_file": "native/{vs_p}.bin" }},
    {{ "code_identity": "{vs_u}", "stage": "vertex", "code_file": "native/{vs_u}.bin" }},
    {{ "code_identity": "{ps_u}", "stage": "pixel",  "code_file": "native/{ps_u}.bin" }},
    {{ "code_identity": "{ps_d}", "stage": "pixel",  "code_file": "native/{ps_d}.bin" }}
  ],
  "dxil": [
    {{ "identity": "{dxbc}", "file": "dxil/{dxbc}.dxbc" }}
  ],
  "pipelines": [
    {{
      "index": 0,
      "vs": {{ "dxil_identity": "", "native_code_identity": "{vs_p}" }},
      "ps": {{ "dxil_identity": "", "native_code_identity": "{ps_u}" }},
      "rtv_formats": [42]
    }},
    {{
      "index": 1,
      "vs": {{ "dxil_identity": "", "native_code_identity": "{vs_p}" }},
      "ps": {{ "dxil_identity": "", "native_code_identity": "{ps_u}" }},
      "rtv_formats": [0]
    }},
    {{
      "index": 2,
      "vs": null,
      "ps": {{ "dxil_identity": "{dxbc}", "native_code_identity": "{ps_d}" }},
      "rtv_formats": []
    }}
  ]
}}"#,
        vs_p = format_shader_hash(vs_paired_id),
        vs_u = format_shader_hash(vs_unpaired_id),
        ps_u = format_shader_hash(ps_uint_id),
        ps_d = format_shader_hash(ps_dxil_id),
        dxbc = format_shader_hash(dxbc_id),
    );
    let parsed = parse_pipeline_dump_manifest(&manifest_json).expect("parse manifest");
    assert_eq!(parsed.pipelines.len(), 3);
    assert_eq!(parsed.dxil.len(), 1);

    let manifest_path = tmp.path.join("manifest.json");
    fs::write(&manifest_path, &manifest_json).unwrap();

    // Verify in-memory packer.
    let in_mem = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("in-memory manifest pack must succeed");
    assert_eq!(in_mem.entries.len(), 4);
    let find_wgsl = |entries: &[playgta6_shaders::pack::PackEntry], id: u64| -> String {
        entries
            .iter()
            .find(|e| e.hash == id)
            .expect("entry present")
            .wgsl
            .clone()
    };

    let vs_p_wgsl = find_wgsl(&in_mem.entries, vs_paired_id);
    assert!(
        vs_p_wgsl.contains("@location(0) param_0_: vec4<f32>"),
        "paired VS must emit zero-filled param_0:\n{vs_p_wgsl}"
    );
    assert_wgsl_valid(&vs_p_wgsl);

    let vs_u_wgsl = find_wgsl(&in_mem.entries, vs_unpaired_id);
    assert!(
        !vs_u_wgsl.contains("@location(0) param_0_"),
        "unpaired VS must stay position-only:\n{vs_u_wgsl}"
    );
    assert_wgsl_valid(&vs_u_wgsl);

    let ps_u_wgsl = find_wgsl(&in_mem.entries, ps_uint_id);
    assert!(
        ps_u_wgsl.contains("@location(0) mrt_0_: vec4<u32>"),
        "PS bound to R32_UINT must emit vec4<u32>:\n{ps_u_wgsl}"
    );
    assert_wgsl_valid(&ps_u_wgsl);

    let ps_d_wgsl = find_wgsl(&in_mem.entries, ps_dxil_id);
    assert!(
        ps_d_wgsl.contains("@location(0) mrt_0_: vec4<u32>"),
        "PS with DXIL OSG1 Uint32 fallback must emit vec4<u32>:\n{ps_d_wgsl}"
    );
    assert_wgsl_valid(&ps_d_wgsl);

    // Verify streaming packer produces byte-identical WGSL results (batch_size=1 forces multi-chunk).
    let stream_out = tmp.path.join("stream.wgsl.pack");
    let mut stream_opts = Rdna2StreamingOptions::default();
    stream_opts.batch_size = 1;
    let stream_summary =
        pack_rdna2_sources_streaming_to_file(None, Some(&manifest_path), &stream_out, &stream_opts)
            .expect("streaming manifest pack must succeed");
    assert_eq!(stream_summary.summary.translated_ok, 4);

    let stream_bytes = fs::read(&stream_out).unwrap();
    let decoded = read_pack(&stream_bytes).expect("read streamed pack");
    let find_decoded = |id: u64| -> String {
        decoded
            .entries
            .iter()
            .find(|e| e.hash == id)
            .expect("decoded entry present")
            .wgsl
            .clone()
    };
    assert_eq!(find_decoded(vs_paired_id), vs_p_wgsl);
    assert_eq!(find_decoded(vs_unpaired_id), vs_u_wgsl);
    assert_eq!(find_decoded(ps_uint_id), ps_u_wgsl);
    assert_eq!(find_decoded(ps_dxil_id), ps_d_wgsl);
}

#[test]
fn compact_module_bindings_spills_excess_uniforms_after_pruning_dead_storage_buffers() {
    // Build a Naga compute module with:
    // - 14 uniform Rdna2Cbv globals (binding 0 = RootConstants, bindings 1..=13 = Table CBVs)
    // - 12 referenced read-only storage buffers (bindings 20..=31)
    // - 4 unreferenced atomic-only storage buffers (bindings 40..=43) -> initially 16 storage buffers!
    // After pruning the 4 unreferenced storage buffers, 4 storage slots open up and Step 4 must
    // promote the 2 highest non-RootConstants uniform buffers (bindings 12, 13) to read-only-storage,
    // bringing uniforms from 14 -> 12 while keeping RootConstants (binding 0) as uniform.
    let mut module = Module::default();
    let u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let vec4_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );
    let arr_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: vec4_u32_ty,
                size: ArraySize::Constant(std::num::NonZeroU32::new(4).unwrap()),
                stride: 16,
            },
        },
        Span::UNDEFINED,
    );
    let cbv_struct_ty = module.types.insert(
        Type {
            name: Some("Rdna2Cbv".to_string()),
            inner: TypeInner::Struct {
                members: vec![StructMember {
                    name: Some("data".to_string()),
                    ty: arr_ty,
                    binding: None,
                    offset: 0,
                }],
                span: 64,
            },
        },
        Span::UNDEFINED,
    );
    let sbuf_arr_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: u32_ty,
                size: ArraySize::Dynamic,
                stride: 4,
            },
        },
        Span::UNDEFINED,
    );

    let mut bindings = Vec::new();
    let mut func = Function {
        name: Some("cs_main".to_string()),
        ..Function::default()
    };
    let mut body = Block::new();
    let zero_u = func
        .expressions
        .append(Expression::Literal(naga::Literal::U32(0)), Span::UNDEFINED);

    // 14 uniform buffers (all referenced in cs_main so dead pruning keeps them).
    for i in 0u32..14 {
        let name = format!("cb{i}");
        let g = module.global_variables.append(
            GlobalVariable {
                name: Some(name.clone()),
                space: AddressSpace::Uniform,
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: i,
                }),
                ty: cbv_struct_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        let g_expr = func
            .expressions
            .append(Expression::GlobalVariable(g), Span::UNDEFINED);
        let data_ptr = func.expressions.append(
            Expression::AccessIndex {
                base: g_expr,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let elem_ptr = func.expressions.append(
            Expression::AccessIndex {
                base: data_ptr,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let load = func
            .expressions
            .append(Expression::Load { pointer: elem_ptr }, Span::UNDEFINED);
        body.push(
            Statement::Emit(naga::Range::new_from_bounds(data_ptr, load)),
            Span::UNDEFINED,
        );
        let src = if i == 0 {
            WgslBindingSource::RootConstants { user_sgpr: 0 }
        } else {
            WgslBindingSource::Table {
                user_sgpr: 2,
                table_byte_offset: i * 32,
            }
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name,
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(3),
            source: Some(src),
        });
    }

    // 12 referenced storage buffers + 4 unreferenced atomic-only storage buffers.
    for i in 0u32..16 {
        let bnum = 20 + i;
        let name = format!("sbuf{i}");
        let g = module.global_variables.append(
            GlobalVariable {
                name: Some(name.clone()),
                space: AddressSpace::Storage {
                    access: StorageAccess::LOAD,
                },
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: bnum,
                }),
                ty: sbuf_arr_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        if i < 12 {
            let g_expr = func
                .expressions
                .append(Expression::GlobalVariable(g), Span::UNDEFINED);
            let elem_ptr = func.expressions.append(
                Expression::Access {
                    base: g_expr,
                    index: zero_u,
                },
                Span::UNDEFINED,
            );
            let load = func
                .expressions
                .append(Expression::Load { pointer: elem_ptr }, Span::UNDEFINED);
            body.push(
                Statement::Emit(naga::Range::new_from_bounds(elem_ptr, load)),
                Span::UNDEFINED,
            );
        }
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: bnum,
            kind: "read-only-storage",
            name,
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        });
    }
    func.body = body;
    module.entry_points.push(EntryPoint {
        name: "cs_main".to_string(),
        stage: NagaStage::Compute,
        early_depth_test: None,
        workgroup_size: [64, 1, 1],
        workgroup_size_overrides: None,
        function: func,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );

    assert_eq!(stats.dead_bindings_pruned, 4);
    assert_eq!(stats.uniform_promoted_to_storage, 2);

    let counts = StageBindingCounts::from_wgsl_bindings(&bindings, false, false);
    assert_eq!(counts.uniform_buffers, 12);
    assert_eq!(counts.storage_buffers, 14);
    // RootConstants at binding 0 must remain uniform; bindings 12 & 13 must now be read-only-storage.
    assert_eq!(
        bindings.iter().find(|b| b.binding == 0).unwrap().kind,
        "uniform"
    );
    for spilled in [12u32, 13u32] {
        let info = bindings.iter().find(|b| b.binding == spilled).unwrap();
        assert_eq!(info.kind, "read-only-storage");
        assert_eq!(info.min_binding_size_bytes, None);
        assert_eq!(info.highest_vec4_offset, None);
    }

    // Must validate and emit valid WGSL via Naga!
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator.validate(&module).expect("compacted module must validate");
    let wgsl = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("emit compacted WGSL");
    assert_wgsl_valid(&wgsl);
}
