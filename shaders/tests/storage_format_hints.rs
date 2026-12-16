use std::collections::BTreeMap;
use std::sync::Arc;

use naga::StorageFormat;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::binding_pack::naga_storage_format_to_wgpu_code;
use playgta6_shaders::convert::fnv1a_64;
use playgta6_shaders::rdna2_pack::{
    HintApplyTracker, HintFailureSample, Rdna2BlobInput, Rdna2PackOptions, SampleTypeHints,
    StorageFormatHints, pack_rdna2_blobs, parse_storage_format_hints, parse_storage_format_name,
    render_hint_apply_report,
};
use playgta6_shaders::rdna2_to_wgsl::{
    MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions, WGPU_STORAGE_FORMAT_RGBA8_UNORM,
    WgslBindingSource, translate_rdna2_to_wgsl,
};

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1_0111_1101_u32 << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase_pair: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg_ex(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
    d16: bool,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(d16) << 31)
        | (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn assert_wgsl_roundtrip_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|err| panic!("WGSL failed Naga parse:\n{}\n\nWGSL:\n{wgsl}", err.emit_to_string(wgsl)));
    Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
        .validate(&module)
        .unwrap_or_else(|err| panic!("WGSL failed Naga validation:\n{}\n\nWGSL:\n{wgsl}", err.emit_to_string(wgsl)));
}

/// Build a compute shader that loads a T# UAV descriptor from user SGPR `s4` table offset `0x20`,
/// computes non-constant VGPR values in `v[8:11]` from thread ID `v0`, and runs `image_store`.
fn single_uav_store_program(dmask: u8, dim: u8, d16: bool) -> Vec<u8> {
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (table ptr lo)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
    ];
    // Load 8-dword T# into s[32:39] (srsrc = 8) from table s[20:21] (pair 10) + 0x20.
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x20, false, false));
    // Populate v8..v11 from v0 (local invocation id) using integer ALU so values stay live.
    words.push(enc_vop2(0x25, 8, 0x80 + 7, 0)); // v_add_nc_u32 v8, 7, v0
    words.push(enc_vop2(0x25, 9, 0x80 + 11, 0)); // v_add_nc_u32 v9, 11, v0
    words.push(enc_vop2(0x25, 10, 0x80 + 13, 0)); // v_add_nc_u32 v10, 13, v0
    words.push(enc_vop2(0x25, 11, 0x80 + 17, 0)); // v_add_nc_u32 v11, 17, v0
    // image_store v[8:11], v[0:2], s[32:39]
    words.extend_from_slice(&enc_mimg_ex(0x08, dmask, dim, 0, 8, 8, 0, d16));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

#[test]
fn parses_storage_format_hints_all_formats_and_skips_unknown() {
    let all_formats = [
        ("r32uint", StorageFormat::R32Uint, 14u8),
        ("r32sint", StorageFormat::R32Sint, 15),
        ("r32float", StorageFormat::R32Float, 16),
        ("rg32uint", StorageFormat::Rg32Uint, 33),
        ("rg32sint", StorageFormat::Rg32Sint, 34),
        ("rg32float", StorageFormat::Rg32Float, 35),
        ("rgba8unorm", StorageFormat::Rgba8Unorm, 22),
        ("rgba8snorm", StorageFormat::Rgba8Snorm, 24),
        ("rgba8uint", StorageFormat::Rgba8Uint, 25),
        ("rgba8sint", StorageFormat::Rgba8Sint, 26),
        ("rgba16uint", StorageFormat::Rgba16Uint, 38),
        ("rgba16sint", StorageFormat::Rgba16Sint, 39),
        ("rgba16float", StorageFormat::Rgba16Float, 40),
        ("rgba32uint", StorageFormat::Rgba32Uint, 41),
        ("rgba32sint", StorageFormat::Rgba32Sint, 42),
        ("rgba32float", StorageFormat::Rgba32Float, 43),
        ("bgra8unorm", StorageFormat::Bgra8Unorm, 27),
        // Sub-32-bit 1ch/2ch integer formats redirect losslessly to 32-bit core WebGPU formats.
        ("r8uint", StorageFormat::R32Uint, 14),
        ("r16uint", StorageFormat::R32Uint, 14),
        ("rg8uint", StorageFormat::Rg32Uint, 33),
        ("rg16uint", StorageFormat::Rg32Uint, 33),
        ("r8sint", StorageFormat::R32Sint, 15),
        ("r16sint", StorageFormat::R32Sint, 15),
        ("rg8sint", StorageFormat::Rg32Sint, 34),
        ("rg16sint", StorageFormat::Rg32Sint, 34),
    ];
    for (name, expected, expected_code) in all_formats {
        assert_eq!(parse_storage_format_name(name), Some(expected), "format {name}");
        assert_eq!(
            naga_storage_format_to_wgpu_code(expected),
            expected_code,
            "wgpu code for {name}"
        );
    }
    assert_eq!(parse_storage_format_name("depth24plus-stencil8"), None);
    assert_eq!(parse_storage_format_name("R32UINT"), None);
    assert_eq!(parse_storage_format_name("bc7-rgba-unorm"), None);

    let json = r#"{
      "version": 1,
      "hints": [
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 3, "format": "r32uint" },
        { "hash": "0123456789abcdef", "stage": "compute", "group": 0, "binding": 4, "format": "r32float" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 5, "format": "r32sint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 6, "format": "rg32uint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 7, "format": "rgba16float" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 8, "format": "rgba32uint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 3, "format": "r32sint" },
        { "hash": "0x00000000000000ff", "stage": "compute", "group": 0, "binding": 1, "format": "unsupported_format" }
      ]
    }"#;
    let hints = parse_storage_format_hints(json).expect("valid hints");
    assert_eq!(hints.len(), 6);
    let slots = hints.for_hash(0x0123_4567_89ab_cdef).expect("hinted hash");
    assert_eq!(slots.get(&(0, 3)), Some(&StorageFormat::R32Uint)); // first hint wins
    assert_eq!(slots.get(&(0, 4)), Some(&StorageFormat::R32Float));
    assert_eq!(slots.get(&(0, 5)), Some(&StorageFormat::R32Sint));
    assert_eq!(slots.get(&(0, 6)), Some(&StorageFormat::Rg32Uint));
    assert_eq!(slots.get(&(0, 7)), Some(&StorageFormat::Rgba16Float));
    assert_eq!(slots.get(&(0, 8)), Some(&StorageFormat::Rgba32Uint));
    assert!(hints.for_hash(0xff).is_none()); // unsupported format skipped cleanly

    assert!(parse_storage_format_hints(r#"{"version": 2, "hints": []}"#).is_err());
    assert!(
        parse_storage_format_hints(
            r#"{"version": 1, "hints": [{"hash": "0x1234", "group": 0, "binding": 0, "format": "r32uint"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_storage_format_hints(
            r#"{"version": 1, "hints": [{"hash": "0x0123456789abcdef", "group": "bad", "binding": 0, "format": "r32uint"}]}"#
        )
        .is_err()
    );
}

fn has_storage_tex_decl(wgsl: &str, dim_suffix: &str, fmt_name: &str) -> bool {
    wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name},write>"))
        || wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name}, write>"))
}

#[test]
fn image_store_dmask_and_d16_emit_bit_exact_naga_valid_wgsl_and_wgpu_codes() {
    let cases = [
        (StorageFormat::R32Uint, "r32uint", 14u8, "uint"),
        (StorageFormat::R32Sint, "r32sint", 15u8, "sint"),
        (StorageFormat::R32Float, "r32float", 16u8, "float"),
        (StorageFormat::Rgba16Float, "rgba16float", 40u8, "float"),
        (StorageFormat::Rg32Uint, "rg32uint", 33u8, "uint"),
        (StorageFormat::Rgba32Uint, "rgba32uint", 41u8, "uint"),
        (StorageFormat::Bgra8Unorm, "bgra8unorm", 27u8, "float"),
    ];

    // Unhinted `single_uav_store_program(0x1, 1, false)` writes integer ALU (`v_add_nc_u32`) with
    // `dmask=0x1`, so static ISA inference infers `r32uint` (14) automatically.
    let inferred_bytes = single_uav_store_program(0x1, 1, false);
    let inferred_out = translate_rdna2_to_wgsl(
        &inferred_bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("inferred translates");
    assert!(inferred_out.naga_validated);
    assert_wgsl_roundtrip_valid(&inferred_out.wgsl);
    assert!(
        has_storage_tex_decl(&inferred_out.wgsl, "2d", "r32uint"),
        "expected static r32uint inference:\n{}",
        inferred_out.wgsl
    );
    let inferred_uav = inferred_out
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("storage-texture binding");
    assert_eq!(inferred_uav.storage_format, Some(14));

    // Unhinted 4-channel float store remains rgba8unorm (22) because rgba8unorm vs bgra8unorm vs
    // rgba16float cannot be distinguished statically.
    let mut float4_words = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
    ];
    float4_words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x20, false, false));
    float4_words.push(enc_vop1(0x01, 8, 242)); // v8 = 1.0
    float4_words.extend_from_slice(&enc_mimg_ex(0x08, 0xF, 1, 0, 8, 8, 0, false));
    float4_words.push(enc_sopp(0x01, 0));
    let default_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&float4_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("4-ch float default translates");
    assert!(default_out.naga_validated);
    assert_wgsl_roundtrip_valid(&default_out.wgsl);
    assert!(
        has_storage_tex_decl(&default_out.wgsl, "2d", "rgba8unorm"),
        "expected rgba8unorm default:\n{}",
        default_out.wgsl
    );
    let default_uav = default_out
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("storage-texture binding");
    assert_eq!(default_uav.storage_format, Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM));

    for (dmask, d16) in [(0x1, false), (0xF, false), (0x3, true), (0xF, true)] {
        let bytes = single_uav_store_program(dmask, 1, d16);
        for (fmt, fmt_name, wgpu_code, kind) in cases {
            let mut storage_tex_formats = BTreeMap::new();
            storage_tex_formats.insert((4, 0x20), fmt);
            let out = translate_rdna2_to_wgsl(
                &bytes,
                &Rdna2TranslateOptions {
                    stage: Rdna2StageOverride::Compute,
                    storage_tex_formats,
                    ..Rdna2TranslateOptions::default()
                },
            )
            .unwrap_or_else(|err| {
                panic!("failed for fmt={fmt_name} dmask=0x{dmask:x} d16={d16}: {err}")
            });
            assert!(out.naga_validated);
            assert_wgsl_roundtrip_valid(&out.wgsl);

            assert!(
                has_storage_tex_decl(&out.wgsl, "2d", fmt_name),
                "missing texture_storage_2d<{fmt_name}, write> (dmask=0x{dmask:x}, d16={d16}):\n{}",
                out.wgsl
            );

            let uav = out
                .bindings
                .iter()
                .find(|b| b.kind == "storage-texture")
                .expect("storage-texture binding");
            assert_eq!(
                uav.storage_format,
                Some(wgpu_code),
                "wrong WGPU code for {fmt_name}"
            );

            match kind {
                "uint" => {
                    assert!(
                        out.wgsl.contains("vec4<u32>("),
                        "uint store must pass vec4<u32> (fmt={fmt_name}, dmask=0x{dmask:x}, d16={d16}):\n{}",
                        out.wgsl
                    );
                    // Integer ALU `v_add_nc_u32` writes `bitcast<f32>(7u + local_id.x)` to v8;
                    // bit-exact `bitcast<u32>(v8)` cancels cleanly to `7u + local_id.x` (never
                    // numeric `u32(bitcast<f32>(...))`).
                    assert!(
                        out.wgsl.contains("7u + local_id.x"),
                        "uint store must preserve raw u32 bits (fmt={fmt_name}, dmask=0x{dmask:x}, d16={d16}):\n{}",
                        out.wgsl
                    );
                    assert!(
                        !out.wgsl.contains("u32(bitcast<f32>") && !out.wgsl.contains("u32(v8)"),
                        "uint store must NOT numerically cast f32 VGPR to u32:\n{}",
                        out.wgsl
                    );
                    if d16 {
                        assert!(
                            out.wgsl.contains("65535u") || out.wgsl.contains("0xffffu"),
                            "d16 uint store must mask low 16 bits:\n{}",
                            out.wgsl
                        );
                        assert!(
                            out.wgsl.contains(">> 16u"),
                            "d16 uint store must shift high 16 bits:\n{}",
                            out.wgsl
                        );
                    }
                }
                "sint" => {
                    assert!(
                        out.wgsl.contains("vec4<i32>("),
                        "sint store must pass vec4<i32> (fmt={fmt_name}, dmask=0x{dmask:x}, d16={d16}):\n{}",
                        out.wgsl
                    );
                    assert!(
                        out.wgsl.contains("bitcast<i32>("),
                        "sint store must bitcast VGPR bits (fmt={fmt_name}, dmask=0x{dmask:x}, d16={d16}):\n{}",
                        out.wgsl
                    );
                    assert!(
                        !out.wgsl.contains("i32(bitcast<f32>") && !out.wgsl.contains("i32(v8)"),
                        "sint store must NOT numerically cast f32 VGPR to i32:\n{}",
                        out.wgsl
                    );
                    if d16 {
                        assert!(
                            out.wgsl.contains("extractBits("),
                            "d16 sint store must sign-extend with extractBits:\n{}",
                            out.wgsl
                        );
                    }
                }
                _ => {
                    assert!(
                        out.wgsl.contains("vec4<f32>("),
                        "float store must pass vec4<f32> (fmt={fmt_name}, dmask=0x{dmask:x}, d16={d16}):\n{}",
                        out.wgsl
                    );
                    if d16 {
                        assert!(
                            out.wgsl.contains("unpack2x16float("),
                            "d16 float store must unpack2x16float:\n{}",
                            out.wgsl
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn float_alu_vgpr_into_uint_and_sint_uav_emits_explicit_bitcast_never_numeric_cast() {
    // Load f32 from an SRV (`image_load`) into v[8:11] and store directly into an `r32uint` and
    // `r32sint` UAV: the stored value comes from `textureLoad(...).x` (f32), so `bitcast<u32>` /
    // `bitcast<i32>` MUST be emitted directly (not `u32(...)` / `i32(...)`).
    let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
    words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x40, false, false)); // SRV T#
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // UAV T#
    words.extend_from_slice(&enc_mimg_ex(0x00, 0xF, 1, 0, 8, 10, 0, false)); // image_load f32
    words.extend_from_slice(&enc_mimg_ex(0x08, 0x1, 1, 0, 8, 8, 0, false)); // image_store
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    for (fmt, cast_pat, forbidden_cast) in [
        (StorageFormat::R32Uint, "bitcast<u32>(", "u32(textureLoad"),
        (StorageFormat::R32Sint, "bitcast<i32>(", "i32(textureLoad"),
    ] {
        let mut storage_tex_formats = BTreeMap::new();
        storage_tex_formats.insert((4, 0x00), fmt);
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                storage_tex_formats,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("translates");
        assert!(out.naga_validated);
        assert_wgsl_roundtrip_valid(&out.wgsl);
        assert!(
            out.wgsl.contains(cast_pat),
            "expected `{cast_pat}` in WGSL:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains(forbidden_cast),
            "forbidden numeric cast `{forbidden_cast}` in WGSL:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn storage_tex_3d_and_2d_array_honor_hinted_formats() {
    for (dim, dim_suffix, fmt, fmt_name, wgpu_code) in [
        (2u8, "3d", StorageFormat::R32Uint, "r32uint", 14u8),
        (2u8, "3d", StorageFormat::Rgba16Float, "rgba16float", 40u8),
        (5u8, "2d_array", StorageFormat::R32Float, "r32float", 16u8),
        (5u8, "2d_array", StorageFormat::R32Sint, "r32sint", 15u8),
    ] {
        let bytes = single_uav_store_program(0xF, dim, false);
        let mut storage_tex_formats = BTreeMap::new();
        storage_tex_formats.insert((4, 0x20), fmt);
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                storage_tex_formats,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("translates");
        assert!(out.naga_validated);
        assert_wgsl_roundtrip_valid(&out.wgsl);
        assert!(
            has_storage_tex_decl(&out.wgsl, dim_suffix, fmt_name),
            "expected texture_storage_{dim_suffix}<{fmt_name}, write>:\n{}",
            out.wgsl
        );
        let uav = out
            .bindings
            .iter()
            .find(|b| b.kind == "storage-texture")
            .expect("storage-texture binding");
        assert_eq!(uav.storage_format, Some(wgpu_code));
    }
}

#[test]
fn st_spill_with_uint_sint_and_float_storage_textures_validates_in_naga() {
    // Emit 10 distinct write-only storage textures (8x 2D + 2x 3D) from table s4 so `st_spill`
    // triggers and spills the 2x 3D textures (offsets 0x100 and 0x120) as well as testing mixed
    // formats on both direct and spilled slots.
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4
        enc_sop1(0x03, 21, 0x80), // s21 = 0
        enc_vop2(0x25, 8, 0x80 + 3, 0),
        enc_vop1(0x01, 9, 0x80 + 5),
        enc_vop1(0x01, 10, 0x80 + 7),
        enc_vop1(0x01, 11, 0x80 + 9),
    ];
    for idx in 0..10u32 {
        let off = (idx * 0x20) as i32;
        let dim = if idx < 8 { 1 } else { 2 }; // 1 = 2D, 2 = 3D (spilled first!)
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, off, false, false));
        words.extend_from_slice(&enc_mimg_ex(0x08, 0xF, dim, 0, 8, 8, 0, false));
    }
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    // Spill slots 8 & 9 (3D textures at 0x100 & 0x120) with R32Uint and R32Sint, plus a second
    // run with Rgba32Uint and R32Float, while also hinting direct 2D slots with R32Uint/R32Float.
    for (spill0_fmt, spill0_code, spill1_fmt, spill1_code) in [
        (StorageFormat::R32Uint, 14u8, StorageFormat::R32Sint, 15u8),
        (StorageFormat::Rgba32Uint, 41u8, StorageFormat::R32Float, 16u8),
    ] {
        let mut storage_tex_formats = BTreeMap::new();
        storage_tex_formats.insert((4, 0x00), StorageFormat::R32Uint);
        storage_tex_formats.insert((4, 0x20), StorageFormat::R32Float);
        storage_tex_formats.insert((4, 0x40), StorageFormat::R32Sint);
        storage_tex_formats.insert((4, 0x60), StorageFormat::Rgba16Float);
        storage_tex_formats.insert((4, 0x100), spill0_fmt);
        storage_tex_formats.insert((4, 0x120), spill1_fmt);

        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                storage_tex_formats,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("st_spill with mixed storage formats must translate and validate");
        assert!(out.naga_validated);
        assert_wgsl_roundtrip_valid(&out.wgsl);

        let st_spill = out.st_spill.as_ref().expect("st_spill must fire for 10 UAVs");
        assert_eq!(st_spill.entries.len(), 2);
        let spilled_codes: Vec<u8> = st_spill.entries.iter().map(|e| e.storage_format).collect();
        assert!(
            spilled_codes.contains(&spill0_code) && spilled_codes.contains(&spill1_code),
            "expected spilled codes [{spill0_code}, {spill1_code}], got {spilled_codes:?}"
        );
        // Verify direct bindings also retained their hinted formats.
        let direct_codes: Vec<u8> = out
            .bindings
            .iter()
            .filter(|b| b.kind == "storage-texture")
            .filter_map(|b| b.storage_format)
            .collect();
        assert_eq!(direct_codes.len(), 8);
        assert!(direct_codes.contains(&14));
        assert!(direct_codes.contains(&16));
        assert!(direct_codes.contains(&15));
        assert!(direct_codes.contains(&40));
        // Ensure st_spill does not emit an identity `bitcast<vec4<u32>>(vec4<u32>(...))`.
        assert!(
            !out.wgsl.contains("bitcast<vec4<u32>>(vec4<u32>"),
            "unexpected identity bitcast in st_spill WGSL:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn packer_combines_sample_type_and_storage_format_hints_in_pass_two() {
    // Compute stage: image_load SRV at table slot (s4, 0x40), image_store UAV at table slot (s4, 0x00).
    let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
    words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x40, false, false)); // SRV T# (srsrc=10)
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // UAV T# (srsrc=8)
    words.extend_from_slice(&enc_mimg_ex(0x00, 0xF, 1, 0, 8, 10, 0, false)); // image_load v[8:11]
    words.extend_from_slice(&enc_mimg_ex(0x08, 0x1, 1, 0, 8, 8, 0, false)); // image_store v8
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);
    let hash = fnv1a_64(&bytes);

    // Pass 1 baseline to discover the `(group, binding)` slots assigned to SRV and UAV.
    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_combo.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain pack succeeds");
    assert_eq!(plain.entries.len(), 1);
    let plain_entry = &plain.summary.entries[0];
    let srv = plain_entry
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("SRV texture_2d");
    let uav = plain_entry
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("UAV storage-texture");
    assert_eq!(
        srv.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x40
        })
    );
    assert_eq!(
        uav.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x00
        })
    );
    assert_eq!(uav.storage_format, Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM));
    assert!(plain.entries[0].wgsl.contains("texture_2d<f32>"));
    assert!(
        has_storage_tex_decl(&plain.entries[0].wgsl, "2d", "rgba8unorm"),
        "expected default rgba8unorm:\n{}",
        plain.entries[0].wgsl
    );

    // Now pack with BOTH SampleTypeHints (SRV -> uint) AND StorageFormatHints (UAV -> r32uint).
    let mut sample_type_hints = SampleTypeHints::default();
    sample_type_hints.insert(hash, srv.group, srv.binding, MrtOutputType::Uint);
    let mut storage_format_hints = StorageFormatHints::default();
    storage_format_hints.insert(hash, uav.group, uav.binding, StorageFormat::R32Uint);
    // Also add a hint targeting a non-storage-texture slot to verify it's cleanly ignored.
    storage_format_hints.insert(hash, srv.group, srv.binding, StorageFormat::Rgba16Float);

    let packed = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_combo.rdna2", bytes).with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            sample_type_hints,
            storage_format_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("combined hints pack succeeds");
    assert_eq!(packed.entries.len(), 1);
    let wgsl = &packed.entries[0].wgsl;
    assert_wgsl_roundtrip_valid(wgsl);
    assert!(wgsl.contains("texture_2d<u32>"), "expected uint SRV:\n{wgsl}");
    assert!(
        has_storage_tex_decl(wgsl, "2d", "r32uint"),
        "expected r32uint UAV:\n{wgsl}"
    );
    assert!(
        !has_storage_tex_decl(wgsl, "2d", "rgba8unorm"),
        "rgba8unorm should be replaced:\n{wgsl}"
    );

    let packed_srv = packed.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("packed SRV");
    let packed_uav = packed.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("packed UAV");
    assert_eq!(packed_srv.sample_type, Some("uint"));
    assert_eq!(packed_uav.storage_format, Some(14));
}

#[test]
fn two_way_choice_mixed_storage_formats_emit_distinct_vec4_types_and_validate() {
    // 2-way CFG diamond selecting between Table(s4, 0x00) [R32Uint] and Table(s4, 0x20) [R32Float]
    // before a single `image_store`: arm 0 must get `vec4<u32>` and arm 1 must get `vec4<f32>`.
    let enc_sopc = |op: u8, ssrc0: u8, ssrc1: u8| -> u32 {
        (0b1_0111_1110_u32 << 23)
            | (u32::from(op & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    };
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (table ptr)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
        enc_sopc(0x06, 0, 128),   // s_cmp_eq_u32 s0, 0
    ];
    let cbr_idx = words.len();
    words.push(0); // s_cbranch_scc0 ELSE
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // arm 0: 0x00
    let br_join_idx = words.len();
    words.push(0); // s_branch JOIN
    let else_idx = words.len();
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x20, false, false)); // arm 1: 0x20
    let join_idx = words.len();
    words[cbr_idx] = enc_sopp(0x04, ((else_idx as isize - cbr_idx as isize - 1) as i16) as u16);
    words[br_join_idx] = enc_sopp(
        0x02,
        ((join_idx as isize - br_join_idx as isize - 1) as i16) as u16,
    );
    words.push(enc_vop2(0x25, 8, 0x80 + 5, 0));
    words.extend_from_slice(&enc_mimg_ex(0x08, 0x1, 1, 0, 8, 8, 0, false));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    let mut storage_tex_formats = BTreeMap::new();
    storage_tex_formats.insert((4, 0x00), StorageFormat::R32Uint);
    storage_tex_formats.insert((4, 0x20), StorageFormat::R32Float);

    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            storage_tex_formats,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("two-way mixed format translates");
    assert!(out.naga_validated);
    assert_wgsl_roundtrip_valid(&out.wgsl);
    assert!(
        has_storage_tex_decl(&out.wgsl, "2d", "r32uint"),
        "expected r32uint arm:\n{}",
        out.wgsl
    );
    assert!(
        has_storage_tex_decl(&out.wgsl, "2d", "r32float"),
        "expected r32float arm:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("vec4<u32>("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("vec4<f32>("), "WGSL:\n{}", out.wgsl);
}

#[test]
fn manifest_packer_applies_combined_sample_type_and_storage_format_hints() {
    use playgta6_shaders::rdna2_pack::{
        load_sample_type_hints_file, load_storage_format_hints_file, pack_rdna2_manifest,
    };

    let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
    words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x40, false, false)); // SRV T#
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // UAV T#
    words.extend_from_slice(&enc_mimg_ex(0x00, 0xF, 1, 0, 8, 10, 0, false)); // image_load
    words.extend_from_slice(&enc_mimg_ex(0x08, 0x1, 1, 0, 8, 8, 0, false)); // image_store
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);
    let hash = fnv1a_64(&bytes);

    let tmp_dir = std::env::temp_dir().join(format!(
        "pg6_storage_format_hints_test_{}_{:016x}",
        std::process::id(),
        hash
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    std::fs::write(tmp_dir.join("cs_stage.bin"), &bytes).expect("write shader");
    let manifest_path = tmp_dir.join("manifest.json");
    let manifest_json = format!(
        r#"{{
          "schema": "playgta6-pipeline-dump",
          "schema_version": 1,
          "native_stages": [
            {{ "code_identity": "0x{hash:016x}", "stage": "compute", "code_file": "cs_stage.bin" }}
          ]
        }}"#
    );
    std::fs::write(&manifest_path, manifest_json).expect("write manifest");

    // Pass 1 via manifest to discover SRV and UAV bindings.
    let plain = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("plain manifest pack");
    let srv = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("SRV");
    let uav = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("UAV");

    let sample_path = tmp_dir.join("sample_type_hints.json");
    std::fs::write(
        &sample_path,
        format!(
            r#"{{"version": 1, "hints": [{{"hash": "0x{hash:016x}", "stage": "compute", "group": {}, "binding": {}, "sample_type": "sint"}}]}}"#,
            srv.group, srv.binding
        ),
    )
    .expect("write sample hints");

    let storage_path = tmp_dir.join("storage_format_hints.json");
    std::fs::write(
        &storage_path,
        format!(
            r#"{{"version": 1, "hints": [{{"hash": "0x{hash:016x}", "stage": "compute", "group": {}, "binding": {}, "format": "r32float"}}]}}"#,
            uav.group, uav.binding
        ),
    )
    .expect("write storage hints");

    let packed = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            sample_type_hints: load_sample_type_hints_file(&sample_path).expect("load sample"),
            storage_format_hints: load_storage_format_hints_file(&storage_path)
                .expect("load storage"),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hinted manifest pack");

    let _ = std::fs::remove_dir_all(&tmp_dir);

    let wgsl = &packed.entries[0].wgsl;
    assert_wgsl_roundtrip_valid(wgsl);
    assert!(wgsl.contains("texture_2d<i32>"), "WGSL:\n{wgsl}");
    assert!(has_storage_tex_decl(wgsl, "2d", "r32float"), "WGSL:\n{wgsl}");
    let packed_srv = packed.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("packed SRV");
    let packed_uav = packed.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("packed UAV");
    assert_eq!(packed_srv.sample_type, Some("sint"));
    assert_eq!(packed_uav.storage_format, Some(16));
}

#[test]
fn cbv_indexed_resource_heap_storage_format_hints_apply_in_pass_two_and_validate() {
    // Compute stage with two `cbv_indexed_resource_heap` storage-texture UAVs:
    // - UAV 0 (cbv[0] << 5): dmask=0xF, d16=true -> default rgba8unorm; hinted `r16uint` -> `r32uint`!
    // - UAV 1 (cbv[4] << 5): dmask=0xF, d16=false -> default rgba8unorm; hinted `rgba16float`!
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // Table s4
        enc_sop1(0x03, 21, 0x80),
        enc_sop1(0x03, 22, 6),    // ResourceHeap s6
        enc_sop1(0x03, 23, 0x80),
    ];
    // CBV V# @ Table(s4, 0x00) -> s[32:35] (sbase pair 16)
    words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x00, false, false));

    // CbvIndexedResourceHeap UAV 0 (cbv[0] << 5) -> s[40:47] (srsrc=10)
    words.extend_from_slice(&enc_smem(0x08, 36, 16, 0x7D, 0x00, false, false));
    words.push(enc_sop2(0x1E, 36, 36, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 36, 0, false, false));

    // CbvIndexedResourceHeap UAV 1 (cbv[4] << 5) -> s[48:55] (srsrc=12)
    words.extend_from_slice(&enc_smem(0x08, 37, 16, 0x7D, 0x04, false, false));
    words.push(enc_sop2(0x1E, 37, 37, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 48, 11, 37, 0, false, false));

    // Populate v8..v11 from v0 and store to both UAVs.
    words.push(enc_vop2(0x25, 8, 128 + 3, 0));
    words.push(enc_vop2(0x25, 9, 128 + 5, 0));
    words.push(enc_vop2(0x25, 10, 128 + 7, 0));
    words.push(enc_vop2(0x25, 11, 128 + 9, 0));
    words.extend_from_slice(&enc_mimg_ex(0x08, 0xF, 1, 0, 8, 10, 0, true));
    words.extend_from_slice(&enc_mimg_ex(0x08, 0xF, 1, 0, 8, 12, 0, false));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);
    let hash = fnv1a_64(&bytes);

    // Pass 1 baseline: both UAVs must be `CbvIndexedResourceHeap` and default to `rgba8unorm`.
    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_cbv_heap_uav.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain cbv_indexed_resource_heap pack succeeds");
    assert_eq!(plain.entries.len(), 1);
    let uavs: Vec<_> = plain.summary.entries[0]
        .bindings
        .iter()
        .filter(|b| b.kind == "storage-texture")
        .collect();
    assert_eq!(uavs.len(), 2, "expected 2 storage textures: {uavs:?}");
    for uav in &uavs {
        assert!(
            matches!(uav.source, Some(WgslBindingSource::CbvIndexedResourceHeap(_))),
            "expected CbvIndexedResourceHeap source, got {:?}",
            uav.source
        );
        assert_eq!(uav.storage_format, Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM));
    }

    // Apply JSON storage-format hints (`r16uint` -> `r32uint` [14], `rgba16float` [40]).
    let hints_json = format!(
        r#"{{
          "version": 1,
          "hints": [
            {{ "hash": "0x{hash:016x}", "stage": "compute", "group": {}, "binding": {}, "format": "r16uint" }},
            {{ "hash": "0x{hash:016x}", "stage": "compute", "group": {}, "binding": {}, "format": "rgba16float" }}
          ]
        }}"#,
        uavs[0].group, uavs[0].binding, uavs[1].group, uavs[1].binding
    );
    let storage_format_hints =
        parse_storage_format_hints(&hints_json).expect("valid cbv-heap storage hints");

    let packed = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_cbv_heap_uav.rdna2", bytes)
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            storage_format_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hinted cbv_indexed_resource_heap pack succeeds");
    assert_eq!(packed.entries.len(), 1);
    let wgsl = &packed.entries[0].wgsl;
    assert_wgsl_roundtrip_valid(wgsl);
    assert!(
        has_storage_tex_decl(wgsl, "2d", "r32uint"),
        "expected r32uint (widened from r16uint hint) on CbvIndexedResourceHeap UAV:\n{wgsl}"
    );
    assert!(
        has_storage_tex_decl(wgsl, "2d", "rgba16float"),
        "expected rgba16float on CbvIndexedResourceHeap UAV:\n{wgsl}"
    );
    assert!(
        !has_storage_tex_decl(wgsl, "2d", "rgba8unorm"),
        "all hinted CbvIndexedResourceHeap UAVs should leave rgba8unorm:\n{wgsl}"
    );

    let packed_uavs: Vec<_> = packed.summary.entries[0]
        .bindings
        .iter()
        .filter(|b| b.kind == "storage-texture")
        .collect();
    let codes: Vec<u8> = packed_uavs.iter().filter_map(|b| b.storage_format).collect();
    assert!(codes.contains(&14) && codes.contains(&40), "codes={codes:?}");
}

#[test]
fn parses_non_core_color_storage_format_hints_losslessly_and_validates_in_pack() {
    let non_core = [
        ("r16float", StorageFormat::Rgba16Float, 40u8),
        ("rg16float", StorageFormat::Rgba16Float, 40),
        ("rg11b10ufloat", StorageFormat::Rgba16Float, 40),
        ("rgb10a2unorm", StorageFormat::Rgba16Float, 40),
        ("r16unorm", StorageFormat::Rgba16Float, 40),
        ("rg16unorm", StorageFormat::Rgba16Float, 40),
        ("rgba16unorm", StorageFormat::Rgba16Float, 40),
        ("r16snorm", StorageFormat::Rgba16Float, 40),
        ("rg16snorm", StorageFormat::Rgba16Float, 40),
        ("rgba16snorm", StorageFormat::Rgba16Float, 40),
        ("r8snorm", StorageFormat::Rgba8Snorm, 24),
        ("rg8snorm", StorageFormat::Rgba8Snorm, 24),
        ("r8unorm", StorageFormat::Rgba8Unorm, 22),
        ("rg8unorm", StorageFormat::Rgba8Unorm, 22),
        ("rgba8unorm-srgb", StorageFormat::Rgba8Unorm, 22),
        ("bgra8unorm-srgb", StorageFormat::Bgra8Unorm, 27),
        ("rgb10a2uint", StorageFormat::Rgba32Uint, 41),
    ];
    for (name, expected, expected_code) in non_core {
        assert_eq!(parse_storage_format_name(name), Some(expected), "format {name}");
        assert_eq!(naga_storage_format_to_wgpu_code(expected), expected_code);
    }

    // End-to-end pack with raw runtime `rg11b10ufloat` and `rgb10a2unorm` hints on a float UAV.
    let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x20, false, false));
    words.push(enc_vop1(0x01, 8, 242)); // v8 = 1.0
    words.extend_from_slice(&enc_mimg_ex(0x08, 0xF, 1, 0, 8, 8, 0, false));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);
    let hash = fnv1a_64(&bytes);

    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_hdr.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain pack succeeds");
    let uav = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("UAV");

    for raw_fmt in ["rg11b10ufloat", "rgb10a2unorm", "r16float", "rg16float"] {
        let hints_json = format!(
            r#"{{"version": 1, "hints": [{{"hash": "0x{hash:016x}", "stage": "compute", "group": {}, "binding": {}, "format": "{raw_fmt}"}}]}}"#,
            uav.group, uav.binding
        );
        let storage_format_hints =
            parse_storage_format_hints(&hints_json).expect("non-core color hint must parse");
        let tracker = Arc::new(HintApplyTracker::new());
        let packed = pack_rdna2_blobs(
            &[Rdna2BlobInput::new("cs_hdr.rdna2", bytes.clone())
                .with_stage(Rdna2StageOverride::Compute)],
            &Rdna2PackOptions {
                storage_format_hints,
                strict_hints: true,
                hint_tracker: Some(Arc::clone(&tracker)),
                ..Rdna2PackOptions::default()
            },
        )
        .expect("strict hinted pack must succeed");
        let wgsl = &packed.entries[0].wgsl;
        assert_wgsl_roundtrip_valid(wgsl);
        assert!(
            has_storage_tex_decl(wgsl, "2d", "rgba16float"),
            "expected rgba16float for raw hint {raw_fmt}:\n{wgsl}"
        );
        let stats = tracker.snapshot();
        assert_eq!(stats.stages_attempted, 1);
        assert_eq!(stats.stages_applied, 1);
        assert_eq!(stats.stages_failed_validation, 0);
        assert_eq!(stats.storage_hints_matched, 1);
    }
}

#[test]
fn hint_apply_tracker_reports_matched_already_ok_unmatched_and_failure_warnings() {
    let bytes = single_uav_store_program(0x1, 1, false); // statically infers r32uint
    let hash = fnv1a_64(&bytes);
    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_track.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain pack succeeds");
    let uav = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("UAV");

    // 1) Hint matching the already-inferred `r32uint` + an unmatched bogus binding (999)
    let mut hints = StorageFormatHints::default();
    hints.insert(hash, uav.group, uav.binding, StorageFormat::R32Uint);
    hints.insert(hash, uav.group, 999, StorageFormat::Rgba16Float);
    let tracker = Arc::new(HintApplyTracker::new());
    pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_track.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            storage_format_hints: hints,
            strict_hints: true,
            hint_tracker: Some(Arc::clone(&tracker)),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("already-matched hint needs no Pass-2 failure");
    let stats = tracker.snapshot();
    assert_eq!(stats.stages_attempted, 0);
    assert_eq!(stats.storage_hints_matched, 0);
    assert_eq!(stats.storage_hints_already_matched, 1);
    assert_eq!(stats.storage_hints_unmatched, 1);
    let ok_report = render_hint_apply_report(&stats);
    assert!(ok_report.contains("[hints] attempted=0 applied=0 partial=0 failed=0"));
    assert!(ok_report.contains("already_ok=1 unmatched=1"));
    assert!(!ok_report.contains("WARNING"));

    // 2) Verify failure report rendering is loud and sanitized
    tracker.record_failure(HintFailureSample {
        hash_fnv1a64: 0x0123_4567_89ab_cdef,
        stage: "compute".to_string(),
        storage_slots: 2,
        sample_slots: 1,
        swizzle_slots: 0,
        partial_recovered: false,
        reason: "naga validation failed: type mismatch".to_string(),
    });
    tracker.record_failure(HintFailureSample {
        hash_fnv1a64: 0xfedc_ba98_7654_3210,
        stage: "fragment".to_string(),
        storage_slots: 1,
        sample_slots: 1,
        swizzle_slots: 0,
        partial_recovered: true,
        reason: "combined sample hint rejected".to_string(),
    });
    let fail_report = render_hint_apply_report(&tracker.snapshot());
    assert!(fail_report.contains("[hints] WARNING: 2 hinted stage(s) failed Pass-2 validation"));
    assert!(fail_report.contains("fallback 0x0123456789abcdef (compute, storage=2 sample=1 swizzle=0)"));
    assert!(fail_report.contains("partial 0xfedcba9876543210 (fragment, storage=1 sample=1 swizzle=0)"));
}


