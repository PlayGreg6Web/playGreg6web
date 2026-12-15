//! Regression tests for `@group(3)` (`st_spill`) `--storage-format-hints` overrides,
//! static RDNA2 ISA inference (`v_lshrrev_b64` 64-bit register moves & DXC software RGB9E5
//! 4-channel splat stores), and lossless `pg6_pack_rgb9e5` lowering on `st_spill` `r32uint`
//! `dmask=0x7` UAV stores (#3380, #3404).

use naga::StorageFormat;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::binding_pack::naga_storage_format_to_wgpu_code;
use playgta6_shaders::convert::fnv1a_64;
use playgta6_shaders::rdna2_pack::{
    Rdna2BlobInput, Rdna2PackOptions, pack_rdna2_blobs, parse_storage_format_hints,
};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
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

fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011_u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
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

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b1101_01_u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg(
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

fn assert_webgpu10_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|err| {
        panic!(
            "WGSL failed Naga parse:\n{}\n\nWGSL:\n{wgsl}",
            err.emit_to_string(wgsl)
        )
    });
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|err| {
            panic!(
                "WGSL failed WebGPU 1.0 Naga validation:\n{}\n\nWGSL:\n{wgsl}",
                err.emit_to_string(wgsl)
            )
        });
}

#[test]
fn st_spill_group3_storage_format_hints_apply_rgba16float_and_r32uint_rgb9e5() {
    // Compute shader with 10 live 2D write-only storage textures (table s4, offsets 0x00..0x120):
    // - Slots 0..7 stay direct (`@group(0)`),
    // - Slots 8 (`0x100`) and 9 (`0x120`) spill into `@group(3) @binding(6)` (`st_spill` slots 0 & 1):
    //   * `st_spill` slot 0 (`0x100`): 4-ch `dmask=0xf` float store (ambiguous -> Pass 1 `rgba8unorm`),
    //   * `st_spill` slot 1 (`0x120`): 3-ch `dmask=0x7` float store via `v_lshrrev_b64 v14, 0, v11`
    //     + `v_mov_b32 v16, v13` (Pass 1 statically infers `rgba16float`, Pass 2 hint `r32uint`
    //     triggers lossless `pg6_pack_rgb9e5` feeding `pg6_st_spill_store_raw(1u, ...)`).
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (table ptr lo)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
        // Produce live f32 values in v11, v12, v13, v14 from local invocation id v0.
        enc_vop1(0x06, 11, 256),       // v_cvt_f32_u32 v11, v0
        enc_vop2(0x03, 12, 240, 11),   // v_add_f32 v12, 0.5, v11
        enc_vop2(0x03, 13, 242, 11),   // v_add_f32 v13, 1.0, v11
        enc_vop2(0x03, 10, 244, 11),   // v_add_f32 v10, 2.0, v11
    ];
    // Direct UAVs 0..7 (`0x00..0xE0`): ambiguous 4-ch float stores (`dmask=0xf`).
    for idx in 0..8u32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, (idx * 0x20) as i32));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 10, 8, 0, false));
    }
    // Spilled UAV slot 0 (`0x100`): 4-ch `dmask=0xf` float store (volumetric transmittance pattern).
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x100));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 10, 8, 0, false));
    // Spilled UAV slot 1 (`0x120`): 3-ch `dmask=0x7` float store via `v_lshrrev_b64 v14, 0, v11`
    // + `v_mov_b32 v16, v13` (RTGI hardware RGB9E5 UAV pattern).
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x120));
    words.extend_from_slice(&enc_vop3(0x300, 14, 128, 256 + 11, 0)); // v_lshrrev_b64 v14, 0, v11
    words.push(enc_vop1(0x01, 16, 256 + 13)); // v_mov_b32 v16, v13
    words.extend_from_slice(&enc_mimg(0x08, 0x7, 1, 0, 14, 8, 0, false));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let hash = fnv1a_64(&bytes);
    let rgba8 = naga_storage_format_to_wgpu_code(StorageFormat::Rgba8Unorm);
    let rgba16f = naga_storage_format_to_wgpu_code(StorageFormat::Rgba16Float);
    let r32u = naga_storage_format_to_wgpu_code(StorageFormat::R32Uint);

    // 1) Pass 1 without hints: verify `st_spill` layout + static `v_lshrrev_b64` move inference.
    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("st_spill_hints.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain pack must succeed");
    assert_eq!(plain.entries.len(), 1);
    assert_webgpu10_wgsl_roundtrip(&plain.entries[0].wgsl);

    let plain_st = plain.summary.entries[0]
        .st_spill
        .as_ref()
        .expect("10 live 2D UAVs must trigger st_spill");
    assert_eq!(plain_st.group, 3);
    assert_eq!(plain_st.binding, 6);
    assert_eq!(plain_st.entries.len(), 2);
    assert_eq!(plain_st.entries[0].slot, 0);
    assert_eq!(
        plain_st.entries[0].storage_format, rgba8,
        "ambiguous 4-ch 2D float store must default to rgba8unorm"
    );
    assert_eq!(plain_st.entries[1].slot, 1);
    assert_eq!(
        plain_st.entries[1].storage_format, rgba16f,
        "v_lshrrev_b64 shift-0 move of f32 pair into dmask=0x7 must statically infer rgba16float"
    );

    let direct_uav = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("expected direct storage-texture binding");

    // 2) Pack with JSON hints targeting BOTH direct `group: 0` AND `group: 3` `st_spill` slots 0 & 1.
    let hints_json = format!(
        r#"{{"version":1,"hints":[
            {{"hash":"0x{hash:016x}","stage":"compute","group":{},"binding":{},"format":"rgba16float"}},
            {{"hash":"0x{hash:016x}","stage":"compute","group":3,"binding":0,"format":"rgba16float"}},
            {{"hash":"0x{hash:016x}","stage":"compute","group":3,"binding":1,"format":"r32uint"}}
        ]}}"#,
        direct_uav.group, direct_uav.binding
    );
    let storage_format_hints =
        parse_storage_format_hints(&hints_json).expect("group 3 storage_format_hints must parse");

    let hinted = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("st_spill_hints.rdna2", bytes)
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            storage_format_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hinted pack must succeed");
    assert_eq!(hinted.entries.len(), 1);
    let wgsl = &hinted.entries[0].wgsl;
    assert_webgpu10_wgsl_roundtrip(wgsl);

    let hinted_direct = hinted.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.group == direct_uav.group && b.binding == direct_uav.binding)
        .expect("direct binding preserved");
    assert_eq!(hinted_direct.storage_format, Some(rgba16f));

    let hinted_st = hinted.summary.entries[0]
        .st_spill
        .as_ref()
        .expect("st_spill preserved in Pass 2");
    assert_eq!(hinted_st.entries.len(), 2);
    assert_eq!(hinted_st.entries[0].slot, 0);
    assert_eq!(
        hinted_st.entries[0].storage_format, rgba16f,
        "group 3 binding 0 hint must resolve st_spill slot 0 to rgba16float"
    );
    assert_eq!(hinted_st.entries[1].slot, 1);
    assert_eq!(
        hinted_st.entries[1].storage_format, r32u,
        "group 3 binding 1 hint must resolve st_spill slot 1 to r32uint"
    );

    // Confirm lossless `pg6_pack_rgb9e5` helper is emitted and called for `st_spill` slot 1 (`dmask=0x7`).
    // Note: Naga's WGSL namer may suffix identifiers ending in a digit (`pg6_pack_rgb9e5_`).
    assert!(
        wgsl.contains("fn pg6_pack_rgb9e5"),
        "r32uint-hinted dmask=0x7 st_spill slot must emit pg6_pack_rgb9e5 helper:\n{wgsl}"
    );
    assert!(
        wgsl.matches("pg6_pack_rgb9e5").count() >= 2,
        "expected definition + call to pg6_pack_rgb9e5:\n{wgsl}"
    );
    assert!(
        wgsl.contains("pg6_st_spill_store_raw(0u,") && wgsl.contains("bitcast<vec4<u32>>("),
        "expected float st_spill slot 0 store with bitcast<vec4<u32>>:\n{wgsl}"
    );
    assert!(
        wgsl.contains("pg6_st_spill_store_raw(1u,") && wgsl.contains(", 0u, 0u, 0u));"),
        "expected r32uint st_spill slot 1 store passing packed vec4<u32> directly:\n{wgsl}"
    );
}

#[test]
fn st_spill_3d_software_rgb9e5_splat_infers_r32uint_and_group3_hint_overrides_slot0() {
    // Compute shader with 10 live 3D (`dim: 2`) write-only storage textures (`0x00..0x120`):
    // - Slots 0..7 stay direct, slots 8 (`0x100`) & 9 (`0x120`) spill into `st_spill` slots 0 & 1:
    //   * `st_spill` slot 0 (`0x100`): raw 4-ch f32 3D store -> statically infers `rgba16float`,
    //     overridden by `group: 3, binding: 0 -> r32uint`.
    //   * `st_spill` slot 1 (`0x120`): DXC software RGB9E5 packer (`v_lshl_add_u32(_, 4, _)` ->
    //     `v_lshl_or_b32(_, 18, _)` -> `v_lshl_or_b32(_, 9, _)` -> `v_and_or_b32(s20, _, _)` +
    //     4-ch `v_mov_b32` splat) -> statically infers `r32uint` WITHOUT needing hints!
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (table ptr lo)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
        enc_sopk(0x00, 19, 0x01FF), // s19 = 0x1ff (9-bit mantissa mask, like DXC s_movk_i32)
        // Live f32 channels in v10..v13.
        enc_vop1(0x06, 10, 256),       // v10 = f32(v0)
        enc_vop2(0x03, 11, 240, 10),   // v11 = v10 + 0.5
        enc_vop2(0x03, 12, 242, 10),   // v12 = v10 + 1.0
        enc_vop2(0x03, 13, 244, 10),   // v13 = v10 + 2.0
    ];
    // Direct 3D UAVs 0..7 (`0x00..0xE0`) + spilled slot 0 (`0x100`): 4-ch f32 stores.
    for idx in 0..9u32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, (idx * 0x20) as i32));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 2, 0, 10, 8, 0, false));
    }
    // Spilled 3D UAV slot 1 (`0x120`): software RGB9E5 bit-packer + 4-ch splat (`dmask=0xf`).
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x120));
    words.extend_from_slice(&enc_vop3(0x346, 16, 256 + 10, 128 + 4, 128)); // v_lshl_add_u32 v16, v10, 4, 0
    words.extend_from_slice(&enc_vop3(0x36F, 17, 256 + 12, 128 + 18, 256 + 16)); // v_lshl_or_b32 v17, v12, 18, v16
    words.extend_from_slice(&enc_vop3(0x36F, 18, 256 + 11, 128 + 9, 256 + 17)); // v_lshl_or_b32 v18, v11, 9, v17
    words.extend_from_slice(&enc_vop3(0x371, 20, 19, 256 + 10, 256 + 18)); // v_and_or_b32 v20, s19, v10, v18
    words.push(enc_vop1(0x01, 21, 256 + 20)); // v_mov_b32 v21, v20
    words.push(enc_vop1(0x01, 22, 256 + 20)); // v_mov_b32 v22, v20
    words.push(enc_vop1(0x01, 23, 256 + 20)); // v_mov_b32 v23, v20
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 2, 0, 20, 8, 0, false));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let hash = fnv1a_64(&bytes);
    let rgba16f = naga_storage_format_to_wgpu_code(StorageFormat::Rgba16Float);
    let r32u = naga_storage_format_to_wgpu_code(StorageFormat::R32Uint);

    // 1) Static inference without hints: slot 0 = rgba16float, slot 1 = r32uint automatically!
    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("st_spill_3d.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain 3D pack must succeed");
    assert_webgpu10_wgsl_roundtrip(&plain.entries[0].wgsl);

    let plain_st = plain.summary.entries[0]
        .st_spill
        .as_ref()
        .expect("10 live 3D UAVs must trigger st_spill");
    assert_eq!(plain_st.entries.len(), 2);
    assert_eq!(plain_st.entries[0].view_dimension, "3d");
    assert_eq!(plain_st.entries[0].storage_format, rgba16f);
    assert_eq!(plain_st.entries[1].view_dimension, "3d");
    assert_eq!(
        plain_st.entries[1].storage_format, r32u,
        "DXC software RGB9E5 4-ch splat store must statically infer r32uint without hints"
    );

    // 2) Hint group 3 binding 0 -> r32uint (overrides static rgba16float on slot 0 while keeping slot 1 r32uint).
    let hints_json = format!(
        r#"{{"version":1,"hints":[
            {{"hash":"0x{hash:016x}","stage":"compute","group":3,"binding":0,"format":"r32uint"}},
            {{"hash":"0x{hash:016x}","stage":"compute","group":3,"binding":1,"format":"r32uint"}}
        ]}}"#
    );
    let storage_format_hints = parse_storage_format_hints(&hints_json).expect("valid 3D hints");
    let hinted = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("st_spill_3d.rdna2", bytes).with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            storage_format_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hinted 3D pack must succeed");
    assert_webgpu10_wgsl_roundtrip(&hinted.entries[0].wgsl);

    let hinted_st = hinted.summary.entries[0]
        .st_spill
        .as_ref()
        .expect("3D st_spill preserved");
    assert_eq!(hinted_st.entries[0].storage_format, r32u);
    assert_eq!(hinted_st.entries[1].storage_format, r32u);
    // `dmask=0xf` pre-packed stores must NOT invoke `pg6_pack_rgb9e5`.
    assert!(
        !hinted.entries[0].wgsl.contains("pg6_pack_rgb9e5"),
        "dmask=0xf r32uint st_spill stores must not invoke pg6_pack_rgb9e5:\n{}",
        hinted.entries[0].wgsl
    );
}

#[test]
fn v_lshlrev_and_v_lshrrev_b64_shift0_preserve_overlapping_float_and_uint_pairs() {
    let translate_uav_fmt = |body: &[u32], dmask: u8| -> u8 {
        let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x40));
        words.extend_from_slice(body);
        words.extend_from_slice(&enc_mimg(0x08, dmask, 1, 0, 12, 8, 0, false));
        words.push(enc_sopp(0x01, 0));
        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("translate succeeds");
        assert!(out.naga_validated);
        assert_webgpu10_wgsl_roundtrip(&out.wgsl);
        out.bindings
            .iter()
            .find(|b| b.kind == "storage-texture")
            .expect("storage-texture")
            .storage_format
            .expect("storage_format")
    };

    let rgba16f = naga_storage_format_to_wgpu_code(StorageFormat::Rgba16Float);
    let rg32u = naga_storage_format_to_wgpu_code(StorageFormat::Rg32Uint);
    let rgba8 = naga_storage_format_to_wgpu_code(StorageFormat::Rgba8Unorm);

    // 1) Overlapping `v_lshrrev_b64 v12, 0, v11` moving `(f32, f32)` into `v[12:13]` + `v14=f32` -> `rgba16float`.
    let mut float_move = vec![
        enc_vop1(0x06, 11, 256),     // v11 = f32(v0)
        enc_vop2(0x03, 12, 240, 11), // v12 = v11 + 0.5
        enc_vop2(0x03, 14, 242, 11), // v14 = v11 + 1.0
    ];
    float_move.extend_from_slice(&enc_vop3(0x300, 12, 128, 256 + 11, 0)); // v_lshrrev_b64 v12, 0, v11
    assert_eq!(translate_uav_fmt(&float_move, 0x7), rgba16f);

    // 2) `v_lshlrev_b64 v12, 0, v10` moving `(u32, u32)` into `v[12:13]` -> `rg32uint` on `dmask=0x3`.
    let mut uint_move = vec![
        enc_vop2(0x25, 10, 128 + 1, 0), // v10 = v0 + 1u
        enc_vop2(0x25, 11, 128 + 2, 0), // v11 = v0 + 2u
    ];
    uint_move.extend_from_slice(&enc_vop3(0x2FF, 12, 128, 256 + 10, 0)); // v_lshlrev_b64 v12, 0, v10
    assert_eq!(translate_uav_fmt(&uint_move, 0x3), rg32u);

    // 3) Negative guard: non-splatted `dmask=0x1` after software-RGB9E5 `v_and_or_b32` on float
    //    must NOT infer `r32uint` (stays conservative `rgba8unorm`).
    let mut non_splat = vec![
        enc_sopk(0x00, 19, 0x01FF),
        enc_vop1(0x06, 10, 256),
        enc_vop2(0x03, 11, 240, 10),
        enc_vop2(0x03, 12, 242, 10),
    ];
    non_splat.extend_from_slice(&enc_vop3(0x346, 16, 256 + 10, 128 + 4, 128));
    non_splat.extend_from_slice(&enc_vop3(0x36F, 17, 256 + 12, 128 + 18, 256 + 16));
    non_splat.extend_from_slice(&enc_vop3(0x36F, 18, 256 + 11, 128 + 9, 256 + 17));
    non_splat.extend_from_slice(&enc_vop3(0x371, 12, 19, 256 + 10, 256 + 18));
    assert_eq!(translate_uav_fmt(&non_splat, 0x1), rgba8);
}

#[test]
fn st_spill_group3_hint_works_for_cbv_indexed_resource_heap_source() {
    // 8 direct table-backed 2D UAVs (`s4 + 0x20..0x100`) + 1 spilled `CbvIndexedResourceHeap`
    // 3D UAV (`s6 + (cbv[0] << 5)`): because `st_spill` prefers spilling 3D UAVs first, the
    // `CbvIndexedResourceHeap` UAV lands at `st_spill` slot 0 (`group: 3, binding: 0`).
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s[20:21] = Table s4
        enc_sop1(0x03, 21, 0x80),
        enc_sop1(0x03, 22, 6),    // s[22:23] = ResourceHeap s6 (pair 11)
        enc_sop1(0x03, 23, 0x80),
        enc_vop1(0x06, 10, 256),     // v10 = f32(v0)
        enc_vop2(0x03, 11, 240, 10), // v11 = v10 + 0.5
        enc_vop2(0x03, 12, 242, 10), // v12 = v10 + 1.0
        enc_vop2(0x03, 13, 244, 10), // v13 = v10 + 2.0
    ];
    // CBV V# at Table(s4, 0x00) -> s[24:27] (pair 12)
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00));
    // 8 direct table-backed 2D UAVs at Table(s4, 0x20..0x100)
    for idx in 1..=8u32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, (idx * 0x20) as i32));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 10, 8, 0, false));
    }
    // 9th UAV: CbvIndexedResourceHeap 3D UAV (cbv[0] << 5 -> s[40:47], srsrc=10), `dmask=0x7`.
    words.extend_from_slice(&enc_smem(0x08, 36, 12, 0x7D, 0x00));
    words.push(enc_sop2(0x1E, 36, 36, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 36, 0));
    words.extend_from_slice(&enc_mimg(0x08, 0x7, 2, 0, 10, 10, 0, false));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let hash = fnv1a_64(&bytes);
    let rgba16f = naga_storage_format_to_wgpu_code(StorageFormat::Rgba16Float);
    let r32u = naga_storage_format_to_wgpu_code(StorageFormat::R32Uint);

    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("st_spill_cbv_heap.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain cbv-heap st_spill pack must succeed");
    assert_webgpu10_wgsl_roundtrip(&plain.entries[0].wgsl);
    let plain_st = plain.summary.entries[0]
        .st_spill
        .as_ref()
        .expect("9 UAVs must trigger st_spill");
    assert_eq!(plain_st.entries.len(), 1);
    assert_eq!(plain_st.entries[0].slot, 0);
    assert_eq!(plain_st.entries[0].view_dimension, "3d");
    assert_eq!(plain_st.entries[0].storage_format, rgba16f);

    let hints_json = format!(
        r#"{{"version":1,"hints":[{{"hash":"0x{hash:016x}","stage":"compute","group":3,"binding":0,"format":"r32uint"}}]}}"#
    );
    let storage_format_hints =
        parse_storage_format_hints(&hints_json).expect("valid cbv-heap st_spill hint");
    let hinted = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("st_spill_cbv_heap.rdna2", bytes)
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            storage_format_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hinted cbv-heap st_spill pack must succeed");
    let wgsl = &hinted.entries[0].wgsl;
    assert_webgpu10_wgsl_roundtrip(wgsl);
    let hinted_st = hinted.summary.entries[0]
        .st_spill
        .as_ref()
        .expect("st_spill preserved");
    assert_eq!(hinted_st.entries[0].storage_format, r32u);
    assert!(
        wgsl.contains("fn pg6_pack_rgb9e5") && wgsl.matches("pg6_pack_rgb9e5").count() >= 2,
        "cbv-heap st_spill dmask=0x7 r32uint hint must emit pg6_pack_rgb9e5:\n{wgsl}"
    );
}
