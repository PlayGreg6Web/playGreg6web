//! S93: Synthetic RDNA2 vertex-shader `SV_InstanceID` (`v3`) live-in detection tests.
//!
//! Verifies that `detect_vs_uses_instance_index` emits `@builtin(instance_index)` whenever a
//! vertex shader reads `v3` before overwriting it via SDWA, DPP16/DPP8, `MUBUF`/`MTBUF` stores
//! and atomics, `MIMG` stores/atomics/resinfo, `FLAT`/`GLOBAL` loads/stores, `DS` swizzle/
//! permute/write, `VOP3` `v_mad_u32_u16`, or `VOP3P` partial-write `v_fma_mixlo_f16`, and does
//! NOT emit `@builtin(instance_index)` when `v3` is overwritten first or when `SDWA` selects
//! scalar `s3` instead of vector `v3`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput, translate_rdna2_to_wgsl,
};

// ---------------------------------------------------------------------------
// Minimal RDNA2 instruction encoders (synthetic fixtures only, zero game code)
// ---------------------------------------------------------------------------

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

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_sdwa_w1(
    src0_raw: u8,
    dst_sel: u8,
    dst_unused: u8,
    src0_sel: u8,
    s0_is_scalar: bool,
    src1_sel: u8,
    s1_is_scalar: bool,
) -> u32 {
    u32::from(src0_raw)
        | (u32::from(dst_sel & 0x7) << 8)
        | (u32::from(dst_unused & 0x3) << 11)
        | (u32::from(src0_sel & 0x7) << 16)
        | (u32::from(s0_is_scalar) << 23)
        | (u32::from(src1_sel & 0x7) << 24)
        | (u32::from(s1_is_scalar) << 31)
}

fn enc_dpp16_w1(vsrc0: u8, dpp_ctrl: u16, bound_ctrl: bool, bank_mask: u8, row_mask: u8) -> u32 {
    u32::from(vsrc0)
        | (u32::from(dpp_ctrl & 0x1FF) << 8)
        | (u32::from(bound_ctrl) << 19)
        | (u32::from(bank_mask & 0xF) << 24)
        | (u32::from(row_mask & 0xF) << 28)
}

fn enc_dpp8_w1(vsrc0: u8, lanes: [u8; 8]) -> u32 {
    let mut w1 = u32::from(vsrc0);
    for (i, &lane) in lanes.iter().enumerate() {
        w1 |= u32::from(lane & 0x7) << (8 + i * 3);
    }
    w1
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b1101_01u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = u32::from(src0 & 0x1FF)
        | (u32::from(src1 & 0x1FF) << 9)
        | (u32::from(src2 & 0x1FF) << 18);
    [w0, w1]
}

fn enc_vop3p(op: u8, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b1100_11u32 << 26) | (u32::from(op & 0x7F) << 16) | u32::from(vdst);
    let w1 = u32::from(src0 & 0x1FF)
        | (u32::from(src1 & 0x1FF) << 9)
        | (u32::from(src2 & 0x1FF) << 18);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    glc: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(glc) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mtbuf(
    op: u8,
    format: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b1110_10u32 << 26)
        | (u32::from(format & 0x7F) << 19)
        | (u32::from(op & 0x7) << 16)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from((op >> 3) & 0x1) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_mimg(op: u8, dmask: u8, dim: u8, glc: bool, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b1111_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(glc) << 13)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_flat(
    seg: u8,
    op: u8,
    offset: i16,
    glc: bool,
    lds: bool,
    addr: u8,
    data: u8,
    saddr: u8,
    vdst: u8,
) -> [u32; 2] {
    let w0 = (0b1101_11u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(seg & 0x3) << 14)
        | (u32::from(lds) << 13)
        | (u32::from(offset as u16) & 0x0FFF);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(saddr & 0x7F) << 16)
        | (u32::from(data) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn enc_ds(op: u8, offset0: u8, offset1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0b1101_10u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(offset1) << 8)
        | u32::from(offset0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b1111_10u32 << 26)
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

/// Append a minimal valid `pos0` export + `s_endpgm` using `vx` for X and `1.0` for Y/Z/W.
fn append_vs_pos_epilogue(words: &mut Vec<u32>, vx: u8) {
    words.push(enc_vop1(0x01, 10, 242)); // v_mov_b32 v10, 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [vx, 10, 10, 10]));
    words.push(enc_sopp(0x01, 0));
}

/// Translate `words` as a Vertex shader, asserting `naga_validated == true` and full WGSL
/// round-trip parse + Naga validation under baseline WebGPU 1.0 capabilities.
fn translate_vs_and_validate(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Default::default()
        },
    )
    .expect("VS translation must succeed");
    assert!(out.naga_validated, "WGSL failed Naga validation:\n{}", out.wgsl);
    let parsed = naga::front::wgsl::parse_str(&out.wgsl).unwrap_or_else(|e| {
        panic!("WGSL round-trip parse failed:\n{}\nWGSL:\n{}", e.emit_to_string(&out.wgsl), out.wgsl)
    });
    let caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32
        .union(Capabilities::CUBE_ARRAY_TEXTURES)
        .union(Capabilities::MULTISAMPLED_SHADING);
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    validator.validate(&parsed).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip validation failed:\n{}\nWGSL:\n{}",
            e.emit_to_string(&out.wgsl),
            out.wgsl
        )
    });
    out
}

// ---------------------------------------------------------------------------
// 1. SDWA & DPP16 / DPP8 liveness tests
// ---------------------------------------------------------------------------

#[test]
fn vs_sdwa_and_dpp_reading_v3_emits_instance_index() {
    // 1a. `v_mov_b32_sdwa v4, v3 dst_sel:DWORD src0_sel:WORD_0` (s0 = 0 -> VGPR v3)
    let mut sdwa_read = vec![
        enc_vop1(0x01, 4, 0xF9),
        enc_sdwa_w1(3, 6, 0, 4, false, 6, false),
        enc_vop1(0x06, 5, 256 + 4),
    ];
    append_vs_pos_epilogue(&mut sdwa_read, 5);
    let out = translate_vs_and_validate(&sdwa_read);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "v_mov_b32_sdwa reading v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 1b. `v_mov_b32_sdwa v4, s3 dst_sel:DWORD src0_sel:DWORD` (s0 = 1 -> SGPR s3, NOT v3!)
    let mut sdwa_scalar = vec![
        enc_vop1(0x01, 4, 0xF9),
        enc_sdwa_w1(3, 6, 0, 6, true, 6, false),
        enc_vop1(0x06, 5, 256 + 4),
    ];
    append_vs_pos_epilogue(&mut sdwa_scalar, 5);
    let out = translate_vs_and_validate(&sdwa_scalar);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("@builtin(instance_index)"),
        "v_mov_b32_sdwa reading scalar s3 (s0=1) must NOT emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 1c. `v_mov_b32_sdwa v3, v0 dst_sel:BYTE_0 dst_unused:UNUSED_PRESERVE`:
    //     partial read-modify-write of v3 preserves upper 24 bits -> v3 is live-in!
    let mut sdwa_preserve = vec![
        enc_vop1(0x01, 3, 0xF9),
        enc_sdwa_w1(0, 0, 2, 6, false, 6, false),
        enc_vop1(0x06, 5, 256 + 3),
    ];
    append_vs_pos_epilogue(&mut sdwa_preserve, 5);
    let out = translate_vs_and_validate(&sdwa_preserve);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "SDWA dst_unused:PRESERVE on v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 1d. `v_mov_b32_sdwa v3, v0 dst_sel:BYTE_0 dst_unused:UNUSED_PAD`:
    //     zero-pads upper 24 bits -> full overwrite of v3 -> NOT live-in!
    let mut sdwa_pad = vec![
        enc_vop1(0x01, 3, 0xF9),
        enc_sdwa_w1(0, 0, 0, 6, false, 6, false),
        enc_vop1(0x06, 5, 256 + 3),
    ];
    append_vs_pos_epilogue(&mut sdwa_pad, 5);
    let out = translate_vs_and_validate(&sdwa_pad);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("@builtin(instance_index)"),
        "SDWA dst_unused:PAD overwriting v3 must NOT emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 1e. `v_add_nc_u32_dpp v4, v3, v0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf`
    let mut dpp16_add = vec![
        enc_vop2(0x25, 4, 0xFA, 0),
        enc_dpp16_w1(3, 0x0B1, true, 0xF, 0xF),
        enc_vop1(0x06, 5, 256 + 4),
    ];
    append_vs_pos_epilogue(&mut dpp16_add, 5);
    let out = translate_vs_and_validate(&dpp16_add);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "v_add_nc_u32_dpp reading v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 1f. `v_mov_b32_dpp8 v4, v3 dpp8:[0,1,2,3,4,5,6,7]` (src0 = 0xE9)
    let mut dpp8_mov = vec![
        enc_vop1(0x01, 4, 0xE9),
        enc_dpp8_w1(3, [0, 1, 2, 3, 4, 5, 6, 7]),
        enc_vop1(0x06, 5, 256 + 4),
    ];
    append_vs_pos_epilogue(&mut dpp8_mov, 5);
    let out = translate_vs_and_validate(&dpp8_mov);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "v_mov_b32_dpp8 reading v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 1g. `v_cmp_eq_u32_sdwa vcc, v3, v0` followed by `v_cndmask_b32 v4, 0, 1.0, vcc`
    let mut vopc_sdwa = vec![
        enc_vopc(0xC2, 0xF9, 0),
        enc_sdwa_w1(3, 0, 0, 6, false, 6, false),
        enc_vop2(0x01, 4, 128, 0),
    ];
    append_vs_pos_epilogue(&mut vopc_sdwa, 4);
    let out = translate_vs_and_validate(&vopc_sdwa);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "VOPC SDWA reading v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 1h. `v_cmp_eq_u32_sdwa vcc, v0, s3` (s1 = 1 -> vsrc1 is SGPR s3, NOT v3!)
    let mut vopc_sdwa_scalar1 = vec![
        enc_vopc(0xC2, 0xF9, 3),
        enc_sdwa_w1(0, 0, 0, 6, false, 6, true),
        enc_vop2(0x01, 4, 128, 0),
    ];
    append_vs_pos_epilogue(&mut vopc_sdwa_scalar1, 4);
    let out = translate_vs_and_validate(&vopc_sdwa_scalar1);
    assert!(
        !out.wgsl.contains("@builtin(instance_index)"),
        "VOPC SDWA with s1=1 (scalar s3) must NOT emit @builtin(instance_index):\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 2. MUBUF / MTBUF store & atomic vdata reads
// ---------------------------------------------------------------------------

#[test]
fn vs_mubuf_and_mtbuf_stores_and_atomics_reading_v3_emit_instance_index() {
    // 2a. `buffer_store_dword v3, v0, s[8:11], 0 offen` (v3 in vdata)
    let mut mubuf_store = Vec::new();
    mubuf_store.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 3, 2, 0x80));
    append_vs_pos_epilogue(&mut mubuf_store, 0);
    let out = translate_vs_and_validate(&mubuf_store);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "buffer_store_dword storing v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 2b. `buffer_store_dwordx4 v[0:3], v4, s[8:11], 0 offen` (v3 is 4th component of vdata)
    let mut mubuf_store_x4 = vec![enc_vop1(0x01, 4, 128)];
    mubuf_store_x4.extend_from_slice(&enc_mubuf(0x1E, 0, true, false, false, 4, 0, 2, 0x80));
    append_vs_pos_epilogue(&mut mubuf_store_x4, 4);
    let out = translate_vs_and_validate(&mubuf_store_x4);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "buffer_store_dwordx4 storing v[0:3] must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 2c. `tbuffer_store_format_x v3, v0, s[8:11], 0 offen format:20`
    let mut mtbuf_store = Vec::new();
    mtbuf_store.extend_from_slice(&enc_mtbuf(0x04, 20, 0, true, false, 0, 3, 2, 0x80));
    append_vs_pos_epilogue(&mut mtbuf_store, 0);
    let out = translate_vs_and_validate(&mtbuf_store);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "tbuffer_store_format_x storing v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 2d. `buffer_atomic_add v3, v0, s[8:11], 0 offen` (both glc=false and glc=true read v3)
    for glc in [false, true] {
        let mut atomic = Vec::new();
        atomic.extend_from_slice(&enc_mubuf(0x32, 0, true, false, glc, 0, 3, 2, 0x80));
        append_vs_pos_epilogue(&mut atomic, 0);
        let out = translate_vs_and_validate(&atomic);
        assert!(
            out.wgsl.contains("@builtin(instance_index)"),
            "buffer_atomic_add (glc={glc}) with vdata=v3 must emit @builtin(instance_index):\n{}",
            out.wgsl
        );
    }
}

// ---------------------------------------------------------------------------
// 3. MIMG image_store / image_atomic / image_get_resinfo reads
// ---------------------------------------------------------------------------

#[test]
fn vs_mimg_store_atomic_and_resinfo_reading_v3_emit_instance_index() {
    // 3a. `image_store v[4:7], v[2:3], s[8:15] dmask:0xf dim:1` (v3 as Y coordinate)
    let mut img_coord = vec![
        enc_vop1(0x01, 2, 128),
        enc_vop1(0x01, 4, 242),
        enc_vop1(0x01, 5, 242),
        enc_vop1(0x01, 6, 242),
        enc_vop1(0x01, 7, 242),
    ];
    img_coord.extend_from_slice(&enc_mimg(0x08, 0xF, 1, false, 2, 4, 2));
    append_vs_pos_epilogue(&mut img_coord, 4);
    let out = translate_vs_and_validate(&img_coord);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "image_store using v3 as coordinate must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 3b. `image_store v[3:6], v[0:1], s[8:15] dmask:0xf dim:1` (v3 as stored texel data)
    let mut img_data = vec![
        enc_vop1(0x01, 1, 128),
        enc_vop1(0x01, 4, 242),
        enc_vop1(0x01, 5, 242),
        enc_vop1(0x01, 6, 242),
    ];
    img_data.extend_from_slice(&enc_mimg(0x08, 0xF, 1, false, 0, 3, 2));
    append_vs_pos_epilogue(&mut img_data, 4);
    let out = translate_vs_and_validate(&img_data);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "image_store storing v3 in vdata must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 3c. `image_atomic_add v3, v[0:1], s[8:15] dmask:0x1 dim:1 glc`
    let mut img_atomic = vec![enc_vop1(0x01, 1, 128)];
    img_atomic.extend_from_slice(&enc_mimg(0x11, 0x1, 1, true, 0, 3, 2));
    append_vs_pos_epilogue(&mut img_atomic, 1);
    let out = translate_vs_and_validate(&img_atomic);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "image_atomic_add reading v3 in vdata must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 3d. `image_get_resinfo v4, v3, s[8:15] dmask:0x1 dim:1` (v3 as mip level)
    let mut img_resinfo = Vec::new();
    img_resinfo.extend_from_slice(&enc_mimg(0x0E, 0x1, 1, false, 3, 4, 2));
    append_vs_pos_epilogue(&mut img_resinfo, 4);
    let out = translate_vs_and_validate(&img_resinfo);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "image_get_resinfo reading v3 as mip level must emit @builtin(instance_index):\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 4. DS & FLAT/GLOBAL reads and writes
// ---------------------------------------------------------------------------

#[test]
fn vs_ds_and_flat_reading_v3_emit_instance_index() {
    // 4a. `ds_swizzle_b32 v4, v3 offset:0x801f` (op=0x35, addr=v3)
    let mut ds_swizzle = Vec::new();
    ds_swizzle.extend_from_slice(&enc_ds(0x35, 0x1F, 0x80, 3, 0, 0, 4));
    ds_swizzle.push(enc_vop1(0x06, 5, 256 + 4));
    append_vs_pos_epilogue(&mut ds_swizzle, 5);
    let out = translate_vs_and_validate(&ds_swizzle);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "ds_swizzle_b32 reading v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 4b. `ds_bpermute_b32 v4, v0, v3` (op=0xB3, data0=v3)
    let mut ds_bperm_data = Vec::new();
    ds_bperm_data.extend_from_slice(&enc_ds(0xB3, 0, 0, 0, 3, 0, 4));
    ds_bperm_data.push(enc_vop1(0x06, 5, 256 + 4));
    append_vs_pos_epilogue(&mut ds_bperm_data, 5);
    let out = translate_vs_and_validate(&ds_bperm_data);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "ds_bpermute_b32 reading v3 via data0 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 4c. `ds_bpermute_b32 v4, v3, v0` (op=0xB3, addr=v3)
    let mut ds_bperm_addr = Vec::new();
    ds_bperm_addr.extend_from_slice(&enc_ds(0xB3, 0, 0, 3, 0, 0, 4));
    ds_bperm_addr.push(enc_vop1(0x06, 5, 256 + 4));
    append_vs_pos_epilogue(&mut ds_bperm_addr, 5);
    let out = translate_vs_and_validate(&ds_bperm_addr);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "ds_bpermute_b32 reading v3 via addr must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 4d. `global_store_dword v[0:1], v3, off` (FLAT seg=2, op=0x1C, data=v3)
    let mut flat_store = vec![enc_vop1(0x01, 1, 128)];
    flat_store.extend_from_slice(&enc_flat(2, 0x1C, 0, false, false, 0, 3, 0x7F, 0));
    append_vs_pos_epilogue(&mut flat_store, 1);
    let out = translate_vs_and_validate(&flat_store);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "global_store_dword storing v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 4e. `global_load_dword v4, v3, s[8:9]` (FLAT seg=2, op=0x0C, addr=v3)
    let mut flat_load_addr = Vec::new();
    flat_load_addr.extend_from_slice(&enc_flat(2, 0x0C, 0, false, false, 3, 0, 8, 4));
    append_vs_pos_epilogue(&mut flat_load_addr, 4);
    let out = translate_vs_and_validate(&flat_load_addr);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "global_load_dword with addr=v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 4f. `global_load_dword v3, v[0:1], off` overwrites v3 before reading v3 -> NOT live-in!
    let mut flat_load_kills_v3 = vec![enc_vop1(0x01, 1, 128)];
    flat_load_kills_v3.extend_from_slice(&enc_flat(2, 0x0C, 0, false, false, 0, 0, 0x7F, 3));
    flat_load_kills_v3.push(enc_vop1(0x06, 4, 256 + 3));
    append_vs_pos_epilogue(&mut flat_load_kills_v3, 4);
    let out = translate_vs_and_validate(&flat_load_kills_v3);
    assert!(
        !out.wgsl.contains("@builtin(instance_index)"),
        "global_load_dword writing v3 before read must NOT emit @builtin(instance_index):\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 5. VOP3 (`v_mad_u32_u16` 0x373) & VOP3P (`v_fma_mixlo_f16` 0x21) reads
// ---------------------------------------------------------------------------

#[test]
fn vs_vop3_mad_u32_u16_and_vop3p_mixlo_reading_v3_emit_instance_index() {
    // 5a. `v_mad_u32_u16 v4, 1, 2, v3` (VOP3 0x373 src2 = v3)
    let mut mad_u32_u16 = Vec::new();
    mad_u32_u16.extend_from_slice(&enc_vop3(0x373, 4, 129, 130, 256 + 3));
    mad_u32_u16.push(enc_vop1(0x06, 5, 256 + 4));
    append_vs_pos_epilogue(&mut mad_u32_u16, 5);
    let out = translate_vs_and_validate(&mad_u32_u16);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "v_mad_u32_u16 reading v3 in src2 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );

    // 5b. `v_fma_mixlo_f16 v3, v0, 1.0, 0.0` (VOP3P 0x21 preserves high 16 bits of v3)
    let mut mixlo = Vec::new();
    mixlo.extend_from_slice(&enc_vop3p(0x21, 3, 256, 242, 128));
    append_vs_pos_epilogue(&mut mixlo, 3);
    let out = translate_vs_and_validate(&mixlo);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "v_fma_mixlo_f16 preserving upper half of v3 must emit @builtin(instance_index):\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 6. Non-regression: overwriting v3 first suppresses @builtin(instance_index)
// ---------------------------------------------------------------------------

#[test]
fn vs_overwriting_v3_before_any_hardened_read_does_not_emit_instance_index() {
    let cases: [(&str, Vec<u32>); 10] = [
        (
            "v_mov_b32_sdwa",
            vec![
                enc_vop1(0x01, 3, 128), // v_mov_b32 v3, 0
                enc_vop1(0x01, 4, 0xF9),
                enc_sdwa_w1(3, 6, 0, 4, false, 6, false),
                enc_vop1(0x06, 5, 256 + 4),
            ],
        ),
        (
            "v_add_nc_u32_dpp",
            vec![
                enc_vop1(0x01, 3, 128),
                enc_vop2(0x25, 4, 0xFA, 0),
                enc_dpp16_w1(3, 0x0B1, true, 0xF, 0xF),
                enc_vop1(0x06, 5, 256 + 4),
            ],
        ),
        (
            "buffer_store_dword",
            {
                let mut w = vec![enc_vop1(0x01, 3, 128)];
                w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 3, 2, 0x80));
                w
            },
        ),
        (
            "tbuffer_store_format_x",
            {
                let mut w = vec![enc_vop1(0x01, 3, 128)];
                w.extend_from_slice(&enc_mtbuf(0x04, 20, 0, true, false, 0, 3, 2, 0x80));
                w
            },
        ),
        (
            "buffer_atomic_add_glc",
            {
                let mut w = vec![enc_vop1(0x01, 3, 128)];
                w.extend_from_slice(&enc_mubuf(0x32, 0, true, false, true, 0, 3, 2, 0x80));
                w
            },
        ),
        (
            "image_store_coord",
            {
                let mut w = vec![
                    enc_vop1(0x01, 2, 128),
                    enc_vop1(0x01, 3, 128),
                    enc_vop1(0x01, 4, 242),
                    enc_vop1(0x01, 5, 242),
                    enc_vop1(0x01, 6, 242),
                    enc_vop1(0x01, 7, 242),
                ];
                w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, false, 2, 4, 2));
                w
            },
        ),
        (
            "image_store_data",
            {
                let mut w = vec![
                    enc_vop1(0x01, 1, 128),
                    enc_vop1(0x01, 3, 128),
                    enc_vop1(0x01, 4, 242),
                    enc_vop1(0x01, 5, 242),
                    enc_vop1(0x01, 6, 242),
                ];
                w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, false, 0, 3, 2));
                w
            },
        ),
        (
            "ds_swizzle_b32",
            {
                let mut w = vec![enc_vop1(0x01, 3, 128)];
                w.extend_from_slice(&enc_ds(0x35, 0x1F, 0x80, 3, 0, 0, 4));
                w.push(enc_vop1(0x06, 5, 256 + 4));
                w
            },
        ),
        (
            "ds_bpermute_b32",
            {
                let mut w = vec![enc_vop1(0x01, 3, 128)];
                w.extend_from_slice(&enc_ds(0xB3, 0, 0, 0, 3, 0, 4));
                w.push(enc_vop1(0x06, 5, 256 + 4));
                w
            },
        ),
        (
            "global_store_dword",
            {
                let mut w = vec![enc_vop1(0x01, 1, 128), enc_vop1(0x01, 3, 128)];
                w.extend_from_slice(&enc_flat(2, 0x1C, 0, false, false, 0, 3, 0x7F, 0));
                w
            },
        ),
    ];

    for (label, mut words) in cases {
        append_vs_pos_epilogue(&mut words, 0);
        let out = translate_vs_and_validate(&words);
        assert!(
            !out.wgsl.contains("@builtin(instance_index)"),
            "case `{label}` overwrote v3 before reading and must NOT emit @builtin(instance_index):\n{}",
            out.wgsl
        );
    }
}
