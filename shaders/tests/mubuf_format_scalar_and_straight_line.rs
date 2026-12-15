//! Regression tests for:
//! 1. Typed 32-bit MUBUF `buffer_load_format_xyzw` / `buffer_store_format_xyzw` (`idxen=1, offen=0`)
//!    narrowing to 1-dword (`stride = 4`) when the shader proves the target `RWBuffer<T>` is a
//!    1-component buffer via 4-way scalar splat (`v[d] == v[d+1] == v[d+2] == v[d+3]`),
//!    64-bit `-1`/`0` splat (`v_lshrrev_b64 ..., 0, 0/-1`), or `.x`-only RMW on a buffer also
//!    accessed by `buffer_load_format_x` / `buffer_store_format_x` (fixing volumetric cloud
//!    radix-sort sky blocks and deferred-lighting tile list scattering).
//! 2. Negative safety guards: genuine distinct 4-component `buffer_store_format_xyzw`, `.y`-channel
//!    RMW, raw untyped `buffer_store_dwordx4`, and `d16` (`bit25 = 1`) ops must NOT be narrowed.
//! 3. Straight-line branchless compute fast path (`lower_straight_line`) running `transfer_exec_inst`
//!    so constant-mask SGPRs (`s_bfm_b64`, `s_brev_b32`, etc.) slice per lane instead of collapsing.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn validate_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "Naga validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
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

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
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
    (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_mubuf(
    op8: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op8) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_smem_load_dwordx4(sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase_pair >> 1) & 0x3F);
    let w1 = (0x7Fu32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn translate_compute(words: &[u32], wg_x: u32) -> String {
    let bytes = words_to_bytes(words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        workgroup_size: [wg_x, 1, 1],
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts)
        .expect("compute shader must translate cleanly");
    validate_wgsl_roundtrip(&out.wgsl);
    out.wgsl
}

#[test]
fn splat4_vgpr_buffer_store_format_xyzw_narrows_to_single_dword_stride4() {
    // Mirrors Wave32/64 radix-sort scatter:
    //   buffer_load_format_x     v4, v0, s[8:11],  0 idxen
    //   v_mov_b32                v5, v4
    //   v_mov_b32                v6, v4
    //   v_mov_b32                v7, v4
    //   buffer_store_format_xyzw v4, v0, s[12:15], 0 idxen
    let mut w = Vec::new();
    w.extend_from_slice(&enc_mubuf(0x00, 0, false, true, 0, 4, 2, 0x80));
    w.push(enc_vop1(0x01, 5, 256 + 4));
    w.push(enc_vop1(0x01, 6, 256 + 4));
    w.push(enc_vop1(0x01, 7, 256 + 4));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 4, 3, 0x80));
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        !wgsl.contains("<< 4u"),
        "splat4 buffer_store_format_xyzw must use 4-byte stride (not 16-byte << 4u):\n{wgsl}"
    );
    let store_count = wgsl.matches("uav_buf0_[").count();
    assert_eq!(
        store_count, 1,
        "splat4 buffer_store_format_xyzw must emit exactly 1 dword write (got {store_count}):\n{wgsl}"
    );
}

#[test]
fn splat4_sgpr_and_b64_neg1_const_store_format_xyzw_narrow_to_single_dword() {
    // Mirrors deferred tile sentinel / scalar-value stores:
    //   v_mov_b32 v4, s4; v5=s4; v6=s4; v7=s4
    //   buffer_store_format_xyzw v4, v0, s[8:11], 0 idxen
    //   v_lshrrev_b64 v8, 0, -1
    //   v_lshrrev_b64 v10, 0, -1
    //   buffer_store_format_xyzw v8, v0, s[12:15], 0 idxen
    let mut w = Vec::new();
    w.push(enc_vop1(0x01, 4, 4));
    w.push(enc_vop1(0x01, 5, 4));
    w.push(enc_vop1(0x01, 6, 4));
    w.push(enc_vop1(0x01, 7, 4));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 4, 2, 0x80));
    w.extend_from_slice(&enc_vop3(0x300, 8, 128, 193, 0)); // v_lshrrev_b64 v[8:9], 0, -1
    w.extend_from_slice(&enc_vop3(0x300, 10, 128, 193, 0)); // v_lshrrev_b64 v[10:11], 0, -1
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 8, 3, 0x80));
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        !wgsl.contains("<< 4u"),
        "SGPR splat4 and b64 -1 splat4 must use 4-byte stride:\n{wgsl}"
    );
    assert_eq!(wgsl.matches("uav_buf0_[").count(), 1, "WGSL:\n{wgsl}");
    assert_eq!(wgsl.matches("uav_buf1_[").count(), 1, "WGSL:\n{wgsl}");
}

#[test]
fn rmw_x_only_pair_with_format_x_load_narrows_both_load_and_store_to_stride4() {
    // Mirrors volumetric cloud radix sort:
    //   s_load_dwordx4 s[16:19], s[4:5], 0x20
    //   buffer_load_format_x    v8,  v0, s[16:19], 0 idxen
    //   v_add_nc_u32            v8,  1,  v8
    //   buffer_load_format_xyzw v12, v0, s[16:19], 0 idxen
    //   v_mov_b32               v12, v8
    //   buffer_store_format_xyzw v12, v0, s[16:19], 0 idxen
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem_load_dwordx4(16, 4, 0x20));
    w.extend_from_slice(&enc_mubuf(0x00, 0, false, true, 0, 8, 4, 0x80));
    w.push(enc_vop2(0x25, 8, 129, 8)); // v_add_nc_u32 v8, 1, v8
    w.extend_from_slice(&enc_mubuf(0x03, 0, false, true, 0, 12, 4, 0x80));
    w.push(enc_vop1(0x01, 12, 256 + 8));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 12, 4, 0x80));
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        !wgsl.contains("<< 4u"),
        "RMW .x-only on a buffer with buffer_load_format_x must narrow to 4-byte stride:\n{wgsl}"
    );
    let writes = wgsl
        .lines()
        .filter(|l| l.trim_start().starts_with("uav_buf0_[") && l.contains(" = "))
        .count();
    assert_eq!(
        writes, 1,
        "RMW .x-only must emit exactly 1 dword store (got {writes}):\n{wgsl}"
    );
}

#[test]
fn splat4_persists_across_waterfall_self_loop_header() {
    // Splat v12..v15 before a self-looping branch (mirrors waterfall descriptor loop):
    //   v_add_nc_u32 v12, 1, v0
    //   v_mov_b32 v13, v12; v14=v12; v15=v12
    // loop:
    //   buffer_store_format_xyzw v12, v0, s[8:11], 0 idxen
    //   s_sub_u32 s4, s4, 1
    //   s_cbranch_scc1 loop
    let mut w = Vec::new();
    w.push(enc_vop2(0x25, 12, 129, 0));
    w.push(enc_vop1(0x01, 13, 256 + 12));
    w.push(enc_vop1(0x01, 14, 256 + 12));
    w.push(enc_vop1(0x01, 15, 256 + 12));
    let loop_start = w.len();
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 12, 2, 0x80));
    w.push(enc_sop2(0x01, 4, 4, 129)); // s_sub_u32 s4, s4, 1
    let br_idx = w.len();
    let delta = ((loop_start as isize) - (br_idx as isize) - 1) as i16 as u16;
    w.push(enc_sopp(0x05, delta)); // s_cbranch_scc1 loop
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        !wgsl.contains("<< 4u"),
        "CFG fixpoint must preserve splat4 across loop header:\n{wgsl}"
    );
    assert_eq!(wgsl.matches("uav_buf0_[").count(), 1, "WGSL:\n{wgsl}");
}

#[test]
fn distinct_four_channel_buffer_store_format_xyzw_preserves_stride16() {
    // Negative test: 4 distinct values in v4..v7 must remain a 4-dword (16-byte stride) store.
    let mut w = Vec::new();
    w.push(enc_vop2(0x25, 4, 129, 0)); // v4 = v0 + 1
    w.push(enc_vop2(0x25, 5, 130, 0)); // v5 = v0 + 2
    w.push(enc_vop2(0x25, 6, 131, 0)); // v6 = v0 + 3
    w.push(enc_vop2(0x25, 7, 132, 0)); // v7 = v0 + 4
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 4, 2, 0x80));
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        wgsl.contains("<< 4u"),
        "distinct 4-channel store must preserve 16-byte element stride:\n{wgsl}"
    );
    let writes = wgsl
        .lines()
        .filter(|l| l.trim_start().starts_with("uav_buf0_[") && l.contains(" = "))
        .count();
    assert_eq!(
        writes, 4,
        "distinct 4-channel store must write all 4 dwords (got {writes}):\n{wgsl}"
    );
}

#[test]
fn rmw_y_channel_overwrite_does_not_narrow_to_single_dword() {
    // Negative test: RMW overwriting `.y` (v9) proves the buffer has >= 2 components.
    let mut w = Vec::new();
    w.extend_from_slice(&enc_mubuf(0x03, 0, false, true, 0, 8, 2, 0x80));
    w.push(enc_vop2(0x25, 9, 129, 0)); // overwrite v9 (.y), keep v8 (.x), v10 (.z), v11 (.w)
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 8, 2, 0x80));
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        wgsl.contains("<< 4u"),
        ".y-channel RMW must preserve multi-component 16-byte stride:\n{wgsl}"
    );
}

#[test]
fn raw_store_dwordx4_and_d16_format_store_are_not_narrowed() {
    // Negative test 1: raw `buffer_store_dwordx4` (op = 0x1E) with splatted v4..v7 must stay 4 dwords.
    // Negative test 2: `buffer_store_format_d16_xyzw` (op8 = 0x87, bit25 = 1) must not be treated
    // as a 32-bit scalar splat.
    let mut w = Vec::new();
    w.push(enc_vop1(0x01, 4, 129));
    w.push(enc_vop1(0x01, 5, 129));
    w.push(enc_vop1(0x01, 6, 129));
    w.push(enc_vop1(0x01, 7, 129));
    w.extend_from_slice(&enc_mubuf(0x1E, 0, false, true, 0, 4, 2, 0x80)); // raw dwordx4
    w.extend_from_slice(&enc_mubuf(0x87, 0, false, true, 0, 4, 3, 0x80)); // d16_xyzw (bit25=1)
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    let uav0_writes = wgsl
        .lines()
        .filter(|l| l.contains("uav_buf0_[") && l.contains(" = "))
        .count();
    let uav1_writes = wgsl
        .lines()
        .filter(|l| l.contains("uav_buf1_[") && l.contains(" = "))
        .count();
    assert_eq!(uav0_writes, 4, "raw buffer_store_dwordx4 must stay 4 dwords:\n{wgsl}");
    assert_eq!(uav1_writes, 4, "d16 bit25=1 op must not be narrowed by 32-bit format rule:\n{wgsl}");
}

#[test]
fn straight_line_branchless_shader_tracks_const_mask_sgpr_into_exec() {
    // Branchless compute shader (hits `lower_straight_line` in `wgsl_emit.rs`):
    //   s_bfm_b64 s[10:11], 1, 63   (bit 63 = lane 63 mask)
    //   s_mov_b64 exec, s[10:11]
    //   buffer_store_dword v0, v0, s[4:7], 0 offen
    //   s_endpgm
    // Without `transfer_exec_inst` in `lower_straight_line`, `s10` is not flagged in
    // `sgpr_const_mask` and `s_mov_b64 exec, s10` treats `s10 = 0u` as a per-lane bool (`false`)
    // instead of slicing `(0x80000000u >> (lane & 31u))` for lane 63!
    let mut w = Vec::new();
    w.push(enc_sop2(0x25, 10, 129, 128 + 63)); // s_bfm_b64 s[10:11], 1, 63
    w.push(enc_sop1(0x04, 126, 10)); // s_mov_b64 exec, s[10:11]
    w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 0, 1, 0x80)); // buffer_store_dword
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        wgsl.contains("2147483648u"),
        "branchless s_bfm_b64(1, 63) -> exec must preserve lane-63 constant bitmask (0x80000000u):\n{wgsl}"
    );
    assert!(
        wgsl.contains("uav_buf0_["),
        "branchless lane-63 guarded store must stay live (not dead-coded as if (false)):\n{wgsl}"
    );
}

#[test]
fn splat2_xyxx_nonconst_buffer_store_format_xyzw_narrows_to_two_dwords_stride8() {
    // Mirrors deferred lighting tile-list RWBuffer<uint2> builder (`(x, y, x, x)`):
    //   v_add_nc_u32 v4, 1, v0
    //   v_add_nc_u32 v5, 2, v0
    //   v_mov_b32    v6, v4
    //   v_mov_b32    v7, v4
    //   buffer_store_format_xyzw v4, v0, s[8:11], 0 idxen
    let mut w = Vec::new();
    w.push(enc_vop2(0x25, 4, 129, 0));
    w.push(enc_vop2(0x25, 5, 130, 0));
    w.push(enc_vop1(0x01, 6, 256 + 4));
    w.push(enc_vop1(0x01, 7, 256 + 4));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 4, 2, 0x80));
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    assert!(
        !wgsl.contains("<< 4u"),
        "non-constant (x, y, x, x) RWBuffer<uint2> store must not use 16-byte stride:\n{wgsl}"
    );
    assert!(
        wgsl.contains("<< 3u"),
        "non-constant (x, y, x, x) RWBuffer<uint2> store must use 8-byte stride (<< 3u):\n{wgsl}"
    );
    let writes = wgsl
        .lines()
        .filter(|l| l.trim_start().starts_with("uav_buf0_[") && l.contains(" = "))
        .count();
    assert_eq!(
        writes, 2,
        "(x, y, x, x) store must emit exactly 2 dword writes (got {writes}):\n{wgsl}"
    );
}

#[test]
fn const_zero_padded_0y00_and_mixed_distinct_plus_zero_clear_preserve_stride16() {
    // Negative test 1: `(0, y, 0, 0)` on uav_buf0_ has a constant `.x` replicated into `.zw` and
    // must NOT be narrowed to 2 dwords (could be a genuine `vec4(0, y, 0, 0)`).
    // Negative test 2: uav_buf1_ receives both a genuine 4-component `(a, b, c, d)` store AND a
    // `(0, 0, 0, 0)` zero-clear store; the distinct store must veto narrowing for the whole buffer.
    let mut w = Vec::new();
    // uav_buf0_: (0, v0+1, 0, 0)
    w.push(enc_vop1(0x01, 4, 128));
    w.push(enc_vop2(0x25, 5, 129, 0));
    w.push(enc_vop1(0x01, 6, 128));
    w.push(enc_vop1(0x01, 7, 128));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 4, 2, 0x80));
    // uav_buf1_: distinct (a, b, c, d) + zero clear (0, 0, 0, 0)
    w.push(enc_vop2(0x25, 8, 129, 0));
    w.push(enc_vop2(0x25, 9, 130, 0));
    w.push(enc_vop2(0x25, 10, 131, 0));
    w.push(enc_vop2(0x25, 11, 132, 0));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 8, 3, 0x80));
    w.extend_from_slice(&enc_vop3(0x300, 12, 128, 128, 0));
    w.extend_from_slice(&enc_vop3(0x300, 14, 128, 128, 0));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 12, 3, 0x80));
    w.push(enc_sopp(0x01, 0));

    let wgsl = translate_compute(&w, 64);
    let uav0_writes = wgsl
        .lines()
        .filter(|l| l.trim_start().starts_with("uav_buf0_[") && l.contains(" = "))
        .count();
    let uav1_writes = wgsl
        .lines()
        .filter(|l| l.trim_start().starts_with("uav_buf1_[") && l.contains(" = "))
        .count();
    assert_eq!(
        uav0_writes, 4,
        "(0, y, 0, 0) constant-padded store must stay 4 dwords (got {uav0_writes}):\n{wgsl}"
    );
    assert_eq!(
        uav1_writes, 8,
        "4-channel buffer with both distinct store and zero clear must keep 4+4=8 dword writes (got {uav1_writes}):\n{wgsl}"
    );
}
