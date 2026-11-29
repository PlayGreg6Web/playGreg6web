//! S83 (#2350, Refs #663): Compute workgroup ID (`TGID.x/y/z`) auto-seeding after user-data
//! SGPRs, dynamic-offset `s_buffer_load*` routing through bounds-checked storage buffers, and
//! 32-bit `buffer_atomic_*` lowering on atomic and mixed atomic/non-atomic storage buffers.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource,
    translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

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

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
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

#[allow(clippy::too_many_arguments)]
fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    omod: u8,
    abs: u8,
    neg: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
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
    let w0 = (0b111000u32 << 26)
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

fn assert_wgsl_roundtrip_valid(out: &Rdna2WgslOutput) {
    assert!(out.naga_validated, "expected naga_validated:\n{}", out.wgsl);
    let module = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|err| panic!("naga WGSL parse failed:\n{err}\n\nWGSL:\n{}", out.wgsl));
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    let info = validator
        .validate(&module)
        .unwrap_or_else(|err| panic!("naga WGSL validate failed:\n{err}\n\nWGSL:\n{}", out.wgsl));
    let rewritten = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("naga WGSL write_string round-trip should succeed");
    let reparsed = naga::front::wgsl::parse_str(&rewritten)
        .unwrap_or_else(|err| panic!("round-trip WGSL re-parse failed:\n{err}\n\n{rewritten}"));
    let mut revalidator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    revalidator
        .validate(&reparsed)
        .unwrap_or_else(|err| panic!("round-trip WGSL re-validate failed:\n{err}\n\n{rewritten}"));
}

fn translate_compute(words: &[u32], wg_base: Option<u8>) -> Rdna2WgslOutput {
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        workgroup_id_sgpr_base: wg_base,
        ..Rdna2TranslateOptions::default()
    };
    translate_rdna2_to_wgsl(&words_to_bytes(words), &opts)
        .expect("compute shader should translate cleanly")
}

// ===========================================================================
// 1. Compute Workgroup ID (`TGID.x/y/z`) Auto-Seeding
// ===========================================================================

#[test]
fn s83_compute_tgid_auto_seeds_s9_after_root_table_and_root_constants() {
    // Compute shader with:
    //   - s[4:5]: 64-bit descriptor table pointer (`s_load_dwordx4 s[16:19], s[4:5], 0x20`)
    //   - s6..s8: 1-dword root constants read in ALU
    //   - s9:     TGID.x used in `(s9 << 6) + v0` (`v_lshl_add_u32 v3, s9, 6, v0`)
    let mut words = Vec::new();
    // s_load_dwordx4 s[16:19], s[4:5], 0x20  (sbase_pair = 2 -> s[4:5])
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x20, false, false));
    // Mix root constants s6, s7, s8 into v4
    words.push(enc_sop2(0x00, 12, 6, 7)); // s_add_u32 s12, s6, s7
    words.push(enc_sop2(0x00, 12, 12, 8)); // s_add_u32 s12, s12, s8
    words.push(enc_vop1(0x01, 4, 12)); // v_mov_b32 v4, s12
    // global_idx = (s9 << 6) + v0  -> byte offset = global_idx << 2
    words.extend_from_slice(&enc_vop3(0x346, 3, 9, 128 + 6, 256 + 0, false, 0, 0, 0));
    words.push(enc_vop2(0x1A, 3, 128 + 2, 3)); // v_lshlrev_b32 v3, 2, v3
    // buffer_store_dword v4, v3, s[16:19], 0 offen
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 4, 128));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words, None);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("wg_id.x"),
        "expected wg_id.x to be auto-seeded into s9:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("wg_id.x << 6u") || out.wgsl.contains("s_9 = wg_id.x;"),
        "expected (wg_id.x << 6u) + local_id.x from s9:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("local_id.x"),
        "expected local_id.x in global index:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("wg_id.y") && !out.wgsl.contains("wg_id.z"),
        "root constants s6..s8 must not be seeded with wg_id:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);

    // Also test 2-instruction SALU shift + VALU add variant:
    //   s_lshl_b32 s10, s9, 6 ; v_add_nc_u32 v3, s10, v0
    let mut words_two_op = Vec::new();
    words_two_op.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x20, false, false));
    words_two_op.push(enc_sop2(0x00, 12, 6, 7));
    words_two_op.push(enc_sop2(0x00, 12, 12, 8));
    words_two_op.push(enc_vop1(0x01, 4, 12));
    words_two_op.push(enc_sop2(0x1E, 10, 9, 128 + 6)); // s_lshl_b32 s10, s9, 6
    words_two_op.push(enc_vop2(0x25, 3, 10, 0)); // v_add_nc_u32 v3, s10, v0
    words_two_op.push(enc_vop2(0x1A, 3, 128 + 2, 3));
    words_two_op.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 4, 128));
    words_two_op.push(enc_sopp(0x01, 0));

    let out_two_op = translate_compute(&words_two_op, None);
    assert_eq!(out_two_op.unsupported_op_count, 0, "WGSL:\n{}", out_two_op.wgsl);
    assert!(
        out_two_op.wgsl.contains("wg_id.x"),
        "expected wg_id.x to be auto-seeded into s9 for 2-op s_lshl_b32 + v_add_nc_u32:\n{}",
        out_two_op.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_two_op);
}

#[test]
fn s83_compute_tgid_auto_seeds_s4_s5_s6_after_s0_to_s3_user_sgprs() {
    // Compute shader with inline 4-dword V# user SGPRs in s[0:3] (`s_buffer_load_dword s12, s[0:3], 0`)
    // and s4/s5/s6 read-before-written as TGID.x/y/z.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x08, 12, 0, 0x7D, 0, false, false)); // s[0:3] -> s12
    words.push(enc_sop2(0x00, 13, 4, 5)); // s13 = s4 + s5
    words.push(enc_sop2(0x00, 13, 13, 6)); // s13 = s4 + s5 + s6
    words.push(enc_sop2(0x00, 13, 13, 12)); // s13 += cb0[0]
    words.push(enc_vop1(0x01, 4, 13)); // v4 = s13
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 4, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words, None);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("wg_id.x")
            && out.wgsl.contains("wg_id.y")
            && out.wgsl.contains("wg_id.z"),
        "expected wg_id.x/y/z seeded into s4/s5/s6 after s0..s3:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);
}

#[test]
fn s83_compute_tgid_respects_explicit_override_and_no_user_sgpr_fallback() {
    // Case A: Explicit workgroup_id_sgpr_base = Some(12) overrides auto-seeding even when
    // s[4:5] is a descriptor table pointer and s9 is in (s9 << 6) + v0.
    let mut words_override = Vec::new();
    words_override.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x20, false, false));
    words_override.push(enc_vop2(0x25, 4, 12, 0)); // v4 = s12 + v0
    words_override.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 4, 128));
    words_override.push(enc_sopp(0x01, 0));

    let out_override = translate_compute(&words_override, Some(12));
    assert_eq!(out_override.unsupported_op_count, 0, "WGSL:\n{}", out_override.wgsl);
    assert!(
        out_override.wgsl.contains("wg_id.x"),
        "explicit workgroup_id_sgpr_base: Some(12) must seed s12 from wg_id.x:\n{}",
        out_override.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_override);

    // Case B: Compute shader with NO user SGPRs falls back cleanly to s0/s1/s2.
    let mut words_fallback = Vec::new();
    words_fallback.push(enc_sop2(0x00, 10, 0, 1)); // s10 = s0 + s1
    words_fallback.push(enc_sop2(0x00, 10, 10, 2)); // s10 = s0 + s1 + s2
    words_fallback.push(enc_vop1(0x01, 4, 10));
    words_fallback.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 4, 128));
    words_fallback.push(enc_sopp(0x01, 0));

    let out_fallback = translate_compute(&words_fallback, None);
    assert_eq!(out_fallback.unsupported_op_count, 0, "WGSL:\n{}", out_fallback.wgsl);
    assert!(
        out_fallback.wgsl.contains("wg_id.x")
            && out_fallback.wgsl.contains("wg_id.y")
            && out_fallback.wgsl.contains("wg_id.z"),
        "no-user-SGPR compute shader must preserve s0/s1/s2 fallback:\n{}",
        out_fallback.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_fallback);
}

// ===========================================================================
// 2. Dynamic-Offset `s_buffer_load*` Through Bounds-Checked Storage Buffer
// ===========================================================================

#[test]
fn s83_dynamic_s_buffer_load_on_shared_storage_descriptor_routes_through_sbuf_without_256b_wrap() {
    // Mirrors real game kernels 0x1d5ef96... / 0xc44a01...:
    //   - s[4:5] descriptor table @ +2752 loaded into V# s[16:19]
    //   - buffer_store_dword uses s[16:19] (binds descriptor as storage buffer `uav_buf0`)
    //   - ONLY dynamic-offset `s_buffer_load_dword` uses s[16:19] (soffset = s6 root/runtime offset,
    //     offset = +264): routes directly through `uav_buf0` with `arrayLength` + `select(0u, ...)`
    //     AND emits ZERO redundant `uniform` `cb0` binding!
    let mut words = Vec::new();
    // s_load_dwordx4 s[16:19], s[4:5], 2752 (sbase_pair = 2 -> s[4:5])
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 2752, false, false));
    // Dynamic-offset scalar load beyond 256 B: s_buffer_load_dword s12, s[16:19], s6 offset:264
    words.extend_from_slice(&enc_smem(0x08, 12, 8, 6, 264, false, false));
    // Store loaded dword back into the same storage buffer at v0 * 4
    words.push(enc_vop1(0x01, 4, 12)); // v4 = s12
    words.push(enc_vop2(0x1A, 3, 128 + 2, 0)); // v3 = v0 << 2
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 4, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words, None);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.bindings.iter().filter(|b| b.kind == "uniform").count(),
        0,
        "pure-dynamic s_buffer_load on shared storage descriptor must NOT emit a redundant uniform cbN:\n{:?}\nWGSL:\n{}",
        out.bindings,
        out.wgsl
    );
    assert_eq!(
        out.bindings.iter().filter(|b| b.kind == "storage").count(),
        1,
        "expected exactly 1 storage buffer binding:\n{:?}",
        out.bindings
    );
    assert_eq!(
        out.bindings[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 2752,
        })
    );
    assert!(
        out.wgsl.contains("arrayLength((&uav_buf0") || out.wgsl.contains("arrayLength(&uav_buf0"),
        "expected arrayLength bounds-check on shared storage buffer:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("wg_id.x"),
        "expected s6 after s[4:5] table pointer to be auto-seeded with wg_id.x:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select(0u,"),
        "expected exact RDNA2 OOB=0 select(0u, ...) on dynamic s_buffer_load:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "dynamic s_buffer_load on shared storage buffer must NOT wrap at 256 B (64 dwords):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("264u"),
        "expected +264 byte immediate offset preserved:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);

    // Mixed static + dynamic s_buffer_load on the same shared storage descriptor:
    //   - Static `s_buffer_load_dword s10, s[16:19], 0x7D offset:0` reads offset from cb0
    //   - Dynamic `s_buffer_load_dword s12, s[16:19], s10 offset:264` MUST still route through
    //     `uav_buf0` with `arrayLength` + `select(0u, ...)` and ZERO 256 B wrap!
    let mut words_mixed = Vec::new();
    words_mixed.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 2752, false, false));
    words_mixed.extend_from_slice(&enc_smem(0x08, 10, 8, 0x7D, 0, false, false));
    words_mixed.extend_from_slice(&enc_smem(0x08, 12, 8, 10, 264, false, false));
    words_mixed.push(enc_vop1(0x01, 4, 12));
    words_mixed.push(enc_vop2(0x1A, 3, 128 + 2, 0));
    words_mixed.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 4, 128));
    words_mixed.push(enc_sopp(0x01, 0));

    let out_mixed = translate_compute(&words_mixed, None);
    assert_eq!(out_mixed.unsupported_op_count, 0, "WGSL:\n{}", out_mixed.wgsl);
    assert!(
        (out_mixed.wgsl.contains("arrayLength((&uav_buf0")
            || out_mixed.wgsl.contains("arrayLength(&uav_buf0"))
            && out_mixed.wgsl.contains("select(0u,"),
        "dynamic s_buffer_load in mixed static+dynamic shader must route through uav_buf0:\n{}",
        out_mixed.wgsl
    );
    assert!(
        !out_mixed.wgsl.contains("% 64u") && !out_mixed.wgsl.contains("& 63u"),
        "dynamic s_buffer_load in mixed static+dynamic shader must NOT wrap at 256 B:\n{}",
        out_mixed.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_mixed);
}

#[test]
fn s83_dynamic_s_buffer_load_x2_and_x4_on_shared_readonly_storage() {
    // Shared read-only storage descriptor (`Table { user_sgpr: 4, table_byte_offset: 2752 }`):
    //   - buffer_load_dword uses s[16:19] (`sbuf0`)
    //   - s_buffer_load_dwordx2 (0x09) and s_buffer_load_dwordx4 (0x0A) with dynamic soffset s6
    //   - result stored into output UAV at table +2784 (`uav_buf0`)
    let mut words = Vec::new();
    // V# shared read buffer @ table +2752 -> s[16:19]
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 2752, false, false));
    // V# output UAV @ table +2784 -> s[20:23]
    words.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 2784, false, false));
    // Dynamic s_buffer_load_dwordx2 s[24:25], s[16:19], s6 offset:68
    words.extend_from_slice(&enc_smem(0x09, 24, 8, 6, 68, false, false));
    // Dynamic s_buffer_load_dwordx4 s[28:31], s[16:19], s6 offset:320
    words.extend_from_slice(&enc_smem(0x0A, 28, 8, 6, 320, false, false));
    // Vector load from the same shared descriptor s[16:19] (srsrc = 4) -> v2
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, false, 0, 2, 4, 128));
    // Combine x2 + x4 + vector load and store to output UAV s[20:23] (srsrc = 5)
    words.push(enc_sop2(0x00, 12, 24, 25));
    words.push(enc_sop2(0x00, 12, 12, 28));
    words.push(enc_sop2(0x00, 12, 12, 29));
    words.push(enc_sop2(0x00, 12, 12, 30));
    words.push(enc_sop2(0x00, 12, 12, 31));
    words.push(enc_vop2(0x25, 2, 12, 2)); // v2 += s12
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 2, 5, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words, None);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.bindings.iter().filter(|b| b.kind == "uniform").count(),
        0,
        "shared read-only storage + pure-dynamic x2/x4 s_buffer_load must NOT emit uniform cbN:\n{:?}",
        out.bindings
    );
    assert!(
        (out.wgsl.contains("arrayLength((&sbuf0") || out.wgsl.contains("arrayLength(&sbuf0"))
            && out.wgsl.contains("select(0u,"),
        "expected bounds-checked storage loads with select(0u, ...) on sbuf0:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "dynamic x2/x4 s_buffer_load must NOT wrap at 256 B:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);
}

// ===========================================================================
// 3. `buffer_atomic_add` & 32-bit MUBUF Atomics on Mixed Atomic + Non-Atomic Storage
// ===========================================================================

#[test]
fn s83_buffer_atomic_add_mixed_with_regular_load_store_and_dynamic_sload() {
    // Single storage buffer descriptor (`Table { user_sgpr: 4, table_byte_offset: 2752 }`)
    // performing ALL FOUR operations on the same buffer:
    //   1. `buffer_atomic_add` WITH `glc=true` (returns old counter in v4)
    //   2. `buffer_atomic_add` WITH `glc=false` (fire-and-forget increment)
    //   3. Regular `buffer_load_dword` and `buffer_store_dword`
    //   4. Dynamic-offset `s_buffer_load_dword` at offset +264 (using soffset = s6)
    let mut words = Vec::new();
    // V# @ table +2752 -> s[16:19] (srsrc = 4, sbase_pair = 8)
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 2752, false, false));
    // v4 = 1u (increment value), v3 = v0 << 2
    words.push(enc_vop1(0x01, 4, 128 + 1));
    words.push(enc_vop2(0x1A, 3, 128 + 2, 0));
    // 1. buffer_atomic_add v4, v3, s[16:19], 0 offen glc  (returns old counter in v4)
    words.extend_from_slice(&enc_mubuf(0x32, 0, true, false, true, 3, 4, 4, 128));
    // 2. buffer_atomic_add v5, v3, s[16:19], 0 offen offset:4  (glc=false)
    words.push(enc_vop1(0x01, 5, 128 + 2));
    words.extend_from_slice(&enc_mubuf(0x32, 4, true, false, false, 3, 5, 4, 128));
    // 3a. Regular buffer_load_dword v6, v3, s[16:19], 0 offen offset:8
    words.extend_from_slice(&enc_mubuf(0x0C, 8, true, false, false, 3, 6, 4, 128));
    // 4. Dynamic-offset s_buffer_load_dword s12, s[16:19], s6 offset:264
    words.extend_from_slice(&enc_smem(0x08, 12, 8, 6, 264, false, false));
    // 3b. Combine old atomic value + regular load + dynamic sload and buffer_store_dword
    words.push(enc_vop2(0x25, 4, 256 + 6, 4)); // v4 += v6
    words.push(enc_vop2(0x25, 4, 12, 4)); // v4 += s12
    words.extend_from_slice(&enc_mubuf(0x1C, 12, true, false, false, 3, 4, 4, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words, None);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.bindings.len(),
        1,
        "mixed atomic + load/store + dynamic s_buffer_load must share 1 storage binding: {:?}",
        out.bindings
    );
    assert_eq!(out.bindings[0].kind, "storage");
    assert!(
        out.wgsl.contains("array<atomic<u32>>"),
        "mixed atomic storage buffer must be declared as array<atomic<u32>>:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("atomicAdd("),
        "expected atomicAdd in emitted WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("atomicLoad("),
        "expected regular load & dynamic s_buffer_load lowered to atomicLoad:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("atomicStore("),
        "expected regular store lowered to atomicStore:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("arrayLength((&uav_buf0") || out.wgsl.contains("arrayLength(&uav_buf0"),
        "expected arrayLength bounds check on atomic buffer:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "must not wrap dynamic s_buffer_load at 256 B:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);
}

#[test]
fn s83_all_native_32bit_mubuf_atomics_lower_and_roundtrip_validate() {
    // Exercise all 9 native WebGPU 32-bit MUBUF atomic ops on one storage buffer:
    //   0x30 swap, 0x31 cmpswap, 0x32 add, 0x33 sub, 0x36 umin, 0x38 umax,
    //   0x39 and, 0x3A or, 0x3B xor.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0, false, false));
    words.push(enc_vop2(0x1A, 1, 128 + 2, 0)); // v1 = v0 << 2
    words.push(enc_vop1(0x01, 4, 128 + 7)); // v4 = 7 (data / new_val)
    words.push(enc_vop1(0x01, 5, 128 + 3)); // v5 = 3 (cmp_val for cmpswap)

    for (idx, op) in [0x30u8, 0x31, 0x32, 0x33, 0x36, 0x38, 0x39, 0x3A, 0x3B]
        .into_iter()
        .enumerate()
    {
        words.extend_from_slice(&enc_mubuf(
            op,
            (idx as u16) * 4,
            true,
            false,
            true,
            1,
            4,
            4,
            128,
        ));
    }
    // Store final v4 so none of the returning atomics are dead.
    words.extend_from_slice(&enc_mubuf(0x1C, 64, true, false, false, 1, 4, 4, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words, None);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    for expected in [
        "array<atomic<u32>>",
        "atomicExchange(",
        "atomicCompareExchangeWeak(",
        "atomicAdd(",
        "atomicSub(",
        "atomicMin(",
        "atomicMax(",
        "atomicAnd(",
        "atomicOr(",
        "atomicXor(",
        "atomicStore(",
    ] {
        assert!(
            out.wgsl.contains(expected),
            "expected `{expected}` in emitted WGSL:\n{}",
            out.wgsl
        );
    }
    assert_wgsl_roundtrip_valid(&out);
}
