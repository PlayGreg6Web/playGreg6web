//! Wave 16 shader translator regression tests:
//! 1. `WaveActiveAnyTrue` in Compute `WorkgroupLds` mode via both `s_cmp_{eq,lg}_{u64,u32,i32}`
//!    against `0` (`128`, symmetric operands) and `s_and_b64 s[dst], mask, exec` -> `src_scc`
//!    before `if _lane0` LDS reductions (plus Wave 15e save/restore exec preservation).
//! 2. Wave32/Wave64 stream compaction (`v_cmp -> s_bcnt1 + s_ff1 + s_lshl + s_and exec + v_mbcnt`)
//!    without `mbcnt_sgprs` suppression and with per-lane bit slicing on `s_and_b64 exec, mask, exec`.
//! 3. `pg6_wave_lds` workgroup thread cap raised from `256` to `1024` (`512` / `1024` dwords).
//! 4. `VOP1 0x42` / `VOP3 0x1C2` (`v_movreld_b32`) relative VGPR writes (dynamic M0 loop,
//!    M0=0 fast-path, and exec-predicated lane preservation).
//! 5. `MIMG 0x0E` (`image_get_resinfo`) descriptor origin resolution in multi-texture shaders
//!    (table + CBV-indexed + storage textures, exact `dmask`, zero bogus samplers, float sample type).
//!
//! Pure synthetic RDNA2 instruction sequences only (zero game data or binaries).

use naga::front::wgsl as wgsl_in;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
use playgta6_shaders::wave_emul::WaveEmulMode;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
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

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (0x7Fu32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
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

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_ds(op: u8, offset0: u8, offset1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0b110110u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(offset1) << 8)
        | u32::from(offset0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b1111_00u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, v0: u8, v1: u8, v2: u8, v3: u8, done: bool) -> [u32; 2] {
    let w0 = (0b1111_10u32 << 26)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = (u32::from(v3) << 24)
        | (u32::from(v2) << 16)
        | (u32::from(v1) << 8)
        | u32::from(v0);
    [w0, w1]
}

fn assert_wgsl_roundtrip(wgsl: &str) {
    let module = wgsl_in::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL re-parse failed: {}\n{}", e.emit_to_string(wgsl), wgsl));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed: {e:?}\n{wgsl}"));
}

fn compute_lds_opts(wg_x: u32) -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size: [wg_x, 1, 1],
        ..Rdna2TranslateOptions::default()
    }
}

// =========================================================================
// 1. WaveActiveAnyTrue (`s_cmp_{eq,lg}_{u64,u32}` vs 0 AND `s_and_b64 ..., exec` -> `src_scc`)
// =========================================================================

#[test]
fn wave_active_any_true_scmp_against_zero_both_operand_orders_promotes_lds_ballot() {
    // Wave64 compute shader:
    //   v_cmp_lt_u32 s[12:13], 5, v0
    //   s_cmp_lg_u64 s[12:13], 0       (operand order: reg, 0)
    //   s_mov_b64 exec, 1              (lane 0 only!)
    //   v_mov_b32 v1, src_scc
    //   v_mov_b32 v2, 0
    //   ds_or_b32 v2, v1
    //   s_mov_b64 exec, -1
    //   v_cmp_gt_u32 s[14:15], v0, 10
    //   s_cmp_eq_u64 0, s[14:15]       (symmetric operand order: 0, reg)
    //   s_mov_b64 exec, 1
    //   v_mov_b32 v3, src_scc
    //   ds_max_u32 v2, v3
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0xC9, 12, 128 + 5, 256, 0)); // v_cmp_lt_u32 s[12:13], 5, v0
    words.push(enc_sopc(0x13, 12, 128)); // s_cmp_lg_u64 s[12:13], 0
    words.push(enc_sop1(0x04, 126, 129)); // s_mov_b64 exec, 1
    words.push(enc_vop1(0x01, 1, 253)); // v_mov_b32 v1, src_scc
    words.push(enc_vop1(0x01, 2, 128)); // v_mov_b32 v2, 0
    words.extend_from_slice(&enc_ds(0x0A, 0, 0, 2, 1, 0, 0)); // ds_or_b32
    words.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    words.extend_from_slice(&enc_vop3(0xCC, 14, 256, 128 + 10, 0)); // v_cmp_gt_u32 s[14:15], v0, 10
    words.push(enc_sopc(0x12, 128, 14)); // s_cmp_eq_u64 0, s[14:15]
    words.push(enc_sop1(0x04, 126, 129)); // s_mov_b64 exec, 1
    words.push(enc_vop1(0x01, 3, 253)); // v_mov_b32 v3, src_scc
    words.extend_from_slice(&enc_ds(0x07, 4, 0, 2, 3, 0, 0)); // ds_max_u32
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &compute_lds_opts(64))
        .expect("Wave64 s_cmp vs 0 shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("var<workgroup> pg6_wave_lds: array<u32, 256>;"),
        "expected pg6_wave_lds ballot reduction for both s_cmp vs 0 sites:\n{}",
        out.wgsl
    );
    // Both s_cmp sites must emit pg6_wave_lds butterfly reductions (>= 12 workgroupBarriers).
    let barrier_count = out.wgsl.matches("workgroupBarrier()").count();
    assert!(
        barrier_count >= 12,
        "expected full 64-lane butterfly ballot reductions for both symmetric s_cmp vs 0 sites (got {barrier_count} barriers):\n{}",
        out.wgsl
    );
}

#[test]
fn wave_active_any_true_wave32_scmp_u32_against_zero_promotes_lds_ballot() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0xC9, 12, 128 + 3, 256, 0)); // v_cmp_lt_u32 s12, 3, v0
    words.push(enc_sopc(0x07, 12, 128)); // s_cmp_lg_u32 s12, 0
    words.push(enc_sop1(0x03, 126, 129)); // s_mov_b32 exec_lo, 1
    words.push(enc_vop1(0x01, 1, 253)); // v_mov_b32 v1, src_scc
    words.push(enc_vop1(0x01, 2, 128));
    words.extend_from_slice(&enc_ds(0x0A, 0, 0, 2, 1, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &compute_lds_opts(64))
        .expect("Wave32 s_cmp_lg_u32 vs 0 must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("pg6_wave_lds"),
        "expected Wave32 pg6_wave_lds ballot for s_cmp_lg_u32 s12, 0:\n{}",
        out.wgsl
    );
}

#[test]
fn wave_active_any_true_s_and_b64_exec_src_scc_preserves_all_64_lanes_and_save_restore() {
    // Exact deferred-lighting tile-mask / Hi-Z culling pattern:
    //   s_mov_b64 s[8:9], exec_lo           (save full exec — must NOT be tagged wave_ballot!)
    //   v_cmp_lt_u32 s[16:17], 0, v0
    //   v_cmp_gt_u32 vcc, v0, 7
    //   s_or_b64 s[16:17], s[16:17], vcc
    //   s_cmp_lg_i32 s4, 0
    //   s_cselect_b64 s[12:13], -1, 0
    //   s_and_b64 vcc, s[12:13], s[16:17]   (sdst == 106 must NOT mask to & 1u!)
    //   s_and_b64 s[12:13], vcc, exec       (ssrc1 == 126 sets full 64-bit scc!)
    //   s_mov_b64 exec, 1                   (lane 0 only)
    //   v_mov_b32 v1, src_scc
    //   v_mov_b32 v2, 0
    //   ds_max_u32 v2, v1
    //   s_mov_b64 exec, s[8:9]              (restore saved exec — must keep all 64 lanes!)
    //   ds_write_b32 v0, v1
    let mut words = Vec::new();
    words.push(enc_sop1(0x04, 8, 126)); // s_mov_b64 s[8:9], exec
    words.extend_from_slice(&enc_vop3(0xC9, 16, 128, 256, 0)); // v_cmp_lt_u32 s[16:17], 0, v0
    words.push(enc_vopc(0xCC, 128 + 7, 0)); // v_cmp_gt_u32 vcc, 7, v0
    words.push(enc_sop2(0x11, 16, 16, 106)); // s_or_b64 s[16:17], s[16:17], vcc
    words.push(enc_sopc(0x01, 4, 128)); // s_cmp_lg_i32 s4, 0
    words.push(enc_sop2(0x0B, 12, 193, 128)); // s_cselect_b64 s[12:13], -1, 0
    words.push(enc_sop2(0x0F, 106, 12, 16)); // s_and_b64 vcc, s[12:13], s[16:17]
    words.push(enc_sop2(0x0F, 12, 106, 126)); // s_and_b64 s[12:13], vcc, exec
    words.push(enc_sop1(0x04, 126, 129)); // s_mov_b64 exec, 1
    words.push(enc_vop1(0x01, 1, 253)); // v_mov_b32 v1, src_scc
    words.push(enc_vop1(0x01, 2, 128)); // v_mov_b32 v2, 0
    words.extend_from_slice(&enc_ds(0x08, 0, 0, 2, 1, 0, 0)); // ds_max_u32
    words.push(enc_sop1(0x04, 126, 8)); // s_mov_b64 exec, s[8:9]
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 1, 0, 0)); // ds_write_b32
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &compute_lds_opts(64))
        .expect("s_and_b64 ..., exec -> src_scc shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("pg6_wave_lds"),
        "expected full 64-lane pg6_wave_lds ballot reduction before atomicMax:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("atomicMax("),
        "expected atomicMax in lane-0 reduction:\n{}",
        out.wgsl
    );
    // Must combine BOTH lo (lanes 0..31) AND hi (lanes 32..63) halves of vcc before `!= 0u`!
    assert!(
        out.wgsl.matches("select(0u, (select(").count() >= 2,
        "expected BOTH lo (0..31) and hi (32..63) 64-bit ballot halves preserved through vcc:\n{}",
        out.wgsl
    );
}

// =========================================================================
// 2. Wave64 stream compaction (`v_cmp -> s_bcnt1 + s_ff1 + s_and exec + v_mbcnt`)
// =========================================================================

#[test]
fn wave64_stream_compaction_promotes_mbcnt_mask_and_slices_leader_exec() {
    // Wave64 stream compaction:
    //   v_cmp_lt_u32 s[14:15], 4, v0
    //   s_and_b64 s[14:15], s[14:15], exec
    //   v_mbcnt_lo_u32_b32 v1, s14, 0
    //   s_bcnt1_i32_b64 s16, s[14:15]
    //   v_mbcnt_hi_u32_b32 v1, s15, v1
    //   s_ff1_i32_b64 s17, s[14:15]
    //   s_lshl_b64 s[18:19], 1, s17
    //   s_and_b64 exec, s[18:19], exec      (must slice 64-bit mask per lane!)
    //   v_mov_b32 v2, s16
    //   ds_add_rtn_u32 v3, v2, v2
    //   s_mov_b64 exec, -1
    //   v_readfirstlane_b32 s20, v3
    //   v_add_nc_u32 v1, s20, v1
    //   ds_write_b32 v1, v0
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0xC9, 14, 128 + 4, 256, 0)); // v_cmp_lt_u32 s[14:15], 4, v0
    words.push(enc_sop2(0x0F, 14, 14, 126)); // s_and_b64 s[14:15], s[14:15], exec
    words.extend_from_slice(&enc_vop3(0x365, 1, 14, 128, 0)); // v_mbcnt_lo_u32_b32 v1, s14, 0
    words.push(enc_sop1(0x10, 16, 14)); // s_bcnt1_i32_b64 s16, s[14:15]
    words.extend_from_slice(&enc_vop3(0x366, 1, 15, 256 + 1, 0)); // v_mbcnt_hi_u32_b32 v1, s15, v1
    words.push(enc_sop1(0x14, 17, 14)); // s_ff1_i32_b64 s17, s[14:15]
    words.push(enc_sop2(0x1F, 18, 129, 17)); // s_lshl_b64 s[18:19], 1, s17
    words.push(enc_sop2(0x0F, 126, 18, 126)); // s_and_b64 exec, s[18:19], exec
    words.push(enc_vop1(0x01, 2, 16)); // v_mov_b32 v2, s16
    words.extend_from_slice(&enc_ds(0x20, 0, 0, 2, 2, 0, 3)); // ds_add_rtn_u32 v3, v2, v2
    words.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    words.push(enc_vop1(0x02, 20, 256 + 3)); // v_readfirstlane_b32 s20, v3
    words.push(enc_vop2(0x25, 1, 20, 1)); // v_add_nc_u32 v1, s20, v1
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 1, 0, 0, 0)); // ds_write_b32
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &compute_lds_opts(64))
        .expect("Wave64 stream compaction shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("pg6_wave_lds"),
        "expected full pg6_wave_lds ballot for stream compaction:\n{}",
        out.wgsl
    );
    // v_mbcnt MUST NOT fall back to `select(lane, 0u, mask < 2u)`!
    assert!(
        !out.wgsl.contains("< 2u"),
        "stream-compaction v_mbcnt must use full lane index, not `< 2u` collapse:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("countOneBits("),
        "expected countOneBits prefix sum:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("countTrailingZeros("),
        "expected countTrailingZeros leader election:\n{}",
        out.wgsl
    );
}

// =========================================================================
// 3. `pg6_wave_lds` supports up to 1024-thread workgroups
// =========================================================================

#[test]
fn pg6_wave_lds_supports_512_and_1024_thread_compute_workgroups() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0xC9, 12, 128 + 3, 256, 0)); // v_cmp_lt_u32 s[12:13], 3, v0
    words.push(enc_sopc(0x13, 12, 128)); // s_cmp_lg_u64 s[12:13], 0
    words.push(enc_vop1(0x01, 1, 253)); // v_mov_b32 v1, src_scc
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0)); // ds_write_b32
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    for wg_x in [512u32, 1024u32] {
        let out = translate_rdna2_to_wgsl(&bytes, &compute_lds_opts(wg_x))
            .unwrap_or_else(|e| panic!("wg_x={wg_x} translation failed: {e}"));
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert_wgsl_roundtrip(&out.wgsl);
        let expected_decl = format!("var<workgroup> pg6_wave_lds: array<u32, {wg_x}>;");
        assert!(
            out.wgsl.contains(&expected_decl),
            "expected `{expected_decl}` for wg_x={wg_x}:\n{}",
            out.wgsl
        );
    }
}

// =========================================================================
// 4. `VOP1 0x42` / `VOP3 0x1C2` (`v_movreld_b32`) — Karis bloom downsample
// =========================================================================

#[test]
fn v_movreld_b32_lowers_dynamic_m0_loop_and_vop3_1c2_cleanly() {
    // Synthetic loop matching Karis bloom 13-tap downsample:
    //   s_mov_b32 s6, 0
    // loop:
    //   s_mov_b32 m0, s6
    //   v_cvt_f32_u32 v20, s6
    //   v_movreld_b32 v0, v20         (VOP1 0x42: writes v[0 + M0])
    //   v_movreld_b32_e64 v8, v20     (VOP3 0x1C2: writes v[8 + M0])
    //   s_add_i32 s6, s6, 1
    //   s_cmp_eq_u32 s6, 4
    //   s_cbranch_scc0 loop
    //   v_add_f32 v0, v0, v1
    //   v_add_f32 v0, v0, v2
    //   v_add_f32 v0, v0, v3
    //   v_add_f32 v8, v8, v9
    //   v_add_f32 v8, v8, v10
    //   v_add_f32 v8, v8, v11
    //   exp mrt0 v0, v8, v0, v8 done
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 6, 128)); // s6 = 0
    let loop_idx = words.len();
    words.push(enc_sop1(0x03, 124, 6)); // s_mov_b32 m0, s6
    words.push(enc_vop1(0x06, 20, 6)); // v_cvt_f32_u32 v20, s6
    words.push(enc_vop1(0x42, 0, 256 + 20)); // v_movreld_b32 v0, v20
    words.extend_from_slice(&enc_vop3(0x1C2, 8, 256 + 20, 0, 0)); // v_movreld_b32_e64 v8, v20
    words.push(enc_sop2(0x02, 6, 6, 129)); // s_add_i32 s6, s6, 1
    words.push(enc_sopc(0x06, 6, 128 + 4)); // s_cmp_eq_u32 s6, 4
    let rel = (loop_idx as i32 - (words.len() as i32 + 1)) as i16 as u16;
    words.push(enc_sopp(0x04, rel)); // s_cbranch_scc0 loop
    words.push(enc_vop2(0x03, 0, 256, 1));
    words.push(enc_vop2(0x03, 0, 256, 2));
    words.push(enc_vop2(0x03, 0, 256, 3));
    words.push(enc_vop2(0x03, 8, 256 + 8, 9));
    words.push(enc_vop2(0x03, 8, 256 + 8, 10));
    words.push(enc_vop2(0x03, 8, 256 + 8, 11));
    words.extend_from_slice(&enc_exp(0, 0xF, 0, 8, 0, 8, true));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("v_movreld_b32 loop fragment shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("switch "),
        "expected M0-indexed switch for dynamic v_movreld_b32:\n{}",
        out.wgsl
    );
}

#[test]
fn v_movreld_b32_fast_path_without_m0_and_exec_predication() {
    // 1. Fast path when M0 is never written -> direct write to vdst (no switch).
    let mut fast_words = Vec::new();
    fast_words.push(enc_vop1(0x01, 4, 242)); // v4 = 1.0
    fast_words.push(enc_vop1(0x42, 2, 256 + 4)); // v_movreld_b32 v2, v4 (m0 == 0)
    fast_words.extend_from_slice(&enc_exp(0, 0xF, 2, 2, 2, 2, true));
    fast_words.push(enc_sopp(0x01, 0));

    let frag_opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let fast = translate_rdna2_to_wgsl(&words_to_bytes(&fast_words), &frag_opts)
        .expect("v_movreld_b32 m0=0 fast path must translate");
    assert!(fast.naga_validated);
    assert_eq!(fast.unsupported_op_count, 0, "WGSL:\n{}", fast.wgsl);
    assert_wgsl_roundtrip(&fast.wgsl);
    assert!(
        !fast.wgsl.contains("switch "),
        "m0=0 fast path must not emit a switch:\n{}",
        fast.wgsl
    );

    // 2. Exec-predicated v_movreld_b32 preserves inactive lanes via select.
    let mut pred_words = Vec::new();
    pred_words.push(enc_sopk(0x00, 124, 1)); // s_movk_i32 m0, 1
    pred_words.push(enc_vop1(0x01, 2, 242)); // v2 = 1.0
    pred_words.push(enc_vop1(0x01, 3, 240)); // v3 = 0.5
    pred_words.push(enc_vop1(0x01, 5, 244)); // v5 = 2.0
    pred_words.push(enc_vopc(0x54, 256, 1)); // v_cmpx_gt_f32 exec, v0, v1 (divergent exec!)
    pred_words.push(enc_vop1(0x42, 2, 256 + 5)); // v_movreld_b32 v2, v5 (writes v3 on active lanes)
    pred_words.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    pred_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 3, 0, 0)); // ds_write_b32 v0, v3
    pred_words.push(enc_sopp(0x01, 0));

    let pred = translate_rdna2_to_wgsl(&words_to_bytes(&pred_words), &compute_lds_opts(64))
        .expect("exec-predicated v_movreld_b32 must translate");
    assert!(pred.naga_validated);
    assert_eq!(pred.unsupported_op_count, 0, "WGSL:\n{}", pred.wgsl);
    assert_wgsl_roundtrip(&pred.wgsl);
    assert!(
        pred.wgsl.contains("select("),
        "exec-predicated v_movreld_b32 must guard inactive lanes with select():\n{}",
        pred.wgsl
    );
}

// =========================================================================
// 5. `MIMG 0x0E` (`image_get_resinfo`) multi-texture origin resolution
// =========================================================================

#[test]
fn image_get_resinfo_resolves_exact_textures_in_multi_texture_shader_without_corrupting_sample_type() {
    // Fragment shader with 3 distinct 2D float textures loaded from a descriptor table at s[8:9]
    // (offsets 0x40, 0x60, 0x80) plus sampler at s[12:13] offset 0x00, calling `image_get_resinfo`
    // (0x0E) with dmask=0x3 (width, height) and dmask=0xF (width, height, depth, mip_count) on
    // specific textures and converting returned integer dimensions via `v_cvt_f32_i32` (must NOT
    // mis-infer `sint` sample_type or add bogus samplers!).
    let mut words = Vec::new();
    // s[16:23] = tex0 (table s8 + 0x40)
    words.extend_from_slice(&enc_smem(0x02, 16, 4, 0x40));
    // s[24:31] = tex1 (table s8 + 0x60)
    words.extend_from_slice(&enc_smem(0x02, 24, 4, 0x60));
    // s[32:39] = tex2 (table s8 + 0x80)
    words.extend_from_slice(&enc_smem(0x02, 32, 4, 0x80));
    // s[40:43] = samp0 (table s12 + 0x00)
    words.extend_from_slice(&enc_smem(0x01, 40, 6, 0x00));
    words.push(enc_sopp(0x0C, 0)); // s_waitcnt
    // Sample all 3 textures so all 3 exist in tex_globals (unique-match fallback cannot guess!).
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 4, 10)); // sample_lz tex0 (srsrc=16/4=4, ssamp=40/4=10)
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 6, 10)); // sample_lz tex1 (srsrc=24/4=6)
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 12, 8, 10)); // sample_lz tex2 (srsrc=32/4=8)
    // v20 = mip level 0
    words.push(enc_vop1(0x01, 20, 128));
    // image_get_resinfo on tex1 (dmask=0x3 -> width, height) and tex2 (dmask=0xF -> w, h, d, mips)
    words.extend_from_slice(&enc_mimg(0x0E, 0x3, 1, 20, 22, 6, 0)); // tex1, ssamp=0 (unused!)
    words.extend_from_slice(&enc_mimg(0x0E, 0xF, 1, 20, 24, 8, 0)); // tex2, ssamp=0 (unused!)
    // Convert returned integer width/height/mip_count to f32 (must NOT corrupt tex1/tex2 to sint!)
    words.push(enc_vop1(0x05, 22, 256 + 22)); // v_cvt_f32_i32 v22, v22
    words.push(enc_vop1(0x05, 23, 256 + 23)); // v_cvt_f32_i32 v23, v23
    words.push(enc_vop1(0x05, 27, 256 + 27)); // v_cvt_f32_i32 v27, v27 (mip_count)
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 4, 256 + 4, 12));
    words.push(enc_vop2(0x03, 4, 256 + 4, 22));
    words.push(enc_vop2(0x03, 5, 256 + 5, 23));
    words.push(enc_vop2(0x03, 6, 256 + 6, 27));
    words.extend_from_slice(&enc_exp(0, 0xF, 4, 5, 6, 7, true));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("multi-texture image_get_resinfo fragment shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("textureDimensions(tex1_,") && out.wgsl.contains("textureDimensions(tex2_,"),
        "expected exact textureDimensions on BOTH tex1_ and tex2_:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureNumLevels(tex2_)"),
        "expected textureNumLevels on tex2_ for dmask=0xF:\n{}",
        out.wgsl
    );
    // All 3 textures must remain float `texture_2d<f32>` (not corrupted to i32/u32), and only 1 sampler!
    assert_eq!(
        out.wgsl.matches("texture_2d<f32>").count(),
        3,
        "all 3 sampled textures must stay texture_2d<f32>:\n{}",
        out.wgsl
    );
    assert_eq!(
        out.wgsl.matches(": sampler;").count(),
        1,
        "image_get_resinfo must not invent a bogus sampler for ssamp=0:\n{}",
        out.wgsl
    );
}
