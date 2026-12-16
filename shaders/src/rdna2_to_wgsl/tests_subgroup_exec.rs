use naga::StorageFormat;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::binding_pack::naga_storage_format_to_wgpu_code;

use super::tests::{
    enc_ds, enc_smem, enc_sop1, enc_sop2, enc_sopp, enc_vop1, enc_vop2, enc_vop3, enc_vopc,
    words_to_bytes,
};
use super::{Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl};

fn assert_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
    Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg_d16(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, d16: bool) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(d16) << 31)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_vop3_cmp_eq_u32(sdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (0x0C2u32 << 16) | u32::from(sdst);
    let w1 = u32::from(src0 & 0x1FF) | (u32::from(src1 & 0x1FF) << 9);
    [w0, w1]
}

fn subgroups_compute_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::Subgroups,
        workgroup_size: [64, 1, 1],
        ..Rdna2TranslateOptions::default()
    }
}

/// Encode a 64-bit VOP3A `v_cmp_lt_u32 sdst, src0, src1` (VOP3 opcode `0x0C1`, `sdst` in bits [7:0]).
fn enc_vop3_cmp_lt_u32(sdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    let w0 = (0x35u32 << 26) | (0x0C1u32 << 16) | u32::from(sdst);
    let w1 = u32::from(src0 & 0x1FF) | (u32::from(src1 & 0x1FF) << 9);
    [w0, w1]
}

#[test]
fn subgroups_exec_mask_uses_sg_lane_and_ballot_not_bit0() {
    // Models the exact GPU culling compaction sequence:
    //   v_cmp_lt_u32 s[14:15], v0, 10        -> subgroupBallot(v0 < 10)
    //   s_and_saveexec_b64 s[20:21], s[14:15] -> saves subgroupBallot(exec != 0), sets exec_mask from sg_lane bit
    //   s_bcnt1_i32_b64 s21, exec             -> countOneBits(subgroupBallot(exec != 0))
    //   s_ff1_i32_b64 s22, exec               -> countTrailingZeros(subgroupBallot(exec != 0))
    //   s_and_b64 exec, s[14:15], s[20:21]    -> extracts sg_lane bit (NOT `& 1u`)
    //   v_mbcnt_lo_u32_b32 v1, exec_lo, 0     -> uses sg_lane against subgroupBallot(exec != 0).x
    //   ds_write_b32 (keeps all outputs live)
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(14, 256, 128 + 10));
    words.push(enc_sop1(0x24, 20, 14)); // s_and_saveexec_b64 s[20:21], s[14:15]
    words.push(enc_sop1(0x10, 22, 126)); // s_bcnt1_i32_b64 s22, exec
    words.push(enc_sop1(0x12, 23, 126)); // s_ff1_i32_b64 s23, exec
    words.push(enc_sop2(0x0F, 126, 14, 20)); // s_and_b64 exec, s[14:15], s[20:21]
    words.extend_from_slice(&enc_vop3(0x365, 1, 126, 128, 0, false, 0, 0, 0)); // v_mbcnt_lo_u32_b32 v1, exec_lo, 0
    words.push(enc_vop1(0x01, 2, 22)); // v2 = s22
    words.push(enc_vop1(0x01, 3, 23)); // v3 = s23
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0)); // ds_write_b32 lds[v0], v1
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0)); // ds_write_b32 lds[v0+4], v2
    words.extend_from_slice(&enc_ds(0x0D, 8, 0, 0, 3, 0, 0)); // ds_write_b32 lds[v0+8], v3
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("subgroups exec compaction sequence must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("enable subgroups;"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("subgroupBallot"),
        "expected subgroupBallot for v_cmp / exec read:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("sg_lane"),
        "expected sg_lane bit extraction when updating exec_mask:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("countOneBits(") && out.wgsl.contains("countTrailingZeros("),
        "expected s_bcnt1 / s_ff1 on subgroupBallot(exec):\n{}",
        out.wgsl
    );
    // Must never collapse subgroup ballot exec updates down to lane 0 (`& 1u` without `>>`).
    assert!(
        !out.wgsl.contains("exec_mask = (_"),
        "exec_mask should be extracted via sg_lane shift/select, not raw bit 0:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_wave64_mbcnt_all_ones_uses_local_idx_while_ballot_uses_sg_lane() {
    // Wave64 thread-ID idiom (`v_mbcnt_lo/hi v, -1, ...`, src0 = 193) must use `local_idx & 63u`
    // so threads 32..63 get 32..63 even on Wave32 GPUs (NVIDIA / Apple Silicon).
    // Meanwhile `v_mbcnt_lo v, s[14], 0` on a subgroupBallot mask must keep using `sg_lane`.
    let mut words = Vec::new();
    // v1 = v_mbcnt_lo(-1, 0); v1 = v_mbcnt_hi(-1, v1)
    words.extend_from_slice(&enc_vop3(0x365, 1, 193, 128, 0, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x366, 1, 193, 257, 0, false, 0, 0, 0));
    // s[14:15] = v_cmp_lt_u32(v0, 10)
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(14, 256, 128 + 10));
    // v2 = v_mbcnt_lo(s14, 0) (ballot prefix sum -> must use sg_lane)
    words.extend_from_slice(&enc_vop3(0x365, 2, 14, 128, 0, false, 0, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("mbcnt shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("(local_id.x & 63u)") || out.wgsl.contains("(local_idx & 63u)"),
        "Wave64 v_mbcnt(-1) must use workgroup local index (0..63), not sg_lane:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("sg_lane"),
        "ballot v_mbcnt(s14) must still use subgroup_invocation_id:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_s_cselect_vcc_extracts_sg_lane_bit() {
    // `v_cmp_lt_u32 s[14:15], v0, 10` then `s_cselect_b64 vcc, -1, s[14:15]`
    // must extract bit `sg_lane` into `vcc`, never hardcoding lane 0 (`& 1u`).
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(14, 256, 128 + 10));
    words.push(enc_sop2(0x0B, 106, 193, 14)); // s_cselect_b64 vcc, -1, s[14:15]
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("s_cselect_b64 vcc must translate");
    assert!(out.naga_validated);
    assert!(
        out.wgsl.contains("sg_lane"),
        "vcc store from subgroup mask must index by sg_lane:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_switch_dispatch_loop_emits_subgroup_min_lockstep() {
    // True 2-entry irreducible cycle (entry -> A or B, A -> B, B -> A) containing a subgroup
    // op forces `_pg6_pc` switch dispatch; under `WaveEmulMode::Subgroups` it must schedule
    // active PCs via `subgroupMin` so divergent lanes reconverge before `subgroupBroadcastFirst`.
    // Layout (dwords):
    //   0: v_cmp_lt_u32 s[14:15], v0, 10 (2 dwords -> 0..1)
    //   2: s_and_saveexec_b64 s[20:21], s[14:15] (1 dword)
    //   3: s_cbranch_execz +4 -> dword 8 (B) (1 dword)
    //   4 (A): v_readfirstlane_b32 s10, v0 (1 dword)
    //   5: v_mov_b32 v1, s10 (1 dword)
    //   6: ds_write_b32 lds[v0], v1 (2 dwords -> 6..7)
    //   8 (B): s_mov_b64 exec, s[20:21] (1 dword)
    //   9: s_cbranch_scc1 -6 -> dword 4 (A) (1 dword)
    //  10: s_cbranch_execnz -3 -> dword 8 (B) (1 dword — second entry to cycle via B)
    //  11: s_endpgm (1 dword)
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(14, 256, 128 + 10));
    words.push(enc_sop1(0x24, 20, 14)); // s_and_saveexec_b64 s[20:21], s[14:15]
    words.push(enc_sopp(0x08, 4)); // s_cbranch_execz +4 -> dword 8 (B)
    words.push(enc_vop1(0x02, 10, 256)); // dword 4 (A): v_readfirstlane_b32 s10, v0
    words.push(enc_vop1(0x01, 1, 10)); // dword 5: v1 = s10
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0)); // dword 6..7: ds_write_b32
    words.push(enc_sop1(0x04, 126, 20)); // dword 8 (B): s_mov_b64 exec, s[20:21]
    words.push(enc_sopp(0x05, (-6i16) as u16)); // dword 9: s_cbranch_scc1 -6 -> dword 4 (A)
    words.push(enc_sopp(0x09, (-3i16) as u16)); // dword 10: s_cbranch_execnz -3 -> dword 8 (B)
    words.push(enc_sopp(0x01, 0)); // dword 11: s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("irreducible subgroup dispatch loop must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("_pg6_pc"),
        "expected irreducible CFG to lower via _pg6_pc dispatch:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("subgroupMin("),
        "subgroup _pg6_pc dispatch must lockstep-schedule via subgroupMin:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_readfirstlane_honors_exec_mask() {
    // When exec_mask is active, v_readfirstlane_b32 must shuffle from the lowest active lane
    // (countTrailingZeros of subgroupBallot(exec_mask != 0u)), not lane 0 via subgroupBroadcastFirst.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(14, 256, 128 + 10));
    words.push(enc_sop1(0x24, 20, 14)); // s_and_saveexec_b64 s[20:21], s[14:15]
    words.push(enc_vop1(0x02, 10, 256)); // v_readfirstlane_b32 s10, v0
    words.push(enc_vop1(0x01, 1, 10)); // v1 = s10
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("v_readfirstlane with exec_mask must translate");
    assert!(out.naga_validated);
    assert!(
        out.wgsl.contains("subgroupShuffle(") && out.wgsl.contains("countTrailingZeros("),
        "v_readfirstlane_b32 with active exec_mask must use subgroupShuffle + ctz(exec ballot):\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("subgroupBroadcastFirst("),
        "v_readfirstlane_b32 with active exec_mask must not ignore exec_mask via subgroupBroadcastFirst:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_32bit_exec_lo_and_vccz_use_ballot() {
    // 32-bit s_mov_b32 exec_lo + s_cbranch_vccnz + v_cmp_lt_u32 vcc under Subgroups:
    // - 32-bit exec_lo read/write uses read_exec_pair / sg_lane bit extraction (not & 1u)
    // - v_cmp masks with exec_mask != 0u
    // - s_cbranch_vccnz tests wave-uniform subgroupBallot(vcc) != 0u
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 126, 128 + 5)); // s_mov_b32 exec_lo, 5
    words.push(enc_sop1(0x03, 10, 126)); // s_mov_b32 s10, exec_lo
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(106, 256, 128 + 4)); // v_cmp_lt_u32 vcc, v0, 4
    words.push(enc_sopp(0x07, 1)); // s_cbranch_vccnz +1
    words.push(enc_vop1(0x01, 1, 10));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("32-bit exec_lo and vccnz must translate");
    assert!(out.naga_validated);
    assert!(
        out.wgsl.contains("subgroupBallot(") && out.wgsl.contains("sg_lane"),
        "expected subgroupBallot + sg_lane for 32-bit exec_lo and vccnz:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_vcc_u32_and_readlane_and_bpermute_mask_lane() {
    // v_readlane_b32 vcc_lo, v0, 35 (const lane >= 32) + v_cmp_lt_u32 vcc + ds_bpermute_b32:
    // - v_readlane_b32 -> vcc_lo sets vcc_is_u32=true, stores full 32-bit value, masks lane by sg_size-1
    // - v_cmp -> vcc_is_u32 stores subgroupBallot(cond).x (and .y on wave64)
    // - ds_bpermute_b32 masks src_lane by sg_size-1 so Wave32 GPUs never hit UB
    let mut words = Vec::new();
    // v_readlane_b32 vcc_lo (106), v0 (256), 35 (inline const 128+35)
    words.extend_from_slice(&enc_vop3(0x360, 106, 256, 128 + 35, 0, false, 0, 0, 0));
    // s_cbranch_vccz +1 (tests u32 vcc)
    words.push(enc_sopp(0x06, 1));
    // v_cmp_lt_u32 vcc, v0, 8
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(106, 256, 128 + 8));
    // ds_bpermute_b32 v2, v0, v0 (GFX10.3 op 0xB3)
    words.extend_from_slice(&enc_ds(0xB3, 0, 0, 0, 0, 0, 2));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("vcc_is_u32 + readlane + bpermute must translate");
    assert!(out.naga_validated);
    assert!(
        out.wgsl.contains("@builtin(subgroup_size)"),
        "shuffle lane masking must use @builtin(subgroup_size) for Wave32 safety:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("subgroupBallot("),
        "v_cmp into u32-backed vcc under Subgroups must store subgroupBallot:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_inverting_salu_masks_wave32_upper_bits_for_vcc_and_exec_src() {
    // s_not_b64 vcc, s[14:15] and s_andn2_b64 s[16:17], exec, s[14:15] must mask to
    // active subgroup lanes under Subgroups so Wave32 upper bits never falsely set scc=true.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(14, 256, 128 + 10));
    words.push(enc_sop1(0x08, 106, 14)); // s_not_b64 vcc, s[14:15]
    words.push(enc_sop2(0x15, 16, 126, 14)); // s_andn2_b64 s[16:17], exec, s[14:15]
    words.push(enc_vop1(0x01, 1, 16));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("inverting SALU ops must translate");
    assert!(out.naga_validated);
    assert!(
        out.wgsl.contains("subgroupBallot(true)"),
        "inverting 64-bit SALU ops touching vcc/exec must mask with subgroupBallot(true):\n{}",
        out.wgsl
    );
}

#[test]
fn mesh_workgroup_size_expands_for_static_counts_above_64() {
    // A mesh shader with GS_ALLOC_REQ (64 verts, 84 prims) must expand @workgroup_size beyond 64
    // so lanes 64..83 are reachable and primitives 64..83 are not dropped.
    // s_mov_b32 m0, (84 << 12) | 64; s_sendmsg sendmsg(GS_ALLOC_REQ); s_endpgm
    let alloc_word = (84u32 << 12) | 64u32;
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 255)); // s_mov_b32 m0, literal
    words.push(alloc_word);
    words.push(enc_sopp(0x10, u16::from(crate::rdna2::SENDMSG_ID_GS_ALLOC_REQ))); // s_sendmsg GS_ALLOC_REQ
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Mesh,
        wave_emul_mode: WaveEmulMode::Subgroups,
        workgroup_size: [64, 1, 1],
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("mesh shader with 84 prims must translate");
    assert!(out.naga_validated);
    assert!(
        out.wgsl.contains("@workgroup_size(128, 1, 1)")
            || out.wgsl.contains("@workgroup_size(96, 1, 1)"),
        "mesh workgroup_size must expand to cover max_primitives=84:\n{}",
        out.wgsl
    );
}

#[test]
fn lds_mode_mbcnt_of_a_lane_mask_counts_no_lower_lanes() {
    // Without subgroups `v_cmp` stores this lane's own bit at bit 0, so `v_mbcnt` of that mask is
    // the accumulator alone (each lane is lane 0 of a one-lane wave); with the real lane index the
    // GPU-cull compaction wrote lanes 1..63 one slot past the slot their atomic claimed.
    // The thread-ID idiom (`v_mbcnt_lo v, -1, 0`) keeps the workgroup lane.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3_cmp_lt_u32(14, 256, 128 + 10)); // s[14:15] = v0 < 10
    words.extend_from_slice(&enc_vop3(0x365, 1, 14, 128, 0, false, 0, 0, 0)); // v1 = v_mbcnt_lo(s14, 0)
    words.extend_from_slice(&enc_vop3(0x365, 2, 193, 128, 0, false, 0, 0, 0)); // v2 = v_mbcnt_lo(-1, 0)
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        ..subgroups_compute_opts()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts).expect("mbcnt shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("sg_lane"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("lds[((local_id.x >> 2u) & 4095u)] = 0u;"), "lane-mask v_mbcnt is 0:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("countOneBits(select(((1u << (local_id.x & 31u)) - 1u)"),
        "the thread-ID idiom keeps the lane:\n{}",
        out.wgsl
    );
}

#[test]
fn lds_mode_wave64_const_vcc_and_exec_bitmasks_slice_per_lane() {
    // Wave64 compute shader in WorkgroupLds mode writing constant alternating lane bitmasks
    // (`0x55555555`, `0xaaaaaaaa`) to `vcc_lo`/`vcc_hi` (used by `v_cndmask_b32 ..., vcc`) and
    // `exec_lo`/`exec_hi` must slice by `(local_idx & 63u)` rather than testing bit 0 (`& 1u`).
    let mut words = Vec::new();
    // vcc = 0x55555555_55555555 -> v2 = select(v0, v1, vcc)
    words.push(enc_sop1(0x03, 106, 255));
    words.push(0x5555_5555);
    words.push(enc_sop1(0x03, 107, 255));
    words.push(0x5555_5555);
    words.push(enc_vop2(0x01, 2, 256, 1)); // v_cndmask_b32 v2, v0, v1, vcc
    // vcc = 0xaaaaaaaa_aaaaaaaa -> v3 = select(v0, v1, vcc)
    words.push(enc_sop1(0x03, 106, 255));
    words.push(0xAAAA_AAAA);
    words.push(enc_sop1(0x03, 107, 255));
    words.push(0xAAAA_AAAA);
    words.push(enc_vop2(0x01, 3, 256, 1)); // v_cndmask_b32 v3, v0, v1, vcc
    // exec = 0x55555555_55555555 -> ds_write_b32
    words.push(enc_sop1(0x03, 126, 255));
    words.push(0x5555_5555);
    words.push(enc_sop1(0x03, 127, 255));
    words.push(0x5555_5555);
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 3, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size: [64, 1, 1],
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("wave64 const vcc/exec bitmask shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        !out.wgsl.contains("(1431655765u & 1u)") && !out.wgsl.contains("(2863311530u & 1u)"),
        "constant wave bitmasks must never collapse to bit-0 test:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains(">>"),
        "expected per-lane right-shift slicing for constant vcc/exec bitmasks:\n{}",
        out.wgsl
    );
}

#[test]
fn lds_mode_wave32_ballot_and_exec_popcount_use_workgroup_lds_and_full_mask() {
    // Wave32 compute shader (`[4, 8, 1]`, WorkgroupLds):
    // 1. Uniform-CF `v_cmp_eq_u32 s4, s2, v0` -> `s_xor_b32 s5, s4, exec_lo` -> `s_bcnt1_i32_b32`
    //    must reduce across all 32 lanes via `pg6_wave_lds` + `workgroupBarrier()` and XOR with
    //    `0xFFFF_FFFFu` (not 1-bit `^ 1u`).
    // 2. Uniform-CF `s_mov_b32 s7, exec_lo` -> `s_bcnt1_i32_b32` must see all 32 active lanes
    //    (`0xFFFF_FFFFu`), not `countOneBits(1u)`.
    // 3. Inside a non-uniform branch, `v_cmp` -> `s_bcnt1` must NOT emit a non-uniform barrier.
    let mut words = Vec::new();
    // 1) Uniform-CF wave ballot equality check
    words.extend_from_slice(&enc_vop3_cmp_eq_u32(4, 2, 256)); // s4 = ballot(s2 == v0)
    words.push(enc_sop2(0x12, 5, 4, 126)); // s_xor_b32 s5, s4, exec_lo
    words.push(enc_sop1(0x0F, 6, 5)); // s_bcnt1_i32_b32 s6, s5
    // 2) Uniform-CF active lane count via exec_lo
    words.push(enc_sop1(0x03, 7, 126)); // s_mov_b32 s7, exec_lo
    words.push(enc_sop1(0x0F, 8, 7)); // s_bcnt1_i32_b32 s8, s7
    // 3) Non-uniform branch with a v_cmp + s_bcnt1 inside (must remain Naga-uniformity valid)
    words.push(enc_vopc(0xC2, 128, 0)); // v_cmp_eq_u32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 10, 106)); // s_and_saveexec_b32 s10, vcc_lo
    words.push(enc_sopp(0x08, 4)); // s_cbranch_execz +4 (skip 4 dwords)
    words.extend_from_slice(&enc_vop3_cmp_eq_u32(12, 129, 256)); // 2 dwords
    words.push(enc_sop1(0x0F, 13, 12)); // 1 dword: s_bcnt1_i32_b32 s13, s12
    words.push(enc_vop1(0x01, 3, 13)); // 1 dword: v3 = s13
    words.push(enc_sop1(0x03, 126, 10)); // s_mov_b32 exec_lo, s10
    // Keep s6, s8, v3 live via ds_write_b32
    words.push(enc_vop1(0x01, 1, 6));
    words.push(enc_vop1(0x01, 2, 8));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 8, 0, 0, 3, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size: [4, 8, 1],
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("wave32 LDS ballot shader must translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("pg6_wave_lds") && out.wgsl.contains("workgroupBarrier()"),
        "expected workgroup LDS butterfly OR ballot reduction:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.matches("4294967295u").count() >= 2 && !out.wgsl.contains("= 1u;"),
        "expected both s_xor(exec_lo) and s_mov(exec_lo) to see full 32-bit 0xFFFFFFFFu active mask:\n{}",
        out.wgsl
    );
}

#[test]
fn storage_format_infer_d16_clear_and_dynamic_f32_splat_infers_r32float() {
    let translate_fmt = |body: &[u32]| -> u8 {
        let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x40, false, false));
        words.extend_from_slice(body);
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
        assert_wgsl_roundtrip(&out.wgsl);
        out.bindings
            .iter()
            .find(|b| b.kind == "storage-texture")
            .expect("storage-texture")
            .storage_format
            .expect("storage_format")
    };

    let r32f = naga_storage_format_to_wgpu_code(StorageFormat::R32Float);
    let rgba8 = naga_storage_format_to_wgpu_code(StorageFormat::Rgba8Unorm);

    // 1) d16=true uniform-half clear (0x3C00_3C00 = (1.0h, 1.0h)) + d16=false dynamic f32 splat -> r32float
    let mut depth_uav = vec![
        enc_vop1(0x01, 4, 255),
        0x3C00_3C00,
        enc_vop1(0x01, 5, 255),
        0x3C00_3C00,
    ];
    depth_uav.extend_from_slice(&enc_mimg_d16(0x08, 0xF, 1, 0, 4, 8, true));
    depth_uav.push(enc_vop1(0x06, 4, 256)); // v4 = f32(v0) (dynamic float)
    depth_uav.push(enc_vop2(0x03, 4, 240, 4)); // v4 = v4 + 0.5
    depth_uav.push(enc_vop1(0x01, 5, 256 + 4));
    depth_uav.push(enc_vop1(0x01, 6, 256 + 4));
    depth_uav.push(enc_vop1(0x01, 7, 256 + 4));
    depth_uav.extend_from_slice(&enc_mimg_d16(0x08, 0xF, 1, 0, 4, 8, false));
    assert_eq!(translate_fmt(&depth_uav), r32f);

    // 2) Negative guard: constant-only f32 splat clear (1.0f) stays conservative rgba8unorm
    let mut const_clear = vec![
        enc_vop1(0x01, 4, 242), // 1.0f
        enc_vop1(0x01, 5, 242),
        enc_vop1(0x01, 6, 242),
        enc_vop1(0x01, 7, 242),
    ];
    const_clear.extend_from_slice(&enc_mimg_d16(0x08, 0xF, 1, 0, 4, 8, false));
    assert_eq!(translate_fmt(&const_clear), rgba8);
}

#[test]
fn storage_format_infer_d16_1ch_clear_cndmask_diamond_and_bitmask_infers_r32uint() {
    // Models a 1-channel integer UAV (e.g. stencil plane) with:
    // - a `d16=true, dmask=0x1` zero-clear, AND
    // - a `d16=false, dmask=0xF` splatted store whose VGPR `v4` held a dead Float before a
    //   self-preserving `v_cndmask_b32 v4, v4, v8, vcc` (where `v8 = v_and_b32 2, v10` on an
    //   untyped load) followed by a diamond branch unconditionally overwriting `v4` with Uint.
    let mut words = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
    ];
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x40, false, false));
    // d16=true, dmask=0x1 zero-clear
    words.push(enc_vop1(0x01, 4, 128));
    words.extend_from_slice(&enc_mimg_d16(0x08, 0x1, 1, 0, 4, 8, true));
    // Dead float in v4, known integer v0 masked by `& 2u` -> Int/Uint in v8
    words.push(enc_vop1(0x06, 4, 256)); // v4 = f32(v0) (dead on the bypass arm!)
    words.push(enc_vop2(0x1B, 8, 128 + 2, 0)); // v8 = v0 & 2u -> Int/Uint
    words.push(enc_vopc(0xC2, 128, 0)); // v_cmp_eq_u32 vcc, 0, v0
    words.push(enc_vop2(0x01, 4, 256 + 4, 8)); // v_cndmask_b32 v4, v4, v8, vcc (self-preserving!)
    // Diamond branch: if scc0 skip overwrite; otherwise unconditionally overwrite v4 with Uint
    words.push(enc_sopp(0x04, 1)); // s_cbranch_scc0 +1 (bypass overwrite)
    words.push(enc_vop2(0x25, 4, 128 + 1, 0)); // v4 = v0 + 1u (Uint overwrite)
    // Merge: splat v4 across v[4:7] and store dmask=0xF
    words.push(enc_vop1(0x01, 5, 256 + 4));
    words.push(enc_vop1(0x01, 6, 256 + 4));
    words.push(enc_vop1(0x01, 7, 256 + 4));
    words.extend_from_slice(&enc_mimg_d16(0x08, 0xF, 1, 0, 4, 8, false));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("stencil-like uav shader must translate");
    assert!(out.naga_validated);
    assert_wgsl_roundtrip(&out.wgsl);
    let fmt = out
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("storage-texture")
        .storage_format
        .expect("storage_format");
    assert_eq!(fmt, naga_storage_format_to_wgpu_code(StorageFormat::R32Uint));
}
