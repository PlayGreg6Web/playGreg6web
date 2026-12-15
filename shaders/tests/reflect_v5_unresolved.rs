//! Synthetic regression & soundness tests for unresolved binding-source fixes:
//! 1. `s_cselect_b{64,32}` (`exec`) + `s_and_b{64,32}` propagating `last_scc_mask_bound` into
//!    `s_and_saveexec_b{64,32}` -> `BoundedCbvIndexedHeapDesc` on writable `image_store`, plus a
//!    negative soundness test when the mask destination overwrites `idx_sgpr`.
//! 2. `UserTable { byte_offset: 0 } + UnshiftedOrShifted(LaneIndex)` resolving waterfall
//!    `s_load_dwordx4` descriptors to `LaneIndexedHeapDesc` instead of `UnsupportedSaluOp` /
//!    `LoadedFromUnknownPtr`.
//! 3. Monotonic `ExeczScratch` propagation on `s_load_dwordx{4,8,16}` preventing non-monotonic
//!    `RawTableDesc` poisoning and false `cfg_join_conflict` on downstream `buffer_load*`.
//! 4. Wave64 `s_andn2_b64` `VgprNeConstKillsFallthrough` detection and `BlockGuard` dead-edge
//!    pruning inside `index_chain::solve`, plus a negative soundness test verifying that
//!    `exec`-widening invalidates active-lane VGPR constants.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, Rdna2StageOverride,
    Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource, translate_rdna2_to_wgsl,
};

const NULL_SOFFSET: u8 = 0x7D;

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

fn branch_simm(branch_word_idx: usize, target_word_idx: usize) -> u16 {
    let delta = (target_word_idx as isize) - (branch_word_idx as isize + 1);
    (delta as i16) as u16
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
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
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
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

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b1111_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(ssamp & 0x1F) << 21);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0xFFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, done: bool, vsrcs: [u8; 4]) -> [u32; 2] {
    let w0 = (0b1111_10u32 << 26)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrcs[0])
        | (u32::from(vsrcs[1]) << 8)
        | (u32::from(vsrcs[2]) << 16)
        | (u32::from(vsrcs[3]) << 24);
    [w0, w1]
}

fn translate_compute(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("compute translation must succeed");
    assert!(out.naga_validated, "Naga failed:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

fn translate_pixel(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        },
    )
    .expect("pixel translation must succeed");
    assert!(out.naga_validated, "Naga failed:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

#[test]
fn bounded_cselect_exec_and_mask_resolves_writable_storage_texture() {
    // Compute shader:
    //   s_load_dwordx4 s[16:19], s[4:5], 0x0          ; CBV V#
    //   v_readfirstlane_b32 s12, v0                   ; runtime slice index
    //   s_cmp_lt_i32 s12, 4                           ; last_scc_bound = (s12, 4)
    //   s_cselect_b64 s[20:21], exec, 0               ; last_scc_mask_bound = (s20, s12, 4)
    //   s_and_b64 s[20:21], s[20:21], s[22:23]        ; narrowing preserves last_scc_mask_bound
    //   s_and_saveexec_b64 s[24:25], s[20:21]         ; last_exec_bound = (s12, 4)
    //   s_cbranch_execz exit                          ; fallthrough bounds s12 < 4
    //   s_lshl_b32 s13, s12, 2
    //   s_buffer_load_dword s14, s[16:19], s13        ; BoundedCbvDword(max_elems=4)
    //   s_lshl_b32 s14, s14, 5
    //   s_load_dwordx8 s[32:39], s[6:7], s14          ; BoundedCbvIndexedHeapDesc
    //   image_store v4, v0, s[32:39] dmask:0xf dim:1
    // exit:
    //   s_endpgm
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, NULL_SOFFSET, 0x0));
    w.push(enc_sop2(0x12, 12, 8, 9)); // s_xor_b32 s12, s8, s9 (Unknown)
    w.push(enc_sopc(0x0A, 12, 128 + 4)); // s_cmp_lt_u32 s12, 4
    w.push(enc_sop2(0x0B, 20, 126, 128)); // s_cselect_b64 s[20:21], exec, 0
    w.push(enc_sop2(0x0F, 20, 20, 10)); // s_and_b64 s[20:21], s[20:21], s[10:11]
    w.push(enc_sop1(0x24, 24, 20)); // s_and_saveexec_b64 s[24:25], s[20:21]
    let br_idx = w.len();
    w.push(0); // s_cbranch_execz exit
    w.push(enc_sop2(0x1E, 13, 12, 128 + 2)); // s_lshl_b32 s13, s12, 2
    w.extend_from_slice(&enc_smem(0x08, 14, 16 / 2, 13, 0)); // s_buffer_load_dword s14, s[16:19], s13
    w.push(enc_sop2(0x1E, 14, 14, 128 + 5)); // s_lshl_b32 s14, s14, 5
    w.extend_from_slice(&enc_smem(0x03, 32, 6 / 2, 14, 0)); // s_load_dwordx8 s[32:39], s[6:7], s14
    w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 32 / 4, 0)); // image_store v4, v0, s[32:39]
    let exit_idx = w.len();
    w.push(enc_sopp(0x01, 0)); // s_endpgm
    w[br_idx] = enc_sopp(0x08, branch_simm(br_idx, exit_idx));

    let out = translate_compute(&w);
    let unresolved: Vec<_> = out.bindings.iter().filter(|b| b.source.is_none()).collect();
    assert!(
        unresolved.is_empty(),
        "expected zero unresolved writable storage textures, got: {unresolved:?}"
    );
    let stex_offsets: Vec<u32> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "storage-texture")
        .map(|b| match b.source {
            Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv:
                    CbvRefSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 0,
                    },
                byte_offset,
                shift: 5,
                stride: 32,
                ..
            })) => byte_offset,
            other => panic!("unexpected storage texture source: {other:?}"),
        })
        .collect();
    assert_eq!(stex_offsets, vec![0, 4, 8, 12]);
}

#[test]
fn bounded_cselect_overwriting_idx_sgpr_does_not_falsely_bound() {
    // Negative soundness test: `s_cselect_b64 s[12:13], exec, 0` overwrites `idx_sgpr = s12`, so
    // the subsequent `s_and_saveexec_b64` MUST NOT attach a bound to the overwritten `s12`.
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, NULL_SOFFSET, 0x0));
    w.push(enc_sop2(0x12, 12, 8, 9)); // s_xor_b32 s12, s8, s9 (Unknown)
    w.push(enc_sopc(0x0A, 12, 128 + 4)); // s_cmp_lt_u32 s12, 4
    w.push(enc_sop2(0x0B, 12, 126, 128)); // s_cselect_b64 s[12:13], exec, 0 (clobbers s12!)
    w.push(enc_sop1(0x24, 24, 12)); // s_and_saveexec_b64 s[24:25], s[12:13]
    let br_idx = w.len();
    w.push(0); // s_cbranch_execz exit
    w.push(enc_sop2(0x1E, 13, 12, 128 + 2));
    w.extend_from_slice(&enc_smem(0x08, 14, 16 / 2, 13, 0));
    w.push(enc_sop2(0x1E, 14, 14, 128 + 5));
    w.extend_from_slice(&enc_smem(0x03, 32, 6 / 2, 14, 0));
    w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 32 / 4, 0));
    let exit_idx = w.len();
    w.push(enc_sopp(0x01, 0));
    w[br_idx] = enc_sopp(0x08, branch_simm(br_idx, exit_idx));

    let out = translate_compute(&w);
    let stex_cbv_indexed = out
        .bindings
        .iter()
        .filter(|b| {
            b.kind == "storage-texture"
                && matches!(b.source, Some(WgslBindingSource::CbvIndexedResourceHeap(_)))
        })
        .count();
    assert_eq!(
        stex_cbv_indexed, 0,
        "clobbered idx_sgpr must never produce BoundedCbvIndexedHeapDesc slices: {:?}",
        out.bindings
    );
}

#[test]
fn unshifted_or_shifted_lane_index_plus_user_table_resolves_waterfall_sload() {
    // Models the CFG join of `ScaledLaneIndex(shift=5, stride=32)` and `LaneIndex(None)` into
    // `UnshiftedOrShifted(LaneIndex, shift=5)` followed by `v_readfirstlane_b32`,
    // `s_add_u32 s22, s10, s20` (`UserTable(10, 0) + UnshiftedOrShifted(LaneIndex)`),
    // `s_load_dwordx4 s[24:27], s[22:23], 0x0`, and both CBV (`s_buffer_load_dword`) and
    // storage-buffer (`buffer_load_dword`) consumers.
    let mut w = Vec::new();
    w.push(enc_sopc(0x00, 4, 128)); // s_cmp_eq_i32 s4, 0
    let br_else = w.len();
    w.push(0); // s_cbranch_scc1 else_bb
    // Arm 1: v4 = v0 << 5 -> ScaledLaneIndex(shift=5, stride=32)
    w.push(enc_vop2(0x18, 4, 0, 128 + 5)); // v_lshlrev_b32 v4, 5, v0
    let br_join = w.len();
    w.push(0); // s_branch join_bb
    // Arm 2: v4 = v_cndmask_b32(1, 2, vcc) -> LaneIndex(None)
    let else_bb = w.len();
    w.push(enc_vop1(0x01, 5, 128 + 2)); // v_mov_b32 v5, 2
    w.push(enc_vop2(0x01, 4, 5, 128 + 1)); // v_cndmask_b32 v4, 1, v5, vcc
    // Join: v4 = UnshiftedOrShifted(LaneIndex, shift=5)
    let join_bb = w.len();
    w.push(enc_vop1(0x02, 20, 256 + 4)); // v_readfirstlane_b32 s20, v4
    w.push(enc_sop2(0x00, 22, 10, 20)); // s_add_u32 s22, s10, s20
    w.push(enc_sop2(0x04, 23, 11, 128)); // s_addc_u32 s23, s11, 0
    w.extend_from_slice(&enc_smem(0x02, 24, 22 / 2, NULL_SOFFSET, 0x0)); // s_load_dwordx4 s[24:27], s[22:23], 0x0
    w.extend_from_slice(&enc_smem(0x08, 28, 24 / 2, NULL_SOFFSET, 0x0)); // s_buffer_load_dword s28, s[24:27], 0x0
    w.extend_from_slice(&enc_mubuf(0x14, 0, true, false, 0, 6, 24 / 4, 128)); // buffer_load_dword v6, v0, s[24:27], 0 offen
    // Write out a result to a known UAV so DCE keeps the loads alive.
    w.push(enc_vop2(0x25, 6, 6, 28)); // v_add_nc_u32 v6, s28, v6
    w.extend_from_slice(&enc_smem(0x02, 32, 4 / 2, NULL_SOFFSET, 0x20)); // s_load_dwordx4 s[32:35], s[4:5], 0x20
    w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 6, 32 / 4, 128)); // buffer_store_dword v6, v0, s[32:35], 0 offen
    w.push(enc_sopp(0x01, 0)); // s_endpgm
    w[br_else] = enc_sopp(0x05, branch_simm(br_else, else_bb));
    w[br_join] = enc_sopp(0x02, branch_simm(br_join, join_bb));

    let out = translate_compute(&w);
    let unresolved: Vec<_> = out.bindings.iter().filter(|b| b.source.is_none()).collect();
    assert!(
        unresolved.is_empty(),
        "UnshiftedOrShifted(LaneIndex) + UserTable must resolve with zero unresolved bindings: {unresolved:?}"
    );
    assert!(
        out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
                shift: 0,
                stride: 0,
                window_base: None,
                ..
            }))
        )),
        "expected prescaled LaneIndexedResourceHeap binding, got: {:?}",
        out.bindings
    );
}

#[test]
fn execz_scratch_sload_monotonicity_prevents_false_cfg_join_conflict() {
    // Regression for the non-monotonic `ExeczScratch` -> `RawTableDesc` bug on `s_load_dwordx4`:
    //   1. `s_cbranch_execz merge1` enters `merge1` with `v8 = ExeczScratch` before the non-execz
    //      path joins `v8 = Unknown`.
    //   2. `merge1` runs `v_readfirstlane_b32 s1, v8; s_load_dwordx4 s[28:31], s[10:11], s1;
    //      s_cbranch_execz merge2`.
    //   3. Without monotonic `ExeczScratch` propagation on `s_load`, pass 1 emits `RawTableDesc`
    //      into `merge2` and pass 2 joins `RawTableDesc ⊔ LaneIndexedHeapDesc = DivergentDesc`
    //      (`cfg_join_conflict`).
    let mut w = Vec::new();
    // Narrow exec and branch to merge1 (taking execz bypass edge before body falls through).
    w.push(enc_sop1(0x03, 2, 126)); // s_mov_b32 s2, exec_lo
    w.push(enc_vopc(0x95, 193, 1)); // v_cmpx_eq_u32 exec, -1, v1
    let br_m1 = w.len();
    w.push(0); // s_cbranch_execz merge1
    w.push(enc_vop2(0x25, 9, 9, 128 + 1)); // v_add_nc_u32 v9, 1, v9 (body doesn't touch v8)
    let merge1 = w.len();
    w.push(enc_sop1(0x03, 126, 2)); // s_mov_b32 exec_lo, s2
    w.push(enc_vop1(0x02, 1, 256 + 8)); // v_readfirstlane_b32 s1, v8
    w.extend_from_slice(&enc_smem(0x02, 28, 10 / 2, 1, 0x0)); // s_load_dwordx4 s[28:31], s[10:11], s1
    w.push(enc_sop1(0x3C, 3, 4)); // s_and_saveexec_b32 s3, s4
    let br_m2 = w.len();
    w.push(0); // s_cbranch_execz merge2
    w.push(enc_vop2(0x25, 10, 10, 128 + 1)); // body2 doesn't touch s[28:31]
    let merge2 = w.len();
    w.push(enc_sop2(0x14, 126, 3, 126)); // s_andn2_b32 exec_lo, s3, exec_lo
    w.extend_from_slice(&enc_mubuf(0x00, 0, false, true, 8, 8, 28 / 4, 128)); // buffer_load_format_x v8, v8, s[28:31], 0 idxen
    // Store result so buffer_load_format_x is kept live.
    w.extend_from_slice(&enc_smem(0x02, 32, 4 / 2, NULL_SOFFSET, 0x20));
    w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 8, 32 / 4, 128));
    w.push(enc_sopp(0x01, 0));
    w[br_m1] = enc_sopp(0x08, branch_simm(br_m1, merge1));
    w[br_m2] = enc_sopp(0x08, branch_simm(br_m2, merge2));

    let out = translate_compute(&w);
    let unresolved: Vec<_> = out.bindings.iter().filter(|b| b.source.is_none()).collect();
    assert!(
        unresolved.is_empty(),
        "monotonic ExeczScratch on s_load must prevent false cfg_join_conflict: {unresolved:?}"
    );
    assert!(
        out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(_))
        )),
        "expected LaneIndexedResourceHeap binding for s[28:31], got: {:?}",
        out.bindings
    );
}

#[test]
fn index_chain_prunes_wave64_vccnz_vgpr_guard_bypass() {
    // Synthetic pixel shader with a 3-level CBV chain (`CBV0 -> CBV1 -> CBV2 -> T#`) guarded by a
    // Wave64 `v_mov_b32 v32, 0` bypass arm + `v_cmp_eq_u32 vcc, -1, v32; s_andn2_b64 vcc, exec, vcc;
    // s_cbranch_vccnz exit`. Without `BlockGuard` pruning in `index_chain::solve` and Wave64
    // `s_andn2_b64` support in `detect_vccnz_vgpr_guard`, the bypass edge wipes `s11` and leaves the
    // texture `dynamic_offset_unbounded`.
    let mut w = Vec::new();
    // Load 3 table CBVs from s[8:9] (user_sgpr 8) and sampler from s[16:17].
    w.extend_from_slice(&enc_smem(0x02, 20, 8 / 2, NULL_SOFFSET, 0x20)); // CBV0
    w.extend_from_slice(&enc_smem(0x02, 24, 8 / 2, NULL_SOFFSET, 0x40)); // CBV1
    w.extend_from_slice(&enc_smem(0x02, 28, 8 / 2, NULL_SOFFSET, 0x60)); // CBV2
    w.extend_from_slice(&enc_smem(0x02, 36, 16 / 2, NULL_SOFFSET, 0x0)); // S#
    // Heap base in s[44:45] from user_sgpr 14 (`s14`, `0`).
    w.push(enc_sop1(0x03, 44, 14)); // s_mov_b32 s44, s14
    w.push(enc_sop1(0x03, 45, 128)); // s_mov_b32 s45, 0
    // Level 1: s18 = CBV0[0x10]
    w.extend_from_slice(&enc_smem(0x08, 18, 20 / 2, NULL_SOFFSET, 0x10));
    // Level 2: s18 = CBV1[s18 << 2]
    w.push(enc_sop2(0x1E, 19, 18, 128 + 2));
    w.extend_from_slice(&enc_smem(0x08, 18, 24 / 2, 19, 0x0));
    // Bypass guard setup: v32 = 0; if s18 < 0 goto merge_bb
    w.push(enc_vop1(0x01, 32, 128)); // v_mov_b32 v32, 0
    w.push(enc_sopc(0x04, 18, 128)); // s_cmp_lt_i32 s18, 0
    let br_skip = w.len();
    w.push(0); // s_cbranch_scc1 merge_bb
    // Active arm: Level 3 s11 = CBV2[s18 * 16]; v32 = -1
    w.push(enc_sop2(0x1E, 12, 18, 128 + 4)); // s_lshl_b32 s12, s18, 4
    w.extend_from_slice(&enc_smem(0x08, 11, 28 / 2, 12, 0x0));
    w.push(enc_vop1(0x01, 32, 193)); // v_mov_b32 v32, -1
    // Merge block with Wave64 `s_andn2_b64 vcc, exec, vcc; s_cbranch_vccnz exit_bb`
    let merge_bb = w.len();
    w.push(enc_vopc(0xC2, 193, 32)); // v_cmp_eq_u32 vcc, -1, v32
    w.push(enc_sop2(0x15, 106, 126, 106)); // s_andn2_b64 vcc, exec, vcc
    let br_exit = w.len();
    w.push(0); // s_cbranch_vccnz exit_bb
    // Fallthrough (guaranteed active arm only!): load T# and sample.
    w.push(enc_sop2(0x1E, 11, 11, 128 + 5)); // s_lshl_b32 s11, s11, 5
    w.extend_from_slice(&enc_smem(0x03, 48, 44 / 2, 11, 0x0)); // s_load_dwordx8 s[48:55], s[44:45], s11
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 48 / 4, 36 / 4)); // image_sample v4, v0, s[48:55], s[36:39]
    let exit_bb = w.len();
    w.extend_from_slice(&enc_exp(0, 0xF, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));
    w[br_skip] = enc_sopp(0x05, branch_simm(br_skip, merge_bb));
    w[br_exit] = enc_sopp(0x07, branch_simm(br_exit, exit_bb));

    let out = translate_pixel(&w);
    let unresolved: Vec<_> = out.bindings.iter().filter(|b| b.source.is_none()).collect();
    assert!(
        unresolved.is_empty(),
        "Wave64 vccnz guard pruning in index_chain must resolve 3-CBV texture: {unresolved:?}"
    );
    assert!(
        out.bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "expected IndexChain binding source for 3-CBV guarded texture, got: {:?}",
        out.bindings
    );
}

#[test]
fn index_chain_exec_widening_invalidates_vconst_negative_soundness() {
    // Negative soundness test: `v_mov_b32 v32, 0` runs under narrowed `exec`, then `s_mov_b32
    // exec_lo, s2` widens `exec` before the bypass jump to `merge_bb`. Inactive lanes could still
    // hold `v32 == -1`, so `index_chain` MUST NOT prune the bypass arm or emit a bogus chain.
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem(0x02, 20, 8 / 2, NULL_SOFFSET, 0x20));
    w.extend_from_slice(&enc_smem(0x02, 24, 8 / 2, NULL_SOFFSET, 0x40));
    w.extend_from_slice(&enc_smem(0x02, 28, 8 / 2, NULL_SOFFSET, 0x60));
    w.extend_from_slice(&enc_smem(0x02, 36, 16 / 2, NULL_SOFFSET, 0x0));
    w.push(enc_sop1(0x03, 44, 14));
    w.push(enc_sop1(0x03, 45, 128));
    w.extend_from_slice(&enc_smem(0x08, 18, 20 / 2, NULL_SOFFSET, 0x10));
    w.push(enc_sop2(0x1E, 19, 18, 128 + 2));
    w.extend_from_slice(&enc_smem(0x08, 18, 24 / 2, 19, 0x0));
    // Narrow exec, write v32 = 0 only on narrowed lanes, then widen exec back!
    w.push(enc_sop1(0x3C, 2, 10)); // s_and_saveexec_b32 s2, s10
    w.push(enc_vop1(0x01, 32, 128)); // v_mov_b32 v32, 0 (partial lanes only!)
    w.push(enc_sop1(0x03, 126, 2)); // s_mov_b32 exec_lo, s2 (widens exec -> invalidates vconst!)
    w.push(enc_sopc(0x04, 18, 128)); // s_cmp_lt_i32 s18, 0
    let br_skip = w.len();
    w.push(0); // s_cbranch_scc1 merge_bb (s11 NOT loaded on this arm!)
    w.push(enc_sop2(0x1E, 12, 18, 128 + 4));
    w.extend_from_slice(&enc_smem(0x08, 11, 28 / 2, 12, 0x0));
    w.push(enc_vop1(0x01, 32, 193));
    let merge_bb = w.len();
    w.push(enc_vopc(0xC2, 193, 32));
    w.push(enc_sop2(0x15, 106, 126, 106));
    let br_exit = w.len();
    w.push(0);
    w.push(enc_sop2(0x1E, 11, 11, 128 + 5));
    w.extend_from_slice(&enc_smem(0x03, 48, 44 / 2, 11, 0x0));
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 48 / 4, 36 / 4));
    let exit_bb = w.len();
    w.extend_from_slice(&enc_exp(0, 0xF, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));
    w[br_skip] = enc_sopp(0x05, branch_simm(br_skip, merge_bb));
    w[br_exit] = enc_sopp(0x07, branch_simm(br_exit, exit_bb));

    let out = translate_pixel(&w);
    assert!(
        !out.bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "exec widening must invalidate vconst so bypass arm is NOT pruned: {:?}",
        out.bindings
    );
}

#[test]
fn index_chain_prunes_zero_flag_sgpr_guard_bypass() {
    // Synthetic pixel shader with a 3-level CBV chain guarded by a zero-flag SGPR guard
    // (`s_mov_b32 s25, 0` on bypass arm -> `s_and_b32 s26, s26, s25; s_and_b32 s26, s26, exec_lo;
    // s_cbranch_scc0 exit_bb`). Verifies `BlockGuard` SGPR zero-kill pruning in `index_chain::solve`.
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem(0x02, 20, 8 / 2, NULL_SOFFSET, 0x20)); // CBV0
    w.extend_from_slice(&enc_smem(0x02, 24, 8 / 2, NULL_SOFFSET, 0x40)); // CBV1
    w.extend_from_slice(&enc_smem(0x02, 28, 8 / 2, NULL_SOFFSET, 0x60)); // CBV2
    w.extend_from_slice(&enc_smem(0x02, 36, 16 / 2, NULL_SOFFSET, 0x0)); // S#
    w.push(enc_sop1(0x03, 44, 14)); // heap base
    w.push(enc_sop1(0x03, 45, 128));
    w.extend_from_slice(&enc_smem(0x08, 18, 20 / 2, NULL_SOFFSET, 0x10)); // CBV0 -> s18
    w.push(enc_sop2(0x1E, 19, 18, 128 + 2));
    w.extend_from_slice(&enc_smem(0x08, 18, 24 / 2, 19, 0x0)); // CBV1 -> s18
    w.push(enc_sopc(0x04, 18, 128)); // s_cmp_lt_i32 s18, 0
    let br_skip = w.len();
    w.push(0); // s_cbranch_scc1 skip_bb
    // Active arm: CBV2 -> s11, s25 = -1
    w.push(enc_sop2(0x1E, 12, 18, 128 + 4));
    w.extend_from_slice(&enc_smem(0x08, 11, 28 / 2, 12, 0x0));
    w.push(enc_sop1(0x03, 25, 193)); // s_mov_b32 s25, -1
    let br_merge = w.len();
    w.push(0); // s_branch merge_bb
    // Bypass arm: s25 = 0 (s11 NOT loaded!)
    let skip_bb = w.len();
    w.push(enc_sop1(0x03, 25, 128)); // s_mov_b32 s25, 0
    // Merge block: zero-flag SGPR guard killing fallthrough when s25 == 0
    let merge_bb = w.len();
    w.push(enc_sop2(0x0E, 26, 26, 25)); // s_and_b32 s26, s26, s25
    w.push(enc_sop2(0x0E, 26, 26, 126)); // s_and_b32 s26, s26, exec_lo
    let br_exit = w.len();
    w.push(0); // s_cbranch_scc0 exit_bb
    // Fallthrough: load T# from s11 << 5 and sample
    w.push(enc_sop2(0x1E, 11, 11, 128 + 5));
    w.extend_from_slice(&enc_smem(0x03, 48, 44 / 2, 11, 0x0));
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 48 / 4, 36 / 4));
    let exit_bb = w.len();
    w.extend_from_slice(&enc_exp(0, 0xF, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));
    w[br_skip] = enc_sopp(0x05, branch_simm(br_skip, skip_bb));
    w[br_merge] = enc_sopp(0x02, branch_simm(br_merge, merge_bb));
    w[br_exit] = enc_sopp(0x04, branch_simm(br_exit, exit_bb));

    let out = translate_pixel(&w);
    let unresolved: Vec<_> = out.bindings.iter().filter(|b| b.source.is_none()).collect();
    assert!(
        unresolved.is_empty(),
        "SGPR zero-flag guard pruning in index_chain must resolve 3-CBV texture: {unresolved:?}"
    );
    assert!(
        out.bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "expected IndexChain binding source for zero-flag guarded texture, got: {:?}",
        out.bindings
    );
}
