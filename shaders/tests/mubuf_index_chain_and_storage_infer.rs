//! Regression tests for:
//! 1. Read-only MUBUF loads unlocked from `cfg_join_conflict` (`TwoWayChoice` / `BoundedIndexed`).
//! 2. `BoundedCbvIndexedHeapDesc` 2-way dispatch on `image_sample*`/`image_gather*` and v1-compatible
//!    `index_chain` expansions (pointer-added `s_load`, `s_lshl_b64`, root-descriptor CBVs, and
//!    root-constant chains).
//! 3. Static storage-format inference fixes (`d16_wide_count > 0`, `v_lshrrev_b64 v, 0, 0` as
//!    `ScalarClass::Zero`, and `is_splatted_1ch_store` `EXEC`/VMEM-load clobber guards).
//!
//! Synthetic RDNA2 programs only.

use naga::StorageFormat;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::binding_pack::naga_storage_format_to_wgpu_code;
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, Rdna2StageOverride, Rdna2TranslateOptions,
    WgslBindingSource, translate_rdna2_to_wgsl,
};

const NULL_SOFFSET: u8 = 0x7D;

fn enc_sopp(op: u8, simm16: i16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16 as u16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1_0111_1110_u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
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

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
}

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrcs: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrcs[0])
        | (u32::from(vsrcs[1]) << 8)
        | (u32::from(vsrcs[2]) << 16)
        | (u32::from(vsrcs[3]) << 24);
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
    let w0 = (0b111000u32 << 26)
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

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> i16 {
    let pc_after = (branch_byte_off + 4) as isize;
    ((target_byte_off as isize - pc_after) / 4) as i16
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn assert_wgsl_roundtrip_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|err| {
        panic!(
            "WGSL failed Naga parse:\n{}\n\nWGSL:\n{wgsl}",
            err.emit_to_string(wgsl)
        )
    });
    Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
        .validate(&module)
        .unwrap_or_else(|err| panic!("WGSL failed Naga validation: {err:?}\n\nWGSL:\n{wgsl}"));
}

fn translate_stage(
    words: &[u32],
    stage: Rdna2StageOverride,
) -> playgta6_shaders::rdna2_to_wgsl::Rdna2WgslOutput {
    let opts = Rdna2TranslateOptions {
        stage,
        workgroup_size: [64, 1, 1],
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(words), &opts).expect("translate");
    assert!(out.naga_validated, "translator validation failed:\n{}", out.wgsl);
    assert_wgsl_roundtrip_valid(&out.wgsl);
    out
}

// ===========================================================================
// 1. Read-only MUBUF loads unlocked from cfg_join_conflict
// ===========================================================================

#[test]
fn mubuf_readonly_dword_and_subdword_two_way_table_choice_resolves_cleanly() {
    for (label, load_op) in [
        ("buffer_load_dwordx4", 0x0Eu8),
        ("buffer_load_ubyte", 0x08u8),
        ("buffer_load_sshort", 0x0Bu8),
    ] {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 32, 4)); // s32 = s4 (table base)
        w.push(enc_sop1(0x03, 33, 128)); // s33 = 0
        // Static output UAV at s4+0x80 into s[44:47] (srsrc = 11)
        w.extend_from_slice(&enc_smem(0x02, 44, 16, NULL_SOFFSET, 0x80));
        // Branch on s0 != 0 to select between s4+0x20 and s4+0x40 into s[40:43] (srsrc = 10)
        w.push(enc_sopc(0x06, 0, 128)); // s_cmp_eq_u32 s0, 0
        let cb_idx = w.len();
        w.push(0); // s_cbranch_scc0 ELSE
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x20));
        let sb_idx = w.len();
        w.push(0); // s_branch MERGE
        let else_off = w.len() * 4;
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x40));
        let merge_off = w.len() * 4;
        w[cb_idx] = enc_sopp(0x04, branch_simm(cb_idx * 4, else_off));
        w[sb_idx] = enc_sopp(0x02, branch_simm(sb_idx * 4, merge_off));
        // Read-only MUBUF load from joined V# s[40:43]
        w.extend_from_slice(&enc_mubuf(load_op, 0, true, false, 0, 4, 10, NULL_SOFFSET));
        // Store v4 to UAV s[44:47] so load stays live
        w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 11, NULL_SOFFSET));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Compute);
        let ro_bufs: Vec<_> = out
            .bindings
            .iter()
            .filter(|b| b.kind == "read-only-storage")
            .collect();
        assert_eq!(
            ro_bufs.len(),
            2,
            "{label}: expected 2 read-only-storage bindings, got {:?}",
            out.bindings
        );
        assert!(
            ro_bufs.iter().all(|b| b.source.is_some() && b.unresolved_reason.is_none()),
            "{label}: read-only MUBUF TwoWayChoice must have zero unresolved bindings: {:?}",
            ro_bufs
        );
        assert!(
            out.wgsl.contains("uav_buf") && out.wgsl.contains("min("),
            "{label}: expected OOB-clamped storage load in WGSL:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn mubuf_readonly_three_way_bounded_choice_resolves_in_compute_and_vertex() {
    for stage in [Rdna2StageOverride::Compute, Rdna2StageOverride::Vertex] {
        let mut w = Vec::new();
        let table_user = if stage == Rdna2StageOverride::Vertex { 8 } else { 4 };
        let cond_user = if stage == Rdna2StageOverride::Vertex { 9 } else { 0 };
        w.push(enc_sop1(0x03, 32, table_user));
        w.push(enc_sop1(0x03, 33, 128));
        if stage == Rdna2StageOverride::Compute {
            w.extend_from_slice(&enc_smem(0x02, 44, 16, NULL_SOFFSET, 0x80)); // UAV
        }
        // 3-way CFG chain selecting s_table+0x20, +0x40, or +0x60 into s[40:43]
        w.push(enc_sopc(0x06, cond_user, 128)); // == 0
        let cb0 = w.len();
        w.push(0);
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x20));
        let sb0 = w.len();
        w.push(0);
        let arm1_off = w.len() * 4;
        w.push(enc_sopc(0x06, cond_user, 129)); // == 1
        let cb1 = w.len();
        w.push(0);
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x40));
        let sb1 = w.len();
        w.push(0);
        let arm2_off = w.len() * 4;
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x60));
        let merge_off = w.len() * 4;
        w[cb0] = enc_sopp(0x04, branch_simm(cb0 * 4, arm1_off));
        w[sb0] = enc_sopp(0x02, branch_simm(sb0 * 4, merge_off));
        w[cb1] = enc_sopp(0x04, branch_simm(cb1 * 4, arm2_off));
        w[sb1] = enc_sopp(0x02, branch_simm(sb1 * 4, merge_off));

        // buffer_load_dword (GFX10.3 op 0x0C) v4, v0, s[40:43], 0 offen
        w.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, 0, 4, 10, NULL_SOFFSET));
        if stage == Rdna2StageOverride::Compute {
            w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 11, NULL_SOFFSET));
        } else {
            w.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
        }
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, stage);
        let ro_bufs: Vec<_> = out
            .bindings
            .iter()
            .filter(|b| b.kind == "read-only-storage")
            .collect();
        assert_eq!(
            ro_bufs.len(),
            3,
            "{stage:?}: expected 3 read-only-storage bindings, got {:?}",
            out.bindings
        );
        assert!(
            ro_bufs.iter().all(|b| b.source.is_some() && b.unresolved_reason.is_none()),
            "{stage:?}: all 3 arms must resolve cleanly: {:?}",
            ro_bufs
        );
        assert!(
            out.wgsl.contains("switch"),
            "{stage:?}: expected BoundedIndexed switch in WGSL:\n{}",
            out.wgsl
        );
    }
}

// ===========================================================================
// 2. BoundedCbvIndexedHeapDesc on image_sample*/image_gather* & index_chain
// ===========================================================================

#[test]
fn bounded_cbv_heap_desc_two_way_on_image_sample_and_gather_resolves() {
    for (label, mimg_op, dmask) in [
        ("image_sample", 0x20u8, 0xFu8),
        ("image_gather4", 0x40u8, 0x1u8),
    ] {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 32, 8)); // s32 = s8 (descriptor table)
        w.push(enc_sop1(0x03, 33, 128));
        w.push(enc_sop1(0x03, 34, 15)); // s34 = s15 (resource heap)
        w.push(enc_sop1(0x03, 35, 128));
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x20)); // CBV V#
        w.extend_from_slice(&enc_smem(0x02, 60, 16, NULL_SOFFSET, 0x80)); // S# (ssamp = 15)
        // Guard: s_cmp_lt_u32 s9, 2 (inline 130) -> max_elems = 2
        w.push(enc_sopc(0x0A, 9, 130));
        let guard_idx = w.len();
        w.push(0); // s_cbranch_scc0 EXIT
        w.push(enc_sop2(0x1E, 44, 9, 130)); // s_lshl_b32 s44, s9, 2
        w.extend_from_slice(&enc_smem(0x08, 45, 20, 44, 0)); // s_buffer_load_dword s45, CBV, s44
        w.push(enc_sop2(0x1E, 45, 45, 133)); // s_lshl_b32 s45, s45, 5
        w.extend_from_slice(&enc_smem(0x03, 48, 17, 45, 0)); // s_load_dwordx8 s[48:55], heap, s45
        w.push(enc_vintrp(0, 2, 0, 0, 0));
        w.push(enc_vintrp(1, 2, 0, 0, 1));
        w.push(enc_vintrp(0, 3, 0, 1, 0));
        w.push(enc_vintrp(1, 3, 0, 1, 1));
        w.extend_from_slice(&enc_mimg(mimg_op, dmask, 1, 2, 4, 48 / 4, 60 / 4, false));
        let exit_off = w.len() * 4;
        w[guard_idx] = enc_sopp(0x04, branch_simm(guard_idx * 4, exit_off));
        w.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        let texs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "texture_2d").collect();
        assert_eq!(
            texs.len(),
            2,
            "{label}: expected 2 BoundedCbvIndexedHeapDesc texture bindings, got {:?}",
            out.bindings
        );
        for (k, b) in texs.iter().enumerate() {
            assert_eq!(b.unresolved_reason, None, "{label}: arm {k} must be resolved");
            assert_eq!(
                b.source,
                Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 8,
                        table_byte_offset: 0x20,
                    },
                    byte_offset: (k as u32) * 4,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: None,
                })),
                "{label}: unexpected arm {k} source"
            );
        }
        assert!(
            out.wgsl.contains("tex0_") && out.wgsl.contains("tex1_"),
            "{label}: expected both bounded texture arms in WGSL:\n{}",
            out.wgsl
        );
    }
}

fn pixel_sample_epilogue(w: &mut Vec<u32>, tsharp_sgpr: u8, samp_sgpr: u8) {
    w.push(enc_vintrp(0, 2, 0, 0, 0));
    w.push(enc_vintrp(1, 2, 0, 0, 1));
    w.push(enc_vintrp(0, 3, 0, 1, 0));
    w.push(enc_vintrp(1, 3, 0, 1, 1));
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mimg(
        0x20,
        0xF,
        1,
        2,
        4,
        tsharp_sgpr / 4,
        samp_sgpr / 4,
        false,
    ));
    w.push(enc_sopp(0x0C, 0x3F70));
    w.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));
}

#[test]
fn index_chain_supports_pointer_added_s_load_and_s_lshl_b64() {
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 20, 15)); // s20 = s15 (resource heap)
    w.push(enc_sop1(0x03, 21, 128)); // s21 = 0
    w.extend_from_slice(&enc_smem(0x02, 24, 4, NULL_SOFFSET, 0x40)); // CB_A at s8+0x40
    w.extend_from_slice(&enc_smem(0x02, 28, 4, NULL_SOFFSET, 0x60)); // CB_B at s8+0x60
    w.extend_from_slice(&enc_smem(0x02, 44, 4, NULL_SOFFSET, 0x80)); // S# at s8+0x80
    // Chain: s0 = CB_A[16]; s1 = CB_B[s0 * 12]; s2 = CB_A[s1]; 64-bit shift + pointer-add to heap!
    w.extend_from_slice(&enc_smem(0x08, 0, 12, NULL_SOFFSET, 0x10));
    w.push(enc_sop2(0x26, 0, 0, 128 + 12)); // s_mul_i32 s0, s0, 12
    w.extend_from_slice(&enc_smem(0x08, 1, 14, 0, 0));
    w.extend_from_slice(&enc_smem(0x08, 2, 12, 1, 0));
    w.push(enc_sop1(0x03, 3, 128)); // s3 = 0
    w.push(enc_sop2(0x1F, 2, 2, 128 + 5)); // s_lshl_b64 s[2:3], s[2:3], 5
    w.push(enc_sop2(0x00, 20, 20, 2)); // s_add_u32 s20, s20, s2
    w.push(enc_sop2(0x04, 21, 21, 3)); // s_addc_u32 s21, s21, s3
    w.extend_from_slice(&enc_smem(0x03, 32, 10, NULL_SOFFSET, 0)); // s_load_dwordx8 s[32:39], s[20:21], 0
    pixel_sample_epilogue(&mut w, 32, 44);

    let out = translate_stage(&w, Rdna2StageOverride::Pixel);
    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").expect("texture_2d");
    assert_eq!(tex.unresolved_reason, None);
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::IndexChain(
            "{\"index_chain\": {\"version\": 1, \"heap\": \"resource\", \"cbvs\": [\
             {\"user_sgpr\": 8, \"table_byte_offset\": 64}, {\"user_sgpr\": 8, \"table_byte_offset\": 96}], \
             \"ops\": [[\"const\", 16], [\"cbv\", 0], [\"const\", 12], \"mul\", [\"cbv\", 1], [\"cbv\", 0], \
             [\"const\", 5], \"shl\"]}}"
        ))
    );
}

#[test]
fn index_chain_supports_root_constant_only_chain() {
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 20, 15)); // s20 = s15 (resource heap)
    w.push(enc_sop1(0x03, 21, 128));
    w.extend_from_slice(&enc_smem(0x02, 44, 4, NULL_SOFFSET, 0x80)); // S# at s8+0x80
    // Non-trivial root-constant expression that origin lattice leaves dynamic_offset_unbounded:
    // ((s9 * 3) + 1) << 5, pointer-added onto s20
    w.push(enc_sop2(0x26, 2, 9, 128 + 3)); // s_mul_i32 s2, s9, 3
    w.push(enc_sop2(0x00, 2, 2, 129)); // s_add_u32 s2, s2, 1
    w.push(enc_sop2(0x1E, 2, 2, 128 + 5)); // s_lshl_b32 s2, s2, 5
    w.push(enc_sop2(0x00, 20, 20, 2)); // s_add_u32 s20, s20, s2
    w.push(enc_sop2(0x04, 21, 21, 128)); // s_addc_u32 s21, s21, 0
    w.extend_from_slice(&enc_smem(0x03, 32, 10, NULL_SOFFSET, 0));
    pixel_sample_epilogue(&mut w, 32, 44);

    let out = translate_stage(&w, Rdna2StageOverride::Pixel);
    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").expect("texture_2d");
    assert_eq!(tex.unresolved_reason, None);
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::IndexChain(
            "{\"index_chain\": {\"version\": 1, \"heap\": \"resource\", \"cbvs\": [], \
             \"ops\": [[\"sgpr\", 9], [\"const\", 3], \"mul\", [\"const\", 1], \"add\", [\"const\", 5], \"shl\"]}}"
        ))
    );
}

#[test]
fn index_chain_supports_synthesized_root_descriptor_cbv_and_pack_hh() {
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 20, 15)); // s20 = s15 (resource heap)
    w.push(enc_sop1(0x03, 21, 128));
    w.extend_from_slice(&enc_smem(0x02, 44, 4, NULL_SOFFSET, 0x80)); // S# at s8+0x80
    // Synthesized RootDescriptor CBV V# in s[24:27] from user SGPR pair s[10:11]
    w.push(enc_sop1(0x03, 24, 10));
    w.push(enc_sop1(0x03, 25, 11));
    w.push(enc_sop1(0x03, 26, 255));
    w.push(0x0000_1000);
    w.push(enc_sop1(0x03, 27, 255));
    w.push(0x0002_0000);
    // Multi-step CBV chain using RootDescriptor + s_pack_hh_b32_b16:
    w.extend_from_slice(&enc_smem(0x08, 0, 12, NULL_SOFFSET, 0x10)); // s0 = root_cbv[16]
    w.push(enc_sop2(0x26, 0, 0, 128 + 12)); // s_mul_i32 s0, s0, 12
    w.extend_from_slice(&enc_smem(0x08, 1, 12, 0, 0)); // s1 = root_cbv[s0]
    w.push(enc_sop2(0x34, 1, 1, 128)); // s_pack_hh_b32_b16 s1, s1, 0 -> s1 >> 16
    w.extend_from_slice(&enc_smem(0x08, 2, 12, 1, 0)); // s2 = root_cbv[s1]
    w.push(enc_sop2(0x1E, 2, 2, 128 + 5)); // s2 <<= 5
    w.extend_from_slice(&enc_smem(0x03, 32, 10, 2, 0));
    pixel_sample_epilogue(&mut w, 32, 44);

    let out = translate_stage(&w, Rdna2StageOverride::Pixel);
    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").expect("texture_2d");
    assert_eq!(tex.unresolved_reason, None);
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::IndexChain(
            "{\"index_chain\": {\"version\": 1, \"heap\": \"resource\", \"cbvs\": [\
             {\"user_sgpr\": 10, \"root_descriptor\": true}], \
             \"ops\": [[\"const\", 16], [\"cbv\", 0], [\"const\", 12], \"mul\", [\"cbv\", 0], \
             [\"const\", 16], \"shr\", [\"cbv\", 0], [\"const\", 5], \"shl\"]}}"
        ))
    );
}

// ===========================================================================
// 3. Storage format inference & is_splatted_1ch_store fixes
// ===========================================================================

fn uav_storage_format(words: &[u32]) -> u8 {
    let out = translate_stage(words, Rdna2StageOverride::Compute);
    out.bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("storage-texture binding")
        .storage_format
        .expect("storage_format")
}

#[test]
fn mixed_d16_wide_and_f32_stores_infer_rgba16float_while_narrow_d16_does_not() {
    // Mixed: one `d16=true, dmask=0xF` float store + one `d16=false, dmask=0xF` float store -> rgba16float
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 8, 4));
        w.push(enc_sop1(0x03, 9, 128));
        w.extend_from_slice(&enc_smem(0x03, 16, 4, NULL_SOFFSET, 0x40));
        w.push(enc_vop2(0x03, 4, 256, 0)); // v_add_f32 v4, v0, v0
        w.push(enc_vop2(0x03, 5, 256, 0));
        w.push(enc_vop2(0x03, 6, 256, 0));
        w.push(enc_vop2(0x03, 7, 256, 0));
        w.extend_from_slice(&enc_vop3(0x367, 8, 256 + 4, 256 + 5, 0));
        w.extend_from_slice(&enc_vop3(0x367, 9, 256 + 6, 256 + 7, 0));
        // Store 1: d16=true, dmask=0xF (wide d16)
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 4, 0, true));
        // Store 2: d16=false, dmask=0xF (32-bit float store)
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 4, 0, false));
        w.push(enc_sopp(0x01, 0));

        assert_eq!(
            uav_storage_format(&w),
            naga_storage_format_to_wgpu_code(StorageFormat::Rgba16Float),
            "mixed d16 wide + f32 store must infer rgba16float"
        );
    }

    // Negative: narrow `d16=true, dmask=0x1` + `d16=false, dmask=0xF` must NOT force rgba16float
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 8, 4));
        w.push(enc_sop1(0x03, 9, 128));
        w.extend_from_slice(&enc_smem(0x03, 16, 4, NULL_SOFFSET, 0x40));
        w.push(enc_vop2(0x03, 4, 256, 0));
        w.push(enc_vop2(0x03, 5, 256, 0));
        w.push(enc_vop2(0x03, 6, 256, 0));
        w.push(enc_vop2(0x03, 7, 256, 0));
        w.extend_from_slice(&enc_vop3(0x367, 8, 256 + 4, 256 + 5, 0));
        w.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 4, 0, true));
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 4, 0, false));
        w.push(enc_sopp(0x01, 0));

        assert_eq!(
            uav_storage_format(&w),
            naga_storage_format_to_wgpu_code(StorageFormat::Rgba8Unorm),
            "narrow 1-ch d16 + 4-ch f32 store must stay rgba8unorm"
        );
    }
}

#[test]
fn v_lshrrev_b64_zero_clear_is_scalar_zero_not_uint() {
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 8, 4));
    w.push(enc_sop1(0x03, 9, 128));
    w.extend_from_slice(&enc_smem(0x03, 16, 4, NULL_SOFFSET, 0x40));
    // Clear v[4:5] to 0 via `v_lshrrev_b64 v4, 0, 0` (must classify as Zero, NOT Uint!)
    w.extend_from_slice(&enc_vop3(0x300, 4, 128, 128, 0));
    w.push(enc_vop2(0x03, 6, 256, 0)); // v_add_f32 v6, v0, v0 (Float)
    // 3-ch RGB HDR float store (`dmask=0x7`) reading v[4:6]: Zero + Zero + Float -> Rgba16Float!
    w.extend_from_slice(&enc_mimg(0x08, 0x7, 1, 0, 4, 4, 0, false));
    w.push(enc_sopp(0x01, 0));

    assert_eq!(
        uav_storage_format(&w),
        naga_storage_format_to_wgpu_code(StorageFormat::Rgba16Float),
        "v_lshrrev_b64 v, 0, 0 must not pollute uint_votes on float UAV"
    );
}

#[test]
fn is_splatted_1ch_store_guards_exec_writes_and_mimg_mubuf_loads() {
    let r32uint = naga_storage_format_to_wgpu_code(StorageFormat::R32Uint);
    let rgba8 = naga_storage_format_to_wgpu_code(StorageFormat::Rgba8Unorm);

    // 1. Positive control: true 4-ch uint splat still infers r32uint
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 8, 4));
        w.push(enc_sop1(0x03, 9, 128));
        w.extend_from_slice(&enc_smem(0x03, 16, 4, NULL_SOFFSET, 0x40));
        w.push(enc_vop2(0x25, 4, 129, 0)); // v_add_nc_u32 v4, 1, v0
        w.push(enc_vop1(0x01, 5, 256 + 4));
        w.push(enc_vop1(0x01, 6, 256 + 4));
        w.push(enc_vop1(0x01, 7, 256 + 4));
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 4, 0, false));
        w.push(enc_sopp(0x01, 0));
        assert_eq!(uav_storage_format(&w), r32uint);
    }

    // 2. EXEC write between splat and store must break reverse scan (NOT r32uint)
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 8, 4));
        w.push(enc_sop1(0x03, 9, 128));
        w.extend_from_slice(&enc_smem(0x03, 16, 4, NULL_SOFFSET, 0x40));
        w.push(enc_vop2(0x25, 4, 129, 0));
        w.push(enc_vop1(0x01, 5, 256 + 4));
        w.push(enc_vop1(0x01, 6, 256 + 4));
        w.push(enc_vop1(0x01, 7, 256 + 4));
        w.push(enc_sop1(0x04, 126, 126)); // s_mov_b64 exec, exec (writes EXEC!)
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 4, 0, false));
        w.push(enc_sopp(0x01, 0));
        assert_eq!(
            uav_storage_format(&w),
            rgba8,
            "EXEC write before image_store must prevent 1-ch splat classification"
        );
    }

    // 3. MIMG load clobbering v[4:7] after a zero splat must NOT classify as 1-ch splatted r32uint
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 8, 4));
        w.push(enc_sop1(0x03, 9, 128));
        w.extend_from_slice(&enc_smem(0x03, 16, 4, NULL_SOFFSET, 0x40)); // UAV
        w.extend_from_slice(&enc_smem(0x03, 24, 4, NULL_SOFFSET, 0x60)); // SRV
        w.push(enc_vop2(0x25, 4, 129, 0)); // uint vote on v4
        w.push(enc_vop1(0x01, 5, 256 + 4));
        w.push(enc_vop1(0x01, 6, 256 + 4));
        w.push(enc_vop1(0x01, 7, 256 + 4));
        // Overwrite v[5:7] with image_load dmask:0x7 from SRV (clobbers 3 channels!)
        w.extend_from_slice(&enc_mimg(0x00, 0x7, 1, 0, 5, 6, 0, false));
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 4, 0, false));
        w.push(enc_sopp(0x01, 0));
        assert_eq!(
            uav_storage_format(&w),
            rgba8,
            "image_load overwriting vdata must clobber prior splat"
        );
    }

    // 4. MUBUF load clobbering v[5:7] after a splat must NOT classify as 1-ch splatted r32uint
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 8, 4));
        w.push(enc_sop1(0x03, 9, 128));
        w.extend_from_slice(&enc_smem(0x03, 16, 4, NULL_SOFFSET, 0x40)); // UAV
        w.extend_from_slice(&enc_smem(0x02, 24, 4, NULL_SOFFSET, 0x60)); // SRV buffer
        w.push(enc_vop2(0x25, 4, 129, 0));
        w.push(enc_vop1(0x01, 5, 256 + 4));
        w.push(enc_vop1(0x01, 6, 256 + 4));
        w.push(enc_vop1(0x01, 7, 256 + 4));
        // Overwrite v[5:7] via buffer_load_dwordx3 (GFX10.3 op 0x0F)
        w.extend_from_slice(&enc_mubuf(0x0F, 0, true, false, 0, 5, 6, NULL_SOFFSET));
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 4, 0, false));
        w.push(enc_sopp(0x01, 0));
        assert_eq!(
            uav_storage_format(&w),
            rgba8,
            "buffer_load overwriting vdata must clobber prior splat"
        );
    }
}

#[test]
fn index_chain_supports_pointer_offset_table_cbv_and_s_load_cbv_deref() {
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 20, 15)); // s20 = s15 (resource heap)
    w.push(enc_sop1(0x03, 21, 128));
    w.extend_from_slice(&enc_smem(0x02, 24, 4, NULL_SOFFSET, 0x40)); // CB_A at s8+0x40
    w.extend_from_slice(&enc_smem(0x02, 28, 4, NULL_SOFFSET, 0x60)); // CB_B at s8+0x60
    w.extend_from_slice(&enc_smem(0x02, 44, 4, NULL_SOFFSET, 0x80)); // S# at s8+0x80
    // Deref CB_A via scalar `s_load_dword` on V#.w0:w1 (s[24:25], sbase_pair=12)
    w.extend_from_slice(&enc_smem(0x00, 0, 12, NULL_SOFFSET, 0x10)); // s0 = CB_A[16]
    w.push(enc_sop2(0x26, 0, 0, 128 + 12)); // s0 *= 12
    // Add dynamic byte offset s0 directly onto CB_B's V#.w0 (`s28`) + carry into `s29`, then s_buffer_load!
    w.push(enc_sop2(0x00, 28, 28, 0)); // s_add_u32 s28, s28, s0
    w.push(enc_sop2(0x04, 29, 29, 128)); // s_addc_u32 s29, s29, 0
    w.extend_from_slice(&enc_smem(0x08, 1, 14, NULL_SOFFSET, 0x08)); // s1 = CB_B[s0 + 8]
    w.push(enc_sop2(0x1E, 2, 1, 128 + 5)); // s2 = s1 << 5
    w.extend_from_slice(&enc_smem(0x03, 32, 10, 2, 0));
    pixel_sample_epilogue(&mut w, 32, 44);

    let out = translate_stage(&w, Rdna2StageOverride::Pixel);
    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").expect("texture_2d");
    assert_eq!(tex.unresolved_reason, None);
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::IndexChain(
            "{\"index_chain\": {\"version\": 1, \"heap\": \"resource\", \"cbvs\": [\
             {\"user_sgpr\": 8, \"table_byte_offset\": 64}, {\"user_sgpr\": 8, \"table_byte_offset\": 96}], \
             \"ops\": [[\"const\", 16], [\"cbv\", 0], [\"const\", 12], \"mul\", [\"const\", 8], \"add\", \
             [\"cbv\", 1], [\"const\", 5], \"shl\"]}}"
        ))
    );
}

#[test]
fn index_chain_rejects_raw_heap_and_lane_values_even_with_pointer_add() {
    for (label, index_load) in [
        ("raw_heap_s_load", enc_smem(0x00, 2, 10, NULL_SOFFSET, 0).to_vec()),
        ("lane_readfirstlane", vec![enc_vop1(0x02, 2, 256 + 2)]),
    ] {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 20, 15)); // s20 = s15 (resource heap)
        w.push(enc_sop1(0x03, 21, 128));
        w.extend_from_slice(&enc_smem(0x02, 44, 4, NULL_SOFFSET, 0x80)); // S#
        w.extend_from_slice(&index_load);
        w.push(enc_sop2(0x1E, 2, 2, 128 + 5));
        w.push(enc_sop2(0x00, 20, 20, 2)); // pointer-added sbase
        w.push(enc_sop2(0x04, 21, 21, 128));
        w.extend_from_slice(&enc_smem(0x03, 32, 10, NULL_SOFFSET, 0));
        pixel_sample_epilogue(&mut w, 32, 44);

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").expect("texture_2d");
        assert!(
            !matches!(tex.source, Some(WgslBindingSource::IndexChain(_))),
            "{label}: must never emit IndexChain for non-uniform/raw-heap index: {:?}",
            tex.source
        );
    }
}

#[test]
fn mubuf_cross_table_readonly_resolves_while_cross_table_write_stays_guarded() {
    // 1. Read-only MUBUF load across two different tables (`s4+0x20` vs `s5+0x40`) resolves cleanly
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 32, 4));
        w.push(enc_sop1(0x03, 33, 128));
        w.push(enc_sop1(0x03, 34, 5));
        w.push(enc_sop1(0x03, 35, 128));
        w.extend_from_slice(&enc_smem(0x02, 44, 16, NULL_SOFFSET, 0x80)); // UAV
        w.push(enc_sopc(0x06, 0, 128));
        let cb_idx = w.len();
        w.push(0);
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x20)); // s4+0x20
        let sb_idx = w.len();
        w.push(0);
        let else_off = w.len() * 4;
        w.extend_from_slice(&enc_smem(0x02, 40, 17, NULL_SOFFSET, 0x40)); // s5+0x40
        let merge_off = w.len() * 4;
        w[cb_idx] = enc_sopp(0x04, branch_simm(cb_idx * 4, else_off));
        w[sb_idx] = enc_sopp(0x02, branch_simm(sb_idx * 4, merge_off));
        w.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, 0, 4, 10, NULL_SOFFSET));
        w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 11, NULL_SOFFSET));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Compute);
        let ro_bufs: Vec<_> = out
            .bindings
            .iter()
            .filter(|b| b.kind == "read-only-storage")
            .collect();
        assert_eq!(ro_bufs.len(), 2, "cross-table read-only MUBUF must resolve both arms: {:?}", out.bindings);
        assert!(ro_bufs.iter().all(|b| b.source.is_some()));
    }

    // 2. Writable MUBUF store across two different tables (`s4+0x20` vs `s5+0x40`) stays guarded
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 32, 4));
        w.push(enc_sop1(0x03, 33, 128));
        w.push(enc_sop1(0x03, 34, 5));
        w.push(enc_sop1(0x03, 35, 128));
        w.push(enc_sopc(0x06, 0, 128));
        let cb_idx = w.len();
        w.push(0);
        w.extend_from_slice(&enc_smem(0x02, 40, 16, NULL_SOFFSET, 0x20));
        let sb_idx = w.len();
        w.push(0);
        let else_off = w.len() * 4;
        w.extend_from_slice(&enc_smem(0x02, 40, 17, NULL_SOFFSET, 0x40));
        let merge_off = w.len() * 4;
        w[cb_idx] = enc_sopp(0x04, branch_simm(cb_idx * 4, else_off));
        w[sb_idx] = enc_sopp(0x02, branch_simm(sb_idx * 4, merge_off));
        w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 10, NULL_SOFFSET));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Compute);
        let uav = out.bindings.iter().find(|b| b.kind == "storage").expect("storage");
        assert_eq!(uav.source, None, "cross-table MUBUF write must remain unresolved: {:?}", out.bindings);
    }
}
