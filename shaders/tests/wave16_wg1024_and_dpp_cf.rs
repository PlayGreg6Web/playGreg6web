//! Wave 16 regression & integration tests for:
//! 1. `>256`-thread compute workgroups (`native_workgroup_size_fits` up to 1024 threads,
//!    exact `pg6_wave_lds` sizing up to 1024 dwords, and 1D shift-inferred fallback when
//!    `fssm_meta.cs_num_threads` is absent).
//! 2. Workgroup-uniform `if` preservation and pure wave-reduction `if` flattening in
//!    `control_flow.rs` / `lds_extended.rs` so nested `v_min_f32_dpp` / `v_max_f32_dpp` /
//!    `v_permlanex16_b32` / `v_readlane_b32` reductions execute via `pg6_wave_lds` +
//!    uniform `workgroupBarrier()` instead of collapsing to `min(x, x)` / `max(x, x)`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    FssmStageMetadata, Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode,
    translate_rdna2_to_wgsl,
};

const BASELINE_CAPS: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn validate_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!("WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(wgsl))
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_CAPS);
    validator.validate(&module).unwrap_or_else(|e| {
        panic!("Naga validation failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(wgsl))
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

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_smem_sload_buf(op: u8, sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (125u32 << 25) | (offset & 0x001F_FFFF);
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

fn enc_vop2_dpp16(op: u8, vdst: u8, vsrc0: u8, vsrc1: u8, dpp_ctrl: u16) -> [u32; 2] {
    let w0 = enc_vop2(op, vdst, 0xFA, vsrc1);
    let w1 = (0xFu32 << 28)
        | (0xFu32 << 24)
        | (1u32 << 19)
        | (u32::from(dpp_ctrl) << 8)
        | u32::from(vsrc0);
    [w0, w1]
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_ds(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0x36u32 << 26) | (u32::from(op) << 18) | (u32::from(off1) << 8) | u32::from(off0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn enc_mubuf_store(offset: u16, vaddr: u8, vdata: u8, srsrc_group: u8) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26) | (0x1Cu32 << 18) | (1u32 << 12) | u32::from(offset & 0x0FFF);
    let w1 = (128u32 << 24)
        | (u32::from(srsrc_group & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn branch_simm(branch_word_idx: usize, target_word_idx: usize) -> u16 {
    ((target_word_idx as isize) - (branch_word_idx as isize) - 1) as i16 as u16
}

fn cs_rsrc2(user_sgprs: u32) -> u32 {
    ((user_sgprs & 0x1F) << 1) | (1 << 7)
}

#[test]
fn native_cs_num_threads_up_to_1024_emits_exact_workgroup_size_and_wave_lds() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_ds(0x35, 0x1B, 0x80, 0, 0, 0, 1)); // ds_swizzle_b32 v1, v0
    words.extend_from_slice(&enc_mubuf_store(0, 0, 1, 1));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    let accepted: &[([u32; 3], u32)] = &[
        ([512, 1, 1], 512),
        ([1024, 1, 1], 1024),
        ([256, 2, 1], 512),
        ([32, 32, 1], 1024),
        ([16, 16, 4], 1024),
    ];
    for &(shape, expected_wave_lds) in accepted {
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            fssm_meta: Some(FssmStageMetadata {
                cs_pgm_rsrc2: Some(cs_rsrc2(8)),
                cs_num_threads: Some(shape),
                ..Default::default()
            }),
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts)
            .unwrap_or_else(|e| panic!("shape {shape:?} failed: {e}"));
        assert_eq!(out.stage, ShaderStage::Compute);
        assert_eq!(out.unsupported_op_count, 0);
        let expected_wg = format!("@compute @workgroup_size({}, {}, {})", shape[0], shape[1], shape[2]);
        assert!(out.wgsl.contains(&expected_wg), "shape {shape:?} missing `{expected_wg}`:\n{}", out.wgsl);
        let expected_lds = format!("var<workgroup> pg6_wave_lds: array<u32, {expected_wave_lds}>;");
        assert!(out.wgsl.contains(&expected_lds), "shape {shape:?} missing `{expected_lds}`:\n{}", out.wgsl);
        validate_wgsl_roundtrip(&out.wgsl);
    }

    // Shapes exceeding 1024 invocations or Z > 64 safely keep default [64, 1, 1].
    for rejected in [[2048, 1, 1], [32, 64, 1], [1, 1, 128]] {
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            fssm_meta: Some(FssmStageMetadata {
                cs_pgm_rsrc2: Some(cs_rsrc2(8)),
                cs_num_threads: Some(rejected),
                ..Default::default()
            }),
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("rejected shape must fallback");
        assert!(
            out.wgsl.contains("@compute @workgroup_size(64, 1, 1)"),
            "rejected shape {rejected:?} must keep default [64, 1, 1]:\n{}",
            out.wgsl
        );
        validate_wgsl_roundtrip(&out.wgsl);
    }
}

#[test]
fn absent_fssm_infers_1d_workgroup_size_from_tgid_shift() {
    for shift in 7u32..=10 {
        let mut words = Vec::new();
        // v1 = (s0 << shift) + v0; buffer_store_dword v1, v1, s[4:7], 0 offen
        words.extend_from_slice(&enc_vop3(0x346, 1, 0, 128 + shift as u16, 256));
        words.extend_from_slice(&enc_mubuf_store(0, 1, 1, 1));
        words.push(enc_sopp(0x01, 0));

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_id_sgpr_base: Some(0),
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
            .expect("shift-inferred 1D compute must translate");
        let want = format!("@compute @workgroup_size({}, 1, 1)", 1u32 << shift);
        assert!(out.wgsl.contains(&want), "shift {shift} expected `{want}`:\n{}", out.wgsl);
        validate_wgsl_roundtrip(&out.wgsl);
    }

    // 2D shader reading v1 before write must NOT mis-infer a 1D [1 << shift, 1, 1] workgroup.
    let mut words_2d = Vec::new();
    words_2d.extend_from_slice(&enc_vop3(0x346, 2, 0, 128 + 8, 256)); // v2 = (s0 << 8) + v0
    words_2d.extend_from_slice(&enc_vop3(0x346, 3, 256 + 2, 128 + 1, 256 + 1)); // v3 = (v2 << 1) + v1
    words_2d.extend_from_slice(&enc_mubuf_store(0, 3, 3, 1));
    words_2d.push(enc_sopp(0x01, 0));
    let out_2d = translate_rdna2_to_wgsl(
        &words_to_bytes(&words_2d),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_id_sgpr_base: Some(0),
            ..Default::default()
        },
    )
    .expect("2D compute must translate");
    assert!(
        out_2d.wgsl.contains("@compute @workgroup_size(64, 1, 1)"),
        "2D shader without FSSM must keep default [64, 1, 1]:\n{}",
        out_2d.wgsl
    );
    validate_wgsl_roundtrip(&out_2d.wgsl);
}

#[test]
fn uniform_cbv_if_and_pure_wave_if_preserve_dpp_min_max_reductions() {
    // Reproduces the 0x6ecdc8be9255c7dc sun-shadow pre-classifier pattern:
    //   s_buffer_load_dword s12, s[4:7], 0     // uniform CBV flag
    //   s_bitcmp1_b32 s12, 0
    //   s_cbranch_scc0 OUTER_ELSE              // workgroup-uniform outer `if`
    //     v_cvt_f32_u32 v1, v0                 // per-lane depth
    //     v_cmp_lt_f32 s16, 0, v1              // per-lane validity
    //     s_and_b64 s[18:19], s[16:17], exec   // wave-divergent scc
    //     s_cbranch_scc0 INNER_ELSE            // pure wave-reduction `if`
    //       s_or_saveexec_b64 s[20:21], -1
    //       v_mov_b32 v22, v1
    //       v_min_f32 v22, dpp16(quad_perm 1,0,3,2), v22
    //       v_min_f32 v22, dpp16(quad_perm 2,3,0,1), v22
    //       v_permlanex16_b32 v23, v22, 0, 0
    //       v_min_f32 v22, v22, v23
    //       v_readlane_b32 s15, v22, 0
    //       v_min_f32 v22, s15, v22
    //       v_readlane_b32 s15, v22, 63
    //       v_mov_b32 v22, v1
    //       v_max_f32 v22, dpp16(quad_perm 1,0,3,2), v22
    //       v_permlanex16_b32 v23, v22, 0, 0
    //       v_max_f32 v22, v22, v23
    //       v_readlane_b32 s16, v22, 63
    //       s_mov_b64 exec, s20
    //       s_branch JOIN
    //   INNER_ELSE:
    //       s_mov_b32 s15, 1.0
    //       s_mov_b32 s16, 0
    //       s_branch JOIN
    //   OUTER_ELSE:
    //       s_mov_b32 s15, 1.0
    //       s_mov_b32 s16, 0
    //   JOIN:
    //       v_mov_b32 v2, s15
    //       v_mov_b32 v3, s16
    //       buffer_store_dwordx2 v2, v0, s[8:11], 0 offen
    //       s_endpgm
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem_sload_buf(0x08, 12, 2, 0)); // s_buffer_load_dword s12, s[4:7], 0
    w.push(enc_sopc(0x0C, 12, 128)); // s_bitcmp1_b32 s12, 0
    let br_outer = w.len();
    w.push(0); // s_cbranch_scc0 OUTER_ELSE

    w.push(enc_vop1(0x06, 1, 256)); // v_cvt_f32_u32 v1, v0
    w.extend_from_slice(&enc_vop3(0x011, 16, 128, 256 + 1, 0)); // v_cmp_lt_f32 s[16:17], 0, v1
    w.push(enc_sop2(0x0F, 18, 16, 126)); // s_and_b64 s[18:19], s[16:17], exec
    let br_inner = w.len();
    w.push(0); // s_cbranch_scc0 INNER_ELSE

    w.push(enc_sop1(0x27, 20, 193)); // s_or_saveexec_b64 s[20:21], -1
    w.push(enc_vop1(0x01, 22, 256 + 1)); // v_mov_b32 v22, v1
    w.extend_from_slice(&enc_vop2_dpp16(0x0F, 22, 22, 22, 0x00B1)); // v_min_f32 dpp16 ^1
    w.extend_from_slice(&enc_vop2_dpp16(0x0F, 22, 22, 22, 0x004E)); // v_min_f32 dpp16 ^2
    w.extend_from_slice(&enc_vop3(0x378, 23, 256 + 22, 128, 128)); // v_permlanex16_b32 v23, v22, 0, 0
    w.push(enc_vop2(0x0F, 22, 256 + 23, 22)); // v_min_f32 v22, v23, v22
    w.extend_from_slice(&enc_vop3(0x360, 15, 256 + 22, 128, 0)); // v_readlane_b32 s15, v22, 0
    w.push(enc_vop2(0x0F, 22, 15, 22)); // v_min_f32 v22, s15, v22
    w.extend_from_slice(&enc_vop3(0x360, 15, 256 + 22, 128 + 63, 0)); // v_readlane_b32 s15, v22, 63

    w.push(enc_vop1(0x01, 22, 256 + 1)); // v_mov_b32 v22, v1
    w.extend_from_slice(&enc_vop2_dpp16(0x10, 22, 22, 22, 0x00B1)); // v_max_f32 dpp16 ^1
    w.extend_from_slice(&enc_vop3(0x378, 23, 256 + 22, 128, 128)); // v_permlanex16_b32 v23, v22, 0, 0
    w.push(enc_vop2(0x10, 22, 256 + 23, 22)); // v_max_f32 v22, v23, v22
    w.extend_from_slice(&enc_vop3(0x360, 16, 256 + 22, 128 + 63, 0)); // v_readlane_b32 s16, v22, 63
    w.push(enc_sop1(0x04, 126, 20)); // s_mov_b64 exec, s[20:21]
    let br_join1 = w.len();
    w.push(0);

    let inner_else = w.len();
    w.push(enc_sop1(0x03, 15, 242)); // s_mov_b32 s15, 1.0
    w.push(enc_sop1(0x03, 16, 128)); // s_mov_b32 s16, 0
    let br_join2 = w.len();
    w.push(0);

    let outer_else = w.len();
    w.push(enc_sop1(0x03, 15, 242)); // s_mov_b32 s15, 1.0
    w.push(enc_sop1(0x03, 16, 128)); // s_mov_b32 s16, 0

    let join = w.len();
    w.push(enc_sopp(0x0A, 0)); // s_barrier triggers strict_barrier_uniformity verification across ALL barriers
    w.push(enc_vop1(0x01, 2, 15)); // v_mov_b32 v2, s15
    w.push(enc_vop1(0x01, 3, 16)); // v_mov_b32 v3, s16
    w.extend_from_slice(&enc_mubuf_store(0, 0, 2, 2)); // store v2
    w.extend_from_slice(&enc_mubuf_store(4, 0, 3, 2)); // store v3
    w.push(enc_sopp(0x01, 0));

    w[br_outer] = enc_sopp(0x04, branch_simm(br_outer, outer_else));
    w[br_inner] = enc_sopp(0x04, branch_simm(br_inner, inner_else));
    w[br_join1] = enc_sopp(0x02, branch_simm(br_join1, join));
    w[br_join2] = enc_sopp(0x02, branch_simm(br_join2, join));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size: [16, 16, 1],
        strict_barrier_uniformity: true,
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
        .expect("nested uniform+pure wave reduction must translate with strict uniform barriers");
    assert!(out.naga_validated);
    assert_eq!(out.barriers_dropped, 0);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("pg6_wave_lds") && out.wgsl.contains("workgroupBarrier()"),
        "expected real pg6_wave_lds + workgroupBarrier() reductions:\n{}",
        out.wgsl
    );
    // Ensure DPP min/max did not collapse into self-lane `min(x, x)` / `max(x, x)`.
    for line in out.wgsl.lines() {
        for op in ["min(", "max("] {
            if let Some(rest) = line.split(op).nth(1)
                && let Some(args) = rest.split(')').next()
                && let Some((a, b)) = args.split_once(',')
            {
                assert_ne!(
                    a.trim(),
                    b.trim(),
                    "DPP reduction collapsed to self-lane {op}{args}) in:\n{}",
                    out.wgsl
                );
            }
        }
    }
    validate_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn uniform_cbv_if_wrapping_execz_dpp_preserves_wave_lds() {
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem_sload_buf(0x08, 12, 2, 0)); // s_buffer_load_dword s12, s[4:7], 0
    w.push(enc_sopc(0x0C, 12, 128)); // s_bitcmp1_b32 s12, 0
    let br_outer = w.len();
    w.push(0); // s_cbranch_scc0 DONE
    w.push(enc_vop1(0x06, 1, 256)); // v_cvt_f32_u32 v1, v0
    w.push(enc_vopc(0xD1, 128 + 32, 0)); // v_cmpx_gt_u32 exec, 32, v0
    let br_execz = w.len();
    w.push(0); // s_cbranch_execz RESTORE
    w.extend_from_slice(&enc_vop2_dpp16(0x0F, 1, 1, 1, 0x00B1)); // v_min_f32 dpp16 ^1
    w.extend_from_slice(&enc_mubuf_store(0, 0, 1, 2));
    let restore = w.len();
    w.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    let done = w.len();
    w.push(enc_sopp(0x0A, 0)); // s_barrier triggers strict_barrier_uniformity verification
    w.push(enc_sopp(0x01, 0));

    w[br_outer] = enc_sopp(0x04, branch_simm(br_outer, done));
    w[br_execz] = enc_sopp(0x08, branch_simm(br_execz, restore));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            workgroup_size: [64, 1, 1],
            strict_barrier_uniformity: true,
            ..Default::default()
        },
    )
    .expect("uniform if + execz DPP must translate with strict uniform barriers");
    assert!(out.naga_validated);
    assert_eq!(out.barriers_dropped, 0);
    assert!(
        out.wgsl.contains("pg6_wave_lds") && out.wgsl.contains("workgroupBarrier()"),
        "expected pg6_wave_lds inside uniform CBV if + execz:\n{}",
        out.wgsl
    );
    validate_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn nonuniform_if_with_side_effects_never_emits_nonuniform_barrier() {
    let mut w = Vec::new();
    w.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    w.push(enc_vopc(0xC1, 256, 0)); // non-uniform vcc
    let br = w.len();
    w.push(0); // s_cbranch_vccz DONE
    w.extend_from_slice(&enc_vop2_dpp16(0x0F, 1, 1, 1, 0x00B1));
    w.extend_from_slice(&enc_mubuf_store(0, 0, 1, 1)); // side effect!
    let done = w.len();
    w.push(enc_sopp(0x01, 0));
    w[br] = enc_sopp(0x06, branch_simm(br, done));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            workgroup_size: [64, 1, 1],
            ..Default::default()
        },
    )
    .expect("non-uniform side-effecting if must translate");
    assert!(out.naga_validated);
    assert!(
        !out.wgsl.contains("workgroupBarrier()"),
        "non-uniform side-effecting if must never emit workgroupBarrier():\n{}",
        out.wgsl
    );
    validate_wgsl_roundtrip(&out.wgsl);
}
