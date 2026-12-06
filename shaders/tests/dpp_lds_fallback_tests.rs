//! Regression & integration tests for 100% lossless `pg6_wave_lds` DPP16/DPP8 lowering
//! under `WaveEmulMode::WorkgroupLds` (`!subgroups_active()`, ref #2419):
//! - DPP16 (`quad_perm`, `row_shl`/`shr`/`ror`, `wave_shl1`/`rol1`/`shr1`/`ror1`,
//!   `row_mirror`/`half_mirror`, `row_bcast15`/`31`, `row_share`, `row_xmask`)
//! - DPP8 & DPP8FI (`0xE9` / `0xEA`) including `fi=0` vs `fi=1` with narrowed `exec_mask`
//! - `VOP1`, `VOP2`, and `VOPC` (`v_cmp_*` & `v_cmpx_*`) DPP with `bound_ctrl`, `row_mask`, `bank_mask`
//! - WGSL uniformity safety: never emitting `workgroupBarrier()` inside non-uniform `if`/loop/post-return
//! - Stage safety: never emitting `var<workgroup>` or `workgroupBarrier()` in Fragment/Vertex stages
//! - Workgroup shape & LDS budget safety: 2D `[8, 8, 1]`, multi-wave `[256, 1, 1]`, Wave32,
//!   partial-wave `[16, 1, 1]`, shared `pg6_wave_lds` with `ds_swizzle`, and 32 KiB extended `lds` guard
//! - Full Naga validation (`naga::valid::Validator`) + WGSL round-trip (`write_string` -> `parse_str` -> `validate`)

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2::{SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn validate_baseline_wgsl_roundtrip(wgsl: &str) {
    assert!(
        !wgsl.contains("enable subgroups;"),
        "WorkgroupLds output must never emit `enable subgroups;`:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("subgroupShuffle"),
        "WorkgroupLds output must never emit `subgroupShuffle`:\n{wgsl}"
    );
    let parsed = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    let info = validator.validate(&parsed).unwrap_or_else(|e| {
        panic!(
            "Baseline Naga validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    // Full round-trip: re-emit WGSL via `write_string`, re-parse, and re-validate.
    let rewritten =
        naga::back::wgsl::write_string(&parsed, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("naga WGSL write_string round-trip must succeed");
    let reparsed = naga::front::wgsl::parse_str(&rewritten).unwrap_or_else(|e| {
        panic!(
            "Round-trip WGSL re-parse failed:\n{}\n\nWGSL:\n{rewritten}",
            e.emit_to_string(&rewritten)
        )
    });
    Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES)
        .validate(&reparsed)
        .unwrap_or_else(|e| {
            panic!(
                "Round-trip Naga validation failed:\n{}\n\nWGSL:\n{rewritten}",
                e.emit_to_string(&rewritten)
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

fn enc_vop3_opsel(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, op_sel: u8) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(op_sel & 0xF) << 11)
        | u32::from(vdst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_ds(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0b110110u32 << 26) | (u32::from(op) << 18) | (u32::from(off1) << 8) | u32::from(off0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, done: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b1111_10u32 << 26)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_dpp16_word(
    vsrc0: u8,
    dpp_ctrl: u16,
    fi: bool,
    bound_ctrl: bool,
    s0_abs: bool,
    s0_neg: bool,
    bank_mask: u8,
    row_mask: u8,
) -> u32 {
    u32::from(vsrc0)
        | (u32::from(dpp_ctrl & 0x1FF) << 8)
        | (u32::from(fi) << 18)
        | (u32::from(bound_ctrl) << 19)
        | (u32::from(s0_neg) << 20)
        | (u32::from(s0_abs) << 21)
        | (u32::from(bank_mask & 0xF) << 24)
        | (u32::from(row_mask & 0xF) << 28)
}

fn enc_dpp8_word(vsrc0: u8, sel: [u8; 8]) -> u32 {
    let mut w = u32::from(vsrc0);
    for (i, &s) in sel.iter().enumerate() {
        w |= u32::from(s & 7) << (8 + i * 3);
    }
    w
}

fn lds_compute_opts(workgroup_size: [u32; 3]) -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size,
        ..Rdna2TranslateOptions::default()
    }
}

#[test]
fn dpp16_quad_perm_and_row_mirror_use_pg6_wave_lds_in_workgroup_lds_mode() {
    // Models a multi-stage wave reduction in compute under WaveEmulMode::WorkgroupLds:
    //   v_min_f32 v1, v1, v1 quad_perm:[1,0,3,2] (0x0B1 -> ^ 1)
    //   v_max_f32 v2, v2, v2 quad_perm:[2,3,0,1] (0x04E -> ^ 2)
    //   v_or_b32  v3, v3, v3 row_half_mirror     (0x141 -> ^ 7)
    //   v_or_b32  v3, v3, v3 row_mirror          (0x140 -> ^ 15)
    //   v_add_f32 v4, v4, v4 quad_perm:[3,1,2,0] (general 4-way selector)
    let mut words = vec![
        enc_vop1(0x06, 1, 256), // v1 = f32(v0)
        enc_vop1(0x06, 2, 256), // v2 = f32(v0)
        enc_vop1(0x01, 3, 256), // v3 = v0
        enc_vop1(0x06, 4, 256), // v4 = f32(v0)
        enc_vop2(0x13, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x0B1, false, false, false, false, 0xF, 0xF),
        enc_vop2(0x14, 2, 0xFA, 2),
        enc_dpp16_word(2, 0x04E, false, false, false, false, 0xF, 0xF),
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x141, false, false, false, false, 0xF, 0xF),
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x140, false, false, false, false, 0xF, 0xF),
        enc_vop2(0x03, 4, 0xFA, 4),
        enc_dpp16_word(4, 0x027, false, false, false, false, 0xF, 0xF), // p0=3,p1=1,p2=2,p3=0
    ];
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 8, 0, 0, 3, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 12, 0, 0, 4, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([64, 1, 1]))
        .expect("DPP16 quad_perm + row_mirror under WorkgroupLds must translate");
    assert!(!out.uses_subgroups);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_baseline_wgsl_roundtrip(&out.wgsl);

    assert!(
        out.wgsl.contains("var<workgroup> pg6_wave_lds: array<u32, 256>;"),
        "expected pg6_wave_lds workgroup array declaration:\n{}",
        out.wgsl
    );
    assert_eq!(
        out.wgsl.matches("workgroupBarrier()").count(),
        10,
        "expected 2 workgroupBarrier() calls per DPP16 exchange (5 ops = 10 barriers):\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("^ 1u"), "expected quad_perm ^ 1u:\n{}", out.wgsl);
    assert!(out.wgsl.contains("^ 2u"), "expected quad_perm ^ 2u:\n{}", out.wgsl);
    assert!(out.wgsl.contains("^ 7u"), "expected row_half_mirror ^ 7u:\n{}", out.wgsl);
    assert!(out.wgsl.contains("^ 15u"), "expected row_mirror ^ 15u:\n{}", out.wgsl);
}

#[test]
fn dpp16_row_shl_shr_ror_wave_shifts_and_bcast_honor_bound_ctrl_and_masks() {
    // Exercises:
    // - ROW_SHL:1 with bound_ctrl=1 (zeroes OOB lanes)
    // - ROW_SHR:2 with bound_ctrl=0 (preserves prior vdst on OOB lanes)
    // - ROW_ROR:3
    // - WAVE_SHL1 / WAVE_ROL1 / WAVE_SHR1 / WAVE_ROR1
    // - ROW_BCAST15 with bound_ctrl=0, row_mask=0xA, bank_mask=0xC, abs/neg
    // - ROW_BCAST31 with bound_ctrl=1
    // - ROW_SHARE:5 and ROW_XMASK:3
    let mut words = vec![
        enc_vop1(0x06, 1, 256), // v1 = f32(v0)
        enc_vop1(0x06, 2, 256), // v2 = f32(v0)
        enc_vop1(0x01, 3, 256), // v3 = v0
        // ROW_SHL:1, bound_ctrl=1
        enc_vop2(0x03, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x101, false, true, false, false, 0xF, 0xF),
        // ROW_SHR:2, bound_ctrl=0
        enc_vop2(0x03, 2, 0xFA, 2),
        enc_dpp16_word(2, 0x112, false, false, false, false, 0xF, 0xF),
        // ROW_ROR:3
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x123, false, false, false, false, 0xF, 0xF),
        // WAVE_SHL1 (0x130) bound_ctrl=1
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x130, false, true, false, false, 0xF, 0xF),
        // WAVE_ROL1 (0x134)
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x134, false, false, false, false, 0xF, 0xF),
        // WAVE_SHR1 (0x138) bound_ctrl=0
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x138, false, false, false, false, 0xF, 0xF),
        // WAVE_ROR1 (0x13C)
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x13C, false, false, false, false, 0xF, 0xF),
        // ROW_BCAST15 (0x142) with bound_ctrl=0, row_mask=0xA, bank_mask=0xC, abs/neg
        enc_vop1(0x01, 4, 0xFA),
        enc_dpp16_word(2, 0x142, false, false, true, true, 0xC, 0xA),
        // ROW_BCAST31 (0x143) with bound_ctrl=1
        enc_vop2(0x03, 5, 0xFA, 1),
        enc_dpp16_word(1, 0x143, false, true, false, false, 0xF, 0xF),
        // ROW_SHARE:5 (0x155) and ROW_XMASK:3 (0x163)
        enc_vop2(0x1C, 6, 0xFA, 3),
        enc_dpp16_word(3, 0x155, false, false, false, false, 0xF, 0xF),
        enc_vop2(0x1C, 6, 0xFA, 6),
        enc_dpp16_word(6, 0x163, false, false, false, false, 0xF, 0xF),
    ];
    for (i, reg) in [1u8, 2, 3, 4, 5, 6].into_iter().enumerate() {
        words.extend_from_slice(&enc_ds(0x0D, (i * 4) as u8, 0, 0, reg, 0, 0));
    }
    words.push(enc_sopp(0x01, 0));

    for is_wave32 in [false, true] {
        let mut prog = Vec::with_capacity(words.len() + 1);
        if is_wave32 {
            // `s_mov_b32 exec_lo, -1` triggers Wave32 program detection while keeping exec_mask = 1u.
            prog.push(enc_sop1(0x03, 126, 193));
        }
        prog.extend_from_slice(&words);
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&prog), &lds_compute_opts([64, 1, 1]))
            .expect("DPP16 shifts/bcast/masks under WorkgroupLds must translate");
        assert!(!out.uses_subgroups);
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        validate_baseline_wgsl_roundtrip(&out.wgsl);

        assert!(
            out.wgsl.contains("pg6_wave_lds"),
            "expected pg6_wave_lds (wave32={is_wave32}):\n{}",
            out.wgsl
        );
        assert_eq!(
            out.wgsl.matches("workgroupBarrier()").count(),
            22,
            "expected 22 barriers for 11 DPP16 ops (wave32={is_wave32}):\n{}",
            out.wgsl
        );
        // ROW_BCAST15 row_mask=0xA (10u) and bank_mask=0xC (12u) must both be enforced!
        assert!(
            out.wgsl.contains("10u") && out.wgsl.contains("12u"),
            "expected row_mask=10u and bank_mask=12u in WorkgroupLds mode (wave32={is_wave32}):\n{}",
            out.wgsl
        );
        // Wave32 uses lane mask 31u; Wave64 uses lane mask 63u.
        let expected_lane_mask = if is_wave32 { "31u" } else { "63u" };
        assert!(
            out.wgsl.contains(expected_lane_mask),
            "expected wave lane mask {expected_lane_mask} (wave32={is_wave32}):\n{}",
            out.wgsl
        );
    }
}

#[test]
fn dpp8_and_dpp8fi_lower_via_pg6_wave_lds_and_honor_fetch_inactive() {
    // 1. Plain DPP8 (0xE9) with all lanes active (`exec_known_one == true`): 2 barriers.
    let mut basic_words = vec![
        enc_vop1(0x01, 1, 256), // v1 = v0
        enc_vop2(0x1C, 2, 0xE9, 1),
        enc_dpp8_word(1, [7, 6, 5, 4, 3, 2, 1, 0]),
    ];
    basic_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    basic_words.push(enc_sopp(0x01, 0));

    let basic_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&basic_words),
        &lds_compute_opts([64, 1, 1]),
    )
    .expect("DPP8 under WorkgroupLds must translate");
    assert!(!basic_out.uses_subgroups);
    assert_eq!(basic_out.unsupported_op_count, 0);
    validate_baseline_wgsl_roundtrip(&basic_out.wgsl);
    assert!(basic_out.wgsl.contains("pg6_wave_lds"));
    assert_eq!(
        basic_out.wgsl.matches("workgroupBarrier()").count(),
        2,
        "DPP8 with exec_known_one should emit exactly 2 barriers:\n{}",
        basic_out.wgsl
    );

    // 2. Narrowed `exec_mask` via `v_cmpx_lt_u32`:
    //    - DPP8 (`0xE9`, fi=0): must also exchange `exec_mask` via pg6_wave_lds (4 barriers)
    //      so inactive source lanes return `0u`.
    //    - DPP8FI (`0xEA`, fi=1): fetches inactive lanes directly (2 barriers).
    for (src0, expected_barriers) in [(0xE9u16, 4usize), (0xEAu16, 2usize)] {
        let mut words = Vec::new();
        words.push(enc_vop1(0x01, 1, 256)); // v1 = v0
        words.extend_from_slice(&enc_vop3_opsel(0x0D1, 0, 256, 128 + 16, 0, 0)); // v_cmpx_lt_u32 exec, v0, 16
        words.push(enc_vop2(0x1C, 2, src0, 1));
        words.push(enc_dpp8_word(1, [1, 2, 3, 4, 5, 6, 7, 0]));
        words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([64, 1, 1]))
            .expect("DPP8/DPP8FI with narrowed exec_mask must translate");
        assert!(!out.uses_subgroups);
        assert_eq!(out.unsupported_op_count, 0);
        validate_baseline_wgsl_roundtrip(&out.wgsl);
        assert_eq!(
            out.wgsl.matches("workgroupBarrier()").count(),
            expected_barriers,
            "src0=0x{src0:X} expected {expected_barriers} barriers:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn vopc_dpp_preserves_vcc_and_exec_under_workgroup_lds_mode() {
    // 1. `v_cmp_lt_f32 vcc, dpp(v1), v1` with `QUAD_PERM ^1, row_mask=0x5`
    let mut cmp_words = Vec::new();
    cmp_words.push(enc_vopc(0xC4, 256, 0)); // initial vcc
    cmp_words.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    cmp_words.push(enc_vopc(0x01, 0xFA, 1)); // v_cmp_lt_f32 vcc, dpp(v1), v1
    cmp_words.push(enc_dpp16_word(1, 0x0B1, false, true, false, false, 0xF, 0x5));
    cmp_words.push(enc_vop2(0x01, 2, 128 + 1, 1)); // v_cndmask_b32 v2, 1, v1, vcc
    cmp_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    cmp_words.push(enc_sopp(0x01, 0));

    let cmp_out =
        translate_rdna2_to_wgsl(&words_to_bytes(&cmp_words), &lds_compute_opts([64, 1, 1]))
            .expect("VOPC v_cmp DPP under WorkgroupLds must translate");
    assert!(!cmp_out.uses_subgroups);
    assert_eq!(cmp_out.unsupported_op_count, 0);
    validate_baseline_wgsl_roundtrip(&cmp_out.wgsl);
    assert!(
        cmp_out.wgsl.contains("pg6_wave_lds")
            && cmp_out.wgsl.contains("workgroupBarrier()")
            && cmp_out.wgsl.contains("5u")
            && cmp_out.wgsl.contains("select("),
        "VOPC v_cmp DPP under WorkgroupLds must use pg6_wave_lds + row_mask=5u + select():\n{}",
        cmp_out.wgsl
    );

    // 2. `v_cmpx_lt_f32 exec, dpp(v1), v1` with `ROW_SHL:1, bound_ctrl=0, row_mask=0x5, bank_mask=0xA`
    let mut cmpx_words = Vec::new();
    cmpx_words.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    cmpx_words.push(enc_vopc(0x11, 0xFA, 1)); // v_cmpx_lt_f32 exec, dpp(v1), v1
    cmpx_words.push(enc_dpp16_word(1, 0x101, false, false, false, false, 0xA, 0x5));
    cmpx_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    cmpx_words.push(enc_sopp(0x01, 0));

    let cmpx_out =
        translate_rdna2_to_wgsl(&words_to_bytes(&cmpx_words), &lds_compute_opts([64, 1, 1]))
            .expect("VOPC v_cmpx DPP under WorkgroupLds must translate");
    assert!(!cmpx_out.uses_subgroups);
    assert_eq!(cmpx_out.unsupported_op_count, 0);
    validate_baseline_wgsl_roundtrip(&cmpx_out.wgsl);
    assert!(
        cmpx_out.wgsl.contains("pg6_wave_lds")
            && cmpx_out.wgsl.contains("workgroupBarrier()")
            && cmpx_out.wgsl.contains("5u")
            && cmpx_out.wgsl.contains("10u")
            && cmpx_out.wgsl.contains("select(1u,")
            && cmpx_out.wgsl.contains("if ("),
        "VOPC v_cmpx DPP under WorkgroupLds must apply row_mask=5u, bank_mask=10u and preserve prior exec=1u:\n{}",
        cmpx_out.wgsl
    );

    // 3. `v_cmp_lt_u32 vcc, dpp8(v0), v0`
    let mut dpp8_cmp_words = Vec::new();
    dpp8_cmp_words.push(enc_vopc(0xC1, 0xE9, 0));
    dpp8_cmp_words.push(enc_dpp8_word(0, [1, 0, 3, 2, 5, 4, 7, 6]));
    dpp8_cmp_words.push(enc_vop2(0x01, 2, 128 + 1, 0));
    dpp8_cmp_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    dpp8_cmp_words.push(enc_sopp(0x01, 0));

    let dpp8_cmp_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&dpp8_cmp_words),
        &lds_compute_opts([64, 1, 1]),
    )
    .expect("VOPC DPP8 under WorkgroupLds must translate");
    assert!(!dpp8_cmp_out.uses_subgroups);
    assert_eq!(dpp8_cmp_out.unsupported_op_count, 0);
    validate_baseline_wgsl_roundtrip(&dpp8_cmp_out.wgsl);
    assert!(
        dpp8_cmp_out.wgsl.contains("pg6_wave_lds")
            && dpp8_cmp_out.wgsl.contains("workgroupBarrier()"),
        "VOPC DPP8 must lower through pg6_wave_lds:\n{}",
        dpp8_cmp_out.wgsl
    );
}

#[test]
fn dpp_inside_nonuniform_if_never_emits_workgroup_barrier() {
    // Lane-divergent `if` (`v_cmp_lt_u32 vcc, v0, 8; s_cbranch_vccz +skip`) wrapping a DPP16 op:
    // WGSL uniformity forbids `workgroupBarrier()` inside non-uniform branches!
    let mut words = Vec::new();
    words.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    words.push(enc_vopc(0xC1, 256, 0)); // v_cmp_lt_u32 vcc, v0, v0 (non-uniform vcc)
    // s_cbranch_vccz +4 dwords (skips 2-dword DPP16 + 2-dword ds_write)
    words.push(enc_sopp(0x06, 4));
    words.push(enc_vop2(0x03, 1, 0xFA, 1));
    words.push(enc_dpp16_word(1, 0x0B1, false, false, false, false, 0xF, 0xF));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([64, 1, 1]))
        .expect("DPP16 inside non-uniform if must translate cleanly");
    assert!(!out.uses_subgroups);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    validate_baseline_wgsl_roundtrip(&out.wgsl);
    assert!(
        !out.wgsl.contains("workgroupBarrier()"),
        "DPP16 inside non-uniform `if` must NEVER emit workgroupBarrier():\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("pg6_wave_lds"),
        "DPP16 inside non-uniform `if` must not allocate unused pg6_wave_lds:\n{}",
        out.wgsl
    );

    // 2. DPP16 after a non-uniform early return (`v_cmp_lt_u32; s_cbranch_vccz +1; s_endpgm`):
    //    `cf_nonuniform_return` must also block `workgroupBarrier()` after the early exit.
    let mut early_ret = Vec::new();
    early_ret.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    early_ret.push(enc_vopc(0xC1, 256, 0)); // non-uniform vcc
    early_ret.push(enc_sopp(0x06, 1)); // s_cbranch_vccz +1 (skip s_endpgm)
    early_ret.push(enc_sopp(0x01, 0)); // non-uniform early return
    early_ret.push(enc_vop2(0x03, 1, 0xFA, 1));
    early_ret.push(enc_dpp16_word(1, 0x0B1, false, false, false, false, 0xF, 0xF));
    early_ret.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    early_ret.push(enc_sopp(0x01, 0));

    let ret_out =
        translate_rdna2_to_wgsl(&words_to_bytes(&early_ret), &lds_compute_opts([64, 1, 1]))
            .expect("DPP16 after non-uniform early return must translate cleanly");
    assert!(!ret_out.uses_subgroups);
    assert!(ret_out.naga_validated);
    assert_eq!(ret_out.unsupported_op_count, 0);
    validate_baseline_wgsl_roundtrip(&ret_out.wgsl);
    assert!(
        !ret_out.wgsl.contains("workgroupBarrier()"),
        "DPP16 after non-uniform early return must NEVER emit workgroupBarrier():\n{}",
        ret_out.wgsl
    );
}

#[test]
fn dpp16_in_mesh_shader_uses_pg6_wave_lds_with_local_invocation_index() {
    // Mesh-to-Compute shader (`s_sendmsg(GS_ALLOC_REQ)` + `EXP POS0` + `EXP PRIM`)
    // performing a DPP16 `QUAD_PERM ^1` under `WaveEmulMode::WorkgroupLds`:
    // verifies `@builtin(local_invocation_index)` routes cleanly through `pg6_wave_lds`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 128 + 3)); // s_mov_b32 m0, 3 (small vert/prim alloc)
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    words.push(enc_vop2(0x03, 1, 0xFA, 1));
    words.push(enc_dpp16_word(1, 0x0B1, false, false, false, false, 0xF, 0xF));
    words.extend_from_slice(&enc_exp(12, 0xF, false, [1, 1, 1, 1])); // EXP POS0
    words.extend_from_slice(&enc_exp(20, 0x1, true, [0, 0, 0, 0])); // EXP PRIM
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Auto,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            workgroup_size: [64, 1, 1],
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("Mesh shader with DPP16 under WorkgroupLds must translate");
    assert!(out.mesh_output.is_some(), "expected mesh_output:\n{}", out.wgsl);
    assert!(!out.uses_subgroups);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("pg6_wave_lds")
            && out.wgsl.contains("workgroupBarrier()")
            && out.wgsl.contains("local_idx"),
        "Mesh DPP16 under WorkgroupLds must use pg6_wave_lds + workgroupBarrier() + local_idx:\n{}",
        out.wgsl
    );
    validate_baseline_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn dpp_workgroup_lds_supports_2d_multiwave_partial_wave_shared_lds_and_32kib_guard() {
    // 1. 2D `[8, 8, 1]` and multi-wave `[256, 1, 1]` compute workgroups.
    let mut dpp_words = vec![
        enc_vop1(0x06, 1, 256),
        enc_vop2(0x13, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x0B1, false, false, false, false, 0xF, 0xF),
        enc_vop2(0x14, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x140, false, false, false, false, 0xF, 0xF),
    ];
    dpp_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    dpp_words.push(enc_sopp(0x01, 0));

    for wg in [[8, 8, 1], [256, 1, 1], [16, 1, 1]] {
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&dpp_words), &lds_compute_opts(wg))
            .expect("DPP16 with 2D/multi-wave/partial-wave workgroup must translate");
        assert!(!out.uses_subgroups);
        assert_eq!(out.unsupported_op_count, 0);
        validate_baseline_wgsl_roundtrip(&out.wgsl);
        assert!(out.wgsl.contains("pg6_wave_lds"), "wg={wg:?}:\n{}", out.wgsl);
        assert_eq!(
            out.wgsl.matches("workgroupBarrier()").count(),
            4,
            "wg={wg:?}:\n{}",
            out.wgsl
        );
        if wg == [16, 1, 1] {
            assert!(
                out.wgsl.contains("< 16u"),
                "partial-wave [16, 1, 1] must bounds-check src_lane < 16u:\n{}",
                out.wgsl
            );
        }
    }

    // 2. Compute shader mixing `ds_swizzle_b32` and DPP16 shares a single `pg6_wave_lds` global.
    let mut mixed_words = vec![enc_vop1(0x01, 1, 256)];
    mixed_words.extend_from_slice(&enc_ds(0x35, 0x1F, 0x04, 1, 0, 0, 2)); // ds_swizzle XOR 1
    mixed_words.push(enc_vop2(0x1C, 3, 0xFA, 2));
    mixed_words.push(enc_dpp16_word(2, 0x140, false, false, false, false, 0xF, 0xF));
    mixed_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 3, 0, 0));
    mixed_words.push(enc_sopp(0x01, 0));

    let mixed_out =
        translate_rdna2_to_wgsl(&words_to_bytes(&mixed_words), &lds_compute_opts([64, 1, 1]))
            .expect("mixed ds_swizzle + DPP16 must translate");
    assert_eq!(
        mixed_out.wgsl.matches("var<workgroup> pg6_wave_lds").count(),
        1,
        "mixed ds_swizzle + DPP16 must declare pg6_wave_lds exactly once:\n{}",
        mixed_out.wgsl
    );
    validate_baseline_wgsl_roundtrip(&mixed_out.wgsl);

    // 3. Extended 32 KiB `lds` (`array<u32, 8192>`) guard: do not exceed 32 KiB by adding `pg6_wave_lds`.
    let mut large_lds_words = vec![
        enc_vop1(0x01, 8, 256),
        enc_vop1(0x01, 9, 256),
        enc_vop1(0x01, 10, 256),
        enc_vop1(0x01, 11, 256),
        enc_vop2(0x1C, 8, 0xFA, 8),
        enc_dpp16_word(8, 0x0B1, false, false, false, false, 0xF, 0xF),
    ];
    // ds_write_b128 (0xDF) at offset 0x4010 (16400 bytes -> 32 KiB extended `lds`)
    large_lds_words.extend_from_slice(&enc_ds(0xDF, 0x10, 0x40, 0, 8, 0, 0));
    large_lds_words.push(enc_sopp(0x01, 0));

    let large_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&large_lds_words),
        &lds_compute_opts([64, 1, 1]),
    )
    .expect("extended 32 KiB LDS + DPP16 must translate cleanly");
    assert!(large_out.wgsl.contains("array<u32, 8192>"), "{}", large_out.wgsl);
    assert!(
        !large_out.wgsl.contains("pg6_wave_lds"),
        "extended 32 KiB LDS shader must not append extra pg6_wave_lds:\n{}",
        large_out.wgsl
    );
    validate_baseline_wgsl_roundtrip(&large_out.wgsl);
}

#[test]
fn dpp_in_fragment_and_vertex_without_subgroups_never_emits_workgroup_lds_or_barriers() {
    // 1. Fragment stage under WaveEmulMode::WorkgroupLds: `var<workgroup>` is illegal in WGSL!
    let mut frag_words = vec![
        enc_vop2(0x13, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x0B1, false, false, false, false, 0xF, 0xF),
        enc_vop2(0x03, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x101, false, true, false, false, 0xA, 0x5),
        enc_vop2(0x1C, 1, 0xE9, 1),
        enc_dpp8_word(1, [7, 6, 5, 4, 3, 2, 1, 0]),
    ];
    frag_words.extend_from_slice(&enc_exp(0, 0xF, true, [1, 1, 1, 1])); // EXP MRT0
    frag_words.push(enc_sopp(0x01, 0));

    let frag_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&frag_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("fragment DPP under WorkgroupLds must translate without var<workgroup>");
    assert!(!frag_out.uses_subgroups);
    assert!(frag_out.naga_validated);
    assert_eq!(frag_out.unsupported_op_count, 0);
    assert!(
        !frag_out.wgsl.contains("var<workgroup>")
            && !frag_out.wgsl.contains("pg6_wave_lds")
            && !frag_out.wgsl.contains("workgroupBarrier"),
        "fragment shader must NEVER emit var<workgroup> or workgroupBarrier:\n{}",
        frag_out.wgsl
    );
    validate_baseline_wgsl_roundtrip(&frag_out.wgsl);

    // 2. Vertex stage under both WorkgroupLds and Subgroups (WebGPU forbids subgroups & workgroup in VS).
    let mut vs_words = vec![
        enc_vop2(0x1C, 1, 0xFA, 0),
        enc_dpp16_word(0, 0x0B1, false, false, false, false, 0xF, 0xF),
    ];
    vs_words.extend_from_slice(&enc_exp(12, 0xF, true, [1, 1, 1, 1])); // EXP POS0
    vs_words.push(enc_sopp(0x01, 0));

    for mode in [WaveEmulMode::WorkgroupLds, WaveEmulMode::Subgroups] {
        let vs_out = translate_rdna2_to_wgsl(
            &words_to_bytes(&vs_words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Vertex,
                wave_emul_mode: mode,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("vertex DPP must translate without var<workgroup> or subgroups");
        assert!(!vs_out.uses_subgroups);
        assert!(vs_out.naga_validated);
        assert_eq!(vs_out.unsupported_op_count, 0);
        assert!(
            !vs_out.wgsl.contains("var<workgroup>")
                && !vs_out.wgsl.contains("pg6_wave_lds")
                && !vs_out.wgsl.contains("workgroupBarrier"),
            "vertex shader (mode={mode:?}) must NEVER emit var<workgroup> or workgroupBarrier:\n{}",
            vs_out.wgsl
        );
        validate_baseline_wgsl_roundtrip(&vs_out.wgsl);
    }
}
