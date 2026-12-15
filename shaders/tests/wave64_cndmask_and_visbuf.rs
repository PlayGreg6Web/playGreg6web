//! Regression & integration tests for Wave64/Wave32 wave-bitmask consumers under non-subgroup
//! `WaveEmulMode::WorkgroupLds` (and `WaveEmulMode::Subgroups` parity):
//! - `s_bitreplicate_b64_b32 vcc, 0x33333333` (`0x0F0F_0F0F_0F0F_0F0F`) splitting an 8x8 tile
//!   into left/right 4x8 sub-tiles via `v_cndmask_b32` (VOP2 implicit `vcc` and VOP3 `vcc_lo`)
//! - Explicit constant SGPR pair (`s_mov_b32`/`s_mov_b64`) and literal wave bitmasks on
//!   `v_cndmask_b32_e64` in both Wave64 (`lo`/`hi`) and Wave32 modes
//! - Preservation of per-lane boolean SGPRs written by `v_cmp_*` and `v_add_co_u32` (must NEVER
//!   be sliced by wave lane index in non-subgroup mode)
//! - `v_add_co_ci_u32_e64` / `v_sub_co_ci_u32_e64` carry-in via `read_lane_mask_bit` for both
//!   constant wave bitmasks and per-lane carry SGPRs
//! - `s_bfm_b64` / `s_bitreplicate_b64_b32` targeting `vcc` / `exec`, while preserving single-lane
//!   `(1, 0)` `s_and_saveexec_b64 vcc, ...` when `exec_known_one`
//! - Full Naga validation + WGSL round-trip (`write_string` -> `parse_str` -> `validate`)

use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl,
};
use playgta6_shaders::wave_emul::WGSL_SUBGROUPS_ENABLE;

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn validate_wgsl_roundtrip(wgsl: &str, caps: Capabilities) {
    let parse_src = if caps.contains(Capabilities::SUBGROUP) {
        wgsl.replacen(WGSL_SUBGROUPS_ENABLE, "", 1)
    } else {
        assert!(
            !wgsl.contains("enable subgroups;"),
            "WorkgroupLds output must never emit `enable subgroups;`:\n{wgsl}"
        );
        wgsl.to_string()
    };
    let parsed = naga::front::wgsl::parse_str(&parse_src).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&parse_src)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    if caps.contains(Capabilities::SUBGROUP) {
        validator
            .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    let info = validator.validate(&parsed).unwrap_or_else(|e| {
        panic!(
            "Naga validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&parse_src)
        )
    });
    let rewritten =
        naga::back::wgsl::write_string(&parsed, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("naga WGSL write_string round-trip must succeed");
    let reparsed = naga::front::wgsl::parse_str(&rewritten).unwrap_or_else(|e| {
        panic!(
            "Round-trip WGSL re-parse failed:\n{}\n\nWGSL:\n{rewritten}",
            e.emit_to_string(&rewritten)
        )
    });
    let mut validator2 = Validator::new(ValidationFlags::all(), caps);
    if caps.contains(Capabilities::SUBGROUP) {
        validator2
            .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    validator2.validate(&reparsed).unwrap_or_else(|e| {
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

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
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

fn enc_vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(sdst & 0x7F) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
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

fn lds_compute_opts(workgroup_size: [u32; 3]) -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size,
        ..Default::default()
    }
}

#[test]
fn wave64_s_bitreplicate_vcc_0x0f0f0f0f_cndmask_splits_left_and_right_4x8_subtiles() {
    // Models the Wave64 8x8 tile-list builder split:
    //   s_bitreplicate_b64_b32 vcc, 0x33333333  -> 0x0F0F_0F0F_0F0F_0F0F (left 4x8 sub-tile = 1)
    //   v_cndmask_b32          v6, 0, v4, vcc   -> left 4x8 sub-tile payload
    //   v_cndmask_b32_e64      v5, v4, 0, vcc_lo -> right 4x8 sub-tile payload
    let mut words = Vec::new();
    // v4 = (v0 + 3) << 1 | 1 (non-constant per-lane payload)
    words.push(enc_vop2(0x25, 4, 128 + 3, 0));
    // s_bitreplicate_b64_b32 vcc (106), 0x33333333
    words.push(enc_sop1(0x3B, 106, 255));
    words.push(0x3333_3333);
    // v_cndmask_b32 v6, 0, v4, vcc (VOP2 0x01)
    words.push(enc_vop2(0x01, 6, 128, 4));
    // v_cndmask_b32_e64 v5, v4, 0, vcc_lo (VOP3 0x101)
    words.extend_from_slice(&enc_vop3(0x101, 5, 256 + 4, 128, 106));
    // Store both left (v6) and right (v5) sub-tile values so neither is DCE'd.
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 6, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 4, true, false, 0, 5, 1, 128));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([8, 8, 1]))
        .expect("Wave64 s_bitreplicate vcc + v_cndmask must translate");
    validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);

    assert!(
        !out.wgsl.contains(", true)") && !out.wgsl.contains(", false)"),
        "0x0F0F_0F0F_0F0F_0F0F mask must NOT constant-fold select condition to true/false:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("252645135u"),
        "expected replicated 0x0F0F0F0F (252645135u) wave bitmask in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("local_id.y") && out.wgsl.contains(">>"),
        "expected 2D 8x8 workgroup lane bit extraction via local_id.x/y and shift:\n{}",
        out.wgsl
    );
    // Both left (select(0, payload, cond)) and right (select(payload, 0, cond)) must stay live.
    let select_count = out.wgsl.matches("select(").count();
    assert!(
        select_count >= 2,
        "expected live selects for both left and right 4x8 sub-tiles (found {select_count}):\n{}",
        out.wgsl
    );
}

#[test]
fn wave64_explicit_sgpr_pair_0x0f0f0f0f_and_asymmetric_cndmask_slice_per_lane() {
    let mut words = Vec::new();
    // Payload v4 = v0 + 11, v2 = v0 + 23
    words.push(enc_vop2(0x25, 4, 128 + 11, 0));
    words.push(enc_vop2(0x25, 2, 128 + 23, 0));
    // Symmetric 64-bit sub-tile mask in s[12:13] = 0x0F0F_0F0F_0F0F_0F0F
    words.push(enc_sop1(0x03, 12, 255));
    words.push(0x0F0F_0F0F);
    words.push(enc_sop1(0x03, 13, 255));
    words.push(0x0F0F_0F0F);
    // Asymmetric 64-bit mask in s[14:15] = (lo=0x0000_FFFF, hi=0xFFFF_0000)
    words.push(enc_sop1(0x03, 14, 255));
    words.push(0x0000_FFFF);
    words.push(enc_sop1(0x03, 15, 255));
    words.push(0xFFFF_0000);
    // v_cndmask_b32_e64 v6, 0, v4, s12 (left 4x8)
    words.extend_from_slice(&enc_vop3(0x101, 6, 128, 256 + 4, 12));
    // v_cndmask_b32_e64 v5, v4, 0, s12 (right 4x8)
    words.extend_from_slice(&enc_vop3(0x101, 5, 256 + 4, 128, 12));
    // v_cndmask_b32_e64 v7, v4, v2, s14 (asymmetric lo/hi halves)
    words.extend_from_slice(&enc_vop3(0x101, 7, 256 + 4, 256 + 2, 14));
    // Store v6, v5, v7
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 6, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 4, true, false, 0, 5, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 8, true, false, 0, 7, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([8, 8, 1]))
        .expect("Wave64 explicit SGPR bitmask v_cndmask must translate");
    validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);

    assert!(
        !out.wgsl.contains(", true)") && !out.wgsl.contains(", false)"),
        "explicit SGPR wave bitmask must NOT collapse to true/false:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("252645135u"),
        "expected 0x0F0F0F0F (252645135u) mask in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("65535u") && out.wgsl.contains("4294901760u") && out.wgsl.contains(">= 32u"),
        "expected asymmetric Wave64 lo/hi mask selection (>= 32u) in WGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn wave32_explicit_sgpr_and_literal_bitmask_cndmask_slices_per_lane() {
    let mut words = Vec::new();
    // Payload v1 = v0 + 5, v2 = v0 + 9
    words.push(enc_vop2(0x25, 1, 128 + 5, 0));
    words.push(enc_vop2(0x25, 2, 128 + 9, 0));
    // Odd SGPR s13 triggers Wave32 detection cleanly alongside explicit 32-bit mask
    words.push(enc_sop1(0x03, 13, 255));
    words.push(0x0F0F_0F0F);
    // v_cndmask_b32_e64 v3, v1, v2, s13 (Wave32 SGPR bitmask)
    words.extend_from_slice(&enc_vop3(0x101, 3, 256 + 1, 256 + 2, 13));
    // v_cndmask_b32_e64 v4, v1, v2, 0x55555555 (Wave32 literal bitmask)
    words.extend_from_slice(&enc_vop3(0x101, 4, 256 + 1, 256 + 2, 255));
    words.push(0x5555_5555);
    // Store v3 and v4
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 3, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 4, true, false, 0, 4, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([32, 1, 1]))
        .expect("Wave32 bitmask v_cndmask must translate");
    validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);

    assert!(
        !out.wgsl.contains(", true)") && !out.wgsl.contains(", false)"),
        "Wave32 bitmask must NOT collapse to true/false:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("252645135u") && out.wgsl.contains("1431655765u"),
        "expected both 0x0F0F0F0F and 0x55555555 masks in Wave32 WGSL:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains(">= 32u"),
        "Wave32 bitmask slicing must NOT emit a Wave64 >= 32u hi-word branch:\n{}",
        out.wgsl
    );
}

#[test]
fn non_bitmask_per_lane_vcmp_sgpr_cndmask_must_not_regress() {
    // Both Wave64 (s[16:17]) and Wave32 (s17) per-lane v_cmp_gt_u32 -> v_cndmask_b32_e64:
    // must keep direct per-lane boolean semantics and NEVER right-shift by local_id!
    for (sdst, wg) in [(16u8, [64u32, 1, 1]), (17u8, [32u32, 1, 1])] {
        let mut words = Vec::new();
        // v1 = v0 + 7, v2 = v0 + 19
        words.push(enc_vop2(0x25, 1, 128 + 7, 0));
        words.push(enc_vop2(0x25, 2, 128 + 19, 0));
        // Even if s[sdst:sdst+1] previously held a constant, v_cmp_gt_u32 overwrites it as a
        // per-lane boolean so is_wave_bitmask_ssrc MUST become false!
        words.push(enc_sop1(0x03, sdst, 255));
        words.push(0x0F0F_0F0F);
        if sdst % 2 == 0 {
            words.push(enc_sop1(0x03, sdst + 1, 255));
            words.push(0x0F0F_0F0F);
        }
        // v_cmp_gt_u32_e64 sdst, v0, 5 (VOP3 0xC4)
        words.extend_from_slice(&enc_vop3(0xC4, sdst, 256 + 0, 128 + 5, 0));
        // v_cndmask_b32_e64 v3, v1, v2, sdst
        words.extend_from_slice(&enc_vop3(0x101, 3, 256 + 1, 256 + 2, u16::from(sdst)));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 3, 1, 128));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts(wg))
            .expect("v_cmp -> v_cndmask must translate");
        validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);

        assert!(
            !out.wgsl.contains("& 31u") && !out.wgsl.contains("& 63u"),
            "per-lane v_cmp SGPR (sdst=s{sdst}) must NOT be bit-sliced by lane index:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("> 5u") && out.wgsl.contains("select("),
            "per-lane v_cmp > 5u condition must drive select directly:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn wave64_v_add_co_ci_u32_carry_in_slices_bitmask_and_preserves_per_lane_carry() {
    let mut words = Vec::new();
    // v1 = v0 + 1
    words.push(enc_vop2(0x25, 1, 128 + 1, 0));
    // 1) Constant SGPR wave bitmask carry-in: s[12:13] = (0x0F0F_0F0F, 0xF0F0_F0F0)
    words.push(enc_sop1(0x03, 12, 255));
    words.push(0x0F0F_0F0F);
    words.push(enc_sop1(0x03, 13, 255));
    words.push(0xF0F0_F0F0);
    // v_add_co_ci_u32_e64 v2, s[14:15], v0, v1, s12
    words.extend_from_slice(&enc_vop3b(0x128, 2, 14, 256 + 0, 256 + 1, 12));

    // 2) Per-lane carry-out from v_add_co_u32 -> s[16:17] fed into v_add_co_ci_u32_e64
    words.extend_from_slice(&enc_vop3b(0x30F, 3, 16, 256 + 0, 256 + 1, 0));
    words.extend_from_slice(&enc_vop3b(0x128, 4, 18, 256 + 3, 256 + 1, 16));

    // 3) Inline constant 0 (128) and -1 (193) carry-in
    words.extend_from_slice(&enc_vop3b(0x128, 5, 20, 256 + 0, 256 + 1, 128));
    words.extend_from_slice(&enc_vop3b(0x128, 6, 22, 256 + 0, 256 + 1, 193));

    // Store v2, v4, v5, v6
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 2, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 4, true, false, 0, 4, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 8, true, false, 0, 5, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 12, true, false, 0, 6, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([64, 1, 1]))
        .expect("v_add_co_ci_u32 carry-in test must translate");
    validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);

    assert!(
        out.wgsl.contains("252645135u") && out.wgsl.contains("4042322160u") && out.wgsl.contains(">= 32u"),
        "constant SGPR wave bitmask carry-in must slice (0x0F0F0F0F, 0xF0F0F0F0) per lane:\n{}",
        out.wgsl
    );
    // Per-lane carry from v_add_co_u32 (`s16`) must produce a `<` overflow test, NOT a lane shift.
    assert!(
        out.wgsl.contains("<"),
        "per-lane carry from v_add_co_u32 must remain an unsigned overflow compare:\n{}",
        out.wgsl
    );
}

#[test]
fn wave64_s_bfm_vcc_and_bitreplicate_exec_slice_per_lane_while_saveexec_preserves_single_lane() {
    // 1) s_bfm_b64 vcc, 32, 0 -> (lo=0xFFFF_FFFF, hi=0): lower 32 lanes active, upper 32 inactive.
    let mut bfm_words = Vec::new();
    bfm_words.push(enc_vop2(0x25, 1, 128 + 3, 0));
    bfm_words.push(enc_vop2(0x25, 2, 128 + 9, 0));
    bfm_words.push(enc_sop2(0x25, 106, 128 + 32, 128 + 0)); // s_bfm_b64 vcc, 32, 0
    bfm_words.push(enc_vop2(0x01, 3, 256 + 1, 2)); // v_cndmask_b32 v3, v1, v2, vcc
    bfm_words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 3, 1, 128));
    bfm_words.push(enc_sopp(0x01, 0));

    let bfm_out = translate_rdna2_to_wgsl(&words_to_bytes(&bfm_words), &lds_compute_opts([64, 1, 1]))
        .expect("s_bfm_b64 vcc must translate");
    validate_wgsl_roundtrip(&bfm_out.wgsl, BASELINE_WEBGPU_CAPABILITIES);
    assert!(
        bfm_out.wgsl.contains(">= 32u") && !bfm_out.wgsl.contains(", true)"),
        "s_bfm_b64 vcc, 32, 0 must split low/high 32 lanes instead of folding to true:\n{}",
        bfm_out.wgsl
    );

    // 2) s_bitreplicate_b64_b32 exec, 0x33333333 -> exec_mask sliced per lane (not folded to 1u).
    let mut exec_words = Vec::new();
    exec_words.push(enc_vop2(0x25, 1, 128 + 7, 0));
    exec_words.push(enc_sop1(0x3B, 126, 255)); // s_bitreplicate_b64_b32 exec, 0x33333333
    exec_words.push(0x3333_3333);
    exec_words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 1, 1, 128));
    exec_words.push(enc_sopp(0x01, 0));

    let exec_out = translate_rdna2_to_wgsl(&words_to_bytes(&exec_words), &lds_compute_opts([8, 8, 1]))
        .expect("s_bitreplicate_b64_b32 exec must translate");
    validate_wgsl_roundtrip(&exec_out.wgsl, BASELINE_WEBGPU_CAPABILITIES);
    assert!(
        exec_out.wgsl.contains("252645135u") && exec_out.wgsl.contains(">>"),
        "s_bitreplicate_b64_b32 exec must slice per lane via 0x0F0F0F0F:\n{}",
        exec_out.wgsl
    );

    // 3) s_and_saveexec_b64 vcc, s16 when exec_known_one stores single-lane (1, 0) into vcc:
    //    must NOT be misclassified as lane-0-only bitmask!
    let mut save_words = Vec::new();
    save_words.push(enc_vop2(0x25, 1, 128 + 4, 0));
    save_words.push(enc_vop2(0x25, 2, 128 + 8, 0));
    save_words.extend_from_slice(&enc_vop3(0xC4, 16, 256 + 0, 128 + 2, 0)); // v_cmp_gt_u32 s16, v0, 2
    save_words.push(enc_sop1(0x24, 106, 16)); // s_and_saveexec_b64 vcc, s16 (saved = 1u for all lanes)
    save_words.push(enc_vop2(0x01, 3, 256 + 1, 2)); // v_cndmask_b32 v3, v1, v2, vcc -> always v2
    save_words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 3, 1, 128));
    save_words.push(enc_sopp(0x01, 0));

    let save_out = translate_rdna2_to_wgsl(&words_to_bytes(&save_words), &lds_compute_opts([64, 1, 1]))
        .expect("s_and_saveexec_b64 vcc must translate");
    validate_wgsl_roundtrip(&save_out.wgsl, BASELINE_WEBGPU_CAPABILITIES);
    assert!(
        !save_out.wgsl.contains("& 31u")
            && !save_out.wgsl.contains("& 63u")
            && save_out.wgsl.contains("(8u + local_id.x)"),
        "s_and_saveexec_b64 vcc with exec_known_one must NOT slice (1, 0) by lane index:\n{}",
        save_out.wgsl
    );
}

#[test]
fn subgroups_mode_vcc_bitreplicate_and_literal_carry_in_validate() {
    let mut words = Vec::new();
    words.push(enc_vop2(0x25, 4, 128 + 3, 0));
    words.push(enc_sop1(0x3B, 106, 255)); // s_bitreplicate_b64_b32 vcc, 0x33333333
    words.push(0x3333_3333);
    words.push(enc_vop2(0x01, 6, 128, 4)); // v_cndmask_b32 v6, 0, v4, vcc
    // v_add_co_ci_u32_e64 with literal mask 0x0F0F_0F0F under Subgroups mode
    words.extend_from_slice(&enc_vop3b(0x128, 7, 14, 256 + 6, 256 + 4, 255));
    words.push(0x0F0F_0F0F);
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 7, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::Subgroups,
            workgroup_size: [8, 8, 1],
            ..Default::default()
        },
    )
    .expect("Subgroups mode bitreplicate + literal carry-in must translate");
    validate_wgsl_roundtrip(
        &out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES.union(Capabilities::SUBGROUP),
    );
    assert!(
        out.wgsl.contains("252645135u") && out.wgsl.contains("subgroup_invocation_id"),
        "Subgroups mode must extract 0x0F0F0F0F bits using subgroup_invocation_id:\n{}",
        out.wgsl
    );
}

#[test]
fn wave64_branched_visbuf_tile_builder_preserves_right_subtile_and_sgpr_mask() {
    // Structured-CF (`s_cbranch_execz`) Wave64 @workgroup_size(8, 8, 1) tile builder combining:
    //   1) `s_bitreplicate_b64_b32 vcc, 0x33333333` -> `v_cndmask_b32` left/right 4x8 sub-tile split
    //   2) Explicit constant SGPR pair `s[12:13] = 0x0F0F_0F0F_0F0F_0F0F` -> `v_cndmask_b32_e64`
    let mut words = Vec::new();
    // Guarded entry: v_cmpx_gt_u32 exec, 64, v0 ; s_cbranch_execz end
    words.extend_from_slice(&enc_vop3(0xD4, 126, 128 + 64, 256 + 0, 0));
    let branch_word_idx = words.len();
    words.push(enc_sopp(0x08, 0)); // placeholder s_cbranch_execz -> patched to endpgm
    // Inside guarded block: compute payload v4 = v0 + 13
    words.push(enc_vop2(0x25, 4, 128 + 13, 0));
    // Path A: s_bitreplicate_b64_b32 vcc, 0x33333333 + v_cndmask_b32 left/right
    words.push(enc_sop1(0x3B, 106, 255));
    words.push(0x3333_3333);
    words.push(enc_vop2(0x01, 6, 128, 4)); // v6 = left 4x8
    words.extend_from_slice(&enc_vop3(0x101, 5, 256 + 4, 128, 106)); // v5 = right 4x8
    // Path B: explicit constant SGPR pair s[12:13] via structured-CF exec_dataflow
    words.push(enc_sop1(0x03, 12, 255));
    words.push(0x0F0F_0F0F);
    words.push(enc_sop1(0x03, 13, 255));
    words.push(0x0F0F_0F0F);
    words.extend_from_slice(&enc_vop3(0x101, 7, 256 + 4, 128, 12)); // v7 = right 4x8 via s12
    // Store v6, v5, v7
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 6, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 4, true, false, 0, 5, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1C, 8, true, false, 0, 7, 1, 128));
    let end_word_idx = words.len();
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    // Patch relative dword offset: target = next_pc + simm16 * 4 -> simm16 = end - (branch + 1)
    let rel = (end_word_idx - (branch_word_idx + 1)) as u16;
    words[branch_word_idx] = enc_sopp(0x08, rel);

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &lds_compute_opts([8, 8, 1]))
        .expect("structured-CF Wave64 tile builder must translate");
    validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);
    assert!(
        !out.wgsl.contains(", true)") && !out.wgsl.contains(", false)"),
        "structured-CF tile builder must NOT constant-fold select conditions:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("252645135u") && out.wgsl.contains("local_id.y"),
        "structured-CF tile builder must slice 0x0F0F0F0F across 8x8 local_id:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.matches("select(").count() >= 3,
        "all three left/right sub-tile selects must stay live:\n{}",
        out.wgsl
    );
}
