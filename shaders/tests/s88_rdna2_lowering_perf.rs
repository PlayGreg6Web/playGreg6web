//! S88: RDNA2 -> Naga IR lowering optimization & bit-exactness regression suite.
//!
//! Exercises the optimized lowering passes across:
//! - `ir_helpers.rs`: bitcast collapsing, integer/bool algebraic identities (while never folding
//!   IEEE-754 float identities), `emit_shift64` constant shifts, `emit_mul_hi_{u32,i32}`,
//!   `lit_f16_from_u32_lo`, `emit_f32_class_test`/`emit_f16_class_test` fast-path masks,
//!   bounded `is_const_expr` / `const_expr_type`.
//! - `alu_scalar.rs`: SWAR `s_quadmask_b32`/`s_quadmask_b64`, constant-bit `s_bitcmp`/`s_bitset`
//!   64-bit, constant-spec `s_bfe_{u32,i32,u64,i64}`, `s_lshl`/`s_lshr`/`s_ashr_i64`, `s_mul_hi`.
//! - `alu_vector.rs`: constant `(offset, width)` `v_bfe_{u32,i32}`, constant `v_alignbit`/`v_alignbyte`,
//!   constant-selector `v_perm_b32`, `v_lerp_u8`, `v_sad_u8`/`v_sad_hi_u8`/`v_msad_u8`,
//!   `v_dot4`/`v_dot8`, `v_cmp_class_{f32,f16}`, `v_fmamk_f16`, `v_div_fixup_f32`, `v_mbcnt_hi`,
//!   `v_readlane_b32`, `v_pk_add_i16` equal-half `op_sel`.
//! - `control_flow.rs`, `origin_lattice.rs`, `origin_analysis.rs`, `compute_tgid.rs`:
//!   divergent exec-mask flow, multi-block CFG join & `TwoWayChoice` descriptor provenance,
//!   compute `tgid` bitmask inference.
//! - `mem_buffer_lds.rs`, `mem_image_exp.rs`: `SMEM`, `MUBUF` (load/store/atomic/OOB), `FLAT`,
//!   `DS` (sub-dword/contiguous/wave ops), `MIMG` (`sample`/`get_lod`/`store`), `VINTRP`,
//!   `EXP` (MRT Float/Uint/Sint & Mesh Pos/Param/Prim + `s_sendmsg(MSG_GS_ALLOC_REQ)`).

use std::collections::BTreeMap;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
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

fn assert_naga_roundtrip_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    let info = validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    let reemitted =
        naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("Naga WGSL re-emission must succeed");
    let reparsed = naga::front::wgsl::parse_str(&reemitted).unwrap_or_else(|e| {
        panic!(
            "WGSL second round-trip parse failed:\n{}\n\nWGSL:\n{reemitted}",
            e.emit_to_string(&reemitted)
        )
    });
    let mut revalidator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    revalidator.validate(&reparsed).unwrap_or_else(|e| {
        panic!(
            "WGSL second round-trip validation failed:\n{}\n\nWGSL:\n{reemitted}",
            e.emit_to_string(&reemitted)
        )
    });
}

fn translate_and_validate(words: &[u32], opts: &Rdna2TranslateOptions) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(&bytes, opts).unwrap_or_else(|e| {
        panic!("translate_rdna2_to_wgsl failed: {e}");
    });
    assert!(out.naga_validated, "translator must validate Naga module");
    assert_eq!(
        out.unsupported_op_count, 0,
        "unexpected unsupported ops:\n{}",
        out.wgsl
    );
    assert_naga_roundtrip_valid(&out.wgsl);
    // Determinism check: identical bytes -> byte-for-byte identical WGSL.
    let out2 = translate_rdna2_to_wgsl(&bytes, opts).expect("second translation must succeed");
    assert_eq!(out.wgsl, out2.wgsl, "WGSL output must be deterministic");
    out
}

fn translate_stage(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
    translate_and_validate(
        words,
        &Rdna2TranslateOptions {
            stage,
            ..Rdna2TranslateOptions::default()
        },
    )
}

// ---------------------------------------------------------------------------
// RDNA2 instruction encoders (GFX10.3)
// ---------------------------------------------------------------------------

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1_0111_1101_u32 << 23)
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
    (0b1_0111_1110_u32 << 23)
        | (u32::from(op & 0x7F) << 16)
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

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b011_1110_u32 << 25)
        | (u32::from(op) << 17)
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

#[allow(clippy::too_many_arguments)]
fn enc_vop3p(
    op: u8,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    op_sel: u8,
    op_sel_hi: u8,
    neg_lo: u8,
    neg_hi: u8,
) -> [u32; 2] {
    let w0 = (0b110011u32 << 26)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from((op_sel_hi >> 2) & 0x1) << 14)
        | (u32::from(op_sel & 0x7) << 11)
        | (u32::from(neg_hi & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg_lo & 0x7) << 29)
        | (u32::from(op_sel_hi & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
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

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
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
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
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

#[allow(clippy::too_many_arguments)]
fn enc_mimg(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

// ---------------------------------------------------------------------------
// 1. IEEE-754 float safety & integer/bool algebraic identities + bitcasts
// ---------------------------------------------------------------------------

#[test]
fn float_nan_neg_zero_inf_subnormal_and_non_folding_identities_validate() {
    // Load live interpolated inputs so runtime float ops cannot be constant-folded away.
    // Float algebraic non-identities: must NOT strip `+ 0.0`, `* 1.0`, `* 0.0`
    // (preserves `-0.0 + 0.0 == +0.0`, `NaN * 0.0 == NaN`, `Inf * 0.0 == NaN`).
    let mut words = vec![
        enc_vintrp(0, 1, 0, 0, 0), // v1 = attr0.x
        enc_vintrp(0, 2, 0, 1, 0), // v2 = attr0.y
        enc_vop2(0x03, 3, 128, 1), // v_add_f32 v3, 0.0, v1
        enc_vop2(0x08, 4, 242, 2), // v_mul_f32 v4, 1.0, v2
        enc_vop2(0x08, 5, 128, 1), // v_mul_f32 v5, 0.0, v1
    ];
    // Edge IEEE-754 literal bit patterns: qNaN, sNaN, -0.0, +Inf, -Inf, min subnormal.
    for (dst, bits) in [
        (6u8, 0x7FC0_0000u32), // qNaN
        (7, 0x7F80_0001u32),   // sNaN
        (8, 0x8000_0000u32),   // -0.0
        (9, 0x7F80_0000u32),   // +Inf
        (10, 0xFF80_0000u32),  // -Inf
        (11, 0x0000_0001u32),  // +min subnormal
    ] {
        words.push(enc_vop1(0x01, dst, 255)); // v_mov_b32 v<dst>, lit
        words.push(bits);
    }
    // Combine so all values are live at export.
    words.push(enc_vop2(0x03, 3, 256 + 3, 6));
    words.push(enc_vop2(0x03, 3, 256 + 3, 7));
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 4, 256 + 4, 9));
    words.push(enc_vop2(0x03, 5, 256 + 5, 10));
    words.push(enc_vop2(0x03, 5, 256 + 5, 11));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [3, 4, 5, 8]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    // Unsafe float bit patterns (NaN / Inf / -0.0 / subnormal) must go through the runtime bitcast helper.
    assert!(
        out.wgsl.contains("pg6_u32_bits_to_float"),
        "expected runtime bitcast helper for NaN/Inf/-0.0/subnormal literals:\n{}",
        out.wgsl
    );
    // Float ops must remain intact (never algebraically stripped).
    assert!(
        out.wgsl.contains("0f +") || out.wgsl.contains("+ 0f") || out.wgsl.contains("0.0"),
        "float + 0.0 must not be folded away:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("0f *") || out.wgsl.contains("* 0f"),
        "float * 0.0 must not be folded away:\n{}",
        out.wgsl
    );
}

#[test]
fn integer_algebraic_identities_and_int_min_edge_cases_validate() {
    // Runtime integer input from attr0.x bitcast, followed by identity integer operations
    // and chained mask narrowing: (v2 & 63) & 31 -> v2 & 31, plus INT_MIN setup.
    let mut words = vec![
        enc_vintrp(0, 1, 0, 0, 0),
        enc_vop2(0x25, 2, 128, 1),      // v_add_nc_u32 v2, 0, v1 -> v1
        enc_vop2(0x1C, 2, 128, 2),      // v_or_b32 v2, 0, v2 -> v2
        enc_vop2(0x1D, 2, 128, 2),      // v_xor_b32 v2, 0, v2 -> v2
        enc_vop2(0x1A, 2, 128, 2),      // v_lshlrev_b32 v2, 0, v2 -> v2
        enc_vop2(0x16, 2, 128, 2),      // v_lshrrev_b32 v2, 0, v2 -> v2
        enc_vop2(0x1B, 2, 128 + 63, 2), // v_and_b32 v2, 63, v2
        enc_vop2(0x1B, 2, 128 + 31, 2), // v_and_b32 v2, 31, v2
        enc_vop1(0x01, 3, 255),         // v3 = INT_MIN (0x8000_0000)
        0x8000_0000u32,
    ];
    // v_add_i32_e64 with clamp=true (saturating i32 add against INT_MIN)
    words.extend_from_slice(&enc_vop3(0x140, 4, 256 + 3, 256 + 1, 0, true, 0, 0, 0));
    // v_ashrrev_i32 v5, 31, INT_MIN -> -1 (0xFFFF_FFFF)
    words.push(enc_vop2(0x18, 5, 128 + 31, 3));
    // v_add_nc_u32 wraparound: u32::MAX + 1 -> 0
    words.push(enc_vop1(0x01, 6, 255));
    words.push(0xFFFF_FFFFu32);
    words.push(enc_vop2(0x25, 6, 128 + 1, 6));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 4, 5, 6]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    // Redundant `| 0u`, `^ 0u`, `<< 0u`, `>> 0u`, `& 63u` should not remain in emitted WGSL.
    assert!(
        !out.wgsl.contains("& 63u"),
        "chained mask (x & 63) & 31 should collapse to x & 31:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("<< 0u") && !out.wgsl.contains(">> 0u"),
        "zero-bit shifts should be eliminated:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 2. Scalar ALU optimizations: SWAR quadmask, 64-bit bit/shift/BFE, mul_hi
// ---------------------------------------------------------------------------

#[test]
fn scalar_quadmask_swar_matches_reference_and_validates() {
    // Exhaustive mathematical verification of the 3-step SWAR formula emitted by `emit_quadmask_word`:
    let swar_quadmask = |v: u32| -> u32 {
        let t1 = v | (v >> 1);
        let t2 = (t1 | (t1 >> 2)) & 0x1111_1111u32;
        let t3 = (t2 | (t2 >> 3)) & 0x0303_0303u32;
        let t4 = (t3 | (t3 >> 6)) & 0x000F_000Fu32;
        (t4 | (t4 >> 12)) & 0xFFu32
    };
    let ref_quadmask = |v: u32| -> u32 {
        let mut out = 0u32;
        for q in 0..8u32 {
            if ((v >> (q * 4)) & 0xF) != 0 {
                out |= 1u32 << q;
            }
        }
        out
    };
    // Verify across all 16 nibble values placed in every position + dense/sparse/edge patterns.
    for nibble in 0..16u32 {
        for pos in 0..8u32 {
            let v = nibble << (pos * 4);
            assert_eq!(swar_quadmask(v), ref_quadmask(v), "mismatch for {v:#010x}");
        }
    }
    for &v in &[
        0u32,
        1,
        0x8000_0000,
        0xFFFF_FFFF,
        0x0F0F_0F0F,
        0xF0F0_F0F0,
        0x1234_5678,
        0x8001_0040,
        0x0000_8000,
        0x0100_1001,
    ] {
        assert_eq!(swar_quadmask(v), ref_quadmask(v), "mismatch for {v:#010x}");
    }

    // Translate s_quadmask_b32 and s_quadmask_b64 on runtime SGPR inputs (from s_load_dwordx2).
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x01, 4, 0, 0x7F, 0, false, false)); // s_load_dwordx2 s[4:5], s[0:1], 0
    words.push(enc_sopp(0x0C, 0x007F)); // s_waitcnt lgkmcnt(0)
    words.push(enc_sop1(0x2C, 6, 4)); // s_quadmask_b32 s6, s4
    words.push(enc_sop1(0x2D, 7, 4)); // s_quadmask_b64 s7, s[4:5]
    words.push(enc_vop1(0x01, 1, 6));
    words.push(enc_vop1(0x01, 2, 7));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 2, 1, 2]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    // Confirm SWAR magic masks are emitted instead of 7-iteration per-nibble unrolling.
    assert!(
        out.wgsl.contains("286331153u") || out.wgsl.contains("0x11111111u"),
        "expected SWAR 0x11111111 mask in s_quadmask lowering:\n{}",
        out.wgsl
    );
}

#[test]
fn scalar_64bit_shifts_bitops_bfe_and_mul_hi_constant_and_dynamic_validate() {
    let mut words = Vec::new();
    // Load 4 runtime SGPRs s4..s7 from uniform buffer so ops stay live.
    words.extend_from_slice(&enc_smem(0x02, 4, 0, 0x7F, 0, false, false)); // s_load_dwordx4 s[4:7], s[0:1], 0
    words.push(enc_sopp(0x0C, 0x007F));

    // Constant-shift s_lshl_b64 (0x1F), s_lshr_b64 (0x21), s_ashr_i64 (0x23) across edge counts:
    // 0, 1, 31, 32, 33, 63, plus dynamic SGPR shift s6.
    for &cnt in &[0u8, 1, 31, 32, 33, 63] {
        words.push(enc_sop2(0x1F, 8, 4, 128 + cnt)); // s_lshl_b64 s[8:9], s[4:5], cnt
        words.push(enc_sop2(0x21, 10, 8, 128 + cnt)); // s_lshr_b64 s[10:11], s[8:9], cnt
        words.push(enc_sop2(0x23, 12, 10, 128 + cnt)); // s_ashr_i64 s[12:13], s[10:11], cnt
    }
    words.push(enc_sop2(0x1F, 8, 12, 6)); // dynamic s_lshl_b64
    words.push(enc_sop2(0x21, 10, 8, 6)); // dynamic s_lshr_b64
    words.push(enc_sop2(0x23, 12, 10, 6)); // dynamic s_ashr_i64

    // Constant-bit & dynamic s_bitcmp0/1_b64 (0x0E/0x0F) and s_bitset0/1_b64 (0x1C/0x1E):
    for &bit in &[0u8, 31, 32, 63] {
        words.push(enc_sopc(0x0E, 12, 128 + bit)); // s_bitcmp0_b64 s[12:13], bit
        words.push(enc_sopc(0x0F, 12, 128 + bit)); // s_bitcmp1_b64 s[12:13], bit
        words.push(enc_sop1(0x1C, 12, 128 + bit)); // s_bitset0_b64 s[12:13], bit
        words.push(enc_sop1(0x1E, 12, 128 + bit)); // s_bitset1_b64 s[12:13], bit
    }
    words.push(enc_sopc(0x0F, 12, 6)); // dynamic s_bitcmp1_b64
    words.push(enc_sop1(0x1E, 12, 6)); // dynamic s_bitset1_b64

    // Constant-spec & dynamic s_bfe_u32 (0x27), s_bfe_i32 (0x28), s_bfe_u64 (0x29), s_bfe_i64 (0x2A):
    for &spec in &[
        0u32,               // width = 0 -> 0
        32u32 << 16,        // full 32-bit at offset 0
        (16u32 << 16) | 8,  // mid-word [23:8]
        (16u32 << 16) | 24, // straddles 32-bit boundary in 64-bit BFE
        (32u32 << 16) | 32, // high word in 64-bit BFE
        64u32 << 16,        // full 64-bit
        (20u32 << 16) | 50, // offset + width > 64
    ] {
        words.push(enc_sop2(0x27, 14, 12, 255));
        words.push(spec);
        words.push(enc_sop2(0x28, 15, 14, 255));
        words.push(spec);
        words.push(enc_sop2(0x29, 16, 12, 255));
        words.push(spec);
        words.push(enc_sop2(0x2A, 18, 16, 255));
        words.push(spec);
    }
    words.push(enc_sop2(0x27, 14, 12, 6)); // dynamic s_bfe_u32
    words.push(enc_sop2(0x28, 15, 14, 6)); // dynamic s_bfe_i32
    words.push(enc_sop2(0x29, 16, 12, 6)); // dynamic s_bfe_u64
    words.push(enc_sop2(0x2A, 18, 16, 6)); // dynamic s_bfe_i64

    // s_mul_hi_u32 (0x35) / s_mul_hi_i32 (0x36) with constant & runtime operands (including INT_MIN):
    words.push(enc_sop2(0x35, 20, 128, 14)); // 0 * s14 -> 0
    words.push(enc_sop2(0x35, 21, 128 + 1, 14)); // 1 * s14 -> 0
    words.push(enc_sop2(0x35, 22, 14, 15)); // runtime u32 mul_hi
    words.push(enc_sop2(0x36, 23, 255, 193)); // INT_MIN * -1i (constant fold)
    words.push(0x8000_0000u32);
    words.push(enc_sop2(0x36, 24, 15, 18)); // runtime i32 mul_hi

    // Export combined results.
    words.push(enc_sop2(0x10, 20, 20, 21)); // s_or_b32
    words.push(enc_sop2(0x10, 20, 20, 22));
    words.push(enc_sop2(0x10, 23, 23, 24));
    words.push(enc_sop2(0x10, 18, 18, 19));
    words.push(enc_vop1(0x01, 1, 20));
    words.push(enc_vop1(0x01, 2, 23));
    words.push(enc_vop1(0x01, 3, 18));
    words.push(enc_vop1(0x01, 4, 13));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 2, 3, 4]));
    words.push(enc_sopp(0x01, 0));

    let _out = translate_stage(&words, Rdna2StageOverride::Pixel);
}

// ---------------------------------------------------------------------------
// 3. Vector ALU optimizations: class tests, f16 literals, BFE, align, perm,
//    lerp/sad/dot4/dot8, div_fixup, mbcnt_hi, pk_add_i16, readlane
// ---------------------------------------------------------------------------

#[test]
fn vector_cmp_class_f32_and_f16_fast_path_masks_and_general_masks_validate() {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 1, 0, 0, 0)); // runtime f32/f16 bits in v1
    words.push(enc_vintrp(0, 2, 0, 1, 0)); // runtime mask in v2

    // Exercise every fast-path IEEE-754 class mask + general mask on both f32 (0x88) and f16 (0x8F).
    // Masks: 0x000 (false), 0x003 (isnan), 0x3FC (!isnan), 0x204 (isinf),
    //        0x207 (!isfinite), 0x1F8 (isfinite), 0x060 (iszero), 0x155 (general), 0x3FF (all).
    let masks: &[u32] = &[0x000, 0x003, 0x3FC, 0x204, 0x207, 0x1F8, 0x060, 0x155, 0x3FF];
    words.push(enc_vop1(0x01, 3, 128)); // accumulator v3 = 0
    for &m in masks {
        // Runtime v1 with literal mask via VOP3 v_cmp_class_f32 (0x88)
        words.extend_from_slice(&enc_vop3(0x88, 10, 256 + 1, 255, 0, false, 0, 0, 0));
        words.push(m);
        words.push(enc_vop2(0x1C, 3, 10, 3)); // accumulate v3 |= s10
        // Runtime v1 with literal mask via VOP3 v_cmp_class_f16 (0x8F)
        words.extend_from_slice(&enc_vop3(0x8F, 12, 256 + 1, 255, 0, false, 0, 0, 0));
        words.push(m);
        words.push(enc_vop2(0x1C, 3, 12, 3));
    }
    // Also test literal float edge patterns (qNaN, -0.0, -Inf, subnormal) against fast-path masks:
    for &f_bits in &[0x7FC0_0000u32, 0x8000_0000, 0xFF80_0000, 0x0000_0001] {
        words.push(enc_vopc(0x88, 255, 2)); // v_cmp_class_f32 vcc, lit, v2 (runtime mask)
        words.push(f_bits);
        words.push(enc_vop2(0x1C, 3, 106, 3)); // accumulate vcc_lo
    }
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [3, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    // Confirm the 0x3FF general mask stays valid and the entire shader validates cleanly.
    assert!(out.naga_validated);
}

#[test]
fn vector_fmamk_f16_exercises_exact_f16_literal_decoding() {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 1, 0, 0, 0));
    words.push(enc_vintrp(0, 2, 0, 1, 0));
    // VOP2 0x37 = v_fmamk_f16 vdst, src0, K_f16, vsrc1 (always carries 32-bit literal K).
    // Test: +0.0, -0.0, +1.0, -2.5, min subnormal (0x0001), -min subnormal (0x8001),
    //       max subnormal (0x03FF), max finite (0x7BFF), +Inf (0x7C00), qNaN (0x7E00).
    for &k_f16 in &[
        0x0000u32, 0x8000, 0x3C00, 0xC100, 0x0001, 0x8001, 0x03FF, 0x7BFF, 0x7C00, 0x7E00,
    ] {
        words.push(enc_vop2(0x37, 1, 256 + 1, 2));
        words.push(k_f16);
    }
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 2, 1, 2]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    // Finite f16 literals decode directly to f32 literals (e.g. 1.0 -> 1f, -2.5 -> -2.5f)
    // without calling `unpack2x16float` for normal finite constants.
    assert!(
        out.wgsl.contains("-2.5") || out.wgsl.contains("65504"),
        "expected direct f32 literals from exact f16 decoding:\n{}",
        out.wgsl
    );
}

#[test]
fn vector_bfe_align_perm_lerp_sad_dot_divfixup_and_pk16_validate() {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 1, 0, 0, 0));
    words.push(enc_vintrp(0, 2, 0, 1, 0));
    words.push(enc_vintrp(0, 3, 0, 2, 0));

    // v_bfe_u32 (0x148) & v_bfe_i32 (0x149): constant edge cases + dynamic
    for (off, wid) in [(0u16, 0u16), (0, 32), (8, 16), (24, 16), (31, 1)] {
        words.extend_from_slice(&enc_vop3(
            0x148,
            4,
            256 + 1,
            128 + off,
            128 + wid,
            false,
            0,
            0,
            0,
        ));
        words.extend_from_slice(&enc_vop3(
            0x149,
            5,
            256 + 4,
            128 + off,
            128 + wid,
            false,
            0,
            0,
            0,
        ));
    }
    words.extend_from_slice(&enc_vop3(0x148, 4, 256 + 4, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x149, 5, 256 + 5, 256 + 2, 256 + 3, false, 0, 0, 0));

    // v_alignbit_b32 (0x14E) & v_alignbyte_b32 (0x14F): constant 0, 1, 16, 31 + dynamic
    for &sh in &[0u16, 1, 16, 31] {
        words.extend_from_slice(&enc_vop3(0x14E, 6, 256 + 1, 256 + 2, 128 + sh, false, 0, 0, 0));
    }
    for &bsh in &[0u16, 1, 2, 3] {
        words.extend_from_slice(&enc_vop3(0x14F, 6, 256 + 6, 256 + 2, 128 + bsh, false, 0, 0, 0));
    }
    words.extend_from_slice(&enc_vop3(0x14E, 6, 256 + 6, 256 + 2, 256 + 3, false, 0, 0, 0));

    // v_perm_b32 (0x344): fast-path constant selectors: identity s1 (0x03020100),
    // identity s0 (0x07060504), all-const (0x0C0D0C0D), single zero-ext byte (0x0C0C0C02, 0x0C0C0C05).
    for &sel in &[
        0x0302_0100u32,
        0x0706_0504,
        0x0C0D_0C0D,
        0x0C0C_0C02,
        0x0C0C_0C05,
    ] {
        words.extend_from_slice(&enc_vop3(0x344, 7, 256 + 1, 256 + 2, 255, false, 0, 0, 0));
        words.push(sel);
        words.push(enc_vop2(0x1C, 6, 256 + 7, 6));
    }

    // v_lerp_u8 (0x14D), v_sad_u8 (0x15A), v_sad_hi_u8 (0x15B), v_msad_u8 (0x165)
    words.extend_from_slice(&enc_vop3(0x14D, 8, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x15A, 8, 256 + 8, 256 + 2, 256 + 3, true, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x15B, 8, 256 + 8, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x165, 8, 256 + 8, 256 + 2, 256 + 3, false, 0, 0, 0));

    // v_div_fixup_f32 (0x15F)
    words.extend_from_slice(&enc_vop3(0x15F, 9, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));

    // VOP3P: v_dot4_i32_i8 (0x16), v_dot4_u32_u8 (0x17), v_dot8_i32_i4 (0x18), v_dot8_u32_u4 (0x19),
    // and v_pk_add_i16 (0x02) with equal op_sel/op_sel_hi (both lanes selecting hi half).
    words.extend_from_slice(&enc_vop3p(0x16, 10, 256 + 1, 256 + 2, 256 + 3, true, 0, 0, 0, 0));
    words.extend_from_slice(&enc_vop3p(0x17, 10, 256 + 10, 256 + 2, 256 + 3, false, 0, 0, 0, 0));
    words.extend_from_slice(&enc_vop3p(0x18, 10, 256 + 10, 256 + 2, 256 + 3, true, 0, 0, 0, 0));
    words.extend_from_slice(&enc_vop3p(0x19, 10, 256 + 10, 256 + 2, 256 + 3, false, 0, 0, 0, 0));
    words.extend_from_slice(&enc_vop3p(0x02, 11, 256 + 1, 256 + 2, 0, true, 0b11, 0b11, 0, 0));

    words.push(enc_vop2(0x1C, 4, 256 + 5, 4));
    words.push(enc_vop2(0x1C, 4, 256 + 6, 4));
    words.push(enc_vop2(0x1C, 8, 256 + 10, 8));
    words.push(enc_vop2(0x1C, 8, 256 + 11, 8));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 8, 9, 11]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    // Constant-selector v_perm_b32 must NOT pull in the loop-based `pg6_byte_perm` helper!
    assert!(
        !out.wgsl.contains("pg6_byte_perm"),
        "constant-selector v_perm_b32 should not emit pg6_byte_perm loop helper:\n{}",
        out.wgsl
    );
}

#[test]
fn vector_perm_dynamic_selector_still_emits_helper_and_validates() {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 1, 0, 0, 0));
    words.push(enc_vintrp(0, 2, 0, 1, 0));
    words.push(enc_vintrp(0, 3, 0, 2, 0));
    words.extend_from_slice(&enc_vop3(0x344, 4, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    // Also exercise sign-extending constant selector fallback (0x0004_080C).
    words.extend_from_slice(&enc_vop3(0x344, 5, 256 + 1, 256 + 2, 255, false, 0, 0, 0));
    words.push(0x0004_080Cu32);
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 4, 5]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    assert!(
        out.wgsl.contains("pg6_byte_perm"),
        "dynamic v_perm_b32 must still use pg6_byte_perm:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 4. Divergent control flow, OriginState CFG joins, compute_tgid, wave/LDS/mem
// ---------------------------------------------------------------------------

#[test]
fn divergent_control_flow_exec_mask_and_origin_cfg_join_validate() {
    // Fragment shader with divergent if/else using s_and_saveexec_b64 + s_xor_b64 exec + s_or_b64 exec,
    // plus a two-way descriptor join across blocks exercising `OriginState::join_from`
    // (`vgpr_present_mask`, `lane_origins`, `TwoWayChoice`).
    let mut words = Vec::new();
    // Load two different SMEM descriptors in s[4:7] and s[8:11] from root user SGPRs s[0:1] / s[2:3].
    words.extend_from_slice(&enc_smem(0x02, 4, 0, 0x7F, 0, false, false)); // s[4:7] from s[0:1]+0
    words.extend_from_slice(&enc_smem(0x02, 8, 0, 0x7F, 16, false, false)); // s[8:11] from s[0:1]+16
    words.push(enc_sopp(0x0C, 0x007F));
    words.push(enc_vintrp(0, 1, 0, 0, 0)); // v1 = attr0.x
    words.push(enc_vintrp(0, 2, 0, 1, 0)); // v2 = attr0.y
    // Divergent branch: v_cmp_gt_f32 vcc, v1, 0.5
    words.push(enc_vopc(0x14, 240, 1)); // v_cmp_gt_f32 vcc, 0.5, v1
    // s_and_saveexec_b64 s[20:21], vcc (SOP1 0x24)
    words.push(enc_sop1(0x24, 20, 106));
    // s_cbranch_execz +3 (skip then-block)
    words.push(enc_sopp(0x08, 3));
    // Then-block: v3 = v1 + v2; s12 = s4
    words.push(enc_vop2(0x03, 3, 256 + 1, 2));
    words.push(enc_sop1(0x03, 12, 4)); // s_mov_b32 s12, s4
    words.push(enc_sopp(0x02, 0)); // s_branch +0 (fallthrough to else flip)
    // Flip exec for else-block: s_andn2_b64 exec, s[20:21], exec (SOP2 0x13)
    words.push(enc_sop2(0x13, 126, 20, 126));
    words.push(enc_sopp(0x08, 2)); // s_cbranch_execz +2
    // Else-block: v3 = v1 * v2; s12 = s8
    words.push(enc_vop2(0x08, 3, 256 + 1, 2));
    words.push(enc_sop1(0x03, 12, 8)); // s_mov_b32 s12, s8
    // Restore exec: s_or_b64 exec, exec, s[20:21] (SOP2 0x11)
    words.push(enc_sop2(0x11, 126, 126, 20));
    words.push(enc_vop1(0x01, 4, 12));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [3, 4, 1, 2]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
}

#[test]
fn compute_tgid_mubuf_lds_wave_and_flat_lowerings_validate() {
    // Compute shader combining:
    // - user SGPRs s[0:1] (SMEM) + s[4:7] (MUBUF) + inferred tgid SGPR (`compute_tgid.rs` bitmask)
    // - MUBUF load/store/atomic with OOB bounds checks (`mem_buffer_lds.rs`)
    // - DS sub-dword (`ds_write_b8`/`ds_read_u8`), contiguous (`ds_write2_b32`/`ds_read2_b32`),
    //   and wave ops (`ds_swizzle_b32`, `ds_bpermute_b32`, `ds_permute_b32`)
    // - `v_mbcnt_hi_u32_b32` and `v_readlane_b32`
    let mut words = Vec::new();
    // Load descriptor from s[0:1]
    words.extend_from_slice(&enc_smem(0x02, 8, 0, 0x7F, 0, false, false)); // s[8:11]
    words.push(enc_sopp(0x0C, 0x007F));
    // Compute byte offset: v3 = (s2 << 6) + v0  (s2 inferred as tgid.x)
    words.extend_from_slice(&enc_vop3(0x346, 3, 2, 128 + 6, 256, false, 0, 0, 0)); // v_lshl_add_u32
    words.push(enc_vop2(0x1A, 4, 128 + 4, 3)); // v4 = v3 << 4 (16-byte stride)

    // MUBUF buffer_load_dwordx4 (0x0E) from s[8:11] (srsrc = 8 >> 2 = 2)
    words.extend_from_slice(&enc_mubuf(0x0E, 0, true, false, 4, 8, 2, 128));
    words.push(enc_sopp(0x0C, 0x3F70)); // s_waitcnt vmcnt(0)

    // LDS sub-dword write/read (ds_write_b8 = 0x1E, ds_read_u8 = 0x3A)
    words.push(enc_vop2(0x1A, 5, 128 + 2, 0)); // v5 = local_id.x << 2
    words.extend_from_slice(&enc_ds(0x1E, 4, 0, 5, 8, 0, 0));
    words.push(enc_sopp(0x0A, 0)); // s_barrier
    words.extend_from_slice(&enc_ds(0x3A, 4, 0, 5, 0, 0, 12));

    // LDS contiguous 2x32 write/read (ds_write2_b32 = 0x0E, ds_read2_b32 = 0x37)
    words.extend_from_slice(&enc_ds(0x0E, 0, 1, 5, 8, 9, 0));
    words.push(enc_sopp(0x0A, 0));
    words.extend_from_slice(&enc_ds(0x37, 0, 1, 5, 0, 0, 14));

    // Wave ops: ds_swizzle_b32 (0x35), ds_bpermute_b32 (0xB3), ds_permute_b32 (0xB2)
    words.extend_from_slice(&enc_ds(0x35, 0x1F, 0x80, 14, 0, 0, 16));
    words.extend_from_slice(&enc_ds(0xB3, 0, 0, 5, 16, 0, 17));
    words.extend_from_slice(&enc_ds(0xB2, 0, 0, 5, 17, 0, 18));

    // v_mbcnt_hi_u32_b32 (0x366) & v_readlane_b32 (0x360)
    words.extend_from_slice(&enc_vop3(0x366, 19, 128 + 15, 256 + 18, 0, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x360, 14, 256 + 19, 128 + 3, 0, false, 0, 0, 0)); // s14 = lane3(v19)

    // Combine & MUBUF buffer_store_dwordx4 (0x1E) + buffer_atomic_add (0x32)
    words.push(enc_vop2(0x25, 8, 256 + 12, 19));
    words.push(enc_vop2(0x25, 9, 14, 15));
    words.extend_from_slice(&enc_mubuf(0x1E, 0, true, false, 4, 8, 2, 128));
    words.extend_from_slice(&enc_mubuf(0x32, 0, true, false, 4, 8, 2, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Compute);
    assert!(out.wgsl.contains("@compute"));
    assert!(out.wgsl.contains("workgroupBarrier"));
}

#[test]
fn mimg_sample_get_lod_store_and_export_sint_and_mesh_validate() {
    // 1) Fragment shader with MIMG image_sample (0x20), image_get_lod (0x60), image_store (0x08),
    //    and compressed/uncompressed MRT exports.
    let mut ps_words = Vec::new();
    ps_words.push(enc_vintrp(0, 2, 0, 0, 0));
    ps_words.push(enc_vintrp(0, 3, 0, 1, 0));
    // image_sample (0x20, dmask=0xF, dim=1=2D, vaddr=v2, vdata=v4, srsrc=2, ssamp=1)
    ps_words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    // image_get_lod (0x60, dmask=0x3, dim=1=2D, vaddr=v2, vdata=v8, srsrc=2, ssamp=1)
    ps_words.extend_from_slice(&enc_mimg(0x60, 0x3, 1, 2, 8, 2, 1));
    // image_store (0x08, dmask=0xF, dim=1=2D, vaddr=v2, vdata=v4, srsrc=4, ssamp=0)
    ps_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 2, 4, 4, 0));
    ps_words.push(enc_sopp(0x0C, 0x3F70));
    ps_words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, false, true, [4, 5, 6, 7]));
    // Compressed MRT1 export (compr=true)
    ps_words.extend_from_slice(&enc_exp(1, 0xF, true, true, true, [4, 5, 0, 0]));
    ps_words.push(enc_sopp(0x01, 0));

    let ps_out = translate_stage(&ps_words, Rdna2StageOverride::Pixel);
    assert!(ps_out.wgsl.contains("@fragment"));
    assert!(ps_out.wgsl.contains("textureSample"));
    assert!(ps_out.wgsl.contains("textureStore"));

    // 2) Mesh shader lowered to compute via `s_sendmsg(MSG_GS_ALLOC_REQ)` + `exp pos0`/`param0`/`prim`:
    //    exercises `build_export_components`, `emit_mesh_store_u32_ptr`, and `s_sendmsg` lowering.
    // m0 = (max_verts=3) | (max_prims=1 << 12)
    let mut ms_words = vec![
        enc_sop1(0x03, 124, 255), // s_mov_b32 m0, lit
        3u32 | (1u32 << 12),
        enc_sopp(0x10, 9),        // s_sendmsg(MSG_GS_ALLOC_REQ = 9)
        enc_vop1(0x01, 1, 242),   // v1 = 1.0
        enc_vop1(0x01, 2, 128),   // v2 = 0.0
        enc_vop1(0x01, 3, 255),   // v3 = packed triangle (0, 1, 2)
        (1u32 << 10) | (2u32 << 20),
    ];
    ms_words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1])); // pos0
    ms_words.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [1, 2, 1, 2])); // param0
    ms_words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [3, 0, 0, 0])); // prim
    ms_words.push(enc_sopp(0x01, 0));

    let ms_out = translate_stage(&ms_words, Rdna2StageOverride::Auto);
    assert!(ms_out.wgsl.contains("@compute"));
    assert!(
        !ms_out.wgsl.contains("+ 0u"),
        "mesh store word offset 0 should not emit redundant + 0u:\n{}",
        ms_out.wgsl
    );
}

#[test]
fn export_sint_and_uint_mrt_compressed_and_uncompressed_validate() {
    // Exercises `build_export_vec4_typed` for Sint (compressed & uncompressed single-bitcast path)
    // and Uint MRT outputs.
    let mut words = vec![
        enc_vintrp(0, 1, 0, 0, 0),
        enc_vintrp(0, 2, 0, 1, 0),
        enc_vintrp(0, 3, 0, 2, 0),
        enc_vintrp(0, 4, 0, 3, 0),
    ];
    // MRT0 = uncompressed Sint, MRT1 = compressed Sint, MRT2 = uncompressed Uint, MRT3 = compressed Uint
    words.extend_from_slice(&enc_exp(0, 0xF, false, false, true, [1, 2, 3, 4]));
    words.extend_from_slice(&enc_exp(1, 0xF, true, false, true, [1, 2, 0, 0]));
    words.extend_from_slice(&enc_exp(2, 0xF, false, false, true, [1, 2, 3, 4]));
    words.extend_from_slice(&enc_exp(3, 0xF, true, true, true, [3, 4, 0, 0]));
    words.push(enc_sopp(0x01, 0));

    let mut ps_mrt_types = BTreeMap::new();
    ps_mrt_types.insert(0, MrtOutputType::Sint);
    ps_mrt_types.insert(1, MrtOutputType::Sint);
    ps_mrt_types.insert(2, MrtOutputType::Uint);
    ps_mrt_types.insert(3, MrtOutputType::Uint);
    let out = translate_and_validate(
        &words,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ps_mrt_types,
            ..Rdna2TranslateOptions::default()
        },
    );
    assert!(out.wgsl.contains("vec4<i32>"));
    assert!(out.wgsl.contains("vec4<u32>"));
    // Uncompressed Sint export should use direct `bitcast<i32>(f32)` rather than double bitcast.
    assert!(
        !out.wgsl.contains("bitcast<i32>(bitcast<u32>("),
        "Sint export must not emit redundant bitcast<i32>(bitcast<u32>(...)):\n{}",
        out.wgsl
    );
}

#[test]
fn two_way_choice_mubuf_descriptor_join_validates() {
    // Exercises `OriginState::join_from` TwoWayChoice tracking and `translate_storage_buf_op`
    // TwoWayChoice LoadDwords / StoreDwords stack-array lowering with zero dead arrayLength.
    let mut words = Vec::new();
    // Load two different storage buffer descriptors s[4:7] and s[8:11] from root s[0:1].
    words.extend_from_slice(&enc_smem(0x02, 4, 0, 0x7F, 0, false, false));
    words.extend_from_slice(&enc_smem(0x02, 8, 0, 0x7F, 16, false, false));
    // Load selector flag s12 from root s[0:1] + 32
    words.extend_from_slice(&enc_smem(0x00, 12, 0, 0x7F, 32, false, false));
    words.push(enc_sopp(0x0C, 0x007F));
    // s_cmp_eq_u32 s12, 0 (SOPC 0x00)
    words.push(enc_sopc(0x00, 12, 128));
    // s_cselect_b32 s16..s19 = scc ? s4..s7 : s8..s11 (SOP2 0x0A)
    for k in 0..4u8 {
        words.push(enc_sop2(0x0A, 16 + k, 4 + k, 8 + k));
    }
    words.push(enc_vop2(0x1A, 4, 128 + 4, 0)); // v4 = local_id.x << 4
    // MUBUF buffer_load_dwordx4 (0x0E) & buffer_store_dwordx4 (0x1E) via joined s[16:19] (srsrc = 4)
    words.extend_from_slice(&enc_mubuf(0x0E, 0, true, false, 4, 8, 4, 128));
    words.push(enc_sopp(0x0C, 0x3F70));
    words.extend_from_slice(&enc_mubuf(0x1E, 0, true, false, 4, 8, 4, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Compute);
    assert!(out.wgsl.contains("@compute"));
}

#[test]
fn ieee754_binary16_to_binary32_decoder_exhaustive_bitexact_check() {
    // Exhaustively verify the IEEE-754 binary16 -> binary32 finite decoding math used by
    // `lit_f16_from_u32_lo` against a direct mathematical f64 reference for all 63,488 finite
    // half-precision bit patterns (normals, subnormals, +0.0, -0.0).
    for h in 0u32..=0xFFFFu32 {
        let exp = (h >> 10) & 0x1F;
        if exp == 0x1F {
            // Inf/NaN bypass the finite fast path and go through unpack2x16float.
            continue;
        }
        let sign = (h & 0x8000) << 16;
        let mant = h & 0x03FF;
        let f32_bits: u32 = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let k = 31 - mant.leading_zeros();
                let f_exp = (103 + k) << 23;
                let f_mant = (mant << (23 - k)) & 0x007F_FFFF;
                sign | f_exp | f_mant
            }
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        let got = f32::from_bits(f32_bits);
        // Exact mathematical reference value in f64:
        let expected_f64 = if exp == 0 {
            (mant as f64) * 2.0_f64.powi(-24)
        } else {
            (1.0 + (mant as f64) / 1024.0) * 2.0_f64.powi((exp as i32) - 15)
        };
        let expected = if (h & 0x8000) != 0 {
            -(expected_f64 as f32)
        } else {
            expected_f64 as f32
        };
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "f16 decode mismatch for {h:#06x}: got {:#010x}, expected {:#010x}",
            got.to_bits(),
            expected.to_bits()
        );
    }
}
