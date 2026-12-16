
#[path = "../../tests/fixtures/wrexec_shader.rs"]
mod wrexec_shader;

use super::*;
use crate::rdna2::decode_program;
use crate::rdna2_cfg::{ControlFlowGraph, StructuredNode, classify_exec_mask_op, structure_cfg};

#[test]
fn param15_mirror_preserves_export_values_and_legacy_write_order() {
    use crate::wave_emul::interp::{Val, call_function};
    for reverse in [false, true] {
        let mut words = vec![enc_vop1(1, 4, 255), 0.25f32.to_bits(),
                             enc_vop1(1, 5, 255), 0.75f32.to_bits()];
        words.extend(enc_exp(12, 15, false, false, false, [4; 4]));
        for (target, reg) in if reverse { [(47, 5), (32, 4)] } else { [(32, 4), (47, 5)] } {
            words.extend(enc_exp(target, 15, false, false, false, [reg; 4]));
        }
        words.push(enc_sopp(1, 0));
        let out = translate_as(&words, Rdna2StageOverride::Vertex);
        assert_eq!(out.binding_summary.output_locations, vec![0, 15]);
        let mut module = naga::front::wgsl::parse_str(&out.wgsl).unwrap();
        let mut function = module.entry_points.remove(0).function;
        let naga::TypeInner::Struct { members, .. } = &module.types[function.result.as_ref().unwrap().ty].inner else {
            panic!("expected vertex output struct");
        };
        let fields: Vec<_> = members.iter().enumerate().filter_map(|(i, member)| {
            match member.binding {
                Some(naga::Binding::Location { location, .. }) => Some((location, i)),
                _ => None,
            }
        }).collect();
        let args = vec![Val::U(0); function.arguments.len()];
        function.name = Some("param15_probe".into());
        module.functions.append(function, naga::Span::UNDEFINED);
        let result = call_function(&module, "param15_probe", args);
        for (location, member) in fields {
            let expected = if location == 0 && reverse { 0.25 } else { 0.75 };
            assert_eq!(result.comps()[member].comps(), vec![Val::F(expected); 4].as_slice());
        }
    }
}

#[test]
fn param15_mirror_does_not_exceed_existing_interface_budget() {
    let mut words = vec![enc_vop1(1, 0, 242)];
    words.extend(enc_exp(12, 15, false, false, false, [0; 4]));
    for target in 32..=47 {
        words.extend(enc_exp(target, 15, false, false, false, [0; 4]));
    }
    words.push(enc_sopp(1, 0));
    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert_eq!(out.binding_summary.output_locations, (0..15).collect::<Vec<_>>());

    // Manifest filler retranslation also consumes capacity before the mirror.
    let mut words = vec![enc_vop1(1, 0, 242)];
    words.extend(enc_exp(12, 15, false, false, false, [0; 4]));
    words.extend(enc_exp(47, 15, false, true, false, [0; 4]));
    words.push(enc_sopp(1, 0));
    let options = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Vertex,
        extra_vs_output_params: (1..15).collect(),
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &options).unwrap();
    assert_eq!(out.binding_summary.output_locations, (0..15).collect::<Vec<_>>());
}

// -----------------------------------------------------------------------
// S28: GFX10 VOP2 slots, 64-bit SOP2/SOPC, mul_hi, 64-bit shifts, class, s_barrier
// -----------------------------------------------------------------------

pub(super) fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

/// VOP3B encoding (`sdst` in bits [14:8]) for carry-out ops such as `v_add_co_ci_u32_e64`.
pub(super) fn enc_vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(sdst & 0x7F) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

pub(super) fn translate_as(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let options = Rdna2TranslateOptions {
        stage,
        ..Rdna2TranslateOptions::default()
    };
    translate_rdna2_to_wgsl(&bytes, &options)
        .unwrap_or_else(|e| panic!("translation must succeed: {e}"))
}

/// Right-hand side of the last `name = <rhs>;` assignment in the WGSL text.
pub(super) fn last_assignment(wgsl: &str, name: &str) -> Option<String> {
    let prefix = format!("{name} = ");
    wgsl.lines()
        .map(str::trim)
        .rfind(|line| line.starts_with(&prefix) && line.ends_with(';'))
        .map(|line| line[prefix.len()..line.len() - 1].to_string())
}

/// Reference multiply-high values computed with native 64-bit integers.
pub(super) fn ref_mul_hi_u32(a: u32, b: u32) -> u32 {
    ((u64::from(a) * u64::from(b)) >> 32) as u32
}

pub(super) fn ref_mul_hi_i32(a: u32, b: u32) -> u32 {
    ((i64::from(a as i32) * i64::from(b as i32)) >> 32) as u32
}

/// Reference `v_cmp_class_f32` class index computed with Rust's `f32::classify`.
pub(super) fn ref_f32_class(bits: u32) -> u32 {
    let f = f32::from_bits(bits);
    let neg = (bits >> 31) != 0;
    match f.classify() {
        std::num::FpCategory::Nan => u32::from((bits & 0x0040_0000) != 0),
        std::num::FpCategory::Infinite => {
            if neg {
                2
            } else {
                9
            }
        }
        std::num::FpCategory::Normal => {
            if neg {
                3
            } else {
                8
            }
        }
        std::num::FpCategory::Subnormal => {
            if neg {
                4
            } else {
                7
            }
        }
        std::num::FpCategory::Zero => {
            if neg {
                5
            } else {
                6
            }
        }
    }
}

#[test]
fn translates_gfx10_vop2_alu_fmac_madk_carry_and_pkrtz_ops_with_zero_unsupported() {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.push(enc_vop1(0x01, 2, 244)); // v_mov_b32 v2, 2.0
    words.push(enc_vop2(0x2B, 3, 256 + 1, 2)); // v_fmac_f32 v3, v1, v2
    words.push(enc_vop2(0x2C, 4, 256 + 1, 2)); // v_fmamk_f32 v4, v1, K, v2
    words.push(0x4040_0000); //   K = 3.0
    words.push(enc_vop2(0x2D, 5, 256 + 1, 2)); // v_fmaak_f32 v5, v1, v2, K
    words.push(0x3F00_0000); //   K = 0.5
    words.push(enc_vop2(0x1F, 3, 256 + 4, 5)); // v_mac_f32 v3, v4, v5
    words.push(enc_vop2(0x20, 6, 256 + 1, 2)); // v_madmk_f32 v6, v1, K, v2
    words.push(0x4000_0000); //   K = 2.0
    words.push(enc_vop2(0x21, 7, 128 + 3, 2)); // v_madak_f32 v7, 3, v2, K (inline src0; K still present)
    words.push(0x4000_0000); //   K = 2.0
    words.push(enc_vop1(0x01, 8, 128 + 7)); // v_mov_b32 v8, 7
    words.push(enc_vop1(0x01, 9, 0xFF)); // v_mov_b32 v9, 0x89abcdef
    words.push(0x89AB_CDEF);
    words.push(enc_vop2(0x25, 10, 256 + 8, 9)); // v_add_nc_u32 v10, v8, v9
    words.push(enc_vop2(0x26, 11, 256 + 10, 8)); // v_sub_nc_u32 v11, v10, v8
    words.push(enc_vop2(0x27, 12, 256 + 8, 11)); // v_subrev_nc_u32 v12, v8, v11
    words.push(enc_vop2(0x1E, 13, 256 + 11, 12)); // v_xnor_b32 v13, v11, v12
    words.push(enc_vop2(0x1B, 14, 128 + 63, 13)); // v_and_b32 v14, 63, v13
    words.push(enc_vop2(0x1C, 14, 256 + 14, 8)); // v_or_b32 v14, v14, v8
    words.push(enc_vop2(0x1D, 14, 256 + 14, 9)); // v_xor_b32 v14, v14, v9
    words.push(enc_vop2(0x1A, 15, 128 + 2, 14)); // v_lshlrev_b32 v15, 2, v14
    words.push(enc_vop2(0x16, 16, 128 + 1, 15)); // v_lshrrev_b32 v16, 1, v15
    words.push(enc_vop2(0x18, 17, 128 + 1, 15)); // v_ashrrev_i32 v17, 1, v15
    words.push(enc_vop2(0x0C, 18, 256 + 9, 15)); // v_mul_hi_u32_u24 v18, v9, v15
    words.push(enc_vop2(0x0A, 19, 256 + 9, 17)); // v_mul_hi_i32_i24 v19, v9, v17
    words.extend_from_slice(&enc_vop3b(0x30F, 20, 106, 256 + 9, 256 + 9, 0)); // v_add_co_u32 v20, vcc, v9, v9
    words.push(enc_vop2(0x28, 21, 256 + 9, 9)); // v_add_co_ci_u32 v21, vcc, v9, v9, vcc
    words.push(enc_vop2(0x29, 22, 256 + 8, 21)); // v_sub_co_ci_u32 v22, vcc, v8, v21, vcc
    words.push(enc_vop2(0x2A, 23, 256 + 8, 22)); // v_subrev_co_ci_u32 v23, vcc, v8, v22, vcc
    words.extend_from_slice(&enc_vop3b(0x128, 24, 4, 256 + 22, 256 + 23, 106)); // v_add_co_ci_u32_e64 v24, s[4:5], v22, v23, vcc
    words.extend_from_slice(&enc_vop3b(0x129, 25, 106, 256 + 24, 256 + 23, 4)); // v_sub_co_ci_u32_e64 v25, vcc, v24, v23, s[4:5]
    words.push(enc_vop2(0x2F, 26, 256 + 3, 4)); // v_cvt_pkrtz_f16_f32 v26, v3, v4
    words.extend_from_slice(&enc_vop3(0x12F, 27, 256 + 6, 256 + 7, 0, true, 0, 0, 0)); // VOP3 pkrtz clamp
    words.push(enc_vop1(0x06, 28, 256 + 25)); // v_cvt_f32_u32 v28, v25
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [3, 5, 26, 28]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_as(&words, Rdna2StageOverride::Auto);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("fma("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pack2x16float("), "WGSL:\n{}", out.wgsl);
    // Carry chains flow through the VCC lane bit and the SGPR lane mask s[4:5];
    // `ir_opt` forwards and dead-store-eliminates the straight-line temps into carry selects.
    assert!(out.wgsl.contains("select(0u, 1u,"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("var s_5_"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn vop2_only_madk_forms_are_rejected_in_vop3_encoding() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0x12C, 1, 256, 256, 0, false, 0, 0, 0)); // invalid v_fmamk_f32_e64
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 1, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("v_fmamk_f32"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_64bit_sop2_bitwise_cselect_shift_and_sopc_ops_on_runtime_sgpr_pairs() {
    let mut words = Vec::new();
    // s[0:3] are runtime values (read before written).
    words.push(enc_sop2(0x0F, 8, 0, 2)); // s_and_b64 s[8:9], s[0:1], s[2:3]
    words.push(enc_sop2(0x11, 10, 0, 2)); // s_or_b64 s[10:11], s[0:1], s[2:3]
    words.push(enc_sop2(0x13, 12, 0, 2)); // s_xor_b64 s[12:13], s[0:1], s[2:3]
    words.push(enc_sop2(0x15, 14, 0, 2)); // s_andn2_b64 s[14:15], s[0:1], s[2:3]
    words.push(enc_sop2(0x17, 16, 0, 8)); // s_orn2_b64 s[16:17], s[0:1], s[8:9]
    words.push(enc_sop2(0x19, 18, 0, 8)); // s_nand_b64 s[18:19], s[0:1], s[8:9]
    words.push(enc_sop2(0x1B, 20, 0, 8)); // s_nor_b64 s[20:21], s[0:1], s[8:9]
    words.push(enc_sop2(0x1D, 22, 0, 8)); // s_xnor_b64 s[22:23], s[0:1], s[8:9]
    words.push(enc_sopc(0x13, 8, 10)); // s_cmp_lg_u64 s[8:9], s[10:11]
    words.push(enc_sop2(0x0B, 24, 0, 2)); // s_cselect_b64 s[24:25], s[0:1], s[2:3]
    words.push(enc_sopc(0x0D, 0, 128 + 3)); // s_bitcmp1_b32 s0, 3
    words.push(enc_sop2(0x0A, 26, 0, 1)); // s_cselect_b32 s26, s0, s1
    words.push(enc_sopc(0x0C, 0, 2)); // s_bitcmp0_b32 s0, s2
    words.push(enc_sopc(0x0E, 0, 2)); // s_bitcmp0_b64 s[0:1], s2
    words.push(enc_sopc(0x0F, 0, 128 + 1)); // s_bitcmp1_b64 s[0:1], 1
    words.push(enc_sopc(0x12, 0, 2)); // s_cmp_eq_u64 s[0:1], s[2:3]
    words.push(enc_sop2(0x1F, 28, 0, 2)); // s_lshl_b64 s[28:29], s[0:1], s2
    words.push(enc_sop2(0x21, 30, 0, 2)); // s_lshr_b64 s[30:31], s[0:1], s2
    words.push(enc_sop2(0x23, 32, 0, 2)); // s_ashr_i64 s[32:33], s[0:1], s2
    words.push(enc_sop2(0x35, 34, 0, 1)); // s_mul_hi_u32 s34, s0, s1
    words.push(enc_sop2(0x36, 35, 0, 1)); // s_mul_hi_i32 s35, s0, s1
    words.push(enc_sop2(0x15, 106, 126, 8)); // s_andn2_b64 vcc, exec, s[8:9]
    words.push(enc_sop2(0x13, 106, 126, 106)); // s_xor_b64 vcc, exec, vcc
    words.push(enc_sop2(0x0F, 126, 126, 106)); // s_and_b64 exec, exec, vcc (exec write is a no-op)
    words.push(enc_vop2(0x01, 1, 128, 0)); // v_cndmask_b32 v1, 0, v0, vcc
    // Observe the runtime 64-bit results via LDS so store-to-load forwarding + dead-local
    // pruning keep the translated 64-bit arithmetic observable.
    for (slot, sreg) in [8u16, 12, 24, 28, 30, 32, 34, 35].into_iter().enumerate() {
        words.push(enc_vop2(0x1D, 1, sreg, 1)); // v_xor_b32 v1, sreg, v1
        let _ = slot;
    }
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0)); // ds_write_b32
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("lds["), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("select("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("wg_id.x"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("i64") && !out.wgsl.contains("u64"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn scalar_mul_hi_shift64_bitwise64_and_sopc_constant_fold_to_exact_reference_values() {
    // With literal / inline-constant operands every emitted u32 op folds in Rust, so the
    // stored constants prove the half-word mul-hi, pair-shift, and 64-bit bitwise trees.
    let a = 0xDEAD_BEEFu32;
    let b = 0x9E37_79B9u32;
    // (program body, register name, expected RHS)
    let cases: Vec<(Vec<u32>, &str, String)> = vec![
        (
            vec![enc_sop2(0x35, 4, 0xFF, 0xFF), a],
            "s_4_",
            format!("{}u", ref_mul_hi_u32(a, a)),
        ),
        (
            vec![enc_sop2(0x35, 4, 0xFF, 0xFF), b],
            "s_4_",
            format!("{}u", ref_mul_hi_u32(b, b)),
        ),
        (
            vec![enc_sop2(0x35, 4, 0xFF, 128 + 64), b],
            "s_4_",
            format!("{}u", ref_mul_hi_u32(b, 64)),
        ),
        (
            vec![enc_sop2(0x36, 4, 0xFF, 0xFF), a],
            "s_4_",
            format!("{}u", ref_mul_hi_i32(a, a)),
        ),
        (
            vec![enc_sop2(0x36, 4, 0xFF, 192 + 7), b],
            "s_4_",
            format!("{}u", ref_mul_hi_i32(b, (-7i32) as u32)),
        ),
        (
            vec![enc_sop2(0x36, 4, 0xFF, 128 + 5), 0x7FFF_FFFF],
            "s_4_",
            format!("{}u", ref_mul_hi_i32(0x7FFF_FFFF, 5)),
        ),
        // s_lshr_b64 s[4:5], -1, 36 -> (0x0fffffff, 0)
        (
            vec![enc_sop2(0x21, 4, 193, 128 + 36)],
            "s_4_",
            format!("{}u", 0x0FFF_FFFFu32),
        ),
        (
            vec![enc_sop2(0x21, 4, 193, 128 + 36)],
            "s_5_",
            "0u".to_string(),
        ),
        // s_lshr_b64 s[4:5], -1, 4 -> (0xffffffff, 0x0fffffff)
        (
            vec![enc_sop2(0x21, 4, 193, 128 + 4)],
            "s_4_",
            format!("{}u", u32::MAX),
        ),
        (
            vec![enc_sop2(0x21, 4, 193, 128 + 4)],
            "s_5_",
            format!("{}u", 0x0FFF_FFFFu32),
        ),
        // s_lshl_b64 s[4:5], 0x80000001 (zero-extended), 31 -> (0x80000000, 0x40000000)
        (
            vec![enc_sop2(0x1F, 4, 0xFF, 128 + 31), 0x8000_0001],
            "s_4_",
            format!("{}u", 0x8000_0000u32),
        ),
        (
            vec![enc_sop2(0x1F, 4, 0xFF, 128 + 31), 0x8000_0001],
            "s_5_",
            format!("{}u", 0x4000_0000u32),
        ),
        // s_lshl_b64 s[4:5], 0x12345678, 44 -> (0, 0x45678000)
        (
            vec![enc_sop2(0x1F, 4, 0xFF, 128 + 44), 0x1234_5678],
            "s_4_",
            "0u".to_string(),
        ),
        (
            vec![enc_sop2(0x1F, 4, 0xFF, 128 + 44), 0x1234_5678],
            "s_5_",
            format!("{}u", 0x4567_8000u32),
        ),
        // shift amount is masked to 6 bits: s_lshr_b64 s[4:5], 0x12345678, 64 -> unchanged
        (
            vec![enc_sop2(0x21, 4, 0xFF, 128 + 64), 0x1234_5678],
            "s_4_",
            format!("{}u", 0x1234_5678u32),
        ),
        // s_ashr_i64 s[4:5], -16, 2 -> (0xfffffffc, 0xffffffff)
        (
            vec![enc_sop2(0x23, 4, 208, 128 + 2)],
            "s_4_",
            format!("{}u", 0xFFFF_FFFCu32),
        ),
        (
            vec![enc_sop2(0x23, 4, 208, 128 + 2)],
            "s_5_",
            format!("{}u", u32::MAX),
        ),
        // s_ashr_i64 s[4:5], -16, 40 -> (0xffffffff, 0xffffffff)
        (
            vec![enc_sop2(0x23, 4, 208, 128 + 40)],
            "s_4_",
            format!("{}u", u32::MAX),
        ),
        // 64-bit bitwise: s_andn2_b64 s[4:5], 0xf0f0f0f1, -2 -> (0xf0f0f0f1 & ~0xfffffffe, 0 & ~0xffffffff)
        (
            vec![enc_sop2(0x15, 4, 0xFF, 194), 0xF0F0_F0F1],
            "s_4_",
            "1u".to_string(),
        ),
        (
            vec![enc_sop2(0x1B, 4, 128, 128)],
            "s_5_",
            format!("{}u", u32::MAX),
        ), // s_nor_b64 0, 0
        (
            vec![enc_sop2(0x1D, 4, 0xFF, 193), 0xF0F0_F0F0],
            "s_4_",
            format!("{}u", 0xF0F0_F0F0u32),
        ), // s_xnor_b64 x, -1
        (
            vec![enc_sop2(0x1D, 4, 0xFF, 193), 0xF0F0_F0F0],
            "s_5_",
            "0u".to_string(),
        ),
        // scc = ((lo | hi) != 0) for 64-bit bitwise ops (read back by s_cselect_b32)
        (
            vec![enc_sop2(0x13, 4, 193, 193), enc_sop2(0x0A, 6, 128, 128)],
            "scc",
            "false".to_string(),
        ),
        (
            vec![
                enc_sop2(0x11, 4, 128, 0xFF),
                0x0000_0100,
                enc_sop2(0x0A, 6, 128, 128),
            ],
            "scc",
            "true".to_string(),
        ),
        // SOPC bit tests and 64-bit compares
        (
            vec![enc_sopc(0x0D, 0xFF, 128 + 3), 0x8],
            "scc",
            "true".to_string(),
        ),
        (
            vec![enc_sopc(0x0D, 0xFF, 128 + 35), 0x8],
            "scc",
            "true".to_string(),
        ), // 35 & 31 == 3
        (
            vec![enc_sopc(0x0C, 0xFF, 128 + 3), 0x8],
            "scc",
            "false".to_string(),
        ),
        (
            vec![enc_sopc(0x0C, 0xFF, 128 + 2), 0x8],
            "scc",
            "true".to_string(),
        ),
        (
            vec![enc_sopc(0x0F, 193, 128 + 63)],
            "scc",
            "true".to_string(),
        ), // bit 63 of -1
        (
            vec![enc_sopc(0x0F, 0xFF, 128 + 33), 0x2],
            "scc",
            "false".to_string(),
        ), // hi = 0
        (
            vec![enc_sopc(0x0E, 0xFF, 128 + 1), 0x2],
            "scc",
            "false".to_string(),
        ),
        (vec![enc_sopc(0x12, 193, 193)], "scc", "true".to_string()),
        (
            vec![enc_sopc(0x12, 193, 0xFF), u32::MAX],
            "scc",
            "false".to_string(),
        ), // hi differs
        (
            vec![enc_sopc(0x13, 128 + 1, 128 + 1)],
            "scc",
            "false".to_string(),
        ),
        (
            vec![enc_sopc(0x13, 128 + 1, 128 + 2)],
            "scc",
            "true".to_string(),
        ),
        // VCC destinations receive this lane's bit (bit 0 of lo)
        (
            vec![enc_sop2(0x13, 106, 126, 128 + 1)],
            "vcc",
            "false".to_string(),
        ), // s_xor_b64 vcc, exec, 1
        (
            vec![enc_sop2(0x13, 106, 126, 128 + 2)],
            "vcc",
            "true".to_string(),
        ), // s_xor_b64 vcc, exec, 2
    ];
    // Append a live LDS read/store of `reg` so dead-local elimination keeps the tested
    // architectural register observable in the compute shader without altering its assignment.
    let keep_compute_reg_live = |words: &mut Vec<u32>, reg: &str| {
        if let Some(s) = reg
            .strip_prefix("s_")
            .and_then(|r| r.strip_suffix('_'))
            .and_then(|n| n.parse::<u16>().ok())
        {
            words.push(enc_vop1(0x01, 250, s)); // v_mov_b32 v250, sN
            words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 250, 0, 0)); // ds_write_b32
        } else if reg == "vcc" {
            words.push(enc_vop2(0x01, 250, 128, 0)); // v_cndmask_b32 v250, 0, v0, vcc
            words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 250, 0, 0));
        } else if reg == "scc" {
            words.push(enc_sop2(0x0A, 90, 128 + 1, 128)); // s_cselect_b32 s90, 1, 0 (reads scc)
            words.push(enc_vop1(0x01, 250, 90));
            words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 250, 0, 0));
        }
    };
    for (body, reg, expect) in cases {
        let mut words = body.clone();
        keep_compute_reg_live(&mut words, reg);
        words.push(enc_sopp(0x01, 0));
        let out = translate_as(&words, Rdna2StageOverride::Compute);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        // Store-to-load forwarding may fold `reg` straight into the `lds[...] = ...;` store.
        let expected_lds_rhs = match (reg, expect.as_str()) {
            ("vcc", "true") => "local_id.x",
            ("vcc", "false") => "0u",
            ("scc", "true") => "1u",
            ("scc", "false") => "0u",
            (_, val) => val,
        };
        let matched = last_assignment(&out.wgsl, reg).as_deref() == Some(expected_lds_rhs)
            || last_assignment(&out.wgsl, reg).as_deref() == Some(expect.as_str())
            || (reg == "scc"
                && last_assignment(&out.wgsl, "s_90_").as_deref() == Some(expected_lds_rhs))
            || out
                .wgsl
                .contains(&format!("] = {expected_lds_rhs};"));
        assert!(
            matched,
            "program {body:08x?} -> {reg} expected {expect} (or lds = {expected_lds_rhs}):\n{}",
            out.wgsl
        );
    }
}

#[test]
fn vector_mul_hi_and_shift64_ops_translate_with_runtime_operands_and_validate() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0x16A, 2, 256, 6, 0, false, 0, 0, 0)); // v_mul_hi_u32 v2, v0, s6
    words.extend_from_slice(&enc_vop3(0x16C, 3, 256, 256 + 2, 0, false, 0, 0, 0)); // v_mul_hi_i32 v3, v0, v2
    words.extend_from_slice(&enc_vop3(0x16A, 10, 0xFF, 256 + 3, 0, false, 0, 0, 0)); // v_mul_hi_u32 v10, lit, v3
    words.push(0x0001_0001);
    words.extend_from_slice(&enc_vop3(0x300, 4, 256, 256 + 2, 0, false, 0, 0, 0)); // v_lshrrev_b64 v[4:5], v0, v[2:3]
    words.extend_from_slice(&enc_vop3(0x2FF, 6, 6, 0, 0, false, 0, 0, 0)); // v_lshlrev_b64 v[6:7], s6, s[0:1]
    words.extend_from_slice(&enc_vop3(0x301, 8, 7, 256 + 4, 0, false, 0, 0, 0)); // v_ashrrev_i64 v[8:9], s7, v[4:5]
    words.extend_from_slice(&enc_vop3(0x300, 11, 128 + 40, 193, 0, false, 0, 0, 0)); // v_lshrrev_b64 v[11:12], 40, -1
    // Observe v8, v9, v10, and constant-folded v11/v12 in LDS so all runtime mul_hi / shift64
    // chains stay observable after store-to-load forwarding + dead-local pruning.
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 11, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 12, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 8, 0, 0, 8, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 12, 0, 0, 9, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 16, 0, 0, 10, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    // 16-bit half-word products and 6-bit masked shift amounts; no 64-bit integer types.
    assert!(out.wgsl.contains("65535u"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("63u"), "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("u64") && !out.wgsl.contains("i64"),
        "WGSL:\n{}",
        out.wgsl
    );
    // Constant-folded v11/v12 (`v_lshrrev_b64 v[11:12], 40, -1` -> 0x00FFFFFF, 0) are
    // forwarded straight into the LDS stores; runtime mul_hi/shift64 ops remain validated.
    assert!(
        out.wgsl.contains("= 16777215u;") && out.wgsl.contains("= 0u;"),
        "expected constant-folded v11/v12 in LDS stores:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn v_cmp_class_f32_constant_folds_to_reference_ieee754_classes() {
    let values: [u32; 14] = [
        0x7F80_0001, // signaling NaN
        0x7FC0_0000, // quiet NaN
        0xFF80_0000, // -Inf
        0xBF80_0000, // -1.0 (normal)
        0x8000_0001, // -subnormal
        0x8000_0000, // -0
        0x0000_0000, // +0
        0x0000_0001, // +subnormal
        0x3F80_0000, // +1.0 (normal)
        0x7F80_0000, // +Inf
        0x0000_0080, // +subnormal with mantissa bit 7 set
        0x0000_0100, // +subnormal with mantissa bit 8 set (bit 7 clear)
        0x3F80_0100, // +normal with bit 8 set
        0x3F80_0080, // +normal with bit 8 clear
    ];
    // (src1 operand encoding, mask value); `None` reuses the shared VOP3 literal (mask == bits).
    let masks: [(Option<u16>, u32); 11] = [
        (Some(128), 0),
        (Some(128 + 1), 1),
        (Some(128 + 2), 2),
        (Some(128 + 4), 4),
        (Some(128 + 8), 8),
        (Some(128 + 16), 16),
        (Some(128 + 32), 32),
        (Some(128 + 63), 63),
        (Some(128 + 64), 64),
        (Some(193), u32::MAX),
        (None, 0),
    ];
    for bits in values {
        let class = ref_f32_class(bits);
        for (mask_src, mask_val) in masks {
            let (src1, mask) = match mask_src {
                Some(src) => (src, mask_val),
                None => (0xFF, bits),
            };
            let mut words = Vec::new();
            // v_cmp_class_f32_e64 vcc, lit(bits), mask
            words.extend_from_slice(&enc_vop3(0x088, 106, 0xFF, src1, 0, false, 0, 0, 0));
            words.push(bits);
            words.push(enc_vop2(0x01, 250, 128, 0)); // observe vcc so ir_opt keeps it live
            words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 250, 0, 0));
            words.push(enc_sopp(0x01, 0));
            let out = translate_as(&words, Rdna2StageOverride::Compute);
            assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
            let expect = ((mask >> class) & 1) != 0;
            let expect_str = if expect { "true" } else { "false" };
            let expect_lds = if expect { "local_id.x" } else { "0u" };
            assert!(
                last_assignment(&out.wgsl, "vcc").as_deref() == Some(expect_str)
                    || out.wgsl.contains(&format!("] = {expect_lds};")),
                "bits {bits:#010x} (class {class}) mask {mask:#x} expect {expect}:\n{}",
                out.wgsl
            );
        }
    }

    // |x| and -x source modifiers act on the raw sign bit: class(-|-1.0|) == -normal.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(
        0x088,
        106,
        0xFF,
        128 + 8,
        0,
        false,
        0,
        0b01,
        0b01,
    ));
    words.push(0xBF80_0000);
    words.push(enc_vop2(0x01, 250, 128, 0));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 250, 0, 0));
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(
        last_assignment(&out.wgsl, "vcc").as_deref() == Some("true")
            || out.wgsl.contains("] = local_id.x;"),
        "WGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn v_cmp_class_f32_runtime_vopc_and_vop3_sgpr_forms_validate() {
    let mut words = Vec::new();
    words.push(enc_vopc(0x88, 256, 1)); // v_cmp_class_f32 vcc, v0, v1
    words.push(enc_vop2(0x01, 2, 128, 0)); // v_cndmask_b32 v2, 0, v0, vcc
    words.extend_from_slice(&enc_vop3(0x088, 10, 256 + 2, 0xFF, 0, false, 0, 0b01, 0)); // v_cmp_class_f32 s[10:11], |v2|, 0x3ff
    words.push(0x3FF);
    words.push(enc_sop2(0x0F, 106, 10, 106)); // s_and_b64 vcc, s[10:11], vcc
    words.push(enc_vop2(0x01, 3, 128, 2)); // v_cndmask_b32 v3, 0, v2, vcc
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 3, 2, 3]));
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    // Lane-mask SGPR destinations are canonical (lo = lane bit forwarded into `select`,
    // dead hi `s_11_` pruned by ir_opt).
    assert!(out.wgsl.contains("1023u"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("& 1u"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("var s_11_"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s_barrier_emits_workgroup_barrier_only_in_compute_and_a_note_elsewhere() {
    let body = |words: &mut Vec<u32>| {
        words.push(enc_vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
        words.push(enc_sopp(0x0A, 0)); // s_barrier
    };

    // Compute: real workgroup barrier.
    let mut cs = Vec::new();
    body(&mut cs);
    cs.push(enc_sopp(0x01, 0));
    let out = translate_as(&cs, Rdna2StageOverride::Compute);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("workgroupBarrier()"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("// note"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Vertex: barrier must not be emitted (WGSL forbids it outside compute).
    let mut vs = Vec::new();
    body(&mut vs);
    vs.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 1, 1, 1])); // exp pos0
    vs.push(enc_sopp(0x01, 0));
    let out = translate_as(&vs, Rdna2StageOverride::Vertex);
    assert_eq!(out.stage, ShaderStage::Vertex);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("workgroupBarrier()"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl
            .contains("// note [0x0004] s_barrier: no-op in vertex stage (workgroupBarrier is compute-only)"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Fragment: same benign no-op.
    let mut ps = Vec::new();
    body(&mut ps);
    ps.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1])); // exp mrt0
    ps.push(enc_sopp(0x01, 0));
    let out = translate_as(&ps, Rdna2StageOverride::Pixel);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("workgroupBarrier()"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("s_barrier: no-op in "),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

// -- S30: structured control flow & exec_mask (rdna2_cfg wiring) --

/// SOPP `simm16` for a branch at byte `from` to byte `to` (`to = from + 4 + simm * 4`).
pub(super) fn branch_simm(from: usize, to: usize) -> u16 {
    (((to as i64 - from as i64 - 4) / 4) as i16) as u16
}

pub(super) fn structured_tree(words: &[u32]) -> StructuredNode {
    let insts = decode_program(&words_to_bytes(words));
    structure_cfg(&ControlFlowGraph::from_instructions(&insts))
}

pub(super) fn tree_has_else(node: &StructuredNode) -> bool {
    match node {
        StructuredNode::If {
            then_branch,
            else_branch,
            ..
        } => else_branch.is_some() || tree_has_else(then_branch),
        StructuredNode::Seq(nodes) => nodes.iter().any(tree_has_else),
        StructuredNode::Loop { body } => tree_has_else(body),
        _ => false,
    }
}

pub(super) fn tree_has_loop(node: &StructuredNode) -> bool {
    match node {
        StructuredNode::Loop { .. } => true,
        StructuredNode::If {
            then_branch,
            else_branch,
            ..
        } => tree_has_loop(then_branch) || else_branch.as_deref().is_some_and(tree_has_loop),
        StructuredNode::Seq(nodes) => nodes.iter().any(tree_has_loop),
        _ => false,
    }
}

#[test]
fn s_cbranch_scc0_if_skip_and_s_branch_diamond_lift_to_structured_wgsl() {
    // If-skip (compute, runtime-dynamic `s0 == wg_id.x` with live buffer store):
    //   s_cmp_eq_u32 s0, 3 ; s_cbranch_scc0 L
    //   v_mov_b32 v1, 1.0 ; buffer_store_dword v1, v0, s[8:11]
    // L: s_endpgm
    let mut words = vec![
        enc_sopc(0x06, 0, 131),
        enc_sopp(0x04, branch_simm(4, 20)),
        enc_vop1(0x01, 1, 242),
    ];
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 1, 0, 2, false));
    words.push(enc_sopp(0x01, 0));
    let tree = structured_tree(&words);
    assert!(tree.is_fully_structured(), "{tree:?}");
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.translated_op_count, 5, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("if "), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("switch"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("exec_mask"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // If/else diamond with an `s_branch` merge (pixel, runtime-dynamic `v0` attr):
    //   v_interp_p1_f32 v0, attr0.x ; v_cmp_lt_f32 vcc, 0.5, v0 ; s_cbranch_vccnz ELSE
    //   v_mov_b32 v1, 1.0 ; s_branch MERGE
    // ELSE: v_mov_b32 v1, 2.0
    // MERGE: v_add_f32 v2, v1, v1 ; exp mrt0 v2 x4 ; s_endpgm
    let mut words = vec![
        enc_vintrp(0, 0, 0, 0, 0),
        enc_vopc(0x01, 240, 0),
        enc_sopp(0x07, branch_simm(8, 20)),
        enc_vop1(0x01, 1, 242),
        enc_sopp(0x02, branch_simm(16, 24)),
        enc_vop1(0x01, 1, 244),
        enc_vop2(0x03, 2, 257, 1),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 2, 2, 2]));
    words.push(enc_sopp(0x01, 0));
    let tree = structured_tree(&words);
    assert!(tree.is_fully_structured(), "{tree:?}");
    assert!(tree_has_else(&tree), "{tree:?}");
    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.translated_op_count, 9, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("} else {") || out.wgsl.contains("select(1f, 2f,"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("= ps_out;"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("return;"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s_and_saveexec_b32_execz_if_else_diamond_models_single_lane_exec_mask() {
    // LLVM-style divergent if/else:
    //   v_mov_b32 v0, 1.0 ; v_cmp_lt_f32 vcc, 0.5, v0
    //   s_and_saveexec_b32 s2, vcc_lo ; s_xor_b32 s2, exec_lo, s2
    //   s_cbranch_execz ELSE
    //   v_mov_b32 v1, 2.0
    // ELSE: s_or_saveexec_b32 s2, s2 ; s_xor_b32 exec_lo, exec_lo, s2
    //   s_cbranch_execz END
    //   v_mov_b32 v1, 4.0
    // END: s_or_b32 exec_lo, exec_lo, s2 ; exp mrt0 v1 x4 ; s_endpgm
    let mut words = vec![
        enc_vop1(0x01, 0, 242),
        enc_vopc(0x01, 240, 0),
        enc_sop1(0x3C, 2, 106),
        enc_sop2(0x12, 2, 126, 2),
        enc_sopp(0x08, branch_simm(16, 24)),
        enc_vop1(0x01, 1, 244),
        enc_sop1(0x3D, 2, 2),
        enc_sop2(0x12, 126, 126, 2),
        enc_sopp(0x08, branch_simm(32, 40)),
        enc_vop1(0x01, 1, 246),
        enc_sop2(0x10, 126, 126, 2),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));

    let tree = structured_tree(&words);
    assert!(tree.is_fully_structured(), "{tree:?}");
    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.translated_op_count, 13, "WGSL:\n{}", out.wgsl);
    // Constant `0.5 < 1.0` folds to `true` via `expr_canon`, proving the `else` and `discard`
    // paths are dead and collapsing the output directly to `vec4<f32>(2f, 2f, 2f, 2f)`.
    assert!(
        out.wgsl.contains("vec4<f32>(2f, 2f, 2f, 2f)")
            || (out.wgsl.matches("\nif ").count() >= 3
                && out.wgsl.contains("v_1_ = 2f;")
                && out.wgsl.contains("v_1_ = 4f;")),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn nested_loop_exit_past_outer_loop_lowers_without_dispatcher() {
    // OUTER: s_add_u32 s0, s0, 1
    // INNER: v_add_f32 v1, 1.0, v1 ; s_cmp_lt_u32 s0, 4 ; s_cbranch_scc0 FAR (leaves both loops)
    //   s_cmp_lt_u32 s0, 3 ; s_cbranch_scc1 INNER ; s_cmp_lt_u32 s0, 2 ; s_cbranch_scc1 OUTER
    //   v_mov_b32 v1, 2.0 ; s_branch JOIN
    // FAR: v_mov_b32 v1, 4.0
    // JOIN: exp mrt0 v1 x4 ; s_endpgm
    let mut words = vec![
        enc_vop1(0x01, 1, 128),
        enc_sop1(0x03, 0, 128),
        enc_sop2(0x00, 0, 0, 129),
        enc_vop2(0x03, 1, 242, 1),
        enc_sopc(0x0A, 0, 132),
        enc_sopp(0x04, branch_simm(20, 48)),
        enc_sopc(0x0A, 0, 131),
        enc_sopp(0x05, branch_simm(28, 12)),
        enc_sopc(0x0A, 0, 130),
        enc_sopp(0x05, branch_simm(36, 8)),
        enc_vop1(0x01, 1, 244),
        enc_sopp(0x02, branch_simm(44, 52)),
        enc_vop1(0x01, 1, 246),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));

    let tree = structured_tree(&words);
    assert!(tree.is_fully_structured(), "{tree:?}");
    assert!(tree.uses_selector(), "{tree:?}");
    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:
{}", out.wgsl);
    assert!(!out.wgsl.contains("switch"), "WGSL:
{}", out.wgsl);
    assert!(out.wgsl.contains("_pg6_sel"), "WGSL:
{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn backward_s_cbranch_scc1_loop_reloads_accumulators_every_iteration() {
    //   v_mov_b32 v1, 0 ; s_mov_b32 s0, 0
    // LOOP: v_add_f32 v1, 1.0, v1 ; s_add_u32 s0, s0, 1
    //   s_cmp_lt_u32 s0, 4 ; s_cbranch_scc1 LOOP
    //   exp mrt0 v1 x4 ; s_endpgm
    let mut words = vec![
        enc_vop1(0x01, 1, 128),
        enc_sop1(0x03, 0, 128),
        enc_vop2(0x03, 1, 242, 1),
        enc_sop2(0x00, 0, 0, 129),
        enc_sopc(0x0A, 0, 132),
        enc_sopp(0x05, branch_simm(20, 8)),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));

    let tree = structured_tree(&words);
    assert!(tree.is_fully_structured(), "{tree:?}");
    assert!(tree_has_loop(&tree), "{tree:?}");
    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.translated_op_count, 8, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("loop {"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("_pg6_loop"), "WGSL:\n{}", out.wgsl);
    // Constant-folding must never carry the pre-loop `0` into the loop body: the
    // accumulators are re-loaded from their `var`s on every iteration.
    assert!(!out.wgsl.contains("v_1_ = 1f;"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("s_0_ = 1u;"), "WGSL:\n{}", out.wgsl);
    let loop_body = &out.wgsl[out.wgsl.find("loop {").unwrap()..];
    assert!(loop_body.contains("= v_1_;"), "WGSL:\n{}", out.wgsl);
    assert!(loop_body.contains("= s_0_;"), "WGSL:\n{}", out.wgsl);
    assert!(
        last_assignment(&out.wgsl, "v_1_").is_some_and(|rhs| rhs.starts_with("(1f + ")),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn irreducible_cfg_falls_back_to_dispatch_with_stage_correct_returns() {
    //   v_mov_b32 v1, 0 ; s_cmp_eq_u32 s0, 0 ; s_cbranch_scc1 B
    // A: v_add_f32 v1, 1.0, v1
    // B: v_add_f32 v1, 2.0, v1 ; s_add_u32 s1, s1, 1 ; s_cmp_lt_u32 s1, 4
    //    s_cbranch_scc1 A          (loop A<->B entered at both A and B)
    //    [exp] ; s_endpgm
    let body = vec![
        enc_vop1(0x01, 1, 128),
        enc_sopc(0x06, 0, 128),
        enc_sopp(0x05, branch_simm(8, 16)),
        enc_vop2(0x03, 1, 242, 1),
        enc_vop2(0x03, 1, 244, 1),
        enc_sop2(0x00, 1, 1, 129),
        enc_sopc(0x0A, 1, 132),
        enc_sopp(0x05, branch_simm(28, 12)),
    ];

    let mut vs = body.clone();
    vs.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 1, 1, 1]));
    vs.push(enc_sopp(0x01, 0));
    let mut ps = body.clone();
    ps.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
    ps.push(enc_sopp(0x01, 0));
    let mut cs = body;
    cs.push(enc_sopp(0x01, 0));

    for (words, stage, ret) in [
        (&vs, Rdna2StageOverride::Vertex, "= vs_out;"),
        (&ps, Rdna2StageOverride::Pixel, "= ps_out;"),
        (&cs, Rdna2StageOverride::Compute, "return;"),
    ] {
        let tree = structured_tree(words);
        assert!(tree.dispatch_count() >= 1, "{stage}: {tree:?}");
        let out = translate_as(words, stage);
        assert_eq!(out.unsupported_op_count, 0, "{stage} WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("switch"), "{stage} WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("_pg6_pc"), "{stage} WGSL:\n{}", out.wgsl);
        // One return inside the dispatcher's `s_endpgm` case, one at function end.
        assert_eq!(
            out.wgsl.matches(ret).count(),
            2,
            "{stage} WGSL:\n{}",
            out.wgsl
        );
        if stage == Rdna2StageOverride::Compute {
            assert!(!out.wgsl.contains("= vs_out;"), "WGSL:\n{}", out.wgsl);
            assert!(!out.wgsl.contains("= ps_out;"), "WGSL:\n{}", out.wgsl);
        } else {
            // Value-returning entry points must never emit a bare `return;`.
            assert!(!out.wgsl.contains("return;"), "{stage} WGSL:\n{}", out.wgsl);
        }
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[test]
fn s_barrier_and_implicit_lod_sampling_inside_branches_pass_uniformity_validation() {
    // Compute: workgroup-ID conditions are uniform, so both barriers remain.
    //   s_cmp_eq_u32 s0, 0 ; s_cbranch_scc1 L ; s_barrier
    // L: s_barrier ; s_endpgm
    let words = vec![
        enc_sopc(0x06, 0, 128),
        enc_sopp(0x05, branch_simm(4, 12)),
        enc_sopp(0x0A, 0),
        enc_sopp(0x0A, 0),
        enc_sopp(0x01, 0),
    ];
    let strict = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        strict_barrier_uniformity: true,
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &strict).unwrap();
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.barriers_dropped, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.wgsl.matches("workgroupBarrier()").count(),
        2,
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Fragment: `image_sample` inside a runtime-dynamic branch keeps implicit-LOD mipmaps via
    // standard WGSL 1.0 `diagnostic(off, derivative_uniformity);` (never downgraded to level 0).
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vopc(0x01, 240, 2),
        enc_sopp(0x07, branch_simm(20, 32)),
    ];
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("diagnostic(off, derivative_uniformity);"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("textureSample("), "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("textureSampleLevel("),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn unproven_barriers_are_skipped_with_warning_by_default_and_rejected_in_strict_mode() {
    let default_opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Default::default()
    };
    let strict_opts = Rdna2TranslateOptions {
        strict_barrier_uniformity: true,
        ..default_opts.clone()
    };
    // A divergent early return before `s_barrier` cannot be hoisted out of control flow.
    let divergent = [
        enc_vopc(0xC1, 128 + 1, 0),
        enc_sopp(0x06, branch_simm(4, 12)),
        enc_sopp(0x01, 0),
        enc_sopp(0x0A, 0),
        enc_sopp(0x01, 0),
    ];
    // A one-armed divergent `if` without early exits IS hoisted cleanly so `s_barrier` survives.
    let one_armed_hoistable = [
        enc_vopc(0xC1, 128 + 1, 0),
        enc_sopp(0x06, branch_simm(4, 12)),
        enc_sopp(0x0A, 0),
        enc_sopp(0x01, 0),
    ];
    let hoisted = translate_rdna2_to_wgsl(&words_to_bytes(&one_armed_hoistable), &strict_opts).unwrap();
    assert_eq!(hoisted.barriers_dropped, 0, "WGSL:\n{}", hoisted.wgsl);
    assert!(hoisted.wgsl.contains("workgroupBarrier()"), "WGSL:\n{}", hoisted.wgsl);
    assert_naga_wgsl_valid(&hoisted.wgsl);
    // A uniform-looking scalar loop still needs a loop-count uniformity proof.
    let looped = [
        enc_sop1(0x03, 0, 128),
        enc_sopp(0x0A, 0),
        enc_sop2(0x00, 0, 0, 129),
        enc_sopc(0x0A, 0, 132),
        enc_sopp(0x05, branch_simm(16, 4)),
        enc_sopp(0x01, 0),
    ];
    for words in [&divergent[..]] {
        let bytes = words_to_bytes(words);
        let out = translate_rdna2_to_wgsl(&bytes, &default_opts).unwrap();
        assert_eq!(out.barriers_dropped, 1, "WGSL:\n{}", out.wgsl);
        assert!(!out.wgsl.contains("workgroupBarrier()"), "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains(
                "// warning: 1 s_barrier(s) skipped: control flow not proven workgroup-uniform"
            ),
            "WGSL:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);

        let error = translate_rdna2_to_wgsl(&bytes, &strict_opts).unwrap_err();
        assert!(
            error.to_string().contains("not proven workgroup-uniform"),
            "{error}"
        );
    }
    let default_output = translate_rdna2_to_wgsl(&words_to_bytes(&looped), &default_opts).unwrap();
    let strict_output = translate_rdna2_to_wgsl(&words_to_bytes(&looped), &strict_opts).unwrap();
    for out in [default_output, strict_output] {
        assert_eq!(out.barriers_dropped, 0);
        assert!(out.wgsl.contains("workgroupBarrier()"), "WGSL:\n{}", out.wgsl);
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[test]
fn uniform_loop_proof_does_not_mask_divergent_early_return() {
    let opts = Rdna2TranslateOptions { stage: Rdna2StageOverride::Compute, strict_barrier_uniformity: true, ..Default::default() };
    let words = [
        enc_vopc(0xC1, 129, 0), enc_sopp(0x06, branch_simm(4, 12)), enc_sopp(0x01, 0),
        enc_sop1(0x03, 20, 128), enc_sopp(0x0A, 0), enc_sop2(0x00, 20, 20, 129),
        enc_sopc(0x0A, 20, 132), enc_sopp(0x05, branch_simm(28, 16)), enc_sopp(0x01, 0),
    ];
    let error = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts).unwrap_err();
    assert!(error.to_string().contains("not proven workgroup-uniform"), "{error}");
}

#[test]
fn wave_split_barrier_pair_is_hoisted_out_of_divergent_branch() {
    // NGG / mesh wave split: one side of a divergent branch writes and waits, the other waits
    // and reads. Each arm holds one `s_barrier`; the pair becomes one barrier between two
    // branches, which is proven uniform even in strict mode.
    //   v_cmp vcc, 1, v0 ; s_cbranch_vccz L ; v_mov v1, 1 ; s_barrier ; s_branch E
    // L: s_barrier ; v_mov v1, 2
    // E: s_endpgm
    let words = [
        enc_vopc(0xC1, 128 + 1, 0),
        enc_sopp(0x06, branch_simm(4, 20)),
        enc_vop1(0x01, 1, 129),
        enc_sopp(0x0A, 0),
        enc_sopp(0x02, branch_simm(16, 28)),
        enc_sopp(0x0A, 0),
        enc_vop1(0x01, 1, 130),
        enc_sopp(0x01, 0),
    ];
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        strict_barrier_uniformity: true,
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts).unwrap();
    assert_eq!(out.barriers_split, 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.barriers_dropped, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.wgsl.matches("workgroupBarrier()").count(),
        1,
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s_andn2_wrexec_b32_and_saveexec_b64_with_execz_translate_without_unsupported_ops() {
    //   v_cmp_lt_f32 vcc, 0.5, v0
    //   s_andn2_wrexec_b32 s3, vcc_lo ; s_cbranch_execz L
    //   v_mov_b32 v1, 2.0 ; buffer_store_dword v1, v0, s[8:11]
    // L: s_mov_b32 exec_lo, -1 ; s_endpgm
    let mut words = vec![
        enc_vopc(0x01, 240, 0),
        enc_sop1(0x47, 3, 106),
        enc_sopp(0x08, branch_simm(8, 24)),
        enc_vop1(0x01, 1, 244),
    ];
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 1, 0, 2, false));
    words.push(enc_sop1(0x03, 126, 193));
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.translated_op_count, 7, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // With one active lane, vcc_lo is either 0 or 1; vcc_lo & ~exec_lo
    // is zero in both cases. Execute the optimized WGSL instead of relying on
    // a particular textual spelling of the mask or on a dead-branch count.
    use crate::wave_emul::interp::{Memory, Val, run_compute};
    for input_one in [false, true] {
        let bytes = words_to_bytes(&wrexec_shader::words(input_one));
        let opts = Rdna2TranslateOptions { stage: Rdna2StageOverride::Compute,
            workgroup_size: [1, 1, 1], ..Default::default() };
        let translated = translate_rdna2_to_wgsl(&bytes, &opts).unwrap();
        assert_eq!(translated.unsupported_op_count, 0);
        let module = naga::front::wgsl::parse_str(&translated.wgsl).unwrap();
        let memory = Memory::new(&module);
        let buffer_name = module.global_variables.iter().find_map(|(_, global)| {
            global.binding.as_ref().filter(|b| b.group == 0 && b.binding == 3)
                .and_then(|_| global.name.as_deref())
        }).expect("expected the storage buffer at binding 0:3");
        let sentinel = 0xdead_beef;
        memory.set(&module, buffer_name, Val::C(vec![Val::U(sentinel); 64]));
        run_compute(&module, &memory, "cs_main", [1, 1, 1]);
        let output = memory.get(&module, buffer_name);
        assert_eq!(output.comps()[0].u(), sentinel, "input_one={input_one}");
        assert_eq!(output.comps()[1].u(), 4.0f32.to_bits(), "input_one={input_one}");
    }

    // Wave64 form: s_and_saveexec_b64 s[4:5], vcc ; s_cbranch_execnz T ; s_branch E
    // T: v_mov_b32 v1, 2.0 ; buffer_store_dword v1, v0, s[8:11]
    // E: s_mov_b64 exec, s[4:5] ; s_endpgm
    let mut words = vec![
        enc_vopc(0x01, 240, 0),
        enc_sop1(0x24, 4, 106),
        enc_sopp(0x09, branch_simm(8, 16)),
        enc_sopp(0x02, branch_simm(12, 28)),
        enc_vop1(0x01, 1, 244),
    ];
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 1, 0, 2, false));
    words.push(enc_sop1(0x04, 126, 4));
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("\nif "), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("var s_5_"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn every_saveexec_and_wrexec_opcode_translates_and_validates() {
    let ops: Vec<u8> = (0x24..=0x2B)
        .chain(0x37..=0x3A)
        .chain(0x3C..=0x47)
        .collect();
    assert_eq!(ops.len(), 24);
    for op in ops {
        let mut words = vec![
            enc_vopc(0x01, 240, 0),
            enc_sop1(op, 2, 106),
            enc_sopp(0x08, branch_simm(8, 24)),
            enc_vop1(0x01, 1, 244),
        ];
        words.extend_from_slice(&enc_mubuf(0x1C, 0, 1, 0, 2, false));
        words.push(enc_sopp(0x01, 0));
        let insts = decode_program(&words_to_bytes(&words));
        assert!(classify_exec_mask_op(&insts[1]).is_some(), "op {op:#x}");
        let out = translate_as(&words, Rdna2StageOverride::Compute);
        assert_eq!(
            out.unsupported_op_count, 0,
            "op {op:#x} WGSL:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("if (")
                || out.wgsl.contains("exec_mask")
                || out.ir_opt.dead_branches_folded > 0,
            "op {op:#x} WGSL:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[test]
fn straight_line_programs_keep_the_linear_fast_path() {
    // No branches and no exec writes: no exec_mask, no structured constructs, and the
    // compute barrier stays a real `workgroupBarrier()`.
    let words = vec![enc_vop1(0x01, 1, 242), enc_sopp(0x0A, 0), enc_sopp(0x01, 0)];
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("exec_mask"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("loop"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("workgroupBarrier()"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s31_compute_descriptor_table_sources_2d_array_and_tight_16b_cbv() {
    // Compute stage copying user SGPR s4 -> s8, zero-extending s9=0,
    // loading CBV V# from s[8:9]+0x40 and two T# descriptors via s_load_dwordx16 at +0x0,
    // reading 16B from CBV, materializing an inline static sampler in s[12:15],
    // and sampling a dim:5 (2d-array) texture with image_sample_l.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 8, 4)); // s_mov_b32 s8, s4
    words.push(enc_sop1(0x03, 9, 0x80)); // s_mov_b32 s9, 0
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x40, false, false)); // s_load_dwordx4 s[12:15], s[8:9], 0x40
    words.extend_from_slice(&enc_smem(0x04, 24, 4, 0x7D, 0x00, false, false)); // s_load_dwordx16 s[24:39], s[8:9], 0x0
    words.extend_from_slice(&enc_smem(0x0A, 8, 6, 0x7D, 0x00, false, false)); // s_buffer_load_dwordx4 s[8:11], s[12:15], 0x0
    words.push(enc_sop1(0x03, 12, 0x81)); // inline static sampler in s[12:15]
    words.push(enc_sop1(0x03, 13, 0x82));
    words.push(enc_sop1(0x03, 14, 0x83));
    words.push(enc_sop1(0x03, 15, 0x84));
    // image_sample_l v4, v8, s[24:31] (srsrc=6), s[12:15] (ssamp=3) dmask:0x1 dim:5 (2d_array)
    words.extend_from_slice(&enc_mimg(0x24, 0x1, 5, 8, 4, 6, 3));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("texture_2d_array<f32>"), "WGSL:\n{}", out.wgsl);
    // Only the real 16-byte CBV should exist (NOT a bogus 64-byte CBV from s_load_dwordx16).
    let cbvs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "uniform").collect();
    assert_eq!(cbvs.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(cbvs[0].min_binding_size_bytes, Some(16));
    assert_eq!(
        cbvs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x40,
        })
    );
    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d_array")
        .unwrap();
    assert_eq!(tex.view_dimension, Some("2d-array"));
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0,
        })
    );
    let samp = out.bindings.iter().find(|b| b.kind == "sampler").unwrap();
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::InlineSampler {
            sdwords: [1, 2, 3, 4],
        })
    );
    let json = out.to_json();
    assert!(json.contains("\"user_sgpr\": 4, \"table_byte_offset\": 64"));
    assert!(json.contains("\"view_dimension\": \"2d-array\""));
    assert!(json.contains("\"inline_sampler\": {\"sdwords\": [1, 2, 3, 4]}"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s31_vertex_inputs_and_user_data_storage_buffer_separation() {
    // Vertex stage:
    //   s[10:11] <- s[0:1] (hardware VB table ptr) -> s_load_dwordx4 s[12:15], s[10:11], 0x0 (vb_slot 0)
    //   s[8:9]   <- user data table s8 (s9=0)      -> s_load_dwordx4 s[16:19], s[8:9], 0x20 (storage SRV)
    //   buffer_load_dwordx3 v0, v0, s[12:15], 0 idxen offset:0   (VsIn attr @location(0))
    //   buffer_load_dwordx2 v4, v0, s[12:15], 0 idxen offset:16  (VsIn attr @location(2))
    //   buffer_load_dwordx4 v8, v0, s[16:19], 0 offen            (read-only-storage sbuf0)
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s_mov_b32 s9, 0
    words.push(enc_sop1(0x04, 10, 0)); // s_mov_b64 s[10:11], s[0:1]
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 0x7D, 0x00, false, false)); // VB slot 0
    words.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0x20, false, false)); // user table slot @ +0x20
    // MUBUF buffer_load_dwordx3 (op 0x0F) idxen=1, offset=0, srsrc=3 (s[12:15])
    let mubuf_pos_w0 = (0b111000u32 << 26) | (0x0Fu32 << 18) | (1u32 << 13);
    let mubuf_pos_w1 = (0x80u32 << 24) | (3u32 << 16);
    words.extend_from_slice(&[mubuf_pos_w0, mubuf_pos_w1]);
    // MUBUF buffer_load_dwordx2 (op 0x0D) idxen=1, offset=16, srsrc=3 (s[12:15])
    let mubuf_uv_w0 = (0b111000u32 << 26) | (0x0Du32 << 18) | (1u32 << 13) | 16;
    let mubuf_uv_w1 = (0x80u32 << 24) | (3u32 << 16) | (4u32 << 8);
    words.extend_from_slice(&[mubuf_uv_w0, mubuf_uv_w1]);
    // MUBUF buffer_load_dwordx4 (op 0x0E) offen=1, offset=0, srsrc=4 (s[16:19])
    let mubuf_sbuf_w0 = (0b111000u32 << 26) | (0x0Eu32 << 18) | (1u32 << 12);
    let mubuf_sbuf_w1 = (0x80u32 << 24) | (4u32 << 16) | (8u32 << 8);
    words.extend_from_slice(&[mubuf_sbuf_w0, mubuf_sbuf_w1]);
    words.extend_from_slice(&enc_exp(12, 0xF, true, false, false, [0, 1, 2, 8]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.vertex_inputs.len(), 2, "inputs: {:?}", out.vertex_inputs);
    assert_eq!(out.vertex_inputs[0].vb_slot, 0);
    assert_eq!(out.vertex_inputs[0].byte_offset, 0);
    assert_eq!(out.vertex_inputs[0].components, 3);
    assert_eq!(out.vertex_inputs[1].vb_slot, 0);
    assert_eq!(out.vertex_inputs[1].byte_offset, 16);
    assert_eq!(out.vertex_inputs[1].components, 2);

    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .expect("expected read-only-storage binding for user-data vertex buffer");
    assert_eq!(
        sbuf.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x20,
        })
    );
    let json = out.to_json();
    assert!(json.contains("\"vertex_inputs\""));
    assert!(json.contains("\"vb_slot\": 0, \"byte_offset\": 16"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s31_vop3_0x371_v_and_or_b32_translates() {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 8, 242)); // v_mov_b32 v8, 1.0
    // v_and_or_b32 (0x371) v12, 0x80000000 (literal), v8, 1.0
    words.extend_from_slice(&enc_vop3(0x371, 12, 255, 256 + 8, 242, false, 0, 0, 0));
    words.push(0x8000_0000);
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s32_storage_texture_exports_rgba8unorm_storage_format_22() {
    // Compute shader writing a 2D UAV via image_store -> storage_format: 22 (Rgba8Unorm).
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 6, 242)); // v6 = 1.0
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 6, 4, 0)); // image_store -> uav_tex0
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let uav = out
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("expected storage-texture binding");
    assert_eq!(uav.storage_format, Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM));
    let json = out.to_json();
    assert!(json.contains("\"storage_format\": 22"), "JSON:\n{json}");
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s32_reflected_fragment_bindings_use_disjoint_offset_64() {
    // Fragment shader loading CBV V# and T# descriptors from graphics user SGPR table s8
    // (zero-extended s9=0) plus an inline static sampler -> all bindings must land at 64+ so
    // VS (0..63) and PS (64+) never collide in join_pipeline_layout.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0 (zero-extend graphics user table ptr s8)
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x00, false, false)); // CBV0 V# @ +0x00
    words.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0x20, false, false)); // CBV1 V# @ +0x20
    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x40, false, false)); // T# @ +0x40
    words.extend_from_slice(&enc_smem(0x0A, 8, 6, 0x7D, 0x00, false, false)); // cb0 load
    words.extend_from_slice(&enc_smem(0x0A, 4, 8, 0x7D, 0x00, false, false)); // cb1 load
    words.push(enc_sop1(0x03, 20, 0x81)); // inline static sampler in s[20:23] (ssamp=5)
    words.push(enc_sop1(0x03, 21, 0x82));
    words.push(enc_sop1(0x03, 22, 0x83));
    words.push(enc_sop1(0x03, 23, 0x84));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 6, 5)); // image_sample_lz tex0/samp0
    words.push(enc_vop2(0x03, 4, 8, 4)); // v4 = s8 + v4
    words.push(enc_vop2(0x03, 5, 4, 5)); // v5 = s4 + v5
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.binding >= FRAGMENT_REFLECTED_BINDING_OFFSET),
        "all reflected PS bindings must be >= {FRAGMENT_REFLECTED_BINDING_OFFSET}: {:?}",
        out.bindings
    );
    let cb0 = out.bindings.iter().find(|b| b.name == "cb0").unwrap();
    let tex0 = out.bindings.iter().find(|b| b.name == "tex0").unwrap();
    let samp0 = out.bindings.iter().find(|b| b.name == "samp0").unwrap();
    let cb1 = out.bindings.iter().find(|b| b.name == "cb1").unwrap();
    assert_eq!(cb0.binding, FRAGMENT_REFLECTED_BINDING_OFFSET);
    assert_eq!(tex0.binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 1);
    assert_eq!(samp0.binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 2);
    assert_eq!(cb1.binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 3);
    assert!(
        out.wgsl.contains(&format!(
            "@group(0) @binding({})",
            FRAGMENT_REFLECTED_BINDING_OFFSET
        )),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains(&format!(
            "@group(0) @binding({})",
            FRAGMENT_REFLECTED_BINDING_OFFSET + 1
        )),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains(&format!(
            "@group(0) @binding({})",
            FRAGMENT_REFLECTED_BINDING_OFFSET + 2
        )),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains(&format!(
            "@group(0) @binding({})",
            FRAGMENT_REFLECTED_BINDING_OFFSET + 3
        )),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s32_unreflected_fragment_extra_bindings_start_at_16_avoiding_vs_collision() {
    // Unreflected VS with extra cb1 (binding 3) + unreflected PS with extra tex1 (binding 16)
    // must never share a binding slot with mismatched resource types.
    let mut vs_words = Vec::new();
    vs_words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x00, false, false)); // cb0 @0
    vs_words.extend_from_slice(&enc_smem(0x0A, 8, 2, 0x7D, 0x00, false, false)); // cb1 @3
    vs_words.push(enc_vop1(0x01, 4, 4));
    vs_words.push(enc_vop1(0x01, 5, 8));
    vs_words.extend_from_slice(&enc_exp(12, 0xF, true, false, false, [4, 5, 4, 5]));
    vs_words.push(enc_sopp(0x01, 0));
    let vs_out = translate_as(&vs_words, Rdna2StageOverride::Vertex);
    assert_eq!(vs_out.unsupported_op_count, 0, "VS WGSL:\n{}", vs_out.wgsl);
    let vs_cb1 = vs_out.bindings.iter().find(|b| b.name == "cb1").unwrap();
    assert_eq!(vs_cb1.binding, 3);

    let mut ps_words = Vec::new();
    ps_words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 2, 1)); // tex0 @1, samp0 @2
    ps_words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 4, 1)); // tex1 @16
    ps_words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    ps_words.push(enc_sopp(0x01, 0));
    let ps_out = translate_as(&ps_words, Rdna2StageOverride::Pixel);
    assert_eq!(ps_out.unsupported_op_count, 0, "PS WGSL:\n{}", ps_out.wgsl);
    let ps_tex1 = ps_out.bindings.iter().find(|b| b.name == "tex1").unwrap();
    assert_eq!(ps_tex1.binding, FRAGMENT_EXTRA_BINDING_BASE);
    assert_ne!(vs_cb1.binding, ps_tex1.binding);
    assert_naga_wgsl_valid(&vs_out.wgsl);
    assert_naga_wgsl_valid(&ps_out.wgsl);
}

#[test]
fn s32_mtbuf_integer_and_sub_element_vertex_inputs_emit_typed_vs_in_and_metadata() {
    // Vertex shader fetching:
    //   offset 0:  MTBUF format:56 (unorm8x4) -> vec4<f32>, component_type="f32", fetch_format="unorm8x4"
    //   offset 8:  MTBUF format:14 (unorm8x2) -> vec2<f32>, component_type="f32", fetch_format="unorm8x2"
    //   offset 12: MTBUF format:5  (uint8)    -> u32,       component_type="u32", fetch_format="uint8"
    let mut words = Vec::new();
    words.push(enc_sop1(0x04, 12, 0)); // s[12:13] = s[0:1] (VB table)
    words.extend_from_slice(&enc_smem(0x02, 12, 6, 0x7D, 0, false, false)); // VB slot 0 V#
    words.extend_from_slice(&enc_mtbuf(0x03, 56, 0, 4, 0, 3, true)); // xyzw unorm8x4 @ 0
    words.extend_from_slice(&enc_mtbuf(0x01, 14, 8, 8, 0, 3, true)); // xy   unorm8x2 @ 8
    words.extend_from_slice(&enc_mtbuf(0x00, 5, 12, 10, 0, 3, true)); // x    uint8    @ 12
    words.push(enc_vop1(0x06, 11, 256 + 10)); // v_cvt_f32_u32 v11, v10
    words.extend_from_slice(&enc_exp(12, 0xF, true, false, false, [4, 5, 8, 11]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.vertex_inputs.len(), 3, "vertex_inputs: {:?}", out.vertex_inputs);

    assert_eq!(out.vertex_inputs[0].byte_offset, 0);
    assert_eq!(out.vertex_inputs[0].components, 4);
    assert_eq!(out.vertex_inputs[0].component_type, "f32");
    assert_eq!(out.vertex_inputs[0].fetch_format, Some("unorm8x4"));

    assert_eq!(out.vertex_inputs[1].byte_offset, 8);
    assert_eq!(out.vertex_inputs[1].components, 2);
    assert_eq!(out.vertex_inputs[1].component_type, "f32");
    assert_eq!(out.vertex_inputs[1].fetch_format, Some("unorm8x2"));

    assert_eq!(out.vertex_inputs[2].byte_offset, 12);
    assert_eq!(out.vertex_inputs[2].components, 1);
    assert_eq!(out.vertex_inputs[2].component_type, "u32");
    assert_eq!(out.vertex_inputs[2].fetch_format, Some("uint8"));

    assert!(out.wgsl.contains("@location(1) attr_8_: vec2<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(2) color: u32"), "WGSL:\n{}", out.wgsl);
    let json = out.to_json();
    assert!(json.contains("\"component_type\": \"u32\""), "JSON:\n{json}");
    assert!(json.contains("\"fetch_format\": \"uint8\""), "JSON:\n{json}");
    assert!(json.contains("\"fetch_format\": \"unorm8x2\""), "JSON:\n{json}");
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s33_dynamic_heap_sampler_load_emits_no_bogus_cbv() {
    // Reproduces RS #3 SM 6.6 SamplerDescriptorHeap pixel shader:
    //   s_mov_b32 s10, s11
    //   s_mov_b32 s11, 0
    //   s_lshl_b32 s9, s9, 4
    //   s_load_dwordx4 s[16:19], s[10:11], s9   ; dynamic sampler descriptor load
    //   s_mov_b32 s9, 0
    //   s_load_dwordx8 s[24:31], s[8:9], 0x0    ; static table T# @ s8 + 0
    //   image_sample v0, v2, s[24:31], s[16:19] dmask:0xf dim:1
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 11)); // s10 = s11
    words.push(enc_sop1(0x03, 11, 0x80)); // s11 = 0
    words.push(enc_sop2(0x0E, 9, 9, 128 + 4)); // s_lshl_b32 s9, s9, 4
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 9, 0x0, false, false)); // dynamic s_load_dwordx4
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x0, false, false)); // T# @ s8 + 0
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 0, 6, 4)); // image_sample srsrc=6, ssamp=4
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.kind != "uniform"),
        "dynamic sampler descriptor load must NOT emit bogus cb0: {:?}",
        out.bindings
    );
    assert_eq!(out.bindings.len(), 2, "bindings: {:?}", out.bindings);
    assert_eq!(out.bindings[0].kind, "texture_2d");
    assert_eq!(
        out.bindings[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0,
        })
    );
    assert_eq!(out.bindings[1].kind, "sampler");
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s33_resource_key_deduplicates_multi_sgpr_loads_and_separates_reused_sgprs() {
    // Compute shader:
    //   - Loads T# from s5 + 32 into BOTH s[32:39] and s[40:47] and image_load's both -> 1 tex0!
    //   - Loads V# from s5 + 64 into s[16:19] -> buffer_store, then reloads s[16:19] from
    //     s5 + 96 -> buffer_store -> 2 distinct uav_buf0 (s5+64) and uav_buf1 (s5+96)!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 8, 5)); // s8 = s5
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x03, 32, 4, 0x7D, 0x20, false, false)); // T# s5+32 -> s[32:39]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 8, 0)); // image_load srsrc=8
    words.extend_from_slice(&enc_smem(0x03, 40, 4, 0x7D, 0x20, false, false)); // SAME T# s5+32 -> s[40:47]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 10, 0)); // image_load srsrc=10
    // V# s5+64 -> s[16:19], buffer_store_dwordx4 (MUBUF op 0x1E) offen=1 srsrc=4
    words.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0x40, false, false));
    let st_w0 = (0b111000u32 << 26) | (0x1Eu32 << 18) | (1u32 << 12);
    let st_w1 = (0x80u32 << 24) | (4u32 << 16) | (4u32 << 8);
    words.extend_from_slice(&[st_w0, st_w1]);
    // Reload SAME s[16:19] from s5+96 -> buffer_store_dwordx4
    words.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0x60, false, false));
    let st2_w1 = (0x80u32 << 24) | (4u32 << 16) | (8u32 << 8);
    words.extend_from_slice(&[st_w0, st2_w1]);
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let texs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "texture_2d").collect();
    assert_eq!(texs.len(), 1, "duplicate T# loads must collapse to 1 binding: {:?}", out.bindings);
    assert_eq!(
        texs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 5,
            table_byte_offset: 32,
        })
    );
    let uavs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "storage").collect();
    assert_eq!(uavs.len(), 2, "reused SGPR with 2 V# offsets must emit 2 UAVs: {:?}", out.bindings);
    assert_eq!(
        uavs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 5,
            table_byte_offset: 64,
        })
    );
    assert_eq!(
        uavs[1].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 5,
            table_byte_offset: 96,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s33_s_bfm_b64_inline_static_sampler_emits_single_static_sampler_source() {
    // Reproduces RS #5 PS inline static sampler built with s_bfm_b64 + s_mov_b64,
    // reused across two image_sample calls.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x0, false, false)); // T# @ s8 + 0
    words.push(enc_sop2(0x25, 20, 128 + 2, 128 + 54)); // s_bfm_b64 s[20:21], 2, 54
    words.push(enc_sop1(0x04, 22, 0xFF)); // s_mov_b64 s[22:23], 0x14500000
    words.push(0x1450_0000);
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 6, 5)); // image_sample #1
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 8, 6, 5)); // image_sample #2 (same sampler)
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let samps: Vec<_> = out.bindings.iter().filter(|b| b.kind == "sampler").collect();
    assert_eq!(samps.len(), 1, "expected 1 deduplicated inline sampler: {:?}", out.bindings);
    assert_eq!(
        samps[0].source,
        Some(WgslBindingSource::InlineSampler {
            sdwords: [0, 0x00C0_0000, 0x1450_0000, 0],
        })
    );
    // All bindings are reflected -> fragment offset +32 applies!
    assert_eq!(samps[0].binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 2);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s33_mimg_dim2_emits_3d_sampled_and_storage_textures() {
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 8, 5)); // s8 = s5
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x03, 16, 4, 0x7D, 0x0, false, false)); // 3D SRV @ s5+0
    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x20, false, false)); // 3D UAV @ s5+32
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 2, 0, 4, 4, 0)); // image_load dim:2 (3d)
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 2, 0, 4, 6, 0)); // image_store dim:2 (3d)
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("texture_3d<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("texture_storage_3d<rgba8unorm,write>")
            || out.wgsl.contains("texture_storage_3d<rgba8unorm, write>"),
        "WGSL:\n{}",
        out.wgsl
    );
    let tex = out.bindings.iter().find(|b| b.kind == "texture_3d").unwrap();
    let uav = out.bindings.iter().find(|b| b.kind == "storage-texture").unwrap();
    assert_eq!(tex.view_dimension, Some("3d"));
    assert_eq!(uav.view_dimension, Some("3d"));
    assert_eq!(uav.storage_format, Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s34_sampler_heap_pattern_a_emits_source_json_and_no_bogus_cbv() {
    // SM 6.6 SAMPLER_HEAP_DIRECTLY_INDEXED (0x800) Pattern A (#482 Comment #21):
    //   s_mov_b32 s10, s11
    //   s_lshl_b32 s9, s9, 4
    //   s_load_dwordx4 s[16:19], s[10:11], s9
    //   s_mov_b32 s9, 0
    //   s_load_dwordx8 s[24:31], s[8:9], 0x0
    //   image_sample v0, v2, s[24:31], s[16:19] dmask:0xf dim:1
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 11)); // s_mov_b32 s10, s11
    words.push(enc_sop2(0x1E, 9, 9, 128 + 4)); // s_lshl_b32 s9, s9, 4
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 9, 0x0, false, false)); // s_load_dwordx4 s[16:19], s[10:11], s9
    words.push(enc_sop1(0x03, 9, 0x80)); // s_mov_b32 s9, 0
    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x0, false, false)); // s_load_dwordx8 s[24:31], s[8:9], 0x0
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 0, 6, 4)); // image_sample srsrc=6, ssamp=4
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.kind != "uniform"),
        "dynamic sampler heap load must NOT fabricate a spurious CBV: {:?}",
        out.bindings
    );
    assert_eq!(out.bindings.len(), 2, "bindings: {:?}", out.bindings);
    assert_eq!(out.bindings[0].kind, "texture_2d");
    assert_eq!(
        out.bindings[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0,
        })
    );
    assert_eq!(out.bindings[1].kind, "sampler");
    assert_eq!(
        out.bindings[1].source,
        Some(WgslBindingSource::SamplerHeap {
            base_user_sgpr: 11,
            stride: 16,
            index_user_sgpr: 9,
            index_shift: 4,
        })
    );
    // All bindings are reflected -> fragment offset +32 applies.
    assert_eq!(out.bindings[0].binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 1);
    assert_eq!(out.bindings[1].binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 2);
    let json = out.to_json();
    assert!(
        json.contains(
            "\"source\": {\"sampler_heap\": {\"base_user_sgpr\": 11, \"stride\": 16, \"index\": {\"user_sgpr\": 9, \"shift\": 4}}}"
        ),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s34_sampler_heap_pattern_b_in_place_overwrite_emits_source() {
    // SM 6.6 SAMPLER_HEAP_DIRECTLY_INDEXED (0x800) Pattern B (#482 Comment #21):
    //   s_mov_b32 s10, s9
    //   s_mov_b32 s9, 0
    //   s_load_dwordx8 s[16:23], s[8:9], 0x0
    //   s_mov_b32 s8, s11
    //   s_lshl_b32 s10, s10, 4
    //   s_load_dwordx4 s[8:11], s[8:9], s10    ; overwrites BOTH base (s8:9) and index (s10)!
    //   image_sample v0, v2, s[16:23], s[8:11] dmask:0xf dim:1
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 9)); // s_mov_b32 s10, s9
    words.push(enc_sop1(0x03, 9, 0x80)); // s_mov_b32 s9, 0
    words.extend_from_slice(&enc_smem(0x03, 16, 4, 0x7D, 0x0, false, false)); // T# @ s8 + 0 -> s[16:23]
    words.push(enc_sop1(0x03, 8, 11)); // s_mov_b32 s8, s11
    words.push(enc_sop2(0x1E, 10, 10, 128 + 4)); // s_lshl_b32 s10, s10, 4
    words.extend_from_slice(&enc_smem(0x02, 8, 4, 10, 0x0, false, false)); // s_load_dwordx4 s[8:11], s[8:9], s10
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 0, 4, 2)); // image_sample srsrc=4, ssamp=2
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.kind != "uniform"),
        "in-place dynamic sampler heap load must NOT fabricate a spurious CBV: {:?}",
        out.bindings
    );
    assert_eq!(out.bindings.len(), 2, "bindings: {:?}", out.bindings);
    assert_eq!(
        out.bindings[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0,
        })
    );
    assert_eq!(
        out.bindings[1].source,
        Some(WgslBindingSource::SamplerHeap {
            base_user_sgpr: 11,
            stride: 16,
            index_user_sgpr: 9,
            index_shift: 4,
        })
    );
    assert_eq!(out.bindings[0].binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 1);
    assert_eq!(out.bindings[1].binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 2);
    let json = out.to_json();
    assert!(
        json.contains(
            "\"source\": {\"sampler_heap\": {\"base_user_sgpr\": 11, \"stride\": 16, \"index\": {\"user_sgpr\": 9, \"shift\": 4}}}"
        ),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s34_resource_heap_texture_and_buffers_emit_source_and_key_by_origin() {
    // Compute shader using SM 6.6 ResourceDescriptorHeap (0x400) + SamplerDescriptorHeap (0x800):
    //   - s4 = resource heap base, s5 = tex index, s6 = buf0 index, s7 = buf1 index,
    //     s8 = sampler heap base, s9 = sampler index
    //   - T# loaded via s_lshl_b32 (shift 5 -> stride 32) into BOTH s[24:31] and s[32:39]
    //     (must deduplicate into 1 texture_2d binding!).
    //   - S# loaded via s_lshl4_add_u32 + static-offset s_load_dwordx4 -> SamplerHeap!
    //   - V#0 loaded via s_mul_i32 (pow2 stride 16 -> shift 4) into s[16:19] -> buffer_load.
    //   - V#1 loaded via s_mul_i32 (non-pow2 stride 24 -> shift 0) into SAME s[16:19] -> buffer_load
    //     (must separate into 2 distinct read-only-storage bindings despite SGPR reuse!).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4)); // s10 = s4 (resource heap base)
    words.push(enc_sop1(0x03, 11, 0x80)); // s11 = 0
    words.push(enc_sop2(0x1E, 12, 5, 128 + 5)); // s_lshl_b32 s12, s5, 5 (stride 32)
    words.extend_from_slice(&enc_smem(0x03, 24, 5, 12, 0x0, false, false)); // T# -> s[24:31]
    words.extend_from_slice(&enc_smem(0x03, 32, 5, 12, 0x0, false, false)); // SAME T# -> s[32:39]
    // S# via s_lshl4_add_u32 s14, s9, s8 ; s_mov_b32 s15, 0 ; s_load_dwordx4 s[20:23], s[14:15], 0x0
    words.push(enc_sop2(0x31, 14, 9, 8)); // s_lshl4_add_u32 s14, s9, s8
    words.push(enc_sop1(0x03, 15, 0x80)); // s15 = 0
    words.extend_from_slice(&enc_smem(0x02, 20, 7, 0x7D, 0x0, false, false)); // S# -> s[20:23]
    // Sample both T# copies with the dynamic heap sampler
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 6, 5)); // image_sample_lz srsrc=6 (s24), ssamp=5 (s20)
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 8, 5)); // image_sample_lz srsrc=8 (s32), ssamp=5 (s20)
    // V#0: s_mul_i32 s13, s6, 16 -> s_load_dwordx4 s[16:19], s[10:11], s13 -> buffer_load_dwordx4
    words.push(enc_sop2(0x26, 13, 6, 128 + 16)); // s_mul_i32 s13, s6, 16
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 13, 0x0, false, false)); // V#0 -> s[16:19]
    let ld_w0 = (0b111000u32 << 26) | (0x0Eu32 << 18) | (1u32 << 12);
    let ld1_w1 = (0x80u32 << 24) | (4u32 << 16) | (12u32 << 8);
    words.extend_from_slice(&[ld_w0, ld1_w1]);
    // V#1: s_mul_i32 s13, s7, 24 -> reload SAME s[16:19] -> buffer_load_dwordx4
    words.push(enc_sop2(0x26, 13, 7, 128 + 24)); // s_mul_i32 s13, s7, 24
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 13, 0x0, false, false)); // V#1 -> s[16:19]
    let ld2_w1 = (0x80u32 << 24) | (4u32 << 16) | (16u32 << 8);
    words.extend_from_slice(&[ld_w0, ld2_w1]);
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.kind != "uniform"),
        "dynamic heap T#/S#/V# loads must NOT fabricate spurious CBVs: {:?}",
        out.bindings
    );

    let texs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "texture_2d").collect();
    assert_eq!(texs.len(), 1, "duplicate ResourceHeap T# must deduplicate: {:?}", out.bindings);
    assert_eq!(
        texs[0].source,
        Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr: 4,
            stride: 32,
            index_user_sgpr: 5,
            index_shift: 5,
        })
    );

    let samps: Vec<_> = out.bindings.iter().filter(|b| b.kind == "sampler").collect();
    assert_eq!(samps.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(
        samps[0].source,
        Some(WgslBindingSource::SamplerHeap {
            base_user_sgpr: 8,
            stride: 16,
            index_user_sgpr: 9,
            index_shift: 4,
        })
    );

    let sbufs: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "read-only-storage")
        .collect();
    assert_eq!(sbufs.len(), 2, "reused SGPR across 2 heap indices must emit 2 sbufs: {:?}", out.bindings);
    assert_eq!(
        sbufs[0].source,
        Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr: 4,
            stride: 16,
            index_user_sgpr: 6,
            index_shift: 4,
        })
    );
    assert_eq!(
        sbufs[1].source,
        Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr: 4,
            stride: 24,
            index_user_sgpr: 7,
            index_shift: 0,
        })
    );

    let json = out.to_json();
    assert!(
        json.contains(
            "\"source\": {\"resource_heap\": {\"base_user_sgpr\": 4, \"stride\": 32, \"index\": {\"user_sgpr\": 5, \"shift\": 5}}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"resource_heap\": {\"base_user_sgpr\": 4, \"stride\": 16, \"index\": {\"user_sgpr\": 6, \"shift\": 4}}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"resource_heap\": {\"base_user_sgpr\": 4, \"stride\": 24, \"index\": {\"user_sgpr\": 7, \"shift\": 0}}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"sampler_heap\": {\"base_user_sgpr\": 8, \"stride\": 16, \"index\": {\"user_sgpr\": 9, \"shift\": 4}}}"
        ),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

pub(super) fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_vop3_opsel(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    op_sel: u8,
    clamp: bool,
    omod: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(op_sel & 0xF) << 11)
        | u32::from(vdst);
    let w1 = (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

#[test]
fn s38_translates_v_interp_f16_p1ll_p2_with_op_sel_packing_into_fma_mix_and_compr_mrt0() {
    // Real UI/menu fragment shader pattern using VOP3 f16 interpolation:
    //   v_interp_p1ll_f16 v15, v0, attr0.x
    //   v_interp_p2_f16   v16, v1, attr0.x, v15               (op_sel=0 -> v16.lo)
    //   v_interp_p1ll_f16 v15, v0, attr0.y
    //   v_interp_p2_f16   v16, v1, attr0.y, v15 op_sel:[0,0,0,1] (op_sel[3]=1 -> v16.hi)
    //   v_interp_p1ll_f16 v17, v0, attr1.x high
    //   v_interp_p2_f16   v18, v1, attr1.x, v17 high          (op_sel=0 -> v18.lo)
    //   v_interp_p1lv_f16 v17, v0, attr1.w, v18
    //   v_interp_p2_f16   v18, v1, attr1.w, v17 op_sel:[0,0,0,1] clamp
    //   v_fma_mixlo_f16   v19, v16, v18, 0.5 op_sel_hi:[1,1,0]
    //   v_fma_mixhi_f16   v19, v16, v18, 0.5 op_sel:[1,1,0] op_sel_hi:[1,1,0]
    //   exp mrt0 v19, v18, off, off done compr vm
    //   s_endpgm
    let attr0_x: u16 = (0 << 6) | 0;
    let attr0_y: u16 = (1 << 6) | 0;
    let attr1_x_hi: u16 = (1 << 8) | (0 << 6) | 1;
    let attr1_w: u16 = (3 << 6) | 1;

    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3_opsel(0x342, 15, attr0_x, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3_opsel(0x35A, 16, attr0_x, 256 + 1, 256 + 15, 0, false, 0));
    words.extend_from_slice(&enc_vop3_opsel(0x342, 15, attr0_y, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3_opsel(
        0x35A,
        16,
        attr0_y,
        256 + 1,
        256 + 15,
        0b1000,
        false,
        0,
    ));
    words.extend_from_slice(&enc_vop3_opsel(0x342, 17, attr1_x_hi, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3_opsel(
        0x35A,
        18,
        attr1_x_hi,
        256 + 1,
        256 + 17,
        0,
        false,
        0,
    ));
    words.extend_from_slice(&enc_vop3_opsel(
        0x343,
        17,
        attr1_w,
        256 + 0,
        256 + 18,
        0,
        false,
        0,
    ));
    words.extend_from_slice(&enc_vop3_opsel(
        0x35A,
        18,
        attr1_w,
        256 + 1,
        256 + 17,
        0b1000,
        true,
        0,
    ));
    words.extend_from_slice(&enc_vop3p(
        0x21,
        19,
        256 + 16,
        256 + 18,
        240,
        false,
        0b000,
        0b011,
        0,
        0,
    ));
    words.extend_from_slice(&enc_vop3p(
        0x22,
        19,
        256 + 16,
        256 + 18,
        240,
        false,
        0b011,
        0b011,
        0,
        0,
    ));
    words.extend_from_slice(&enc_exp(0, 0xF, true, true, true, [19, 18, 0, 0]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("v_interp_*_f16 fragment shader must translate and validate");
    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.binding_summary.fragment_input_locations, vec![0, 1]);
    assert!(
        out.wgsl.contains("@location(0) attr_0_: vec4<f32>"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@location(1) attr_1_: vec4<f32>"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("pack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("unpack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("var s_0_:") && !out.wgsl.contains("var s_1_:"),
        "attr bitfield in src0 must not allocate bogus SGPRs:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s38_translates_ieee_f32_cmp_and_cmpx_family_with_nan_aware_logic_and_exec_updates() {
    let mut words = Vec::new();
    // Seed v0, v1 from fragment attr0.xy so compares stay runtime expressions.
    words.push(enc_vintrp(0, 0, 0, 0, 0));
    words.push(enc_vintrp(0, 1, 0, 1, 0));
    // VOPC v_cmp_*_f32: o (0x07), u (0x08), nge (0x09), nlg (0x0A), ngt (0x0B), nle (0x0C), nlt (0x0E)
    words.push(enc_vopc(0x07, 256 + 0, 1));
    words.push(enc_vopc(0x08, 256 + 0, 1));
    words.push(enc_vopc(0x09, 256 + 0, 1));
    words.push(enc_vopc(0x0A, 256 + 0, 1));
    words.push(enc_vopc(0x0B, 256 + 0, 1));
    words.push(enc_vopc(0x0C, 256 + 0, 1));
    words.push(enc_vopc(0x0E, 256 + 0, 1));
    // VOP3 v_cmp_*_f32 into SGPR pair s[4:5]
    words.extend_from_slice(&enc_vop3(0x00E, 4, 256 + 0, 256 + 1, 0, false, 0, 0, 0)); // v_cmp_nlt_f32
    words.extend_from_slice(&enc_vop3(0x009, 6, 256 + 0, 256 + 1, 0, false, 0, 0, 0)); // v_cmp_nge_f32
    words.extend_from_slice(&enc_vop3(0x00B, 8, 256 + 0, 256 + 1, 0, false, 0, 0, 0)); // v_cmp_ngt_f32
    words.extend_from_slice(&enc_vop3(0x00A, 10, 256 + 0, 256 + 1, 0, false, 0, 0, 0)); // v_cmp_nlg_f32
    // VOPC v_cmpx_*_f32: nge (0x19), nlg (0x1A), ngt (0x1B), nlt (0x1E)
    words.push(enc_vopc(0x19, 256 + 0, 1));
    words.push(enc_vopc(0x1A, 256 + 0, 1));
    words.push(enc_vopc(0x1B, 256 + 0, 1));
    words.push(enc_vopc(0x1E, 256 + 0, 1));
    // VOP3 v_cmpx_*_f32 writing exec_lo (0x7E)
    words.extend_from_slice(&enc_vop3(0x01E, 126, 256 + 0, 256 + 1, 0, false, 0, 0b001, 0));
    words.extend_from_slice(&enc_vop3(0x019, 126, 256 + 0, 256 + 1, 0, false, 0, 0, 0b010));
    words.extend_from_slice(&enc_vop3(0x01B, 126, 256 + 0, 256 + 1, 0, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x01A, 126, 256 + 0, 256 + 1, 0, false, 0, 0, 0));
    // Structured s_cbranch_execz +1 (skips 1 dword v_mov_b32 v2, 1.0)
    words.push(enc_sopp(0x08, 1));
    words.push(enc_vop1(0x01, 2, 242));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 2]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("if (") || out.wgsl.contains("if _"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("discard;"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("!(") || out.wgsl.contains("select(1u, 0u, ") || out.wgsl.contains("select(1f, 0f,"),
        "NaN-aware negated compare expected:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s38_translates_s_round_mode_and_image_get_lod_without_breaking_texture_bindings() {
    // Case A: s_round_mode + image_get_lod alongside image_sample (bindings stay intact)
    let mut words = Vec::new();
    words.push(enc_sopp(0x24, 0x0000)); // s_round_mode
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    // Load T# from user SGPR s8 table (sbase=4 -> s[8:9]) into s[12:19], S# into s[20:23]
    words.extend_from_slice(&enc_smem(0x03, 12, 4, 0x7D, 0x20, false, false)); // T# -> s[12:19]
    words.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0x40, false, false)); // S# -> s[20:23]
    words.extend_from_slice(&enc_mimg(0x60, 0x3, 1, 2, 4, 3, 5)); // image_get_lod v[4:5], v[2:3], s[12:19], s[20:23] dmask:0x3
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 6, 3, 5)); // image_sample v[6:9], v[2:3], s[12:19], s[20:23]
    words.push(enc_vop2(0x03, 6, 256 + 6, 4)); // v6 = v6 + v4 (uses lod.x)
    words.push(enc_vop2(0x03, 7, 256 + 7, 5)); // v7 = v7 + v5 (uses lod.y)
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 7, 8, 9]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.translated_op_count >= 9);
    assert_eq!(
        out.bindings.iter().filter(|b| b.kind == "texture_2d").count(),
        1,
        "bindings: {:?}",
        out.bindings
    );
    assert_eq!(
        out.bindings.iter().filter(|b| b.kind == "sampler").count(),
        1,
        "bindings: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().all(|b| b.kind != "uniform"),
        "T#/S# descriptor loads must not become CBVs: {:?}",
        out.bindings
    );
    assert!(out.wgsl.contains("v_4_ = 0f;"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("v_5_ = 0f;"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Case B: standalone image_get_lod (no image_sample) emits zero dead texture/CBV bindings
    let mut solo = Vec::new();
    solo.push(enc_sopp(0x24, 0x0001)); // s_round_mode
    solo.extend_from_slice(&enc_smem(0x03, 12, 4, 0x7D, 0x20, false, false)); // T#
    solo.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0x40, false, false)); // S#
    solo.extend_from_slice(&enc_mimg(0x60, 0xF, 1, 2, 4, 3, 5)); // image_get_lod dmask:0xf
    solo.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    solo.push(enc_sopp(0x01, 0));

    let out_solo = translate_as(&solo, Rdna2StageOverride::Pixel);
    assert!(out_solo.naga_validated);
    assert_eq!(out_solo.unsupported_op_count, 0, "WGSL:\n{}", out_solo.wgsl);
    assert!(
        out_solo.bindings.is_empty(),
        "standalone image_get_lod must emit no dead bindings or bogus CBVs: {:?}",
        out_solo.bindings
    );
    assert_naga_wgsl_valid(&out_solo.wgsl);
}

#[test]
fn s38_translates_v_add_f64_s_flbit_s_bitset1_s_cmpk_and_v_cvt_pk_u8_f32() {
    // Part 1: runtime forms (with fragment attribute + CBV inputs)
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 0, 0, 0, 0)); // v0 = attr0.x
    words.push(enc_vintrp(0, 1, 0, 1, 0)); // v1 = attr0.y
    words.extend_from_slice(&enc_smem(0x00, 2, 0, 0x7D, 0x00, false, false)); // s2 = cb0[0].x
    // s_flbit_i32_b32 s3, s2
    words.push(enc_sop1(0x15, 3, 2));
    // s_bitset1_b32 s3, 5 (read-modify-write s3)
    words.push(enc_sop1(0x1D, 3, 128 + 5));
    // s_bitset0_b32 s3, 2
    words.push(enc_sop1(0x1B, 3, 128 + 2));
    // s_cmpk_eq_i32 s3, 32 -> SCC, then s_cselect_b32 s4, s3, 0
    words.push(enc_sopk(0x03, 3, 32));
    words.push(enc_sop2(0x0A, 4, 3, 128));
    // Also cover signed/unsigned s_cmpk_* variants
    words.push(enc_sopk(0x04, 3, (-1i16) as u16)); // s_cmpk_lg_i32
    words.push(enc_sopk(0x09, 3, 0xFFFF)); // s_cmpk_eq_u32
    words.push(enc_sopk(0x0D, 3, 100)); // s_cmpk_lt_u32
    // v_add_f64 v[4:5], v0, v1
    words.extend_from_slice(&enc_vop3(0x280, 4, 256 + 0, 256 + 1, 0, false, 0, 0, 0));
    // v_cvt_pk_u8_f32 v6, v0, 0, 0
    words.extend_from_slice(&enc_vop3(0x15E, 6, 256 + 0, 128 + 0, 128 + 0, false, 0, 0, 0));
    // v_cvt_pk_u8_f32 v6, v1, 2, v6
    words.extend_from_slice(&enc_vop3(0x15E, 6, 256 + 1, 128 + 2, 256 + 6, false, 0, 0, 0));
    // v_cvt_pk_u8_f32 v7, v4, s4, v6 (runtime byte index + constant f32 variant too)
    words.extend_from_slice(&enc_vop3(0x15E, 7, 256 + 4, 4, 256 + 6, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x15E, 8, 242, 128 + 3, 256 + 7, false, 0, 0, 0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 8]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("countLeadingZeros("), "WGSL:\n{}", out.wgsl);
    // v_add_f64 hi word (v5) is 0f, forwarded straight into `ps_out.mrt_0_.y`.
    assert!(
        out.wgsl.contains("v_5_ = 0f;") || out.wgsl.contains(", 0f,"),
        "v_add_f64 hi word should be 0:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("clamp("), "v_cvt_pk_u8_f32 should clamp f32:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Part 2: constant-folding verification for s_flbit_i32_b32 exact edge cases
    let mut cwords = Vec::new();
    cwords.push(enc_sop1(0x15, 2, 128 + 0)); // s_flbit_i32_b32 s2, 0 -> 0xFFFFFFFF (-1)
    cwords.push(enc_sop1(0x15, 3, 0xFF)); // s_flbit_i32_b32 s3, 0x80000000 -> 0
    cwords.push(0x8000_0000);
    cwords.push(enc_sop1(0x15, 4, 0xFF)); // s_flbit_i32_b32 s4, 0x0000CCCC -> 16
    cwords.push(0x0000_CCCC);
    cwords.push(enc_sop1(0x15, 5, 128 + 1)); // s_flbit_i32_b32 s5, 1 -> 31
    // Observe s2..s5 via LDS so dead-local pruning keeps their constant-folded assignments live.
    for sreg in [2u16, 3, 4, 5] {
        cwords.push(enc_vop1(0x01, 250, sreg));
        cwords.extend_from_slice(&enc_ds(0x0D, (sreg * 4) as u8, 0, 0, 250, 0, 0));
    }
    cwords.push(enc_sopp(0x01, 0));

    let cout = translate_as(&cwords, Rdna2StageOverride::Compute);
    assert_eq!(cout.unsupported_op_count, 0, "WGSL:\n{}", cout.wgsl);
    for (reg, val) in [
        ("s_2_", "4294967295u"),
        ("s_3_", "0u"),
        ("s_4_", "16u"),
        ("s_5_", "31u"),
    ] {
        assert!(
            last_assignment(&cout.wgsl, reg).as_deref() == Some(val)
                || cout.wgsl.contains(&format!("] = {val};")),
            "expected {reg} == {val}:\n{}",
            cout.wgsl
        );
    }
    assert_naga_wgsl_valid(&cout.wgsl);
}

#[test]
fn s39_translates_v_swap_b32_with_exact_read_write_tracking_and_temp_swap() {
    // Fragment shader swapping v0 and v1 via VOP1 v_swap_b32, swapping v2 and v3 via VOP3
    // v_swap_b32 (0x1E5), plus self-swap v_swap_b32 v2, v2 (no-op).
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 0, 0, 0, 0)); // v0 = attr0.x
    words.push(enc_vintrp(0, 1, 0, 1, 0)); // v1 = attr0.y
    words.push(enc_vintrp(0, 2, 0, 2, 0)); // v2 = attr0.z
    words.push(enc_vintrp(0, 3, 0, 3, 0)); // v3 = attr0.w
    words.push(enc_vop1(0x65, 0, 256 + 1)); // v_swap_b32 v0, v1
    words.extend_from_slice(&enc_vop3(0x1E5, 2, 256 + 3, 0, 0, false, 0, 0, 0)); // v_swap_b32_e64 v2, v3
    words.push(enc_vop1(0x65, 2, 256 + 2)); // self-swap no-op
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    // Verify swap preserves both pre-swap values without clobbering: after store-to-load
    // forwarding, `v0<->v1` and `v2<->v3` collapse directly to `(attr0.y, attr0.x, attr0.w, attr0.z)`.
    assert!(
        out.wgsl.contains(
            "vec4<f32>(frag_in.attr_0_.y, frag_in.attr_0_.x, frag_in.attr_0_.w, frag_in.attr_0_.z)"
        ),
        "v_swap_b32 must export exact swapped components (y, x, w, z):\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Verify vertex read-before-write tracking: swapping unwritten v4 with v0 marks v4 as read!
    // Without IA MUBUF/MTBUF fetches, vertex_input_mode stays "vertex_index" (S42 / #949),
    // while with an IA MUBUF fetch, reading unwritten v4 triggers the legacy uv input.
    let mut vs_words = Vec::new();
    vs_words.push(enc_vop1(0x65, 2, 256 + 0)); // v_swap_b32 v2, v0 (no IA fetch -> vertex_index)
    vs_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [0, 1, 2, 3]));
    vs_words.push(enc_sopp(0x01, 0));
    let vs_out = translate_as(&vs_words, Rdna2StageOverride::Vertex);
    assert_eq!(vs_out.unsupported_op_count, 0, "WGSL:\n{}", vs_out.wgsl);
    assert_eq!(
        vs_out.binding_summary.vertex_input_mode, "vertex_index",
        "VS without IA buffer fetches must emit vertex_index mode (S42 / #949)"
    );
    assert!(
        vs_out
            .wgsl
            .contains("vec4<f32>(0f, 0f, bitcast<f32>(vertex_index), bitcast<f32>(instance_index))"),
        "v_swap_b32 v2, v0 must swap vertex_index into position.z (and seed v3 from instance_index):\n{}",
        vs_out.wgsl
    );
    assert_naga_wgsl_valid(&vs_out.wgsl);

    let mut vs_attr_words = Vec::new();
    vs_attr_words.extend_from_slice(&enc_mubuf(0x03, 0, 0, 0, 1, true)); // buffer_load_format_xyzw
    vs_attr_words.push(enc_vop1(0x65, 4, 256 + 0)); // v_swap_b32 v4, v0 (v4 read before write!)
    vs_attr_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [0, 1, 2, 3]));
    vs_attr_words.push(enc_sopp(0x01, 0));
    let vs_attr_out = translate_as(&vs_attr_words, Rdna2StageOverride::Vertex);
    assert_eq!(vs_attr_out.unsupported_op_count, 0, "WGSL:\n{}", vs_attr_out.wgsl);
    assert_eq!(vs_attr_out.binding_summary.vertex_input_mode, "attributes");
    assert!(
        vs_attr_out.wgsl.contains("@location(1) uv: vec2<f32>"),
        "v_swap_b32 with unwritten v4 must record read-before-write VGPR:\n{}",
        vs_attr_out.wgsl
    );
    assert_naga_wgsl_valid(&vs_attr_out.wgsl);
}

#[test]
fn s39_translates_v_writelane_and_v_readlane_b32_multi_lane_sgpr_spill_and_descriptor_origin() {
    // Real GTA VI compiler pattern:
    //   1. Spill descriptor table pointer s8 -> (v40, lane 0) and scalar constants/loop vars -> (v40, lane 1 & 2)
    //   2. Clobber s8 with another value
    //   3. Reload s12 <- (v40, lane 0) [restoring s8's UserTable origin!], s14 <- (v40, lane 1), s15 <- (v40, lane 2)
    //   4. Load T# from s[12:13] + 0x10 and sample it (verifying descriptor reflection survives the spill!)
    //   5. Also test dynamic-lane v_readlane_b32 (selecting across lane slots) & v_readlane_b32 on a normal VALU VGPR.
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0)); // v2 = attr0.x
    words.push(enc_vintrp(0, 3, 0, 1, 0)); // v3 = attr0.y
    // Spill s8 (UserTable 8) to v40 lane 0, 0x11112222 to v40 lane 1, 0x33334444 to v40 lane 2
    words.extend_from_slice(&enc_vop3(0x361, 40, 8, 128 + 0, 0, false, 0, 0, 0)); // v_writelane_b32 v40, s8, 0
    words.extend_from_slice(&enc_vop3(0x361, 40, 0xFF, 128 + 1, 0, false, 0, 0, 0)); // v_writelane_b32 v40, lit1, 1
    words.push(0x1111_2222);
    words.extend_from_slice(&enc_vop3(0x361, 40, 0xFF, 128 + 2, 0, false, 0, 0, 0)); // v_writelane_b32 v40, lit2, 2
    words.push(0x3333_4444);
    // Clobber s8
    words.push(enc_sop1(0x03, 8, 128 + 0)); // s_mov_b32 s8, 0
    // Reload spilled values from DISTINCT lanes of v40
    words.extend_from_slice(&enc_vop3(0x360, 12, 256 + 40, 128 + 0, 0, false, 0, 0, 0)); // s12 <- v40[0] (s8!)
    words.push(enc_sop1(0x03, 13, 0x80)); // s13 = 0 (zero-extend 32-bit console table ptr)
    words.extend_from_slice(&enc_vop3(0x360, 14, 256 + 40, 128 + 1, 0, false, 0, 0, 0)); // s14 <- v40[1]
    words.extend_from_slice(&enc_vop3(0x360, 15, 256 + 40, 128 + 2, 0, false, 0, 0, 0)); // s15 <- v40[2]
    // Dynamic-lane read from v40 using s14 as lane index
    words.extend_from_slice(&enc_vop3(0x360, 16, 256 + 40, 14, 0, false, 0, 0, 0)); // s16 <- v40[s14 & 63]
    // Readlane from normal VALU VGPR v2 (no writelane on v2 -> reads v_2_)
    words.extend_from_slice(&enc_vop3(0x360, 17, 256 + 2, 128 + 0, 0, false, 0, 0, 0)); // s17 <- v2[0]
    // Load T# from reloaded s[12:13] + 0x10 -> s[24:31], S# from s[12:13] + 0x30 -> s[20:23]
    words.extend_from_slice(&enc_smem(0x03, 24, 6, 0x7D, 0x10, false, false)); // sbase=6 -> s[12:13]
    words.extend_from_slice(&enc_smem(0x02, 20, 6, 0x7D, 0x30, false, false));
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 6, 5)); // image_sample srsrc=6 (s24), ssamp=5 (s20)
    // Use reloaded scalars s14, s15, s16, s17
    words.push(enc_vop2(0x1D, 4, 14, 4)); // v4 ^= s14
    words.push(enc_vop2(0x1D, 5, 15, 5)); // v5 ^= s15
    words.push(enc_vop2(0x1D, 6, 16, 6)); // v6 ^= s16
    words.push(enc_vop2(0x1D, 7, 17, 7)); // v7 ^= s17
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    // Distinct per-(vgpr, lane) spill values must not clobber each other: lane 1 (`0x11112222`),
    // lane 2 (`0x33334444`), and normal VGPR readlane (`v2` = `attr_0_.x`) flow intact into the
    // XORs (after store-to-load forwarding eliminates the temporary `lane_v40_*` locals).
    assert!(
        out.wgsl.contains("286335522u"),
        "0x11112222 from lane 1 must survive into v4 XOR:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("858997828u"),
        "0x33334444 from lane 2 must survive into v5 XOR:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("bitcast<u32>(frag_in.attr_0_.x)"),
        "readlane from normal VGPR v2 must survive into v7 XOR:\n{}",
        out.wgsl
    );
    // v_readlane_b32 writes SGPRs s12, s14..s17 and must NOT fabricate bogus VGPRs v_12_/v_14_/v_15_
    assert!(!out.wgsl.contains("var v_12_:"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("var v_14_:"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("var v_15_:"), "WGSL:\n{}", out.wgsl);
    // Descriptor table reflection MUST survive the spill/reload through v40 lane 0!
    assert!(
        out.bindings.iter().all(|b| b.kind != "uniform"),
        "spilled descriptor table T#/S# loads must not fabricate bogus CBVs: {:?}",
        out.bindings
    );
    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("texture_2d binding expected");
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x10,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s39_translates_s_not_b64_and_s_ff1_i32_b32_runtime_and_const_fold() {
    // Part 1: Runtime shader with s_not_b64 (updating SGPR pair + SCC), s_not_b64 vcc,
    // and s_ff1_i32_b32
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x01, 2, 0, 0x7D, 0x00, false, false)); // s[2:3] = cb0[0].xy
    words.push(enc_sop1(0x08, 4, 2)); // s_not_b64 s[4:5], s[2:3] (sets scc)
    words.push(enc_sop2(0x0A, 6, 4, 5)); // s_cselect_b32 s6, s4, s5 (reads scc)
    words.push(enc_sop1(0x08, 106, 106)); // s_not_b64 vcc, vcc
    words.push(enc_sop1(0x13, 7, 6)); // s_ff1_i32_b32 s7, s6
    words.push(enc_vop1(0x01, 0, 4));
    words.push(enc_vop1(0x01, 1, 5));
    words.push(enc_vop1(0x01, 2, 6));
    words.push(enc_vop1(0x01, 3, 7));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("~("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("select("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("countTrailingZeros("), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Part 2: Exact constant folding for s_not_b64 (lo/hi/scc) and s_ff1_i32_b32 edge cases
    let mut cwords = Vec::new();
    cwords.push(enc_sop1(0x08, 2, 128 + 0)); // s_not_b64 s[2:3], 0 -> (0xFFFFFFFF, 0xFFFFFFFF), scc=true
    cwords.push(enc_sop2(0x0A, 4, 128 + 1, 128 + 0)); // s4 = scc ? 1 : 0 -> 1
    cwords.push(enc_sop1(0x08, 6, 193)); // s_not_b64 s[6:7], -1 -> (0, 0), scc=false
    cwords.push(enc_sop2(0x0A, 8, 128 + 1, 128 + 0)); // s8 = scc ? 1 : 0 -> 0
    cwords.push(enc_sop1(0x13, 10, 128 + 0)); // s_ff1_i32_b32 s10, 0 -> 0xFFFFFFFF
    cwords.push(enc_sop1(0x13, 11, 128 + 1)); // s_ff1_i32_b32 s11, 1 -> 0
    cwords.push(enc_sop1(0x13, 12, 0xFF)); // s_ff1_i32_b32 s12, 0x80000000 -> 31
    cwords.push(0x8000_0000);
    cwords.push(enc_sop1(0x13, 13, 0xFF)); // s_ff1_i32_b32 s13, 0x00010000 -> 16
    cwords.push(0x0001_0000);
    cwords.push(enc_sop1(0x13, 14, 0xFF)); // s_ff1_i32_b32 s14, 0x000000F0 -> 4
    cwords.push(0x0000_00F0);
    // Observe tested SGPRs via LDS so dead-local pruning keeps their folded assignments live.
    for sreg in [2u16, 3, 6, 7, 10, 11, 12, 13, 14] {
        cwords.push(enc_vop1(0x01, 250, sreg));
        cwords.extend_from_slice(&enc_ds(0x0D, (sreg * 4) as u8, 0, 0, 250, 0, 0));
    }
    cwords.push(enc_sopp(0x01, 0));

    let cout = translate_as(&cwords, Rdna2StageOverride::Compute);
    assert_eq!(cout.unsupported_op_count, 0, "WGSL:\n{}", cout.wgsl);
    for (reg, val) in [
        ("s_2_", "4294967295u"),
        ("s_3_", "4294967295u"),
        ("s_6_", "0u"),
        ("s_7_", "0u"),
        ("s_10_", "4294967295u"),
        ("s_11_", "0u"),
        ("s_12_", "31u"),
        ("s_13_", "16u"),
        ("s_14_", "4u"),
    ] {
        assert!(
            last_assignment(&cout.wgsl, reg).as_deref() == Some(val)
                || cout.wgsl.contains(&format!("] = {val};")),
            "expected {reg} == {val}:\n{}",
            cout.wgsl
        );
    }
    assert_naga_wgsl_valid(&cout.wgsl);
}

#[test]
fn s39_translates_v_cmp_class_f16_all_10_ieee754_classes_op_sel_and_16bit_compares() {
    // Part 1: Verify exact constant-folded IEEE-754 binary16 classification for all 10 classes:
    //   0 sNaN, 1 qNaN, 2 -Inf, 3 -Normal, 4 -Subnormal, 5 -0, 6 +0, 7 +Subnormal, 8 +Normal, 9 +Inf
    let cases: &[(u32, u32)] = &[
        (0x7C01, 0), // sNaN
        (0x7E00, 1), // qNaN
        (0xFC00, 2), // -Inf
        (0xBC00, 3), // -1.0 (-Normal)
        (0x8001, 4), // -Subnormal
        (0x8000, 5), // -0.0
        (0x0000, 6), // +0.0
        (0x0001, 7), // +Subnormal
        (0x3C00, 8), // +1.0 (+Normal)
        (0x7C00, 9), // +Inf
    ];
    for &(hbits, expected_class) in cases {
        let match_mask = 1u32 << expected_class;
        let miss_mask = 0x3FFu32 ^ match_mask;
        // Test low half (op_sel = 0) with garbage in upper 16 bits, and high half (op_sel = 1)
        let packed_lo = 0xFFFF_0000 | hbits;
        let packed_hi = (hbits << 16) | 0x3C00; // low is +1.0, high is target
        let mut words = Vec::new();
        // v_cmp_class_f16 s[2:3], lit(packed_lo), match_mask (inline when <= 64; runtime lit mask otherwise)
        if match_mask <= 64 {
            words.extend_from_slice(&enc_vop3_opsel(
                0x08F,
                2,
                0xFF,
                128 + match_mask as u16,
                0,
                0,
                false,
                0,
            ));
            words.push(packed_lo);
            // op_sel[0]=1 selects high half
            words.extend_from_slice(&enc_vop3_opsel(
                0x08F,
                4,
                0xFF,
                128 + match_mask as u16,
                0,
                1,
                false,
                0,
            ));
            words.push(packed_hi);
            // Observe s2 and s4 via LDS so dead-local pruning keeps them live.
            words.push(enc_vop1(0x01, 250, 2));
            words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 250, 0, 0));
            words.push(enc_vop1(0x01, 250, 4));
            words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 250, 0, 0));
            words.push(enc_sopp(0x01, 0));
            let out = translate_as(&words, Rdna2StageOverride::Compute);
            assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
            assert!(
                (last_assignment(&out.wgsl, "s_2_").as_deref() == Some("1u")
                    && last_assignment(&out.wgsl, "s_4_").as_deref() == Some("1u"))
                    || out.wgsl.matches("] = 1u;").count() >= 2,
                "f16 0x{hbits:04x} expected class {expected_class} (both lo & hi == 1u):\n{}",
                out.wgsl
            );
            assert_naga_wgsl_valid(&out.wgsl);
        } else {
            // Verify runtime lowering with literal mask (`match_mask` and `miss_mask`)
            words.push(enc_sop1(0x03, 10, 0xFF));
            words.push(packed_lo);
            words.extend_from_slice(&enc_vop3_opsel(0x08F, 2, 10, 0xFF, 0, 0, false, 0));
            words.push(match_mask);
            words.extend_from_slice(&enc_vop3_opsel(0x08F, 4, 10, 0xFF, 0, 0, false, 0));
            words.push(miss_mask);
            words.push(enc_sopp(0x01, 0));
            let out = translate_as(&words, Rdna2StageOverride::Compute);
            assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
            assert_naga_wgsl_valid(&out.wgsl);
        }
    }

    // Verify abs/neg modifiers on v_cmp_class_f16: |-1.0| -> +Normal (bit 8), -(1.0) -> -Normal (bit 3)
    let mut mod_words = Vec::new();
    // v_cmp_class_f16 s[2:3], -1.0 (inline 243) with abs=1, mask=0x100 (+Normal) -> 1u
    mod_words.extend_from_slice(&enc_vop3(0x08F, 2, 243, 0xFF, 0, false, 0, 0b01, 0));
    mod_words.push(1u32 << 8);
    // v_cmp_class_f16 s[4:5], 1.0 (inline 242) with neg=1, mask=0x008 (-Normal) -> 1u
    mod_words.extend_from_slice(&enc_vop3(0x08F, 4, 242, 128 + 8, 0, false, 0, 0, 0b01));
    mod_words.push(enc_vop1(0x01, 250, 2));
    mod_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 250, 0, 0));
    mod_words.push(enc_vop1(0x01, 250, 4));
    mod_words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 250, 0, 0));
    mod_words.push(enc_sopp(0x01, 0));
    let mod_out = translate_as(&mod_words, Rdna2StageOverride::Compute);
    assert_eq!(mod_out.unsupported_op_count, 0, "WGSL:\n{}", mod_out.wgsl);
    assert!(
        (last_assignment(&mod_out.wgsl, "s_2_").as_deref() == Some("1u")
            && last_assignment(&mod_out.wgsl, "s_4_").as_deref() == Some("1u"))
            || mod_out.wgsl.matches("] = 1u;").count() >= 2,
        "WGSL:\n{}",
        mod_out.wgsl
    );
    assert_naga_wgsl_valid(&mod_out.wgsl);

    // Part 2: Runtime fragment shader exercising VOPC/VOP3 v_cmp_class_f16, v_cmpx_class_f16,
    // and GFX10.3 16-bit VOPC compares (0xC9, 0xCA, 0xCC, 0xCE, 0xD9, 0xE8, 0x89, 0xA9)
    let mut rt = Vec::new();
    rt.push(enc_vintrp(0, 0, 0, 0, 0));
    rt.push(enc_vintrp(0, 1, 0, 1, 0));
    rt.push(enc_vopc(0x8F, 256 + 0, 1)); // v_cmp_class_f16 vcc, v0, v1
    rt.push(enc_vopc(0x9F, 256 + 0, 1)); // v_cmpx_class_f16 exec, v0, v1
    rt.extend_from_slice(&enc_vop3_opsel(0x08F, 4, 256 + 0, 128 + 3, 0, 1, false, 0)); // op_sel hi
    rt.push(enc_vopc(0xC9, 256 + 0, 1)); // v_cmp_lt_f16
    rt.push(enc_vopc(0xCA, 256 + 0, 1)); // v_cmp_eq_f16
    rt.push(enc_vopc(0xCC, 256 + 0, 1)); // v_cmp_gt_f16
    rt.push(enc_vopc(0xCE, 256 + 0, 1)); // v_cmp_ge_f16
    rt.push(enc_vopc(0xD9, 256 + 0, 1)); // v_cmpx_lt_f16
    rt.push(enc_vopc(0xE8, 256 + 0, 1)); // v_cmp_u_f16
    rt.push(enc_vopc(0x89, 256 + 0, 1)); // v_cmp_lt_i16
    rt.push(enc_vopc(0xA9, 256 + 0, 1)); // v_cmp_lt_u16
    rt.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    rt.push(enc_sopp(0x01, 0));

    let rt_out = translate_as(&rt, Rdna2StageOverride::Pixel);
    assert!(rt_out.naga_validated);
    assert_eq!(rt_out.unsupported_op_count, 0, "WGSL:\n{}", rt_out.wgsl);
    assert!(rt_out.wgsl.contains("discard;"), "WGSL:\n{}", rt_out.wgsl);
    assert!(rt_out.wgsl.contains("unpack2x16float("), "WGSL:\n{}", rt_out.wgsl);
    assert_naga_wgsl_valid(&rt_out.wgsl);
}

#[test]
fn s39_translates_v_xad_u32_v_or3_b32_0x372_v_xor3_b32_and_cubemap_vop3_ops() {
    // Part 1: Constant-folded exact verification of v_xad_u32, v_or3_b32 (0x372), v_xor3_b32 (0x178)
    let mut cwords = Vec::new();
    // v_xad_u32 v1, 15, 6, 10 => (15 ^ 6) + 10 = 9 + 10 = 19
    cwords.extend_from_slice(&enc_vop3(
        0x345,
        1,
        128 + 15,
        128 + 6,
        128 + 10,
        false,
        0,
        0,
        0,
    ));
    // v_or3_b32 (0x372) v2, 1, 4, 16 => 1 | 4 | 16 = 21
    cwords.extend_from_slice(&enc_vop3(
        0x372,
        2,
        128 + 1,
        128 + 4,
        128 + 16,
        false,
        0,
        0,
        0,
    ));
    // v_xor3_b32 (0x178) v3, 7, 12, 5 => 7 ^ 12 ^ 5 = 14
    cwords.extend_from_slice(&enc_vop3(
        0x178,
        3,
        128 + 7,
        128 + 12,
        128 + 5,
        false,
        0,
        0,
        0,
    ));
    cwords.push(enc_sopp(0x01, 0));

    let cout = translate_as(&cwords, Rdna2StageOverride::Compute);
    assert_eq!(cout.unsupported_op_count, 0, "WGSL:\n{}", cout.wgsl);
    assert!(
        cout.wgsl.contains("19u") && cout.wgsl.contains("21u") && cout.wgsl.contains("14u"),
        "expected folded results 19u, 21u, 14u:\n{}",
        cout.wgsl
    );
    assert_naga_wgsl_valid(&cout.wgsl);

    // Part 2: Runtime fragment shader exercising all 4 cubemap VOP3 ops + bitwise ternary ops
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 0, 0, 0, 0)); // v0 = dir.x
    words.push(enc_vintrp(0, 1, 0, 1, 0)); // v1 = dir.y
    words.push(enc_vintrp(0, 2, 0, 2, 0)); // v2 = dir.z
    words.extend_from_slice(&enc_vop3(0x144, 4, 256 + 0, 256 + 1, 256 + 2, false, 0, 0, 0)); // v_cubeid_f32
    words.extend_from_slice(&enc_vop3(0x145, 5, 256 + 0, 256 + 1, 256 + 2, false, 0, 0, 0)); // v_cubesc_f32
    words.extend_from_slice(&enc_vop3(0x146, 6, 256 + 0, 256 + 1, 256 + 2, false, 0, 0, 0)); // v_cubetc_f32
    words.extend_from_slice(&enc_vop3(0x147, 7, 256 + 0, 256 + 1, 256 + 2, false, 0, 0, 0)); // v_cubema_f32
    // Also exercise modifiers (abs/neg/clamp) on v_cubema_f32 and runtime v_xad_u32/v_or3_b32/v_xor3_b32
    words.extend_from_slice(&enc_vop3(
        0x147,
        8,
        256 + 0,
        256 + 1,
        256 + 2,
        true,
        0,
        0b001,
        0b010,
    ));
    words.extend_from_slice(&enc_vop3(0x345, 9, 256 + 4, 256 + 5, 256 + 6, false, 0, 0, 0)); // v_xad_u32
    words.extend_from_slice(&enc_vop3(0x372, 10, 256 + 4, 256 + 5, 256 + 6, false, 0, 0, 0)); // v_or3_b32
    words.extend_from_slice(&enc_vop3(0x178, 11, 256 + 4, 256 + 5, 256 + 6, false, 0, 0, 0)); // v_xor3_b32
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.extend_from_slice(&enc_exp(1, 0xF, false, true, true, [8, 9, 10, 11]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("abs("), "cubemap ops must compute abs(x/y/z):\n{}", out.wgsl);
    assert!(out.wgsl.contains("select("), "cubemap ops must select face/axes:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

// -- S40 (#890): SGPR descriptor-source propagation fixes --

#[test]
fn s40_propagates_64bit_add_addc_or_lshl_add_and_const_sgpr_soffset_table_offsets() {
    // Fragment shader deriving multiple T#/S#/CBV descriptors from root table s8 via:
    //   - s_add_u32 + s_addc_u32 (accumulating +32, then +32 -> +64)
    //   - s_or_b32 (LLVM `or disjoint`: s8 | 32 -> +32)
    //   - s_lshl4_add_u32 (compact `(6 << 4) + s8` -> +96, `(8 << 4) + s8` -> +128)
    //   - s_movk_i32 + s_load_dwordx4 with constant-SGPR `soffset` (+160)
    //   - s_mov_b64 copy of derived 64-bit pointer pair
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0)); // v2 = attr0.x
    words.push(enc_vintrp(0, 3, 0, 1, 0)); // v3 = attr0.y
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0

    // 1. s_or_b32 s10, s8, 32 -> s8 + 32; s_mov_b32 s11, 0 -> T#0 @ s8 + 32
    words.push(enc_sop2(0x10, 10, 8, 128 + 32)); // s_or_b32 s10, s8, 32
    words.push(enc_sop1(0x03, 11, 0x80)); // s11 = 0
    words.extend_from_slice(&enc_smem(0x03, 24, 5, 0x7D, 0x0, false, false)); // T#0 @ s8+32 -> s[24:31]

    // 2. s_add_u32 + s_addc_u32 twice: s[10:11] + 32 -> s[12:13] (+64), then s_mov_b64 -> s[14:15]
    words.push(enc_sop2(0x00, 12, 10, 128 + 32)); // s_add_u32 s12, s10, 32 -> s8 + 64
    words.push(enc_sop2(0x04, 13, 11, 128 + 0)); // s_addc_u32 s13, s11, 0
    words.push(enc_sop1(0x04, 14, 12)); // s_mov_b64 s[14:15], s[12:13]
    words.extend_from_slice(&enc_smem(0x03, 32, 7, 0x7D, 0x0, false, false)); // T#1 @ s8+64 -> s[32:39]

    // 3. s_lshl4_add_u32 s10, 6, s8 -> (6 << 4) + s8 = s8 + 96 -> T#2 @ s8 + 96
    words.push(enc_sop2(0x31, 10, 128 + 6, 8)); // s_lshl4_add_u32 s10, 6, s8
    words.push(enc_sop1(0x03, 11, 0x80));
    words.extend_from_slice(&enc_smem(0x03, 40, 5, 0x7D, 0x0, false, false)); // T#2 @ s8+96 -> s[40:47]

    // 4. s_lshl4_add_u32 s10, 8, s8 -> (8 << 4) + s8 = s8 + 128 -> CBV V# @ s8 + 128
    words.push(enc_sop2(0x31, 10, 128 + 8, 8)); // s_lshl4_add_u32 s10, 8, s8
    words.push(enc_sop1(0x03, 11, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x0, false, false)); // CBV V# @ s8+128 -> s[16:19]
    words.extend_from_slice(&enc_smem(0x0A, 4, 8, 0x7D, 0x0, false, false)); // s_buffer_load_dwordx4 s[4:7], s[16:19], 0

    // 5. Constant-SGPR soffset via s_movk_i32 s10, 160 -> S# @ s8 + 160
    words.push(enc_sopk(0x00, 10, 160)); // s_movk_i32 s10, 160
    words.extend_from_slice(&enc_smem(0x02, 20, 4, 10, 0x0, false, false)); // S# @ s8+160 -> s[20:23]

    // Sample all 3 textures with S# @ s8+160 and combine with CBV s4
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 6, 5)); // srsrc=6 (s24), ssamp=5 (s20)
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 8, 8, 5)); // srsrc=8 (s32), ssamp=5 (s20)
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 12, 10, 5)); // srsrc=10 (s40), ssamp=5 (s20)
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 4, 256 + 4, 12));
    words.push(enc_vop2(0x03, 4, 4, 4)); // v4 += s4
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );
    let cbv = out.bindings.iter().find(|b| b.kind == "uniform").unwrap();
    assert_eq!(
        cbv.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 128,
        })
    );
    let tex_offsets: Vec<u32> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "texture_2d")
        .map(|b| match b.source {
            Some(WgslBindingSource::Table {
                user_sgpr: 8,
                table_byte_offset,
            }) => table_byte_offset,
            other => panic!("unexpected tex source: {other:?}"),
        })
        .collect();
    assert_eq!(tex_offsets, vec![32, 64, 96]);
    let samp = out.bindings.iter().find(|b| b.kind == "sampler").unwrap();
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 160,
        })
    );
    // All bindings reflected -> fragment offset +32 applies.
    assert!(out.bindings.iter().all(|b| b.binding >= FRAGMENT_REFLECTED_BINDING_OFFSET));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s40_propagates_nested_2level_table_pointers_and_cbv_pointers_without_spurious_cbv() {
    // Vertex shader exercising 2-level `s_load_dwordx2` indirections from user table s8:
    //   1. `s_load_dwordx2 s[12:13], s[8:9], 0x20` -> nested table ptr -> `s_load_dwordx8 s[16:23], s[12:13], 0x40` (T# @ s8 + 0x60)
    //   2. `s_load_dwordx2 s[14:15], s[8:9], 0x80` -> 64-bit CBV ptr -> two `s_load_dwordx4` CBV reads (must coalesce into 1 CBV @ s8 + 0x80, 32B!)
    //   3. `s_load_dwordx4 s[24:27], s[8:9], 0xA0` -> copied via `s_mov_b64` to s[28:31] -> `s_buffer_load_dwordx4` (CBV @ s8 + 0xA0)
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0

    // Nested table ptr at s8 + 0x20 -> T# at +0x40 => effective table_byte_offset = 0x60
    words.extend_from_slice(&enc_smem(0x01, 12, 4, 0x7D, 0x20, false, false)); // s_load_dwordx2 s[12:13], s[8:9], 0x20
    words.extend_from_slice(&enc_smem(0x03, 16, 6, 0x7D, 0x40, false, false)); // s_load_dwordx8 s[16:23], s[12:13], 0x40

    // 64-bit CBV pointer at s8 + 0x80 -> two CBV data loads at +0x00 and +0x10
    words.extend_from_slice(&enc_smem(0x01, 14, 4, 0x7D, 0x80, false, false)); // s_load_dwordx2 s[14:15], s[8:9], 0x80
    words.extend_from_slice(&enc_smem(0x02, 4, 7, 0x7D, 0x00, false, false)); // cb0[0]
    words.extend_from_slice(&enc_smem(0x02, 32, 7, 0x7D, 0x10, false, false)); // cb0[1]

    // V# loaded at s8 + 0xA0 into s[24:27], copied via s_mov_b64 into s[28:31], consumed by s_buffer_load_dwordx4
    words.extend_from_slice(&enc_smem(0x02, 24, 4, 0x7D, 0xA0, false, false)); // V# @ s8+0xA0
    words.push(enc_sop1(0x04, 28, 24)); // s_mov_b64 s[28:29], s[24:25]
    words.push(enc_sop1(0x04, 30, 26)); // s_mov_b64 s[30:31], s[26:27]
    words.extend_from_slice(&enc_smem(0x0A, 36, 14, 0x7D, 0x00, false, false)); // s_buffer_load_dwordx4 s[36:39], s[28:31], 0

    // image_load from T# s[16:23] + combine with CBV values
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 4, 0)); // image_load srsrc=4 (s16)
    words.push(enc_vop2(0x03, 4, 4, 4)); // v4 += s4
    words.push(enc_vop2(0x03, 5, 32, 5)); // v5 += s32
    words.push(enc_vop2(0x03, 6, 36, 6)); // v6 += s36
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );

    let cbvs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "uniform").collect();
    assert_eq!(
        cbvs.len(),
        2,
        "nested pointer/V# loads must NOT fabricate extra CBVs: {:?}",
        out.bindings
    );
    assert_eq!(
        cbvs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x80,
        })
    );
    assert_eq!(cbvs[0].min_binding_size_bytes, Some(32));
    assert_eq!(
        cbvs[1].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0xA0,
        })
    );
    assert_eq!(cbvs[1].min_binding_size_bytes, Some(16));

    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").unwrap();
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x60,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s40_propagates_and_masking_movk_mul_heap_indexing_and_lshl64_heap_sources() {
    // Compute shader exercising:
    //   1. Table address masked with `s_and_b32 ..., 0xFFFFFFFC` & `s_andn2_b32 ..., 3` -> T#0 @ s4 + 32
    //   2. SM 6.6 ResourceHeap via `s_movk_i32` stride 32 + `s_mul_i32` + `s_add_u32` + `s_addc_u32` -> T#1
    //   3. SM 6.6 SamplerHeap via 64-bit `s_lshl_b64` (shift 4) + `s_add_u32` + `s_addc_u32` -> S#0
    //   4. SM 6.6 ResourceHeap via shift-add non-pow2 stride (`s_lshl1_add_u32` = 3x, `s_lshl_b32` << 3 = 24x) -> sbuf0
    let mut words = Vec::new();

    // 1. Masking s4 with `s_and_b32 s12, s4, 0xFFFFFFFC` then `s_andn2_b32 s12, s12, 3`
    words.push(enc_sop2(0x0E, 12, 4, 0xFF)); // s_and_b32 s12, s4, 0xFFFFFFFC
    words.push(0xFFFF_FFFC);
    words.push(enc_sop2(0x14, 12, 12, 128 + 3)); // s_andn2_b32 s12, s12, 3
    words.push(enc_sop1(0x03, 13, 0x80)); // s13 = 0
    words.extend_from_slice(&enc_smem(0x03, 24, 6, 0x7D, 0x20, false, false)); // T#0 @ s4 + 32 -> s[24:31]

    // 2. ResourceHeap via s_movk_i32 s14, 32; s_mul_i32 s14, s6, s14; s_add_u32 s16, s5, s14; s_addc_u32 s17, 0, 0
    words.push(enc_sopk(0x00, 14, 32)); // s_movk_i32 s14, 32
    words.push(enc_sop2(0x26, 14, 6, 14)); // s_mul_i32 s14, s6, s14 (stride 32, shift 5)
    words.push(enc_sop2(0x00, 16, 5, 14)); // s_add_u32 s16, s5, s14
    words.push(enc_sop2(0x04, 17, 128 + 0, 128 + 0)); // s_addc_u32 s17, 0, 0
    words.extend_from_slice(&enc_smem(0x03, 32, 8, 0x7D, 0x0, false, false)); // T#1 -> s[32:39]

    // 3. SamplerHeap via 64-bit shift: s[14:15] = (s8, 0); s_lshl_b64 s[14:15], s[14:15], 4; s_add_u32 s16, s7, s14; s_addc_u32 s17, 0, s15
    words.push(enc_sop1(0x03, 14, 8)); // s14 = s8 (sampler index)
    words.push(enc_sop1(0x03, 15, 0x80)); // s15 = 0
    words.push(enc_sop2(0x1F, 14, 14, 128 + 4)); // s_lshl_b64 s[14:15], s[14:15], 4
    words.push(enc_sop2(0x00, 16, 7, 14)); // s_add_u32 s16, s7, s14 (base s7)
    words.push(enc_sop2(0x04, 17, 128 + 0, 15)); // s_addc_u32 s17, 0, s15
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x0, false, false)); // S#0 -> s[20:23]

    // 4. Non-pow2 stride 24 via shift-add: s_lshl1_add_u32 s14, s9, s9 (3*s9); s_lshl_b32 s14, s14, 3 (24*s9)
    words.push(enc_sop2(0x2E, 14, 9, 9)); // s_lshl1_add_u32 s14, s9, s9
    words.push(enc_sop2(0x1E, 14, 14, 128 + 3)); // s_lshl_b32 s14, s14, 3 (stride 24, shift 0)
    words.push(enc_sop1(0x03, 16, 5)); // s16 = s5 (resource heap base)
    words.push(enc_sop1(0x03, 17, 0x80)); // s17 = 0
    words.extend_from_slice(&enc_smem(0x02, 40, 8, 14, 0x0, false, false)); // V# -> s[40:43]

    // Consume all descriptors
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 6, 5)); // T#0 + S#0
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 8, 5)); // T#1 + S#0
    let ld_w0 = (0b111000u32 << 26) | (0x0Eu32 << 18) | (1u32 << 12);
    let ld_w1 = (0x80u32 << 24) | (10u32 << 16) | (12u32 << 8); // srsrc=10 (s[40:43])
    words.extend_from_slice(&[ld_w0, ld_w1]);
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.kind != "uniform"),
        "no spurious CBVs expected: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a source: {:?}",
        out.bindings
    );

    let texs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "texture_2d").collect();
    assert_eq!(texs.len(), 2, "bindings: {:?}", out.bindings);
    assert_eq!(
        texs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 32,
        })
    );
    assert_eq!(
        texs[1].source,
        Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr: 5,
            stride: 32,
            index_user_sgpr: 6,
            index_shift: 5,
        })
    );

    let samp = out.bindings.iter().find(|b| b.kind == "sampler").unwrap();
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::SamplerHeap {
            base_user_sgpr: 7,
            stride: 16,
            index_user_sgpr: 8,
            index_shift: 4,
        })
    );

    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .unwrap();
    assert_eq!(
        sbuf.source,
        Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr: 5,
            stride: 24,
            index_user_sgpr: 9,
            index_shift: 0,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s40_propagates_cmov_cselect_multi_lane_descriptor_spills_and_branch_isolation() {
    // Fragment shader testing:
    //   1. `s_cselect_b32` with null fallback (`s8` vs `0`) & `s_cmov_b32` with same origin
    //   2. Full 256-bit T# (8 lanes) & 128-bit V# CBV (4 lanes) spilled via `v_writelane_b32`,
    //      original SGPRs clobbered, then reloaded via `v_readlane_b32`
    //   3. Uniform VGPR spill (`v_mov_b32` + `v_readfirstlane_b32`) for a sampler table pointer
    //   4. If/else branch isolation: `then` branch clobbers `s8` before `s_branch MERGE`,
    //      while `else` branch still sees intact `s8` (UserTable 8) and loads T#1!
    //   5. Inline static sampler built via `s_mov_b32` + `s_or_b32` + `s_bitset1_b32`
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0)); // v2 = attr0.x
    words.push(enc_vintrp(0, 3, 0, 1, 0)); // v3 = attr0.y
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0

    // 1. s_cselect_b32 s10, s8, 0 (known table origin + null fallback -> UserTable(8, 0))
    words.push(enc_sopc(0x06, 8, 128 + 0)); // sets scc
    words.push(enc_sop2(0x0A, 10, 8, 128 + 0)); // s_cselect_b32 s10, s8, 0
    words.push(enc_sop1(0x05, 10, 8)); // s_cmov_b32 s10, s8 (both branches UserTable(8, 0))
    words.push(enc_sop1(0x03, 11, 0x80));

    // 2. Load T#0 @ s8+0x20 into s[16:23] and CBV V# @ s8+0x40 into s[12:15], spill all 12 dwords to v40[0..11]
    words.extend_from_slice(&enc_smem(0x03, 16, 5, 0x7D, 0x20, false, false)); // T#0 @ s8+0x20
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 0x7D, 0x40, false, false)); // V# @ s8+0x40
    for lane in 0..8u16 {
        words.extend_from_slice(&enc_vop3(
            0x361,
            40,
            16 + lane,
            128 + lane,
            0,
            false,
            0,
            0,
            0,
        ));
    }
    for lane in 0..4u16 {
        words.extend_from_slice(&enc_vop3(
            0x361,
            40,
            12 + lane,
            128 + 8 + lane,
            0,
            false,
            0,
            0,
            0,
        ));
    }
    // Uniform VGPR spill of table ptr s10 via v_mov_b32 v41, s10 -> v_readfirstlane_b32 s10, v41
    words.push(enc_vop1(0x01, 41, 10)); // v_mov_b32 v41, s10
    // Clobber s10, s12..s23
    words.push(enc_sop1(0x03, 10, 128 + 0));
    for r in 12..=23u8 {
        words.push(enc_sop1(0x03, r, 128 + 0));
    }
    // Reload T#0 into s[24:31] and CBV V# into s[32:35] from v40[0..11]
    for lane in 0..8u16 {
        words.extend_from_slice(&enc_vop3(
            0x360,
            24 + lane as u8,
            256 + 40,
            128 + lane,
            0,
            false,
            0,
            0,
            0,
        ));
    }
    for lane in 0..4u16 {
        words.extend_from_slice(&enc_vop3(
            0x360,
            32 + lane as u8,
            256 + 40,
            128 + 8 + lane,
            0,
            false,
            0,
            0,
            0,
        ));
    }
    // Reload table ptr from v41 via v_readfirstlane_b32 and load S#0 @ s8+0x60 into s[36:39]
    words.push(enc_vop1(0x02, 10, 256 + 41)); // v_readfirstlane_b32 s10, v41
    words.push(enc_sop1(0x03, 11, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 36, 5, 0x7D, 0x60, false, false)); // S#0 @ s8+0x60

    // Consume reloaded CBV V# s[32:35] and T#0 s[24:31] + S#0 s[36:39]
    words.extend_from_slice(&enc_smem(0x0A, 4, 16, 0x7D, 0x0, false, false)); // s_buffer_load_dwordx4 s[4:7], s[32:35], 0
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 4, 6, 9)); // srsrc=6 (s24), ssamp=9 (s36)

    // 5. Inline static sampler built with s_mov_b32 + s_or_b32 + s_bitset1_b32 in s[40:43]
    words.push(enc_sop1(0x03, 40, 128 + 1));
    words.push(enc_sop2(0x10, 40, 40, 128 + 4)); // s_or_b32 s40, s40, 4
    words.push(enc_sop1(0x1D, 40, 128 + 8)); // s_bitset1_b32 s40, 8
    words.push(enc_sop1(0x03, 41, 128 + 0));
    words.push(enc_sop1(0x03, 42, 128 + 0));
    words.push(enc_sop1(0x03, 43, 128 + 0));

    // 4. Branch diamond: `then` clobbers s8 then jumps to MERGE; `else` loads T#1 @ s8+0x80!
    // Compare runtime CBV dword `s4` so both branches stay live after post-ir_opt compaction.
    words.push(enc_sopc(0x06, 4, 128 + 0)); // s_cmp_eq_u32 s4, 0
    let branch_pos = words.len() * 4;
    // Placeholder for s_cbranch_scc0 ELSE (patched below)
    let cbranch_idx = words.len();
    words.push(0);
    // THEN block: clobber s8 -> 0, branch to MERGE
    words.push(enc_sop1(0x03, 8, 128 + 0)); // clobbers s8 on THEN path only!
    let sbranch_idx = words.len();
    words.push(0); // placeholder for s_branch MERGE
    // ELSE block: s8 MUST still be UserTable(8, 0)!
    let else_off = words.len() * 4;
    words.extend_from_slice(&enc_smem(0x03, 48, 4, 0x7D, 0x80, false, false)); // T#1 @ s8+0x80 -> s[48:55]
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 8, 12, 10)); // srsrc=12 (s48), ssamp=10 (s40 static)
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    // MERGE block:
    let merge_off = words.len() * 4;
    words[cbranch_idx] = enc_sopp(0x04, branch_simm(branch_pos, else_off));
    words[sbranch_idx] = enc_sopp(0x02, branch_simm(sbranch_idx * 4, merge_off));

    words.push(enc_vop2(0x03, 4, 4, 4)); // v4 += s4
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );

    let cbvs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "uniform").collect();
    assert_eq!(cbvs.len(), 1, "spilled V# must not create extra CBV: {:?}", out.bindings);
    assert_eq!(
        cbvs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x40,
        })
    );

    let tex_offsets: Vec<u32> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "texture_2d")
        .map(|b| match b.source {
            Some(WgslBindingSource::Table {
                user_sgpr: 8,
                table_byte_offset,
            }) => table_byte_offset,
            other => panic!("unexpected tex source: {other:?}"),
        })
        .collect();
    assert_eq!(tex_offsets, vec![0x20, 0x80]);

    let samps: Vec<_> = out.bindings.iter().filter(|b| b.kind == "sampler").collect();
    assert_eq!(samps.len(), 2, "bindings: {:?}", out.bindings);
    assert!(samps.iter().any(|s| {
        s.source
            == Some(WgslBindingSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x60,
            })
    }));
    assert!(samps.iter().any(|s| {
        s.source
            == Some(WgslBindingSource::InlineSampler {
                sdwords: [0x105, 0, 0, 0],
            })
    }));
    assert_naga_wgsl_valid(&out.wgsl);
}


#[path = "../../tests/fixtures/align_mods_shader.rs"]
mod align_mods_shader;

#[test]
fn align_source_one_modifiers_execute_like_rdna2() {
    use crate::wave_emul::interp::{Memory, Val, run_compute};
    // gfx1036 measurements show ABS clears, then NEG flips, src1 bit 31;
    // the other two sign bits cannot affect these masked funnel shifts.
    let cases = [
        (0x1234_5678, 0x89ab_cdef, 0),
        (0xfedc_ba98, 0x0123_4567, 1),
        (0x8123_4567, 0x8000_0000, 7),
        (0xffff_ffff, 0x7fff_ffff, 31),
    ];
    for mode in ["bit", "byte"] {
        for modifier in ["none", "abs1", "neg1", "absneg1", "absall", "negall", "absnegall"] {
            for dst in [0, 1, 2, 4] {
                let words = align_mods_shader::words(mode, modifier, dst);
                let opts = Rdna2TranslateOptions { stage: Rdna2StageOverride::Compute,
                    workgroup_size: [1, 1, 1], workgroup_id_sgpr_base: Some(8), ..Default::default() };
                let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts).unwrap();
                assert_eq!(out.unsupported_op_count, 0);
                let module = naga::front::wgsl::parse_str(&out.wgsl).unwrap();
                let buffer = module.global_variables.iter().find_map(|(_, global)| {
                    global.binding.as_ref().filter(|b| b.group == 0 && b.binding == 3)
                        .and_then(|_| global.name.as_deref())
                }).expect("storage binding 0:3");
                for (hi, lo, shift) in cases {
                    let mut expected_lo = lo;
                    if modifier.starts_with("abs") { expected_lo &= 0x7fff_ffff; }
                    if modifier.contains("neg") { expected_lo ^= 0x8000_0000; }
                    let amount = if mode == "bit" { shift & 31 } else { (shift & 3) * 8 };
                    let expected = (((u64::from(hi) << 32) | u64::from(expected_lo)) >> amount) as u32;
                    let memory = Memory::new(&module);
                    let mut data = vec![Val::U(0); 64];
                    data[0] = Val::U(hi); data[1] = Val::U(lo); data[2] = Val::U(shift);
                    data[3] = Val::U(0xdead_beef);
                    memory.set(&module, buffer, Val::C(data));
                    run_compute(&module, &memory, "cs_main", [1, 1, 1]);
                    assert_eq!(memory.get(&module, buffer).comps()[3].u(), expected,
                        "mode={mode} modifier={modifier} dst={dst} input=({hi:#x},{lo:#x},{shift:#x})");
                }
            }
        }
    }
}

#[test]
fn nested_structured_loops_share_single_per_invocation_iteration_budget() {
    use crate::wave_emul::interp::{Memory, Val, run_compute};

    // Synthetic compute shader with a depth-2 nested `!=` loop whose bounds come from
    // UAV storage buffer dwords 0 (outer) and 1 (inner), writing total inner-body count
    // to dword 2:
    //   s[10:11] = Table(s4, 0) -> V# in s[16:19]
    //   buffer_load_dword v2 (outer), v3 (inner) -> s20, s21 via v_readfirstlane_b32
    //   s22 = 0 (outer idx), s24 = 0 (total inner count)
    //   OUTER:
    //     s23 = 0 (inner idx)
    //     INNER:
    //       s24 += 1; s23 += 1; s_cmp_eq_i32 s23, s21; s_cbranch_scc0 INNER
    //     s22 += 1; s_cmp_eq_i32 s22, s20; s_cbranch_scc0 OUTER
    //   buffer_store_dword dword[2] = s24
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0, false, false)); // V# s[16:19] @ s4+0
    words.push(enc_vop1(0x01, 1, 128)); // v1 = 0
    words.extend_from_slice(&enc_mubuf(0x0C, 0, 2, 1, 4, false)); // v2 = buf[0]
    words.extend_from_slice(&enc_mubuf(0x0C, 4, 3, 1, 4, false)); // v3 = buf[1]
    words.push(enc_vop1(0x02, 20, 256 + 2)); // v_readfirstlane_b32 s20, v2 (outer)
    words.push(enc_vop1(0x02, 21, 256 + 3)); // v_readfirstlane_b32 s21, v3 (inner)
    words.push(enc_sop1(0x03, 24, 128)); // s24 = 0 (acc)
    words.push(enc_sop1(0x03, 22, 128)); // s22 = 0 (outer i)
    // Guard outer > 0 && inner > 0
    words.push(enc_sopc(0x06, 20, 128)); // s_cmp_eq_u32 s20, 0
    let skip_outer_br = words.len();
    words.push(0); // s_cbranch_scc1 EXIT
    words.push(enc_sopc(0x06, 21, 128)); // s_cmp_eq_u32 s21, 0
    let skip_inner_br = words.len();
    words.push(0); // s_cbranch_scc1 EXIT

    let outer_pc = words.len() * 4;
    words.push(enc_sop1(0x03, 23, 128)); // s23 = 0 (inner j)
    let inner_pc = words.len() * 4;
    words.push(enc_sop2(0x00, 24, 24, 129)); // s24 += 1
    words.push(enc_sop2(0x00, 23, 23, 129)); // s23 += 1
    words.push(enc_sopc(0x00, 23, 21)); // s_cmp_eq_i32 s23, s21
    let inner_latch_pc = words.len() * 4;
    words.push(enc_sopp(0x04, branch_simm(inner_latch_pc, inner_pc))); // s_cbranch_scc0 INNER
    words.push(enc_sop2(0x00, 22, 22, 129)); // s22 += 1
    words.push(enc_sopc(0x00, 22, 20)); // s_cmp_eq_i32 s22, s20
    let outer_latch_pc = words.len() * 4;
    words.push(enc_sopp(0x04, branch_simm(outer_latch_pc, outer_pc))); // s_cbranch_scc0 OUTER

    let exit_pc = words.len() * 4;
    words[skip_outer_br] = enc_sopp(0x05, branch_simm(skip_outer_br * 4, exit_pc));
    words[skip_inner_br] = enc_sopp(0x05, branch_simm(skip_inner_br * 4, exit_pc));
    words.push(enc_vop1(0x01, 4, 24)); // v4 = s24
    words.extend_from_slice(&enc_mubuf(0x1C, 8, 4, 1, 4, false)); // buf[2] = v4
    words.push(enc_sopp(0x01, 0));

    let tree = structured_tree(&words);
    assert!(tree.is_fully_structured(), "{tree:?}");
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.wgsl.matches("loop {").count(), 2, "WGSL:\n{}", out.wgsl);
    // Both loops must share a single per-invocation `_pg6_loop` budget counter initialized
    // once to 0u before the outer loop (never reset inside the outer loop).
    assert!(out.wgsl.contains("_pg6_loop0"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("_pg6_loop1"), "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.wgsl.matches("_pg6_loop0_ = 0u;").count()
            + out.wgsl.matches("_pg6_loop0 = 0u;").count(),
        1,
        "shared loop budget must be initialized exactly once:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Execute via Naga interpreter to confirm exact nested count on normal inputs.
    let module = naga::front::wgsl::parse_str(&out.wgsl).unwrap();
    let buf_name = module
        .global_variables
        .iter()
        .find_map(|(_, g)| g.binding.as_ref().and_then(|_| g.name.as_deref()))
        .expect("storage binding");
    let mem = Memory::new(&module);
    let mut init = vec![Val::U(0); 8];
    init[0] = Val::U(5); // outer = 5
    init[1] = Val::U(7); // inner = 7
    mem.set(&module, buf_name, Val::C(init));
    run_compute(&module, &mem, "cs_main", [1, 1, 1]);
    assert_eq!(mem.get(&module, buf_name).comps()[2].u(), 35);
}

#[test]
fn single_lane_exec_and_vcc_64bit_bitwise_ops_clear_scc_without_upper_bit_pollution() {
    use crate::wave_emul::interp::{Memory, Val, run_compute};

    // Exercises single-lane wave-mask 64-bit scalar ops that previously left upper bits [63:1]
    // set (`0xFFFF_FFFE` / `0xFFFF_FFFF`), pinning `scc = true` and causing `s_cbranch_scc0`
    // loop exits to spin to the 65,536-step cap:
    //   1. `s_cselect_b64 s[14:15], -1, 0` (all-1s mask) + `s_andn2_b64 s[14:15], s[14:15], exec`
    //      inside a `s_cbranch_scc1` loop -> must clear lane 0 and exit after 1 iteration!
    //   2. `s_orn2_b64 s[16:17], s[16:17], exec` + `s_andn2_b64 exec, s[16:17], exec` -> must
    //      set `exec = 0u` AND `scc = false`!
    //   3. `s_not_b64 vcc, vcc` when `vcc == true` -> must set `vcc = false` AND `scc = false`!
    //   4. `s_cmp_eq_u64 s[18:19], exec` where `s[18:19] == (-1, -1)` and `exec == 1u` -> `scc = true`!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 0, false, false)); // UAV V# s[20:23] @ s4+0

    // Enable `exec_local` via a harmless `s_and_saveexec_b64 s[24:25], -1` (lane 0 stays 1u).
    words.push(enc_sop1(0x25, 24, 193)); // s_and_saveexec_b64 s[24:25], -1

    // Part 1: Loop using `s_andn2_b64 s[14:15], s[14:15], exec` with initial (-1, -1) mask.
    words.push(enc_sopc(0x06, 128, 128)); // scc = true
    words.push(enc_sop2(0x0B, 14, 193, 128)); // s_cselect_b64 s[14:15], -1, 0
    words.push(enc_sop1(0x03, 26, 128)); // s26 = 0 (iteration counter)
    let loop_pc = words.len() * 4;
    words.push(enc_sop2(0x00, 26, 26, 129)); // s26 += 1
    words.push(enc_sop2(0x15, 14, 14, 126)); // s_andn2_b64 s[14:15], s[14:15], exec
    let latch_pc = words.len() * 4;
    words.push(enc_sopp(0x05, branch_simm(latch_pc, loop_pc))); // s_cbranch_scc1 LOOP

    // Part 2: `s_orn2_b64` + `s_andn2_b64 exec, ..., exec` must set scc = false when exec -> 0.
    words.push(enc_sop1(0x04, 16, 128)); // s[16:17] = 0
    words.push(enc_sop2(0x17, 16, 16, 126)); // s_orn2_b64 s[16:17], s[16:17], exec (bit0 = 0, hi = 0)
    words.push(enc_sop2(0x0B, 18, 193, 128)); // s[18:19] = (-1, -1) if scc else (0, 0)
    // Now set s[16:17] = (-1, -1) via s_cmp_eq 0,0 + s_cselect_b64, then `s_andn2_b64 exec, s[16:17], exec`
    words.push(enc_sopc(0x06, 128, 128)); // scc = true
    words.push(enc_sop2(0x0B, 16, 193, 128)); // s[16:17] = (-1, -1)
    words.push(enc_sop2(0x15, 126, 16, 126)); // s_andn2_b64 exec, s[16:17], exec -> exec=0, scc=false
    words.push(enc_sop2(0x0A, 27, 129, 128)); // s27 = scc ? 1 : 0 (must be 0!)
    // Restore exec = 1u from s[24:25]
    words.push(enc_sop1(0x04, 126, 24)); // s_mov_b64 exec, s[24:25]

    // Part 3: `s_not_b64 vcc, vcc` when vcc == true must clear scc to false.
    words.push(enc_sop1(0x04, 106, 129)); // s_mov_b64 vcc, 1 (vcc = true)
    words.push(enc_sop1(0x08, 106, 106)); // s_not_b64 vcc, vcc -> vcc=false, scc=false
    words.push(enc_sop2(0x0A, 28, 129, 128)); // s28 = scc ? 1 : 0 (must be 0!)

    // Part 4: `s_cmp_eq_u64 s[16:17], exec` with s[16:17] = (-1,-1) and exec = 1u -> scc = true.
    words.push(enc_sopc(0x12, 16, 126)); // s_cmp_eq_u64 s[16:17], exec -> scc = true
    words.push(enc_sop2(0x0A, 29, 129, 128)); // s29 = scc ? 1 : 0 (must be 1!)

    // Store [s26, s27, s28, s29] into UAV buffer dwords 0..3.
    words.push(enc_vop1(0x01, 1, 128)); // v1 = 0
    words.push(enc_vop1(0x01, 4, 26));
    words.push(enc_vop1(0x01, 5, 27));
    words.push(enc_vop1(0x01, 6, 28));
    words.push(enc_vop1(0x01, 7, 29));
    words.extend_from_slice(&enc_mubuf(0x1E, 0, 4, 1, 5, false)); // buffer_store_dwordx4
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    let module = naga::front::wgsl::parse_str(&out.wgsl).unwrap();
    let buf_name = module
        .global_variables
        .iter()
        .find_map(|(_, g)| g.binding.as_ref().and_then(|_| g.name.as_deref()))
        .expect("storage binding");
    let mem = Memory::new(&module);
    mem.set(&module, buf_name, Val::C(vec![Val::U(0xDEAD); 8]));
    run_compute(&module, &mem, "cs_main", [1, 1, 1]);
    let got = mem.get(&module, buf_name);
    let comps = got.comps();
    assert_eq!(comps[0].u(), 1, "s_andn2_b64 loop must exit after 1 iter");
    assert_eq!(comps[1].u(), 0, "s_andn2_b64 exec must clear scc to false");
    assert_eq!(comps[2].u(), 0, "s_not_b64 vcc must clear scc to false");
    assert_eq!(comps[3].u(), 1, "s_cmp_eq_u64 -1, exec must see lane 0 match");
}

#[allow(clippy::too_many_arguments)]
fn enc_vop3_full(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    op_sel: u8,
    clamp: bool,
    omod: u8,
    abs: u8,
    neg: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(op_sel & 0xF) << 11)
        | (u32::from(abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

#[test]
fn vop3_0x36f_lshl_or_and_0x371_and_or_decode_and_execute_bit_exactly() {
    use crate::wave_emul::interp::{Memory, Val, run_compute};

    // Verify disassembly & arity first: 0x36F must decode as v_lshl_or_b32 (NOT v_and_or_b32).
    let mut disasm_words = Vec::new();
    disasm_words.extend_from_slice(&enc_vop3(0x36F, 4, 256 + 1, 128 + 16, 256 + 2, false, 0, 0, 0));
    disasm_words.extend_from_slice(&enc_vop3(0x371, 5, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    disasm_words.push(enc_sopp(0x01, 0));
    let insts = decode_program(&words_to_bytes(&disasm_words));
    assert_eq!(insts[0].mnemonic, "v_lshl_or_b32");
    assert_eq!(insts[0].format_text(), "v_lshl_or_b32 v4, v1, 16, v2");
    assert_eq!(insts[1].mnemonic, "v_and_or_b32");
    assert_eq!(insts[1].format_text(), "v_and_or_b32 v5, v1, v2, v3");

    // Compute shader: read inputs from UAV buffer dwords 0..3, run 0x36F and 0x371, write dwords 4..7.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 0, false, false)); // UAV V# s[20:23] @ s4+0
    words.push(enc_vop1(0x01, 1, 128)); // v1 = 0 (index)
    words.extend_from_slice(&enc_mubuf(0x0E, 0, 4, 1, 5, false)); // load v[4:7] = buf[0..4]

    // v8 = v_lshl_or_b32(v4, 16, v5) -> (0x0013 << 16) | 0x0042 = 0x0013_0042
    // (Under the old P0 miscompile as v_and_or_b32, this silently produced (0x13 & 16) | 0x42 = 0x52!)
    words.extend_from_slice(&enc_vop3(0x36F, 8, 256 + 4, 128 + 16, 256 + 5, false, 0, 0, 0));
    // v9 = v_lshl_or_b32(v4, v6, v5) with runtime shift v6 = 36 -> (v6 & 31) = 4: (0x13 << 4) | 0x42 = 0x172
    words.extend_from_slice(&enc_vop3(0x36F, 9, 256 + 4, 256 + 6, 256 + 5, false, 0, 0, 0));
    // v10 = v_lshl_or_b32(v4, 32, v5) -> shift-by-32 masks to 0: (0x13 << 0) | 0x42 = 0x53 (no WGSL shift UB!)
    words.extend_from_slice(&enc_vop3(0x36F, 10, 256 + 4, 128 + 32, 256 + 5, false, 0, 0, 0));
    // v11 = v_and_or_b32(v7, 0x00FF_00FF, 0x1000_0000) via 0x371:
    words.push(enc_vop1(0x01, 12, 255));
    words.push(0x00FF_00FF);
    words.push(enc_vop1(0x01, 13, 255));
    words.push(0x1000_0000);
    words.extend_from_slice(&enc_vop3(0x371, 11, 256 + 7, 256 + 12, 256 + 13, false, 0, 0, 0));

    words.extend_from_slice(&enc_mubuf(0x1E, 16, 8, 1, 5, false)); // store v[8:11] -> buf[4..8]
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    let module = naga::front::wgsl::parse_str(&out.wgsl).unwrap();
    let buf_name = module
        .global_variables
        .iter()
        .find_map(|(_, g)| g.binding.as_ref().and_then(|_| g.name.as_deref()))
        .expect("storage binding");
    let mem = Memory::new(&module);
    let mut init = vec![Val::U(0); 8];
    init[0] = Val::U(0x0000_0013); // v4
    init[1] = Val::U(0x0000_0042); // v5
    init[2] = Val::U(36); // v6 (36 & 31 = 4)
    init[3] = Val::U(0xFF00_1234); // v7
    mem.set(&module, buf_name, Val::C(init));
    run_compute(&module, &mem, "cs_main", [1, 1, 1]);
    let got = mem.get(&module, buf_name);
    let comps = got.comps();
    assert_eq!(comps[4].u(), 0x0013_0042, "0x36F v_lshl_or_b32 <<16");
    assert_eq!(comps[5].u(), 0x0000_0172, "0x36F v_lshl_or_b32 runtime shift 36&31=4");
    assert_eq!(comps[6].u(), 0x0000_0053, "0x36F v_lshl_or_b32 shift 32&31=0");
    assert_eq!(comps[7].u(), 0x1000_0034, "0x371 v_and_or_b32");
}

#[test]
fn vop3_0x373_mad_u32_u16_0x363_bfm_0x311_pack_f16_0x36a_cvt_pk_u16_execute_bit_exactly() {
    use crate::wave_emul::interp::{Memory, Val, run_compute};

    // 1. Verify exact decoding & 2-src vs 3-src arity (no stray 3rd operand on 2-src ops).
    let mut disasm_words = Vec::new();
    disasm_words.extend_from_slice(&enc_vop3_full(0x373, 4, 256 + 1, 256 + 2, 256 + 3, 0b0011, true, 0, 0, 0));
    disasm_words.extend_from_slice(&enc_vop3(0x363, 5, 256 + 1, 256 + 2, 0xFF, false, 0, 0, 0)); // unused src2=0xFF must NOT read literal
    disasm_words.extend_from_slice(&enc_vop3_full(0x311, 6, 256 + 1, 256 + 2, 0, 0b0010, false, 0, 0b01, 0b10));
    disasm_words.extend_from_slice(&enc_vop3(0x36A, 7, 256 + 1, 256 + 2, 0, false, 0, 0, 0));
    disasm_words.push(enc_sopp(0x01, 0));
    let insts = decode_program(&words_to_bytes(&disasm_words));
    assert_eq!(insts[0].mnemonic, "v_mad_u32_u16");
    assert_eq!(insts[0].format_text(), "v_mad_u32_u16 v4, v1, v2, v3 clamp");
    assert_eq!(insts[1].mnemonic, "v_bfm_b32");
    assert_eq!(insts[1].size, 8, "2-src v_bfm_b32 must not consume literal from unused src2");
    assert_eq!(insts[1].format_text(), "v_bfm_b32 v5, v1, v2");
    assert_eq!(insts[2].mnemonic, "v_pack_b32_f16");
    assert_eq!(insts[2].format_text(), "v_pack_b32_f16 v6, |v1|, -v2");
    assert_eq!(insts[3].mnemonic, "v_cvt_pk_u16_u32");
    assert_eq!(insts[3].format_text(), "v_cvt_pk_u16_u32 v7, v1, v2");

    // 2. Execute all 4 integer/bit-packing opcodes in Naga interpreter across edge cases.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 0, false, false)); // UAV V# s[20:23] @ s4+0
    words.push(enc_vop1(0x01, 1, 128)); // v1 = 0
    words.extend_from_slice(&enc_mubuf(0x0E, 0, 4, 1, 5, false)); // v[4:7] = buf[0..4]
    words.extend_from_slice(&enc_mubuf(0x0E, 16, 8, 1, 5, false)); // v[8:11] = buf[4..8]

    // --- 0x373 v_mad_u32_u16 ---
    // v12: op_sel=0 (lo*lo + u32): 0x0003 * 0x0007 + 0x0001_0000 = 0x0001_0015
    words.extend_from_slice(&enc_vop3_full(0x373, 12, 256 + 4, 256 + 5, 256 + 6, 0b0000, false, 0, 0, 0));
    // v13: op_sel=3 (hi*hi + u32): 0x0004 * 0x0005 + 0x0001_0000 = 0x0001_0014
    words.extend_from_slice(&enc_vop3_full(0x373, 13, 256 + 4, 256 + 5, 256 + 6, 0b0011, false, 0, 0, 0));
    // v14: clamp=true saturation: 0xFFFF * 0xFFFF + 0x0003_0000 = 0xFFFE_0001 + 0x0003_0000 -> 0xFFFF_FFFF
    words.extend_from_slice(&enc_vop3_full(0x373, 14, 256 + 7, 256 + 7, 256 + 8, 0b0000, true, 0, 0, 0));
    // v15: clamp=false wraparound: 0xFFFF * 0xFFFF + 0x0003_0000 -> 0x0001_0001
    words.extend_from_slice(&enc_vop3_full(0x373, 15, 256 + 7, 256 + 7, 256 + 8, 0b0000, false, 0, 0, 0));

    // --- 0x363 v_bfm_b32 ---
    // v16: runtime (w=5, o=3) -> ((1<<5)-1)<<3 = 0xF8
    words.extend_from_slice(&enc_vop3(0x363, 16, 256 + 9, 256 + 10, 0, false, 0, 0, 0));
    // v17: runtime (w=32, o=3) -> (32 & 31) = 0 -> 0
    words.extend_from_slice(&enc_vop3(0x363, 17, 256 + 11, 256 + 10, 0, false, 0, 0, 0));
    // v18: const-folded (w=31, o=1) -> 0xFFFF_FFFE
    words.extend_from_slice(&enc_vop3(0x363, 18, 128 + 31, 128 + 1, 0, false, 0, 0, 0));
    // v19: const-folded (w=32, o=0) -> 0 (and verify w=16, o=24 below)
    words.extend_from_slice(&enc_vop3(0x363, 19, 128 + 32, 128 + 0, 0, false, 0, 0, 0));

    // --- 0x311 v_pack_b32_f16 ---
    // Load buf[8..12] into v[20:23] for f16/u32 packing inputs.
    words.extend_from_slice(&enc_mubuf(0x0E, 32, 20, 1, 5, false));
    // v24: op_sel=0b10 (src0.lo, src1.hi), abs0=true (clears bit15 of 0xC000 -> 0x4000),
    //      neg1=true (flips bit15 of 0x0000 -> 0x8000 = -0.0) => 0x8000_4000
    words.extend_from_slice(&enc_vop3_full(0x311, 24, 256 + 20, 256 + 21, 0, 0b0010, false, 0, 0b01, 0b10));
    // v25: inline float constants src0=1.0 (242 -> 0x3C00), src1=-2.0 (245 -> 0xC000),
    //      abs0=1, neg0=1 (-|1.0| = 0xBC00), abs1=1 (|-2.0| = 0x4000) => 0x4000_BC00
    words.extend_from_slice(&enc_vop3_full(0x311, 25, 242, 245, 0, 0, false, 0, 0b11, 0b01));
    // v26: raw bit-exact NaN/integer payload preserved when abs=0, neg=0: (0x7E01, 0xDEAD) => 0xDEAD_7E01
    words.extend_from_slice(&enc_vop3_full(0x311, 26, 256 + 22, 256 + 22, 0, 0b0010, false, 0, 0, 0));

    // --- 0x36A v_cvt_pk_u16_u32 ---
    // v27: (v23 = 0x0002_0001 -> saturates to 0xFFFF, v4.raw -> 0x0004_0003 -> 0xFFFF) => test mixed too:
    // Use v9=5 (fits in u16) and v23=0x0002_0001 (saturates to 0xFFFF) => 0x0005_FFFF
    words.extend_from_slice(&enc_vop3(0x36A, 27, 256 + 23, 256 + 9, 0, false, 0, 0, 0));

    // Store outputs: v[12:15] -> buf[12..16], v[16:19] -> buf[16..20], v[24:27] -> buf[20..24]
    words.extend_from_slice(&enc_mubuf(0x1E, 48, 12, 1, 5, false));
    words.extend_from_slice(&enc_mubuf(0x1E, 64, 16, 1, 5, false));
    words.extend_from_slice(&enc_mubuf(0x1E, 80, 24, 1, 5, false));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    let module = naga::front::wgsl::parse_str(&out.wgsl).unwrap();
    let buf_name = module
        .global_variables
        .iter()
        .find_map(|(_, g)| g.binding.as_ref().and_then(|_| g.name.as_deref()))
        .expect("storage binding");
    let mem = Memory::new(&module);
    let mut init = vec![Val::U(0); 24];
    init[0] = Val::U(0x0004_0003); // v4: lo=3, hi=4
    init[1] = Val::U(0x0005_0007); // v5: lo=7, hi=5
    init[2] = Val::U(0x0001_0000); // v6: addend
    init[3] = Val::U(0x0000_FFFF); // v7: 0xFFFF
    init[4] = Val::U(0x0003_0000); // v8: overflow addend
    init[5] = Val::U(5); // v9: bfm width=5 / u16-safe value
    init[6] = Val::U(3); // v10: bfm offset=3
    init[7] = Val::U(32); // v11: bfm width=32 -> 0
    init[8] = Val::U(0x1234_C000); // v20: lo=-2.0f16 (0xC000)
    init[9] = Val::U(0x0000_3C00); // v21: hi=+0.0f16 (0x0000)
    init[10] = Val::U(0xDEAD_7E01); // v22: lo=NaN(0x7E01), hi=0xDEAD
    init[11] = Val::U(0x0002_0001); // v23: >0xFFFF for saturation test
    mem.set(&module, buf_name, Val::C(init));
    run_compute(&module, &mem, "cs_main", [1, 1, 1]);
    let got = mem.get(&module, buf_name);
    let c = got.comps();
    assert_eq!(c[12].u(), 0x0001_0015, "v_mad_u32_u16 lo*lo+c");
    assert_eq!(c[13].u(), 0x0001_0014, "v_mad_u32_u16 hi*hi+c (op_sel=3)");
    assert_eq!(c[14].u(), 0xFFFF_FFFF, "v_mad_u32_u16 clamp saturation");
    assert_eq!(c[15].u(), 0x0001_0001, "v_mad_u32_u16 unwrapped overflow");
    assert_eq!(c[16].u(), 0x0000_00F8, "v_bfm_b32 runtime (5, 3)");
    assert_eq!(c[17].u(), 0x0000_0000, "v_bfm_b32 runtime (32, 3) -> 0");
    assert_eq!(c[18].u(), 0xFFFF_FFFE, "v_bfm_b32 const (31, 1)");
    assert_eq!(c[19].u(), 0x0000_0000, "v_bfm_b32 const (32, 0) -> 0");
    assert_eq!(c[20].u(), 0x8000_4000, "v_pack_b32_f16 op_sel+abs+neg (-0.0 hi)");
    assert_eq!(c[21].u(), 0x4000_BC00, "v_pack_b32_f16 inline f16 consts + abs/neg");
    assert_eq!(c[22].u(), 0xDEAD_7E01, "v_pack_b32_f16 bit-exact NaN/raw payload");
    assert_eq!(c[23].u(), 0x0005_FFFF, "v_cvt_pk_u16_u32 saturate lo & preserve hi");
}

#[test]
fn vop3_0x362_ldexp_f32_0x357_med3_f16_0x369_cvt_pknorm_u16_f32_lower_and_validate() {
    // Verify decoding & arity first.
    let mut disasm_words = Vec::new();
    disasm_words.extend_from_slice(&enc_vop3(0x362, 4, 256 + 1, 256 + 2, 0, true, 1, 0b01, 0b01));
    disasm_words.extend_from_slice(&enc_vop3_full(0x357, 5, 256 + 1, 256 + 2, 256 + 3, 0b1101, true, 0, 0b001, 0b010));
    disasm_words.extend_from_slice(&enc_vop3(0x369, 6, 256 + 1, 256 + 2, 0, false, 0, 0b01, 0b10));
    disasm_words.push(enc_sopp(0x01, 0));
    let insts = decode_program(&words_to_bytes(&disasm_words));
    assert_eq!(insts[0].mnemonic, "v_ldexp_f32");
    assert_eq!(insts[0].format_text(), "v_ldexp_f32 v4, -|v1|, v2 clamp mul:2");
    assert_eq!(insts[1].mnemonic, "v_med3_f16");
    assert_eq!(insts[1].format_text(), "v_med3_f16 v5, |v1|, -v2, v3 clamp");
    assert_eq!(insts[2].mnemonic, "v_cvt_pknorm_u16_f32");
    assert_eq!(insts[2].format_text(), "v_cvt_pknorm_u16_f32 v6, |v1|, -v2");

    // Fragment shader exercising all 3 float ops across edge cases:
    //   - v_ldexp_f32: constant exponent in [-126,126], const float overflow guard (1e38 * 2^10),
    //     runtime exponent (INT_MIN / INT_MAX / subnormal safe 3-step clamp), abs/neg/omod/clamp, -0.0 & NaN.
    //   - v_med3_f16: op_sel lo/hi on all 3 srcs + dst lo & dst hi, abs/neg/omod/clamp, NaN-safe min/max.
    //   - v_cvt_pknorm_u16_f32: runtime & constant f32 inputs, abs/neg, -0.0, NaN, out-of-range [-1.0, 2.0].
    let mut words = Vec::new();
    // Seed v0, v1, v2 from v_interp so inputs are runtime values, plus special literals in v3..v5.
    words.push(enc_vintrp(0, 0, 0, 0, 0)); // v0 = interp attr0.x
    words.push(enc_vintrp(2, 0, 0, 0, 0));
    words.push(enc_vintrp(0, 1, 0, 1, 0)); // v1 = interp attr0.y
    words.push(enc_vintrp(2, 1, 0, 1, 0));
    words.push(enc_vintrp(0, 2, 0, 2, 0)); // v2 = interp attr0.z
    words.push(enc_vintrp(2, 2, 0, 2, 0));
    words.push(enc_vop1(0x01, 3, 255));
    words.push(0x8000_0000); // v3 = -0.0f32
    words.push(enc_vop1(0x01, 4, 255));
    words.push(0x7FC0_0000); // v4 = qNaN
    words.push(enc_vop1(0x01, 5, 255));
    words.push(0x8000_0000); // v5 = INT_MIN as i32

    // 0x362 v_ldexp_f32:
    // 1) constant exponent = 2 with runtime float + abs/neg/clamp
    words.extend_from_slice(&enc_vop3(0x362, 6, 256 + 0, 128 + 2, 0, true, 0, 0b01, 0b01));
    // 2) const float (1e38) + const exp (10) -> MUST NOT trigger WGSL/Tint const-eval overflow!
    words.extend_from_slice(&enc_vop3(0x362, 7, 255, 128 + 10, 0, false, 0, 0, 0));
    words.push(1.0e38f32.to_bits());
    // 3) runtime exponent (v5 = INT_MIN) + -0.0 (v3) and NaN (v4) + omod=mul:2
    words.extend_from_slice(&enc_vop3(0x362, 8, 256 + 3, 256 + 5, 0, false, 1, 0, 0));
    words.extend_from_slice(&enc_vop3(0x362, 9, 256 + 4, 256 + 1, 0, false, 0, 0, 0));
    // 4) constant exponent outside [-126, 126] (lit = 200) -> 3-step clamp
    words.extend_from_slice(&enc_vop3(0x362, 10, 256 + 0, 255, 0, false, 0, 0, 0));
    words.push(200u32);

    // 0x357 v_med3_f16:
    // 1) dst lo (op_sel=0b0110: src0.lo, src1.hi, src2.hi -> dst.lo), abs0=1, neg1=1, clamp=true
    words.extend_from_slice(&enc_vop3_full(0x357, 11, 256 + 0, 256 + 1, 256 + 2, 0b0110, true, 0, 0b001, 0b010));
    // 2) dst hi (op_sel=0b1001: src0.hi, src1.lo, src2.lo -> dst.hi), omod=div:2
    words.extend_from_slice(&enc_vop3_full(0x357, 11, 256 + 0, 256 + 1, 256 + 2, 0b1001, false, 3, 0, 0));

    // 0x369 v_cvt_pknorm_u16_f32:
    // 1) runtime inputs with abs0/neg1
    words.extend_from_slice(&enc_vop3(0x369, 12, 256 + 0, 256 + 1, 0, false, 0, 0b01, 0b10));
    // 2) edge cases: -0.0 and NaN
    words.extend_from_slice(&enc_vop3(0x369, 13, 256 + 3, 256 + 4, 0, false, 0, 0, 0));
    // 3) inline constants (-0.5, 2.0) -> clamped to [0, 1]
    words.extend_from_slice(&enc_vop3(0x369, 14, 241, 244, 0, false, 0, 0, 0));

    // Combine outputs so DCE keeps every op alive, then export MRT0.
    words.push(enc_vop2(0x03, 6, 256 + 6, 7)); // v6 += v7
    words.push(enc_vop2(0x03, 6, 256 + 6, 8)); // v6 += v8
    words.push(enc_vop2(0x03, 6, 256 + 6, 9)); // v6 += v9
    words.push(enc_vop2(0x03, 6, 256 + 6, 10)); // v6 += v10
    words.push(enc_vop2(0x1C, 12, 256 + 12, 13)); // v12 |= v13
    words.push(enc_vop2(0x1C, 12, 256 + 12, 14)); // v12 |= v14
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 11, 12, 0]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("ldexp("), "expected ldexp() in WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("pg6_runtime_float("),
        "const ldexp overflow must use pg6_runtime_float:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("unpack2x16float("), "v_med3_f16 must unpack f16:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pack2x16float("), "v_med3_f16 must pack f16:\n{}", out.wgsl);
    assert!(out.wgsl.contains("round("), "v_cvt_pknorm_u16_f32 must emit round():\n{}", out.wgsl);
    assert!(out.wgsl.contains("65535"), "v_cvt_pknorm_u16_f32 must scale by 65535.0:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("enable f16"), "must stay core WGSL without enable f16:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}
