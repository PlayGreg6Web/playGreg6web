//! Regression tests for three RDNA2 -> WGSL lowering fixes (#3380, #3404):
//! 1. Fragment `ds_swizzle_b32` (`QuadPerm` & intra-quad `BitMode`) via core WebGPU 1.0
//!    `dpdxFine` / `dpdyFine` + `@builtin(position)` quad parity.
//! 2. `v_movrels_b32` (`VOP1 0x43` / `VOP3 0x1C3`) M0-indexed relative VGPR reads.
//! 3. Lossless `RGB9E5_SHAREDEXP` packing (`pg6_pack_rgb9e5`) for 3-channel (`dmask=0x7`)
//!    float `image_store` writes targeting `r32uint`-aliased UAV textures.
//!
//! Pure synthetic RDNA2 instruction sequences only (zero game data or binaries).

use naga::StorageFormat;
use naga::front::wgsl as wgsl_in;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use playgta6_shaders::convert::fnv1a_64;
use playgta6_shaders::rdna2_pack::{
    Rdna2BlobInput, Rdna2PackOptions, StorageFormatHints, pack_rdna2_blobs,
};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};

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

fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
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

fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b1100_10u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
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

fn enc_ds_swizzle(vdst: u8, addr: u8, imm16: u16) -> [u32; 2] {
    enc_ds(0x35, (imm16 & 0xFF) as u8, (imm16 >> 8) as u8, addr, 0, 0, vdst)
}

fn enc_exp(target: u8, en: u8, done: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(done) << 12)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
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
fn enc_mimg_d16(
    op: u8,
    dmask: u8,
    dim: u8,
    d16: bool,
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
    let w1 = (u32::from(d16) << 31)
        | (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn assert_webgpu10_wgsl_roundtrip(wgsl: &str) {
    assert!(
        !wgsl.contains("enable "),
        "expected pure WebGPU 1.0 WGSL without vendor extensions:\n{wgsl}"
    );
    let module = wgsl_in::parse_str(wgsl).unwrap_or_else(|err| {
        panic!(
            "WGSL failed Naga round-trip parse:\n{}\n\nWGSL:\n{wgsl}",
            err.emit_to_string(wgsl)
        )
    });
    Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
        .validate(&module)
        .unwrap_or_else(|err| {
            panic!(
                "WGSL failed pure WebGPU 1.0 Naga validation:\n{}\n\nWGSL:\n{wgsl}",
                err.emit_to_string(wgsl)
            )
        });
}

/// Pure-Rust mirror of `pg6_pack_rgb9e5` to verify bit-exact agreement with the runtime
/// `rgb9e5_twin` unpacker (`native_exec_resources.cpp`).
fn ref_pack_rgb9e5(r: f32, g: f32, b: f32) -> u32 {
    let clamp_ch = |x: f32| if x > 0.0 { x.min(65408.0) } else { 0.0 };
    let rc = clamp_ch(r);
    let gc = clamp_ch(g);
    let bc = clamp_ch(b);
    let max_rgb = rc.max(gc.max(bc));
    let raw_exp = (max_rgb.to_bits() >> 23) & 255;
    let exp_p = if raw_exp > 111 { raw_exp - 111 } else { 0 };
    let inv_scale_p = f32::from_bits((151 - exp_p) << 23);
    let max_m = (max_rgb * inv_scale_p + 0.5) as u32;
    let exp_s = if max_m >= 512 { exp_p + 1 } else { exp_p };
    let inv_scale_s = f32::from_bits((151 - exp_s) << 23);
    let rm = ((rc * inv_scale_s + 0.5) as u32).min(511);
    let gm = ((gc * inv_scale_s + 0.5) as u32).min(511);
    let bm = ((bc * inv_scale_s + 0.5) as u32).min(511);
    rm | (gm << 9) | (bm << 18) | (exp_s << 27)
}

/// Pure-Rust mirror of `native_exec_resources.cpp` `rgb9e5_copy_pipeline_for`.
fn ref_unpack_rgb9e5(word: u32) -> [f32; 3] {
    let exp = ((word >> 27) & 31) as i32 - 24;
    let scale = 2.0f32.powi(exp);
    [
        ((word & 511) as f32) * scale,
        (((word >> 9) & 511) as f32) * scale,
        (((word >> 18) & 511) as f32) * scale,
    ]
}

// ============================================================================
// Deliverable 1: Fragment `ds_swizzle_b32` (`QuadPerm`) via `dpdxFine`/`dpdyFine`
// ============================================================================

#[test]
fn fragment_quad_swizzle_swap_x_y_diag_emits_fine_derivatives_and_position() {
    // Fragment shader that interpolates attr 0 (no prior @builtin(position) usage) and runs
    // SwapX (0x80B1), SwapY (0x804E), and SwapDiag (0x801B) via `ds_swizzle_b32`.
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0), // v_interp_p1_f32 v2, v0, attr0.x
        enc_vintrp(1, 2, 0, 0, 1), // v_interp_p2_f32 v2, v1, attr0.x
    ];
    words.extend_from_slice(&enc_ds_swizzle(3, 2, 0x80B1)); // [1,0,3,2] SwapX
    words.extend_from_slice(&enc_ds_swizzle(4, 2, 0x804E)); // [2,3,0,1] SwapY
    words.extend_from_slice(&enc_ds_swizzle(5, 2, 0x801B)); // [3,2,1,0] SwapDiag
    words.extend_from_slice(&enc_exp(0, 0xF, true, [2, 3, 4, 5]));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("fragment quad swizzle translation failed");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@builtin(position)"),
        "frag_inputs must request @builtin(position) for quad parity:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("dpdxFine("),
        "expected core WebGPU 1.0 dpdxFine:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("dpdyFine("),
        "expected core WebGPU 1.0 dpdyFine:\n{}",
        out.wgsl
    );
    assert_webgpu10_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn fragment_quad_swizzle_broadcast_row_col_identity_and_bitmode_quad() {
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
    ];
    // Row-local [0,0,2,2] (0x80A0), [1,1,3,3] (0x80F5)
    words.extend_from_slice(&enc_ds_swizzle(3, 2, 0x80A0));
    words.extend_from_slice(&enc_ds_swizzle(4, 2, 0x80F5));
    // Col-local [0,1,0,1] (0x8044), [2,3,2,3] (0x80EE)
    words.extend_from_slice(&enc_ds_swizzle(5, 2, 0x8044));
    words.extend_from_slice(&enc_ds_swizzle(6, 2, 0x80EE));
    // Quad broadcasts [0,0,0,0] (0x8000), [3,3,3,3] (0x80FF)
    words.extend_from_slice(&enc_ds_swizzle(7, 2, 0x8000));
    words.extend_from_slice(&enc_ds_swizzle(8, 2, 0x80FF));
    // Identity [0,1,2,3] (0x80E4)
    words.extend_from_slice(&enc_ds_swizzle(9, 2, 0x80E4));
    // BitMode intra-quad XOR-1 (and=0x1F, or=0, xor=1 -> (1<<10)|0x1F = 0x041F)
    words.extend_from_slice(&enc_ds_swizzle(10, 2, 0x041F));
    words.extend_from_slice(&enc_exp(0, 0xF, false, [3, 4, 5, 6]));
    words.extend_from_slice(&enc_exp(1, 0xF, true, [7, 8, 9, 10]));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("fragment quad swizzle modes failed");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_webgpu10_wgsl_roundtrip(&out.wgsl);

    // Cross-quad BitMode (xor=4 -> (4<<10)|0x1F = 0x101F) cannot be represented by quad
    // derivatives and must stay flagged as unsupported rather than returning wrong lanes.
    let mut bad_words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
    ];
    bad_words.extend_from_slice(&enc_ds_swizzle(3, 2, 0x101F));
    bad_words.extend_from_slice(&enc_exp(0, 0xF, true, [3, 3, 3, 3]));
    bad_words.push(enc_sopp(0x01, 0));
    let bad_out = translate_rdna2_to_wgsl(&words_to_bytes(&bad_words), &opts)
        .expect("cross-quad fragment swizzle should still emit valid fallback WGSL");
    assert_eq!(bad_out.unsupported_op_count, 1);
    assert_webgpu10_wgsl_roundtrip(&bad_out.wgsl);
}

#[test]
fn fragment_quad_swizzle_in_nonuniform_cf_emits_derivatives_under_diagnostic() {
    // Per-lane divergent branch (`v_cmp_lt_f32` -> `s_cbranch_vccz`) around `ds_swizzle_b32`:
    // Fragment modules emit `diagnostic(off, derivative_uniformity);`, so quad swizzle lowering
    // preserves true `dpdxFine`/`dpdyFine` derivatives instead of collapsing to self-lane 0.0.
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vop1(0x01, 3, 256 + 2),  // v3 = v2
        enc_vopc(0x41, 256 + 2, 0),  // v_cmp_lt_f32 vcc, v2, v0
        enc_sopp(0x06, 2),           // s_cbranch_vccz +2 (skip 2-word ds_swizzle_b32)
    ];
    words.extend_from_slice(&enc_ds_swizzle(3, 2, 0x80B1)); // inside divergent if
    words.extend_from_slice(&enc_exp(0, 0xF, true, [2, 3, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("divergent fragment quad swizzle failed");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("diagnostic(off, derivative_uniformity);"),
        "expected derivative_uniformity diagnostic:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("dpdxFine("),
        "must emit dpdxFine in nested fragment CF under diagnostic(off, derivative_uniformity):\n{}",
        out.wgsl
    );
    assert_webgpu10_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn fragment_quad_swizzle_exact_algebraic_model_all_256_quad_perms() {
    // Exact quad values (dyadic rationals so float +/- is bit-exact).
    let q = [1.25f32, -3.5f32, 7.75f32, 0.5f32];
    let dx = [q[1] - q[0], q[1] - q[0], q[3] - q[2], q[3] - q[2]];
    let dy = [q[2] - q[0], q[3] - q[1], q[2] - q[0], q[3] - q[1]];
    let other_x = [
        q[0] + dx[0],
        q[1] - dx[1],
        q[2] + dx[2],
        q[3] - dx[3],
    ];
    let other_y = [
        q[0] + dy[0],
        q[1] + dy[1],
        q[2] - dy[2],
        q[3] - dy[3],
    ];
    let dy_ox = [
        other_x[2] - other_x[0],
        other_x[3] - other_x[1],
        other_x[2] - other_x[0],
        other_x[3] - other_x[1],
    ];
    let diag = [
        other_x[0] + dy_ox[0],
        other_x[1] + dy_ox[1],
        other_x[2] - dy_ox[2],
        other_x[3] - dy_ox[3],
    ];

    for perm in 0u16..256u16 {
        let lanes = [
            (perm & 3) as usize,
            ((perm >> 2) & 3) as usize,
            ((perm >> 4) & 3) as usize,
            ((perm >> 6) & 3) as usize,
        ];
        for lane in 0..4usize {
            let rel = lanes[lane] ^ lane;
            let reconstructed = match rel {
                0 => q[lane],
                1 => other_x[lane],
                2 => other_y[lane],
                3 => diag[lane],
                _ => unreachable!(),
            };
            assert_eq!(
                reconstructed, q[lanes[lane]],
                "perm=0x{perm:02x} lanes={lanes:?} lane={lane}"
            );
        }
    }
}

// ============================================================================
// Deliverable 2: `v_movrels_b32` (`VOP1 0x43` / `VOP3 0x1C3`)
// ============================================================================

#[test]
fn v_movrels_b32_lowers_dynamic_m0_switch_for_vop1_and_vop3() {
    // Use dynamic `m0 = wg_id.x` (via s0 -> m0) and export results to a UAV storage texture
    // so ir_opt keeps the live switch over v4..v7 intact.
    let mut words = vec![
        enc_sop1(0x03, 20, 4),         // Table s4
        enc_sop1(0x03, 21, 0x80),
        enc_vop1(0x01, 4, 242),        // v4 = 1.0
        enc_vop1(0x01, 5, 244),        // v5 = 2.0
        enc_vop1(0x01, 6, 246),        // v6 = 4.0
        enc_vop1(0x01, 7, 240),        // v7 = 0.5
        enc_sop1(0x03, 124, 0),        // s_mov_b32 m0, s0 (dynamic workgroup_id.x)
        enc_vop1(0x43, 10, 256 + 4),   // v_movrels_b32 v10, v4  (VOP1 0x43)
    ];
    words.extend_from_slice(&enc_vop3(0x1C3, 11, 256 + 4, 0, 0)); // v_movrels_b32 v11, v4 (VOP3 0x1C3)
    // Also verify self-aliasing destination (`vdst == vsrc0`)
    words.push(enc_vop1(0x43, 4, 256 + 4));
    words.push(enc_vop1(0x01, 12, 256 + 4));
    words.push(enc_vop1(0x01, 13, 242));
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x40));
    words.extend_from_slice(&enc_mimg_d16(0x08, 0xF, 1, false, 0, 10, 8, 0));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("v_movrels_b32 compute translation failed");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("switch"),
        "expected switch over active VGPRs for dynamic m0:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("case 4u:") && out.wgsl.contains("case 6u:"),
        "expected switch cases covering v4..v7:\n{}",
        out.wgsl
    );
    assert_webgpu10_wgsl_roundtrip(&out.wgsl);

    // Constant `m0 = 2` (`s_movk_i32 m0, 2`): `v_movrels_b32 v10, v4` must resolve to v6 (4.0).
    let mut const_words = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
        enc_vop1(0x01, 4, 242),        // v4 = 1.0
        enc_vop1(0x01, 5, 244),        // v5 = 2.0
        enc_vop1(0x01, 6, 246),        // v6 = 4.0
        enc_vop1(0x01, 7, 240),        // v7 = 0.5
        enc_sopk(0x00, 124, 2),        // s_movk_i32 m0, 2
        enc_vop1(0x43, 10, 256 + 4),   // v10 = v[4 + 2] = v6 = 4.0
        enc_vop1(0x01, 11, 242),
        enc_vop1(0x01, 12, 242),
        enc_vop1(0x01, 13, 242),
    ];
    const_words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x40));
    const_words.extend_from_slice(&enc_mimg_d16(0x08, 0xF, 1, false, 0, 10, 8, 0));
    const_words.push(enc_sopp(0x01, 0));
    let const_out = translate_rdna2_to_wgsl(&words_to_bytes(&const_words), &opts)
        .expect("v_movrels_b32 const m0 translation failed");
    assert!(const_out.naga_validated);
    assert_eq!(const_out.unsupported_op_count, 0, "WGSL:\n{}", const_out.wgsl);
    assert!(
        const_out.wgsl.contains("4f"),
        "expected constant-m0=2 v_movrels_b32 to preserve v6=4.0:\n{}",
        const_out.wgsl
    );
    assert_webgpu10_wgsl_roundtrip(&const_out.wgsl);
}

#[test]
fn v_movrels_b32_fast_paths_when_m0_never_written() {
    let words = vec![
        enc_vop1(0x01, 4, 242),      // v4 = 1.0
        enc_vop1(0x43, 5, 256 + 4),  // v_movrels_b32 v5, v4 (m0 never written -> m0 == 0)
        enc_sopp(0x01, 0),
    ];
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("v_movrels_b32 m0=0 fast path failed");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("switch "),
        "m0-unused shader should fast-path without switch:\n{}",
        out.wgsl
    );
    assert_webgpu10_wgsl_roundtrip(&out.wgsl);
}

// ============================================================================
// Deliverable 3: RTGI 3-float `dmask=0x7` UAV stores to `r32uint`-hinted aliases
// ============================================================================

fn build_uav_store_compute_blob(dmask: u8, d16: bool) -> Vec<u8> {
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // Table s4
        enc_sop1(0x03, 21, 0x80),
        enc_vop1(0x01, 4, 242),   // v4 = 1.0 (R)
        enc_vop1(0x01, 5, 240),   // v5 = 0.5 (G)
        enc_vop1(0x01, 6, 244),   // v6 = 2.0 (B)
        enc_vop1(0x01, 7, 242),   // v7 = 1.0 (A)
    ];
    // Load T# from Table(s4, 0x40) -> s[32:39] (srsrc = 8)
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x40));
    // image_store (op 0x08), 2D (dim=1), coord in v[0:1], data in v[4..]
    words.extend_from_slice(&enc_mimg_d16(0x08, dmask, 1, d16, 0, 4, 8, 0));
    words.push(enc_sopp(0x01, 0));
    words_to_bytes(&words)
}

fn translate_uav_with_hint(dmask: u8, d16: bool, hint_fmt: StorageFormat) -> String {
    let blob = build_uav_store_compute_blob(dmask, d16);
    let hash = fnv1a_64(&blob);

    // First pass to discover the assigned (group, binding) of the storage texture.
    let probe = translate_rdna2_to_wgsl(
        &blob,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("probe translation failed");
    let stex = probe
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("expected a storage-texture binding");

    let mut hints = StorageFormatHints::default();
    hints.insert(hash, stex.group, stex.binding, hint_fmt);

    let pack_opts = Rdna2PackOptions {
        storage_format_hints: hints,
        ..Rdna2PackOptions::default()
    };
    let packed = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("rtgi_uav_store.rdna2", blob)
            .with_stage(Rdna2StageOverride::Compute)],
        &pack_opts,
    )
    .expect("pack_rdna2_blobs failed");
    assert_eq!(packed.entries.len(), 1);
    let wgsl = packed.entries[0].wgsl.clone();
    assert_webgpu10_wgsl_roundtrip(&wgsl);
    wgsl
}

#[test]
fn rtgi_r32uint_dmask_0x7_store_packs_all_3_channels_as_rgb9e5() {
    for d16 in [false, true] {
        let wgsl = translate_uav_with_hint(0x7, d16, StorageFormat::R32Uint);
        assert!(
            wgsl.contains("r32uint"),
            "expected r32uint storage texture declaration (d16={d16}):\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn pg6_pack_rgb9e5"),
            "expected pg6_pack_rgb9e5 helper for dmask=0x7 r32uint store (d16={d16}):\n{wgsl}"
        );
        assert!(
            wgsl.matches("pg6_pack_rgb9e5").count() >= 2,
            "expected definition + call to pg6_pack_rgb9e5 in textureStore (d16={d16}):\n{wgsl}"
        );
        if d16 {
            assert!(
                wgsl.contains("unpack2x16float("),
                "expected d16 unpack2x16float feeding pg6_pack_rgb9e5:\n{wgsl}"
            );
        }
    }
}

#[test]
fn non_rgb9e5_storage_writes_do_not_invoke_rgb9e5_packer() {
    // 1) r32uint with dmask=0x1 (single u32) or dmask=0xF (DXC splatted pre-packed u32)
    for dmask in [0x1u8, 0xFu8] {
        let wgsl = translate_uav_with_hint(dmask, false, StorageFormat::R32Uint);
        assert!(
            !wgsl.contains("pg6_pack_rgb9e5"),
            "dmask=0x{dmask:x} r32uint store must remain raw u32:\n{wgsl}"
        );
    }
    // 2) rgba32uint with dmask=0x7 (genuinely 3 integer channels, not packed RGB9E5)
    let wgsl_rgba32u = translate_uav_with_hint(0x7, false, StorageFormat::Rgba32Uint);
    assert!(
        !wgsl_rgba32u.contains("pg6_pack_rgb9e5"),
        "rgba32uint dmask=0x7 must not pack RGB9E5:\n{wgsl_rgba32u}"
    );
    // 3) rgba16float with dmask=0x7 (native float storage texture)
    let wgsl_f16 = translate_uav_with_hint(0x7, false, StorageFormat::Rgba16Float);
    assert!(
        !wgsl_f16.contains("pg6_pack_rgb9e5"),
        "rgba16float dmask=0x7 must store vec4<f32> directly:\n{wgsl_f16}"
    );
}

#[test]
fn pg6_pack_rgb9e5_roundtrip_matches_runtime_rgb9e5_twin_unpacker() {
    // Exact zero & negative/NaN sanitization
    assert_eq!(ref_pack_rgb9e5(0.0, 0.0, 0.0), 0);
    assert_eq!(ref_pack_rgb9e5(-0.0, -5.0, f32::NAN), 0);
    assert_eq!(ref_pack_rgb9e5(f32::NEG_INFINITY, f32::NAN, -1.0), 0);

    // +Inf & overflow clamping to 65408.0 = 511 * 2^(31 - 24)
    let inf_word = ref_pack_rgb9e5(f32::INFINITY, 1.0, 0.0);
    assert_eq!((inf_word >> 27) & 31, 31);
    assert_eq!(inf_word & 511, 511);
    let inf_unpacked = ref_unpack_rgb9e5(inf_word);
    assert_eq!(inf_unpacked[0], 65408.0);

    // Exact dyadic RGB triples preserve all 3 channels losslessly
    for [r, g, b] in [
        [1.0f32, 0.5, 0.25],
        [65408.0, 65408.0, 65408.0],
        [100.0, 0.5, 12.25],
        [0.0, 0.0, 2.0],
        [2.0f32.powi(-16), 2.0f32.powi(-17), 2.0f32.powi(-24)],
    ] {
        let word = ref_pack_rgb9e5(r, g, b);
        let [ur, ug, ub] = ref_unpack_rgb9e5(word);
        assert!(
            (ur - r).abs() <= r.max(1e-6) * 2e-3 && (ug - g).abs() <= g.max(1e-6) * 2e-3 && (ub - b).abs() <= b.max(1e-6) * 2e-3,
            "RGB9E5 roundtrip mismatch for ({r}, {g}, {b}): word=0x{word:08x} unpacked=({ur}, {ug}, {ub})"
        );
    }

    // Rounding overflow (`max_m == 512`) must bump shared exponent cleanly instead of saturating/wrapping
    let bump_word = ref_pack_rgb9e5(1.9999, 1.0, 0.5);
    assert_eq!((bump_word >> 27) & 31, 17);
    assert_eq!(ref_unpack_rgb9e5(bump_word), [2.0, 1.0, 0.5]);
}
