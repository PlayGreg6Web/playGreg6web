//! Integration tests for Wave-3 origin analysis & compute TGID refinements (Refs #2419, #663):
//! 1. Wave32 `detect_wave32_program`: `s_mov_b64 vcc, ...` scratch copies must not mask explicit
//!    Wave32 `exec_lo` / odd-SGPR proofs (preventing false `v_cmp_*` `sd + 1` clobbers), while
//!    Wave64 `exec` ops still preserve 64-bit `v_cmp_*` pair clobbers.
//! 2. Compute `TGID.{x,y}` vs speculative `index_offset` / `RootConstants`: direct `TGID.x`
//!    detection overrides speculative `index_offset` on `TGID.y`, re-analyzes with proven `TGID`
//!    SGPRs excluded from `UserTable`, seeds `@builtin(workgroup_id).xy`, and emits zero bogus
//!    `RootConstants` or `index_offset` reflection bindings.
//! 3. 3-XOR in-place SGPR swap (`a ^= b; b ^= a; a ^= b`) when one operand is `ConstImmediate(0)`
//!    (e.g. inline sampler word 0 from `s_bfm_b64`), resolving cleanly to `InlineSampler`.
//! 4. Wave64 64-bit SGPR-pair zero-kill & dual `s_orn2_b64` + `s_andn2_b64` guard pruning (plus
//!    negative test when only one half of the 64-bit pair is zero).
//! 5. Multi-iteration `for`-loop CBV struct-array negative test ensuring zero false positives and
//!    100% PR #2834 ABI + Naga WGSL validation compliance.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, Rdna2StageOverride, Rdna2TranslateOptions,
    Rdna2WgslOutput, WgslBindingSource, translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::{
    SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
    validate_bindless_binding_strides,
};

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

fn validate_sidecar_roundtrip(out: &Rdna2WgslOutput, stage: ShaderStage) {
    let violations = validate_bindless_binding_strides(&out.bindings);
    assert!(
        violations.is_empty(),
        "PR #2834 bindless stride/depth/mutual-exclusion violations: {violations:#?}"
    );
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: out.hash_fnv1a64,
            stage,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: &out.binding_summary.vertex_input_mode,
            vs_outputs: &out.vs_outputs,
            ps_inputs: &out.ps_inputs,
            mesh_output: out.mesh_output,
            rt_arena: out.rt_arena,
            rect_list_expanded: out.rect_list_expanded,
            ro_pack: out.ro_pack.as_ref(),
            st_spill: out.st_spill.as_ref(),
        }],
        &SidecarBuildOptions::default(),
    );
    assert!(
        sidecar.stride_violations.is_empty(),
        "sidecar stride violations: {:#?}",
        sidecar.stride_violations
    );
    let errors = sidecar.validate();
    assert!(errors.is_empty(), "sidecar validate errors: {errors:#?}");
    let json = sidecar.render_json();
    let parsed = StageReflectionSidecar::parse_json(&json)
        .expect("sidecar JSON round-trip parse must succeed");
    let parsed_errors = parsed.validate();
    assert!(
        parsed_errors.is_empty(),
        "round-tripped sidecar validate errors: {parsed_errors:#?}"
    );
    assert_eq!(parsed.stages, sidecar.stages);
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> u16 {
    let delta_dwords = ((target_byte_off as isize) - (branch_byte_off as isize + 4)) / 4;
    (delta_dwords as i16) as u16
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

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b1101_01u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = u32::from(src0 & 0x1FF)
        | (u32::from(src1 & 0x1FF) << 9)
        | (u32::from(src2 & 0x1FF) << 18);
    [w0, w1]
}

fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mubuf(op: u8, offset: u16, offen: bool, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (u32::from(srsrc & 0x1F) << 16)
        | (128u32 << 24);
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

fn enc_exp_mrt0(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
    let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | 0xF;
    let w1 = u32::from(v0)
        | (u32::from(v1) << 8)
        | (u32::from(v2) << 16)
        | (u32::from(v3) << 24);
    [w0, w1]
}

fn build_wave_vcmp_vcc_copy_compute(wave32: bool) -> Vec<u8> {
    let mut words = Vec::new();
    // Explicit Wave32 (`s_mov_b32 s14, exec_lo`) vs Wave64 (`s_and_saveexec_b64 s[14:15], vcc`).
    if wave32 {
        words.push(enc_sop1(0x03, 14, 126)); // s_mov_b32 s14, exec_lo
    } else {
        words.push(enc_sop1(0x24, 14, 106)); // s_and_saveexec_b64 s[14:15], vcc
    }
    // Load CBV descriptor from user table s6+0 into s[16:19], and spill a 64-bit pair into `vcc`
    // (`s_mov_b64 vcc, s[16:17]`) — common in Wave32 compute shaders!
    words.extend_from_slice(&enc_smem(0x02, 16, 3, 125, 0)); // s_load_dwordx4 s[16:19], s[6:7], 0
    words.push(enc_sop1(0x04, 106, 16)); // s_mov_b64 vcc, s[16:17]
    // Load UAV buffer descriptor from s6+32 into s[20:23].
    words.extend_from_slice(&enc_smem(0x02, 20, 3, 125, 32)); // s_load_dwordx4 s[20:23], s[6:7], 32
    // Load bindless texture index into odd SGPR `s37` from CBV `s[16:19]` at byte offset 16.
    words.extend_from_slice(&enc_smem(0x08, 37, 8, 125, 16)); // s_buffer_load_dword s37, s[16:19], 16
    // `v_cmp_eq_u32_e64 s36, v0, v1`: writes ONLY `s36` in Wave32, writes `s[36:37]` in Wave64!
    words.extend_from_slice(&enc_vop3(0x0C2, 36, 256, 257, 0));
    // Shift `s37` by 5 (32-byte resource heap slot) and load T# from resource heap base `s[4:5]`.
    words.push(enc_sop2(0x1E, 37, 37, 133)); // s_lshl_b32 s37, s37, 5
    words.extend_from_slice(&enc_smem(0x03, 40, 2, 37, 0)); // s_load_dwordx8 s[40:47], s[4:5], s37
    // Sample/load from T# s[40:47] (`srsrc=10`) and store result into UAV s[20:23] (`srsrc=5`).
    words.push(enc_vop1(0x01, 2, 128)); // v_mov_b32 v2, 0
    words.push(enc_vop1(0x01, 3, 128)); // v_mov_b32 v3, 0
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 0x1, 2, 4, 10, 0)); // image_load v[4:7], v[2:3], s[40:47]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, 0, 4, 5)); // buffer_store_dword v4, v0, s[20:23], 0 offen
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

#[test]
fn wave32_s_mov_b64_vcc_preserves_odd_vcmp_neighbor_cbv_origin() {
    let bytes = build_wave_vcmp_vcc_copy_compute(true);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("Wave32 compute shader must translate");
    validate_wgsl_roundtrip(&out.wgsl);
    validate_sidecar_roundtrip(&out, ShaderStage::Compute);

    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::CbvIndexedResourceHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 6,
                    table_byte_offset: 0,
                },
                byte_offset: 16,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: None,
            }
        )),
        "Wave32 `s_mov_b64 vcc` must not cause `v_cmp` into `s36` to clobber `s37`: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().all(|b| b.unresolved_reason.is_none()),
        "expected 0 unresolved bindings, got: {:?}",
        out.bindings
    );
}

#[test]
fn wave64_exec_op_still_clobbers_even_plus_one_on_vcmp() {
    let bytes = build_wave_vcmp_vcc_copy_compute(false);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("Wave64 compute shader must translate");
    validate_wgsl_roundtrip(&out.wgsl);
    validate_sidecar_roundtrip(&out, ShaderStage::Compute);

    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert!(
        !matches!(
            tex.source,
            Some(
                WgslBindingSource::CbvIndexedResourceHeap(_)
                    | WgslBindingSource::IndexChain(_)
            )
        ),
        "Wave64 `v_cmp` into `s36` writes `s[36:37]` and must clobber `s37` (no CPU CbvIndexedResourceHeap/IndexChain): {:?}",
        tex
    );
}

#[test]
fn compute_tgid_xy_overrides_speculative_index_offset_and_root_constants() {
    // Matches the live Iter 7 compute root-signature layout:
    //   s4 = table param[0], s5 = table param[1] (CBV at s5+32, UAV at s5+96),
    //   s6 = 1-dword root constant, s7 = implicit ResourceDescriptorHeap base,
    //   s8 = TGID.x (`v_lshl_add_u32 v0, s8, 10, v0`),
    //   s9 = TGID.y (`s_mul_i32 s9, s9, 52` indexing CBV `s5+32`).
    let mut words = Vec::new();
    // Materialize 64-bit table pointer from 32-bit user SGPR `s5` into `s[10:11]`.
    words.push(enc_sop1(0x03, 10, 5)); // s_mov_b32 s10, s5
    words.push(enc_sop1(0x03, 11, 128)); // s_mov_b32 s11, 0
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 125, 32)); // s_load_dwordx4 s[12:15], s[10:11], 32 (CBV)
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 125, 96)); // s_load_dwordx4 s[16:19], s[10:11], 96 (UAV)
    // Materialize 64-bit resource heap base from `s7` into `s[20:21]`.
    words.push(enc_sop1(0x03, 20, 7)); // s_mov_b32 s20, s7
    words.push(enc_sop1(0x03, 21, 128)); // s_mov_b32 s21, 0
    // Use `s6` as a genuine root constant (added to v1).
    words.push(enc_vop1(0x01, 1, 6)); // v_mov_b32 v1, s6
    // Direct `TGID.x` signature at `s8`: `v0 = (s8 << 10) + v0`.
    words.extend_from_slice(&enc_vop3(0x346, 0, 8, 138, 256)); // v_lshl_add_u32 v0, s8, 10, v0
    // `TGID.y` at `s9`: `s9 = s9 * 52`, used both to load a runtime CBV data dword AND to index
    // CBV `s[12:15]` for a bindless SRV V#.
    words.push(enc_sop2(0x26, 9, 9, 180)); // s_mul_i32 s9, s9, 52 (inline 52 = 128+52 = 180)
    words.extend_from_slice(&enc_smem(0x08, 23, 6, 9, 8)); // s_buffer_load_dword s23, s[12:15], s9 offset:8 (live data)
    words.extend_from_slice(&enc_smem(0x08, 22, 6, 9, 4)); // s_buffer_load_dword s22, s[12:15], s9 offset:4 (bindless idx)
    words.push(enc_sop2(0x1E, 22, 22, 133)); // s_lshl_b32 s22, s22, 5
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 22, 0)); // s_load_dwordx4 s[24:27], s[20:21], s22
    // Load from the TGID.y-indexed SRV buffer `s[24:27]` (`srsrc=6`), combine with `s6` + `s23`, and store to UAV `s[16:19]`.
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, 0, 2, 6)); // buffer_load_dword v2, v0, s[24:27], 0 offen
    words.push(enc_vop2(0x25, 2, 2, 257)); // v_add_nc_u32 v2, v1, v2
    words.push(enc_vop2(0x25, 2, 2, 23)); // v_add_nc_u32 v2, s23, v2
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, 0, 2, 4)); // buffer_store_dword v2, v0, s[16:19], 0 offen
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("Iter 7 compute TGID.xy shader must translate");
    validate_wgsl_roundtrip(&out.wgsl);
    validate_sidecar_roundtrip(&out, ShaderStage::Compute);

    assert!(
        out.wgsl.contains("wg_id.x") && out.wgsl.contains("wg_id.y"),
        "expected both wg_id.x (s8) and wg_id.y (s9) in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        !out.bindings
            .iter()
            .any(|b| b.source == Some(WgslBindingSource::RootConstants { user_sgpr: 8 })),
        "s8 (TGID.x) must NOT be emitted as RootConstants: {:?}",
        out.bindings
    );
    assert!(
        !out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::CbvIndexedResourceHeap(h))
                if h.index_offset.is_some_and(|io| io.user_sgpr == 9)
        )),
        "s9 (TGID.y) must NOT be emitted as speculative index_offset: {:?}",
        out.bindings
    );
    assert!(
        out.bindings
            .iter()
            .any(|b| b.source == Some(WgslBindingSource::RootConstants { user_sgpr: 6 })),
        "genuine root constant at s6 must stay resolved: {:?}",
        out.bindings
    );
    let srv = out
        .bindings
        .iter()
        .find(|b| b.name.starts_with("sbuf"))
        .expect("expected read-only-storage SRV binding");
    assert_eq!(srv.source, None);
    assert_eq!(
        srv.unresolved_reason.as_deref(),
        Some("dynamic_offset_unbounded")
    );
}

#[test]
fn three_xor_swap_with_const_zero_preserves_inline_sampler() {
    let mut words = Vec::new();
    // Load T# from user table `s[8:9]` offset 0 into `s[40:47]`.
    words.extend_from_slice(&enc_smem(0x03, 40, 4, 125, 0)); // s_load_dwordx8 s[40:47], s[8:9], 0
    // Also place a TableDesc in `s[100:103]` so `s100` has a swappable TableDesc origin.
    words.extend_from_slice(&enc_smem(0x02, 100, 4, 125, 32)); // s_load_dwordx4 s[100:103], s[8:9], 32
    // Construct inline sampler word 0 = 0 via `s_bfm_b64 s[32:33], 2, 54` (lo = 0, hi = 0x00C0_0000).
    words.push(enc_sop2(0x25, 32, 130, 182)); // s_bfm_b64 s[32:33], 2, 54
    // Build words 1..3 of sampler in `s[61:63]`, and seed `s60` with an unrelated TableDesc word.
    words.push(enc_sop1(0x03, 60, 101)); // s_mov_b32 s60, s101
    words.push(enc_sop1(0x03, 61, 33)); // s_mov_b32 s61, s33
    words.push(enc_sop1(0x03, 62, 128)); // s_mov_b32 s62, 0
    words.push(enc_sop1(0x03, 63, 128)); // s_mov_b32 s63, 0
    // 3-XOR swap #1: swap `s100` (TableDesc) and `s32` (ConstImmediate(0)).
    words.push(enc_sop2(0x12, 100, 100, 32)); // s_xor_b32 s100, s100, s32
    words.push(enc_sop2(0x12, 32, 32, 100)); // s_xor_b32 s32, s32, s100
    words.push(enc_sop2(0x12, 100, 100, 32)); // s_xor_b32 s100, s100, s32 -> s100 = ConstImmediate(0)!
    // 3-XOR swap #2: swap `s60` (TableDesc) and `s100` (ConstImmediate(0)).
    words.push(enc_sop2(0x12, 60, 60, 100)); // s_xor_b32 s60, s60, s100
    words.push(enc_sop2(0x12, 100, 100, 60)); // s_xor_b32 s100, s100, s60
    words.push(enc_sop2(0x12, 60, 60, 100)); // s_xor_b32 s60, s60, s100 -> s60 = ConstImmediate(0)!
    // Sample T# `s[40:47]` (`srsrc=10`) with inline sampler `s[60:63]` (`ssamp=15`).
    words.push(enc_vop1(0x01, 0, 128)); // v_mov_b32 v0, 0
    words.push(enc_vop1(0x01, 1, 128)); // v_mov_b32 v1, 0
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 0x1, 0, 4, 10, 15)); // image_sample v[4:7], v[0:1], s[40:47], s[60:63]
    words.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        },
    )
    .expect("fragment shader with 3-XOR zero swap inline sampler must translate");
    validate_wgsl_roundtrip(&out.wgsl);
    validate_sidecar_roundtrip(&out, ShaderStage::Fragment);

    let samp = out
        .bindings
        .iter()
        .find(|b| b.kind == "sampler")
        .expect("expected sampler binding");
    assert!(
        matches!(samp.source, Some(WgslBindingSource::InlineSampler { .. })),
        "expected InlineSampler after 3-XOR swap with ConstImmediate(0), got: {:?}",
        samp
    );
    assert!(
        out.bindings.iter().all(|b| b.unresolved_reason.is_none()),
        "expected 0 unresolved bindings, got: {:?}",
        out.bindings
    );
}

#[derive(Clone, Copy)]
enum Wave64GuardMode {
    AndPairZero,
    Orn2Andn2PairZero,
    HalfZeroNegative,
}

fn build_wave64_pair_guard_fragment(mode: Wave64GuardMode) -> Vec<u8> {
    let mut words: Vec<u32> = Vec::new();
    // Load CBV descriptor from `s[10:11]`+0 into `s[12:15]`, and static sampler from `s[10:11]`+32 into `s[16:19]`.
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 125, 0)); // s_load_dwordx4 s[12:15], s[10:11], 0
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 125, 32)); // s_load_dwordx4 s[16:19], s[10:11], 32
    // Branch on unknown CBV condition (word at offset 0) to skip arm vs active arm, and load
    // dynamic 64-bit mask partner `s[54:55]` from CBV offset 8 so the merge guard is live.
    words.extend_from_slice(&enc_smem(0x08, 20, 6, 125, 0)); // s_buffer_load_dword s20, s[12:15], 0
    words.extend_from_slice(&enc_smem(0x09, 54, 6, 125, 8)); // s_buffer_load_dwordx2 s[54:55], s[12:15], 8
    words.push(enc_sopc(0x00, 20, 128)); // s_cmp_eq_i32 s20, 0
    let br_skip_idx = words.len();
    words.push(0); // placeholder: s_cbranch_scc1 skip_arm

    // Active arm: loads valid CbvDword texture index at offset 24 into `s68`, sets `s[52:53]` unknown.
    words.extend_from_slice(&enc_smem(0x08, 68, 6, 125, 24)); // s_buffer_load_dword s68, s[12:15], 24
    words.push(enc_sop2(0x0B, 52, 193, 128)); // s_cselect_b64 s[52:53], -1, 0 (unknown mask pair)
    let br_merge_idx = words.len();
    words.push(0); // placeholder: s_branch merge

    // Skip arm: clobbers `s68` with an unrelated non-CBV value (`v_readfirstlane_b32`), sets guard pair.
    let skip_off = words.len() * 4;
    words.push(enc_vop1(0x02, 68, 256)); // v_readfirstlane_b32 s68, v0 (clobbers s68!)
    match mode {
        Wave64GuardMode::AndPairZero | Wave64GuardMode::Orn2Andn2PairZero => {
            words.push(enc_sop1(0x04, 52, 128)); // s_mov_b64 s[52:53], 0 (both halves == 0)
        }
        Wave64GuardMode::HalfZeroNegative => {
            words.push(enc_sop1(0x03, 52, 128)); // s_mov_b32 s52, 0
            words.push(enc_sop1(0x03, 53, 129)); // s_mov_b32 s53, 1 (pair != 0!)
        }
    }

    // Merge block: Wave64 64-bit mask guard before fallthrough texture sample.
    let merge_off = words.len() * 4;
    match mode {
        Wave64GuardMode::AndPairZero | Wave64GuardMode::HalfZeroNegative => {
            words.push(enc_sop2(0x0F, 106, 54, 52)); // s_and_b64 vcc, s[54:55], s[52:53]
            words.push(enc_sop2(0x0F, 52, 106, 126)); // s_and_b64 s[52:53], vcc, exec
        }
        Wave64GuardMode::Orn2Andn2PairZero => {
            words.push(enc_sop2(0x17, 52, 54, 52)); // s_orn2_b64 s[52:53], s[54:55], s[52:53]
            words.push(enc_sop2(0x15, 52, 126, 52)); // s_andn2_b64 s[52:53], exec, s[52:53]
        }
    }
    let br_exit_idx = words.len();
    words.push(0); // placeholder: s_cbranch_scc0 exit

    // Fallthrough: uses `s68` as resource heap index (`s68 << 5`) into heap `s[8:9]`.
    words.push(enc_sop2(0x1E, 68, 68, 133)); // s_lshl_b32 s68, s68, 5
    words.extend_from_slice(&enc_smem(0x03, 40, 4, 68, 0)); // s_load_dwordx8 s[40:47], s[8:9], s68
    words.push(enc_vop1(0x01, 0, 128)); // v_mov_b32 v0, 0
    words.push(enc_vop1(0x01, 1, 128)); // v_mov_b32 v1, 0
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 0x1, 0, 4, 10, 4)); // image_sample v[4:7], v[0:1], s[40:47], s[16:19]

    let exit_off = words.len() * 4;
    words.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    words[br_skip_idx] = enc_sopp(0x05, branch_simm(br_skip_idx * 4, skip_off)); // s_cbranch_scc1
    words[br_merge_idx] = enc_sopp(0x02, branch_simm(br_merge_idx * 4, merge_off)); // s_branch
    words[br_exit_idx] = enc_sopp(0x04, branch_simm(br_exit_idx * 4, exit_off)); // s_cbranch_scc0
    words_to_bytes(&words)
}

#[test]
fn wave64_pair_zero_guard_and_orn2_andn2_prune_skip_arm() {
    for mode in [
        Wave64GuardMode::AndPairZero,
        Wave64GuardMode::Orn2Andn2PairZero,
    ] {
        let bytes = build_wave64_pair_guard_fragment(mode);
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Default::default()
            },
        )
        .expect("Wave64 pair-guarded fragment shader must translate");
        validate_wgsl_roundtrip(&out.wgsl);
        validate_sidecar_roundtrip(&out, ShaderStage::Fragment);

        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 10,
                        table_byte_offset: 0,
                    },
                    byte_offset: 24,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: None,
                }
            )),
            "Wave64 64-bit pair guard must prune skip arm and resolve tex0: {:?}",
            out.bindings
        );
        assert!(
            out.bindings.iter().all(|b| b.unresolved_reason.is_none()),
            "expected 0 unresolved bindings, got: {:?}",
            out.bindings
        );
    }
}

#[test]
fn wave64_pair_guard_does_not_prune_when_only_one_half_is_zero() {
    let bytes = build_wave64_pair_guard_fragment(Wave64GuardMode::HalfZeroNegative);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        },
    )
    .expect("Wave64 half-zero fragment shader must translate");
    validate_wgsl_roundtrip(&out.wgsl);
    validate_sidecar_roundtrip(&out, ShaderStage::Fragment);

    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert!(
        !matches!(
            tex.source,
            Some(
                WgslBindingSource::CbvIndexedResourceHeap(_)
                    | WgslBindingSource::IndexChain(_)
            )
        ),
        "non-zero 64-bit pair (lo=0, hi=1) must NOT prune skip arm into static CbvIndexedResourceHeap/IndexChain: {:?}",
        tex
    );
}

#[test]
fn multi_iteration_for_loop_cbv_array_stays_cleanly_unresolved() {
    let mut words: Vec<u32> = Vec::new();
    // Load CBV from `s[10:11]`+0 into `s[12:15]` and static sampler from `s[10:11]`+32 into `s[16:19]`.
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 125, 0)); // s_load_dwordx4 s[12:15], s[10:11], 0
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 125, 32)); // s_load_dwordx4 s[16:19], s[10:11], 32
    // Load dynamic loop count from CBV offset 0 into `s19`, init induction variable `s20 = 0`.
    words.extend_from_slice(&enc_smem(0x08, 19, 6, 125, 0)); // s_buffer_load_dword s19, s[12:15], 0
    words.push(enc_sop1(0x03, 20, 128)); // s_mov_b32 s20, 0
    words.push(enc_vop1(0x01, 0, 128)); // v_mov_b32 v0, 0
    words.push(enc_vop1(0x01, 1, 128)); // v_mov_b32 v1, 0
    words.push(enc_vop1(0x01, 4, 128)); // v_mov_b32 v4, 0
    words.push(enc_vop1(0x01, 5, 128)); // v_mov_b32 v5, 0
    words.push(enc_vop1(0x01, 6, 128)); // v_mov_b32 v6, 0
    words.push(enc_vop1(0x01, 7, 128)); // v_mov_b32 v7, 0

    let loop_off = words.len() * 4;
    // `s21 = s20 * 144` (literal 144)
    words.push(enc_sop2(0x26, 21, 20, 255));
    words.push(144);
    words.extend_from_slice(&enc_smem(0x08, 22, 6, 21, 16)); // s_buffer_load_dword s22, s[12:15], s21 offset:16
    words.push(enc_sop2(0x1E, 22, 22, 133)); // s_lshl_b32 s22, s22, 5
    words.extend_from_slice(&enc_smem(0x03, 40, 4, 22, 0)); // s_load_dwordx8 s[40:47], s[8:9], s22
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 0x1, 0, 4, 10, 4)); // image_sample v[4:7], v[0:1], s[40:47], s[16:19]
    words.push(enc_sop2(0x00, 20, 20, 129)); // s_add_u32 s20, s20, 1
    words.push(enc_sopc(0x01, 20, 19)); // s_cmp_lg_i32 s20, s19
    let back_idx = words.len();
    words.push(enc_sopp(0x05, branch_simm(back_idx * 4, loop_off))); // s_cbranch_scc1 loop_off

    words.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        },
    )
    .expect("for-loop CBV array shader must translate");
    validate_wgsl_roundtrip(&out.wgsl);
    validate_sidecar_roundtrip(&out, ShaderStage::Fragment);

    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert!(
        !matches!(
            tex.source,
            Some(
                WgslBindingSource::CbvIndexedResourceHeap(_)
                    | WgslBindingSource::IndexChain(_)
            )
        ),
        "multi-iteration for-loop induction variable must NOT falsely resolve to static CbvIndexedResourceHeap/IndexChain: {:?}",
        tex
    );
    assert!(
        matches!(tex.source, Some(WgslBindingSource::TexBankSlot { .. })),
        "multi-iteration for-loop heap fetch should route cleanly through GPU-side TexBank: {:?}",
        tex
    );
}
