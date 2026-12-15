//! S90 (Refs #663): Synthetic RDNA2 + Naga validation + Sidecar v3 tests for:
//! 1. Per-binding sanitized `{"unresolved": "<reason>"}` diagnostic attribution across all
//!    unresolved descriptor failure categories (including `descriptor_loaded_from_cbv_or_buffer`).
//! 2. Newly closed provably sound RDNA2 descriptor-origin gaps (`m0`-indexed `v_writelane_b32` /
//!    `v_readlane_b32` spills, `soffset = m0`, `s_movrels_b64`, unspilled `v_readlane_b32` ->
//!    `LaneIndex`, `s_cselect_b32` lane-bound widening, 48-bit VA masking + stride pack on
//!    table-loaded synthesized V#s, 256-byte pointer alignment masks, `s_setreg_imm32_b32`
//!    non-clobber, bounded CBV `s_mul_i32`/`s_mulk_i32` scaling, and `CbvDword` index doubling).

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, Rdna2StageOverride,
    Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingInfo, WgslBindingSource,
    translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::{
    STAGE_REFLECTION_VERSION_V3, SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
};

// ---------------------------------------------------------------------------
// Minimal RDNA2 instruction encoders (synthetic fixtures only, zero game code)
// ---------------------------------------------------------------------------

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

fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase: u8,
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
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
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
        | (u32::from(abs & 7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 7) << 29)
        | (u32::from(omod & 3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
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
    glc: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(glc) << 14)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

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
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn translate_compute_validated(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("translation must succeed");
    assert!(out.naga_validated, "WGSL failed Naga validation:\n{}", out.wgsl);
    let parsed = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed: {e}\n{}", out.wgsl));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("WGSL round-trip validation failed: {e}\n{}", out.wgsl));
    out
}

fn build_single_stage_sidecar(
    hash: u64,
    out: &Rdna2WgslOutput,
    options: &SidecarBuildOptions,
) -> (StageReflectionSidecar, String) {
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash,
            stage: out.stage,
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
        options,
    );
    let errs = sidecar.validate();
    assert!(errs.is_empty(), "sidecar validation errors: {errs:?}");
    let json = sidecar.render_json();
    (sidecar, json)
}

// ---------------------------------------------------------------------------
// Part A: Newly Closed Provably Sound RDNA2 Descriptor-Origin Gaps
// ---------------------------------------------------------------------------

#[test]
fn s90_m0_indexed_writelane_readlane_spill_smem_soffset_and_movrels_resolve() {
    let mut w = Vec::new();
    // 1. Load V# from table s[4:5] + 64 into s[16:19], spill all 4 dwords to v40[0..3] via m0,
    //    clobber s[16:19], reload into s[24:27] via m0, and store via MUBUF.
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 64, false, false));
    for lane in 0..4u8 {
        w.push(enc_sop1(0x03, 124, 128 + lane)); // s_mov_b32 m0, lane
        w.extend_from_slice(&enc_vop3(0x361, 40, u16::from(16 + lane), 124, 0, false, 0, 0, 0));
    }
    for r in 16..20u8 {
        w.push(enc_sop1(0x15, r, 128)); // clobber s16..s19 with s_flbit_i32_b32
    }
    for lane in 0..4u8 {
        w.push(enc_sop1(0x03, 124, 128 + lane)); // s_mov_b32 m0, lane
        w.extend_from_slice(&enc_vop3(0x360, 24 + lane, 256 + 40, 124, 0, false, 0, 0, 0));
    }
    // 2. Load V# using `soffset = m0` (`0x7C` = 124) with `s_movk_i32 m0, 32`.
    w.push(enc_sopk(0x00, 124, 32)); // s_movk_i32 m0, 32
    w.extend_from_slice(&enc_smem(0x02, 28, 4 / 2, 124, 0, false, false)); // s[28:31] = table s4 + 32
    // 3. Copy user table pointer s[8:9] via `s_mov_b32 m0, 4; s_movrels_b64 s[20:21], s[4:5]`
    //    and load V# from s[20:21] + 96 into s[32:35].
    w.push(enc_sop1(0x03, 124, 128 + 4)); // m0 = 4 -> s[4+4 : 5+4] = s[8:9]
    w.push(enc_sop1(0x2F, 20, 4)); // s_movrels_b64 s[20:21], s[4:5]
    w.extend_from_slice(&enc_smem(0x02, 32, 20 / 2, 0x7D, 96, false, false));

    // Consume all 3 V#s (2 loads + 1 store).
    w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 28 / 4, 128)); // buffer_load_dword s[28:31]
    w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 2, 32 / 4, 128)); // buffer_load_dword s[32:35]
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 1, 24 / 4, 128)); // buffer_store_dword s[24:27]
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some() && b.unresolved_reason.is_none()),
        "every binding must resolve with zero unresolved reasons: {:?}",
        out.bindings
    );
    let sources: Vec<WgslBindingSource> = out.bindings.iter().filter_map(|b| b.source).collect();
    assert!(
        sources.contains(&WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 64,
        }),
        "m0-spilled V# must resolve to s4+64: {sources:?}"
    );
    assert!(
        sources.contains(&WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 32,
        }),
        "m0-soffset V# must resolve to s4+32: {sources:?}"
    );
    assert!(
        sources.contains(&WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 96,
        }),
        "s_movrels_b64 V# must resolve to s8+96: {sources:?}"
    );
    let (sidecar, _) = build_single_stage_sidecar(0x9001, &out, &SidecarBuildOptions::default());
    assert_eq!(sidecar.census.unresolved_bindings, 0);
}

#[test]
fn s90_readlane_unspilled_vgpr_lane_indexed_heap_and_cselect_widening() {
    let mut w = Vec::new();
    // WaveReadLaneAt(v0, 0) via `v_readlane_b32 s12, v0, 0` (v0 is NOT an SGPR spill).
    w.extend_from_slice(&enc_vop3(0x360, 12, 256 + 0, 128 + 0, 0, false, 0, 0, 0));
    // Mask to 0..=3 (`max_count = 4`)
    w.push(enc_sop2(0x0E, 12, 12, 128 + 3)); // s_and_b32 s12, s12, 3
    // Predicated fallback to 7 via `s_cselect_b32 s12, s12, 7` -> must widen max_count to 8!
    w.push(enc_sopc(0x06, 6, 128)); // s_cmp_eq_u32 s6, 0
    w.push(enc_sop2(0x0A, 12, 12, 128 + 7)); // s_cselect_b32 s12, s12, 7
    // Shift by 5 (32-byte stride) and load V# from heap s[4:5]
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 12, 0, false, false)); // s_load_dwordx4 s[16:19], s[4:5], s12
    w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 16 / 4, 128)); // buffer_load_dword
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some() && b.unresolved_reason.is_none()),
        "v_readlane_b32 lane-indexed heap must resolve cleanly: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.source
                == Some(WgslBindingSource::LaneIndexedResourceHeap(
                    LaneIndexedHeapSource {
                        max_count: 8,
                        shift: 5,
                        stride: 32,
                        window_base: None,
                    },
                ))
        }),
        "expected LaneIndexedResourceHeap(max_count=8, shift=5): {:?}",
        out.bindings
    );
}

#[test]
fn s90_table_loaded_va_48bit_mask_stride_pack_and_256b_align_resolve() {
    let mut w = Vec::new();
    // 1. Load 64-bit GPU VA from table s[4:5]+32 -> dynamic offset s_add_u32/s_addc_u32 ->
    //    48-bit VA high-word mask `s_and_b32 s17, s17, 0xFFFF` -> `s_or_b32 s17, s17, 0x00040000` ->
    //    synthesized V# in s[16:19] -> buffer_store_dword.
    w.extend_from_slice(&enc_smem(0x01, 16, 4 / 2, 0x7D, 32, false, false));
    w.push(enc_sop2(0x00, 16, 16, 30)); // s_add_u32 s16, s16, s30 (dynamic)
    w.push(enc_sop2(0x04, 17, 17, 128)); // s_addc_u32 s17, s17, 0
    w.push(enc_sop2(0x0E, 17, 17, 0xFF)); // s_and_b32 s17, s17, 0x0000FFFF
    w.push(0x0000_FFFF);
    w.push(enc_sop2(0x10, 17, 17, 0xFF)); // s_or_b32 s17, s17, 0x00040000
    w.push(0x0004_0000);
    w.push(enc_sop1(0x03, 18, 0xFF)); // num_records
    w.push(0xFFFF_FFFF);
    w.push(enc_sop1(0x03, 19, 0xFF)); // rsrc_word3
    w.push(0x3101_4000);
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 1, 16 / 4, 128));

    // 2. Same pattern using `s_pack_ll_b32_b16` after 48-bit mask on table s[4:5]+64.
    w.extend_from_slice(&enc_smem(0x01, 20, 4 / 2, 0x7D, 64, false, false));
    w.push(enc_sop2(0x00, 20, 20, 30)); // dynamic base offset
    w.push(enc_sop2(0x04, 21, 21, 128)); // carry
    w.push(enc_sop2(0x0E, 21, 21, 0xFF)); // mask 0xFFFF
    w.push(0x0000_FFFF);
    w.push(enc_sop2(0x32, 21, 21, 128 + 16)); // s_pack_ll_b32_b16 s21, s21, 16 (stride=16)
    w.push(enc_sop1(0x03, 22, 0xFF));
    w.push(0xFFFF_FFFF);
    w.push(enc_sop1(0x03, 23, 0xFF));
    w.push(0x3101_4000);
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 1, 20 / 4, 128));

    // 3. 256-byte pointer alignment mask `s_and_b32 s12, s4, 0xFFFFFF00` before `s_load_dwordx4`.
    w.push(enc_sop2(0x0E, 12, 4, 0xFF));
    w.push(0xFFFF_FF00);
    w.push(enc_sop1(0x03, 13, 5));
    w.extend_from_slice(&enc_smem(0x02, 24, 12 / 2, 0x7D, 96, false, false));
    w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 2, 24 / 4, 128));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some() && b.unresolved_reason.is_none()),
        "all 3 bindings must resolve with zero unresolved: {:?}",
        out.bindings
    );
    let sources: Vec<WgslBindingSource> = out.bindings.iter().filter_map(|b| b.source).collect();
    for off in [32u32, 64, 96] {
        assert!(
            sources.contains(&WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off,
            }),
            "missing Table(s4, {off}) in {sources:?}"
        );
    }
}

#[test]
fn s90_setreg_imm32_non_clobber_and_bounded_cbv_mul_and_doubling_resolve() {
    let mut w = Vec::new();
    // 1. Load V# from s[4:5]+0 into s[16:19], then execute `s_setreg_imm32_b32` with sdst=16
    //    (SOPK op 0x15 + imm32) — must NOT clobber s16!
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 0, false, false));
    w.push(enc_sopk(0x15, 16, 0x0001)); // s_setreg_imm32_b32
    w.push(0x0000_0003);
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 1, 16 / 4, 128));

    // 2. CBV index doubling: load dword from s[4:5]+32 CBV into s20, double via `s_add_u32 s20, s20, s20`,
    //    shift left 4 (`<< 5` total, stride 32), load V# from heap s[6:7], buffer_load_dword.
    w.extend_from_slice(&enc_smem(0x02, 12, 4 / 2, 0x7D, 32, false, false)); // CBV V# s[12:15]
    w.extend_from_slice(&enc_smem(0x08, 20, 12 / 2, 0x7D, 16, false, false)); // s_buffer_load_dword s20, s[12:15], 16
    w.push(enc_sop2(0x00, 20, 20, 20)); // s_add_u32 s20, s20, s20 (idx * 2)
    w.push(enc_sop2(0x1E, 20, 20, 128 + 4)); // s_lshl_b32 s20, s20, 4 (idx * 32)
    w.extend_from_slice(&enc_smem(0x02, 24, 6 / 2, 20, 0, false, false)); // s_load_dwordx4 s[24:27], s[6:7], s20
    w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 2, 24 / 4, 128));

    // 3. Bounded CBV heap UAV using `s_mul_i32 idx, 4` + `s_mulk_i32 s_h, 32` + `s_load_dwordx4` on TableDesc base!
    w.push(enc_sopc(0x0A, 30, 128 + 2)); // s_cmp_lt_u32 s30, 2
    w.push(enc_sopp(0x04, 10)); // s_cbranch_scc0 +10 -> s_endpgm
    w.push(enc_sop2(0x26, 21, 30, 128 + 4)); // s_mul_i32 s21, s30, 4 -> BoundedByteOffset(max=2)
    w.extend_from_slice(&enc_smem(0x08, 22, 12 / 2, 21, 64, false, false)); // s_buffer_load_dword s22, s[12:15], s21+64
    w.push(enc_sopk(0x10, 22, 32)); // s_mulk_i32 s22, 32 -> BoundedScaledCbvDword(shift=5)
    w.extend_from_slice(&enc_smem(0x01, 28, 4 / 2, 0x7D, 96, false, false)); // heap ptr TableDesc in s[28:29]
    w.extend_from_slice(&enc_smem(0x02, 32, 28 / 2, 22, 0, false, false)); // s_load_dwordx4 s[32:35], s[28:29], s22
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 2, 32 / 4, 128));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some() && b.unresolved_reason.is_none()),
        "every binding must resolve cleanly: {:?}",
        out.bindings
    );
    let sources: Vec<WgslBindingSource> = out.bindings.iter().filter_map(|b| b.source).collect();
    assert!(
        sources.contains(&WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0,
        }),
        "s_setreg_imm32_b32 must not clobber s16 Table(s4, 0): {sources:?}"
    );
    assert!(
        sources.contains(&WgslBindingSource::CbvIndexedResourceHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 32,
                },
                byte_offset: 16,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: None,
            }
        )),
        "doubled CBV index must resolve to shift=5 stride=32: {sources:?}"
    );
    // Bounded UAV expands into byte_offset 64 and 68.
    for off in [64u32, 68] {
        assert!(
            sources.contains(&WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 32,
                    },
                    byte_offset: off,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: None,
                }
            )),
            "bounded mul CBV UAV missing offset {off}: {sources:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Part B: Per-Binding Sanitized `{"unresolved": "<reason>"}` Diagnostics
// ---------------------------------------------------------------------------

#[test]
fn s90_unresolved_reason_descriptor_loaded_from_cbv_or_buffer_and_sidecar_precedence() {
    // Pattern 1: V# loaded directly via `s_buffer_load_dwordx4` from a CBV.
    let mut w1 = Vec::new();
    w1.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 0, false, false)); // CBV V# s[16:19]
    w1.extend_from_slice(&enc_smem(0x0A, 20, 16 / 2, 0x7D, 0x40, false, false)); // s_buffer_load_dwordx4 s[20:23], s[16:19], 0x40
    w1.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128)); // buffer_load_dword (read-only)
    w1.push(enc_sopp(0x01, 0));

    let out1 = translate_compute_validated(&w1);
    let sbuf1 = out1
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .expect("must emit read-only-storage binding");
    assert_eq!(sbuf1.source, None);
    assert_eq!(
        sbuf1.unresolved_reason,
        Some("descriptor_loaded_from_cbv_or_buffer")
    );
    let (sc1, json1) = build_single_stage_sidecar(
        0x9010,
        &out1,
        &SidecarBuildOptions {
            allow_unresolved_readonly: true,
            validate_bindless_strides: true,
            unresolved_reason: Some("fallback_should_not_override".to_string()),
        },
    );
    assert_eq!(sc1.version, STAGE_REFLECTION_VERSION_V3);
    assert_eq!(sc1.census.unresolved_bindings, 1);
    assert!(
        json1.contains("\"unresolved\": \"descriptor_loaded_from_cbv_or_buffer\""),
        "per-binding reason must override options fallback:\n{json1}"
    );
    assert!(!json1.contains("fallback_should_not_override"));

    // Pattern 2: Pointer loaded via `s_buffer_load_dwordx2` from a CBV, then `s_load_dwordx4`
    // loads a V# from that pointer!
    let mut w2 = Vec::new();
    w2.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 0, false, false)); // CBV V# s[16:19]
    w2.extend_from_slice(&enc_smem(0x09, 20, 16 / 2, 0x7D, 0x80, false, false)); // s_buffer_load_dwordx2 s[20:21]
    w2.extend_from_slice(&enc_smem(0x02, 24, 20 / 2, 0x7D, 0, false, false)); // s_load_dwordx4 s[24:27], s[20:21], 0
    w2.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 24 / 4, 128));
    w2.push(enc_sopp(0x01, 0));

    let out2 = translate_compute_validated(&w2);
    let sbuf2 = out2
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .expect("must emit read-only-storage binding");
    assert_eq!(sbuf2.source, None);
    assert_eq!(
        sbuf2.unresolved_reason,
        Some("descriptor_loaded_from_cbv_or_buffer")
    );
    let (_, json2) = build_single_stage_sidecar(0x9011, &out2, &SidecarBuildOptions::default());
    assert!(
        json2.contains("\"unresolved\": \"descriptor_loaded_from_cbv_or_buffer\""),
        "2-hop CBV-pointer descriptor load must report descriptor_loaded_from_cbv_or_buffer:\n{json2}"
    );

    // Fallback check: manual WgslBindingInfo with `unresolved_reason: None` still respects
    // `options.unresolved_reason` and falls back to `true` when both are `None`.
    let manual = vec![WgslBindingInfo {
        group: 0,
        binding: 0,
        kind: "read-only-storage",
        name: "sbuf0".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: None,
        unresolved_reason: None,
        sample_type: None,
    }];
    let sc_opt = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x9012,
            stage: ShaderStage::Compute,
            bindings: &manual,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        }],
        &SidecarBuildOptions {
            allow_unresolved_readonly: true,
            validate_bindless_strides: true,
            unresolved_reason: Some("legacy_option_tag".to_string()),
        },
    );
    assert!(sc_opt.render_json().contains("\"unresolved\": \"legacy_option_tag\""));

    let sc_bool = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x9013,
            stage: ShaderStage::Compute,
            bindings: &manual,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        }],
        &SidecarBuildOptions::default(),
    );
    assert!(sc_bool.render_json().contains("\"unresolved\": true"));
}

#[test]
fn s90_unresolved_reason_covers_all_concrete_failure_categories() {
    // 1. unwritten_sgpr: consume scratch s[40:43] never written.
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 40 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        assert_eq!(out.bindings[0].unresolved_reason, Some("unwritten_sgpr"));
        let (_, json) = build_single_stage_sidecar(0x9020, &out, &SidecarBuildOptions::default());
        assert!(json.contains("\"unresolved\": \"unwritten_sgpr\""), "{json}");
    }

    // 2. loaded_from_unknown_ptr: s_load_dwordx4 from system/untracked s[0:1] in compute.
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x02, 20, 0 / 2, 0x7D, 0, false, false));
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        let sbuf = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .unwrap();
        assert_eq!(sbuf.unresolved_reason, Some("loaded_from_unknown_ptr"));
        let (_, json) = build_single_stage_sidecar(0x9021, &out, &SidecarBuildOptions::default());
        assert!(
            json.contains("\"unresolved\": \"loaded_from_unknown_ptr\""),
            "{json}"
        );
    }

    // 3. cfg_join_conflict: read-only buffer_load after CFG merge of a static table slot (`s4+0`)
    //    with an unknown-pointer load (`s[0:1]+0`), forming an unresolvable `DivergentDesc`.
    {
        let mut w = Vec::new();
        w.push(enc_sopc(0x06, 8, 128)); // s_cmp_eq_u32 s8, 0
        w.push(enc_sopp(0x04, 3)); // s_cbranch_scc0 +3 -> else
        w.extend_from_slice(&enc_smem(0x02, 20, 4 / 2, 0x7D, 0, false, false));
        w.push(enc_sopp(0x02, 2)); // s_branch +2 -> merge
        w.extend_from_slice(&enc_smem(0x02, 20, 0 / 2, 0x7D, 0, false, false));
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        let sbuf = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .unwrap();
        assert_eq!(sbuf.unresolved_reason, Some("cfg_join_conflict"));
        let (_, json) = build_single_stage_sidecar(0x9022, &out, &SidecarBuildOptions::default());
        assert!(json.contains("\"unresolved\": \"cfg_join_conflict\""), "{json}");
    }

    // 4. vgpr_spill_untracked: v_writelane_b32 / v_readlane_b32 with dynamic untracked lane s30.
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 0, false, false));
        w.extend_from_slice(&enc_vop3(0x361, 40, 16, 30, 0, false, 0, 0, 0)); // dynamic lane s30
        w.extend_from_slice(&enc_vop3(0x360, 20, 256 + 40, 30, 0, false, 0, 0, 0));
        w.extend_from_slice(&enc_vop3(0x360, 21, 256 + 40, 30, 0, false, 0, 0, 0));
        w.extend_from_slice(&enc_vop3(0x360, 22, 256 + 40, 30, 0, false, 0, 0, 0));
        w.extend_from_slice(&enc_vop3(0x360, 23, 256 + 40, 30, 0, false, 0, 0, 0));
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        let sbuf = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .unwrap();
        assert_eq!(sbuf.unresolved_reason, Some("vgpr_spill_untracked"));
    }

    // 5. unsupported_salu_op: descriptor words clobbered by untracked SALU (`s_flbit_i32_b32`).
    {
        let mut w = Vec::new();
        for r in 20..24u8 {
            w.push(enc_sop1(0x15, r, 30)); // s_flbit_i32_b32 s20..s23, s30
        }
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        assert_eq!(out.bindings[0].unresolved_reason, Some("unsupported_salu_op"));
    }

    // 6. dynamic_offset_unbounded: s_load_dwordx4 with unbounded dynamically computed soffset s36.
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x15, 36, 8)); // s_flbit_i32_b32 s36, s8 (unbounded dynamic offset)
        w.extend_from_slice(&enc_smem(0x02, 20, 4 / 2, 36, 0, false, false)); // soffset = s36
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        let sbuf = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .unwrap();
        assert_eq!(sbuf.unresolved_reason, Some("dynamic_offset_unbounded"));
    }

    // 7. partial_descriptor_overwrite: load 4-word V# then overwrite 3 of 4 words incompatibly.
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x02, 20, 4 / 2, 0x7D, 0, false, false));
        w.push(enc_sop1(0x15, 20, 30)); // overwrite w0
        w.push(enc_sop1(0x15, 21, 30)); // overwrite w1
        w.push(enc_sop1(0x15, 22, 30)); // overwrite w2 (leaves w3 intact -> partial overwrite)
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        let sbuf = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .unwrap();
        assert_eq!(
            sbuf.unresolved_reason,
            Some("partial_descriptor_overwrite")
        );
    }

    // 8. shader_call_clobber: s_call_b64 writes return PC into s[20:21], then s[20:23] used as V#.
    {
        let mut w = Vec::new();
        w.push(enc_sopk(0x16, 20, 0)); // s_call_b64 s[20:21], +0
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128));
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        assert_eq!(out.bindings[0].unresolved_reason, Some("shader_call_clobber"));
        let (_, json) = build_single_stage_sidecar(0x9027, &out, &SidecarBuildOptions::default());
        assert!(json.contains("\"unresolved\": \"shader_call_clobber\""), "{json}");
    }

    // 9. MIMG texture + sampler unresolved reasons propagate cleanly into sidecar v3 JSON.
    {
        let mut w = Vec::new();
        // s[32:39] unwritten T#, s[40:43] loaded from CBV S#.
        w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 0, false, false)); // CBV V#
        w.extend_from_slice(&enc_smem(0x0A, 40, 16 / 2, 0x7D, 0, false, false)); // S# from CBV!
        w.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 32 / 4, 40 / 4)); // image_sample_lz
        w.push(enc_sopp(0x01, 0));
        let out = translate_compute_validated(&w);
        let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").unwrap();
        let samp = out.bindings.iter().find(|b| b.kind == "sampler").unwrap();
        assert_eq!(tex.unresolved_reason, Some("unwritten_sgpr"));
        assert_eq!(
            samp.unresolved_reason,
            Some("descriptor_loaded_from_cbv_or_buffer")
        );
        let (_, json) = build_single_stage_sidecar(0x9028, &out, &SidecarBuildOptions::default());
        assert!(json.contains("\"unresolved\": \"unwritten_sgpr\""), "{json}");
        assert!(
            json.contains("\"unresolved\": \"descriptor_loaded_from_cbv_or_buffer\""),
            "{json}"
        );
    }
}
