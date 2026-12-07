//! S91 (Refs #663): Synthetic RDNA2 + Naga validation tests for 4 provably sound
//! origin-analysis & bound-tracking fixes:
//! 1. `m0` read-modify-write constant tracking (`SOP2` RMW + missing ops, `SOP1`/`SOPK`,
//!    `operand_u32_bound`, and `v_writelane_b32` reading `m0`).
//! 2. Sound upper-bound (`bounded_sgprs`, `1..=8`) propagation in `SOP2`, `SOP1`, and `SOPK`.
//! 3. Bounded CBV indexing on 64-bit `s_load_dword` and read-only `MUBUF` dispatched loads
//!    (`BoundedCbvIndexedHeapDesc` + `CbvIndexedHeapDescChoice`, Compute & Vertex stages).
//! 4. 64-bit `s_bfe_u64` / `s_lshr_b64` / `s_lshl_b64` origin tracking & 64-bit `bounded_sgprs`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, Rdna2StageOverride, Rdna2TranslateOptions,
    Rdna2WgslOutput, WgslBindingSource, translate_rdna2_to_wgsl,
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

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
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

fn enc_exp(
    target: u8,
    en: u8,
    compr: bool,
    done: bool,
    vm: bool,
    vsrc: [u8; 4],
) -> [u32; 2] {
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

fn translate_validated(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage,
            ..Default::default()
        },
    )
    .expect("translation must succeed");
    assert!(
        out.naga_validated,
        "WGSL failed Naga validation:\n{}",
        out.wgsl
    );
    let parsed = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed: {e}\n{}", out.wgsl));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("WGSL round-trip validation failed: {e}\n{}", out.wgsl));
    out
}

fn translate_compute_validated(words: &[u32]) -> Rdna2WgslOutput {
    translate_validated(words, Rdna2StageOverride::Compute)
}

fn assert_all_bindings_resolved(out: &Rdna2WgslOutput, label: &str) {
    assert!(
        out.bindings
            .iter()
            .all(|b| b.source.is_some() && b.unresolved_reason.is_none()),
        "{label}: every binding must resolve cleanly with zero unresolved reasons: {:?}",
        out.bindings
    );
}

/// Emit a synthetic compute shader that seeds two runtime `Unknown` scalars (`s20`, `s21`)
/// from user SGPRs `s8`/`s9`, computes a bounded index into `s10` via `build_idx`,
/// scales it by 4 into `s11`, loads a heap index dword via 64-bit `s_load_dword` from CBV
/// `s[4:5]`, shifts by 5, loads V# `s[16:19]` from heap `s[6:7]`, and stores via MUBUF.
fn run_bounded_index_probe<F: FnOnce(&mut Vec<u32>)>(build_idx: F) -> Rdna2WgslOutput {
    let mut w = Vec::new();
    w.push(enc_sop2(0x26, 20, 8, 9)); // s_mul_i32 s20, s8, s9 -> runtime Unknown
    w.push(enc_sop2(0x26, 21, 9, 8)); // s_mul_i32 s21, s9, s8 -> runtime Unknown
    build_idx(&mut w);
    w.push(enc_sop2(0x1E, 11, 10, 128 + 2)); // s_lshl_b32 s11, s10, 2
    w.extend_from_slice(&enc_smem(0x00, 12, 4 / 2, 11, 0, false, false)); // s_load_dword s12, s[4:5], s11
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5
    w.extend_from_slice(&enc_smem(0x02, 16, 6 / 2, 12, 0, false, false)); // s_load_dwordx4 s[16:19], s[6:7], s12
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 1, 16 / 4, 128)); // buffer_store_dword
    w.push(enc_sopp(0x01, 0));
    translate_compute_validated(&w)
}

fn assert_exact_bounded_heap_offsets(
    out: &Rdna2WgslOutput,
    cbv_user_sgpr: u32,
    expected_count: u32,
    label: &str,
) {
    assert_all_bindings_resolved(out, label);
    let mut offsets: Vec<u32> = out
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::CbvIndexedResourceHeap(h))
                if h.cbv == CbvRefSource::RootDescriptor { user_sgpr: cbv_user_sgpr }
                    && h.shift == 5
                    && h.stride == 32
                    && h.bit_offset == 0
                    && h.mask == u32::MAX =>
            {
                Some(h.byte_offset)
            }
            _ => None,
        })
        .collect();
    offsets.sort_unstable();
    let expected: Vec<u32> = (0..expected_count).map(|k| k * 4).collect();
    assert_eq!(
        offsets, expected,
        "{label}: expected bounded CBV heap offsets {expected:?}, got {offsets:?}; all bindings: {:?}",
        out.bindings
    );
}

// ---------------------------------------------------------------------------
// Gap 1: `m0` Read-Modify-Write Constant Tracking
// ---------------------------------------------------------------------------

#[test]
fn s91_gap1_m0_rmw_sop2_sop1_and_writelane_spill_resolve() {
    let mut w = Vec::new();
    // 1. `s_add_u32 m0, m0, 32` RMW: 32 + 32 = 64 -> Table(s4, 64)
    w.push(enc_sop1(0x03, 124, 128 + 32)); // s_mov_b32 m0, 32
    w.push(enc_sop2(0x00, 124, 124, 128 + 32)); // s_add_u32 m0, m0, 32
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 124, 0, false, false));

    // 2. `s_andn2_b32 m0, m0, 0x80` on 0xE0 -> 0x60 = 96 -> Table(s4, 96)
    w.push(enc_sop1(0x03, 124, 255));
    w.push(0xE0);
    w.push(enc_sop2(0x14, 124, 124, 255));
    w.push(0x80);
    w.extend_from_slice(&enc_smem(0x02, 20, 4 / 2, 124, 0, false, false));

    // 3. `s_pack_ll_b32_b16` + `s_max_u32` + `s_lshl_b32` on `m0`: max(32, 64) << 1 = 128 -> Table(s4, 128)
    w.push(enc_sop1(0x03, 124, 128 + 32));
    w.push(enc_sop2(0x32, 124, 124, 128)); // pack_ll(32, 0) = 32
    w.push(enc_sop2(0x09, 124, 124, 128 + 64)); // max_u32(32, 64) = 64
    w.push(enc_sop2(0x1E, 124, 124, 128 + 1)); // 64 << 1 = 128
    w.extend_from_slice(&enc_smem(0x02, 24, 4 / 2, 124, 0, false, false));

    // 4. `s_bfe_u32 m0, m0, (8<<16)|4` on 0x0C00 -> 0xC0 = 192 -> Table(s4, 192)
    w.push(enc_sop1(0x03, 124, 255));
    w.push(0x0000_0C00);
    w.push(enc_sop2(0x27, 124, 124, 255));
    w.push((8u32 << 16) | 4);
    w.extend_from_slice(&enc_smem(0x02, 28, 4 / 2, 124, 0, false, false));

    // 5. `s_pack_hh_b32_b16 m0, m0, 0` on 0x00E0_0000 -> 0xE0 = 224 -> Table(s4, 224)
    w.push(enc_sop1(0x03, 124, 255));
    w.push(0x00E0_0000);
    w.push(enc_sop2(0x34, 124, 124, 128));
    w.extend_from_slice(&enc_smem(0x02, 32, 4 / 2, 124, 0, false, false));

    // 6. SOP1 reading `m0`: `s_mov_b32 m0, -32; s_abs_i32 s12, m0` -> 32 -> Table(s4, 32)
    w.push(enc_sopk(0x00, 124, (-32i16) as u16));
    w.push(enc_sop1(0x34, 12, 124)); // s_abs_i32 s12, m0 -> 32
    w.extend_from_slice(&enc_smem(0x02, 36, 4 / 2, 12, 0, false, false));

    // 7. `v_writelane_b32` reading `m0` as `src0`: `m0 = 160` -> spill to v10[0] -> reload s14 -> Table(s4, 160)
    w.push(enc_sopk(0x00, 124, 160));
    w.extend_from_slice(&enc_vop3(0x361, 10, 124, 128 + 0, 0, false, 0, 0, 0));
    w.extend_from_slice(&enc_vop3(0x360, 14, 256 + 10, 128 + 0, 0, false, 0, 0, 0));
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 14, 0, false, false));

    // Consume all 7 V#s via MUBUF loads/store.
    for (idx, reg) in [16u8, 20, 24, 28, 32, 36].into_iter().enumerate() {
        w.extend_from_slice(&enc_mubuf(
            0x0C,
            0,
            false,
            false,
            false,
            0,
            1 + idx as u8,
            reg / 4,
            128,
        ));
    }
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 1, 40 / 4, 128));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert_all_bindings_resolved(&out, "Gap 1 m0 RMW + writelane spill");
    let sources: Vec<WgslBindingSource> = out.bindings.iter().filter_map(|b| b.source).collect();
    for off in [32u32, 64, 96, 128, 160, 192, 224] {
        assert!(
            sources.contains(&WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off,
            }),
            "expected Table(s4, {off}) in {sources:?}"
        );
    }
}

#[test]
fn s91_gap1_operand_u32_bound_reads_m0_const() {
    // `m0 = 3` -> `s_min_u32 s10, s20, m0` bounds `s10 < 4` via `operand_u32_bound` reading `m0`.
    let out = run_bounded_index_probe(|w| {
        w.push(enc_sop1(0x03, 124, 128 + 3)); // s_mov_b32 m0, 3
        w.push(enc_sop2(0x07, 10, 20, 124)); // s_min_u32 s10, s20, m0 -> bound 4
    });
    assert_exact_bounded_heap_offsets(&out, 4, 4, "s_min_u32 with m0=3");
}

// ---------------------------------------------------------------------------
// Gap 2: Sound Upper-Bound (`bounded_sgprs`, 1..=8) Propagation
// ---------------------------------------------------------------------------

#[test]
fn s91_gap2_sop2_upper_bound_propagation() {
    // 1. `s_andn2_b32 s10, s20, !3` => `x & 3 < 4`
    let out_andn2 = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x14, 10, 20, 255));
        w.push(!3u32);
    });
    assert_exact_bounded_heap_offsets(&out_andn2, 4, 4, "s_andn2_b32 mask !3");

    // 2. `s_lshr_b32 s10, s20, 30` (unconditional < 4) then `s_ashr_i32 s10, s10, 1` (< 2)
    let out_shr = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x20, 10, 20, 128 + 30)); // s_lshr_b32 -> bound 4
        w.push(enc_sop2(0x22, 10, 10, 128 + 1)); // s_ashr_i32 -> bound 2
    });
    assert_exact_bounded_heap_offsets(&out_shr, 4, 2, "s_lshr_b32(30) + s_ashr_i32(1)");

    // 3. `s_add_u32` (bound 2 + bound 3 -> bound 4) + `s_sub_u32(..., 0)` (preserves bound 4)
    let out_add_sub = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x0E, 14, 20, 128 + 1)); // s14 < 2
        w.push(enc_sop2(0x0E, 15, 21, 128 + 3)); // s15 < 4 -> clamp to <= 2 via s_min_u32
        w.push(enc_sop2(0x07, 15, 15, 128 + 2)); // s15 < 3
        w.push(enc_sop2(0x00, 10, 14, 15)); // s10 < 2 + 3 - 1 = 4
        w.push(enc_sop2(0x01, 10, 10, 128 + 0)); // s_sub_u32 s10, s10, 0 -> preserves 4
    });
    assert_exact_bounded_heap_offsets(&out_add_sub, 4, 4, "s_add_u32 + s_sub_u32(0)");

    // 4. `s_or_b32` (bound 2 | bound 2 -> bound 3) + `s_max_u32` (max(bound 3, bound 5) -> bound 5)
    let out_or_max = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x0E, 14, 20, 128 + 1)); // s14 < 2
        w.push(enc_sop2(0x0E, 15, 21, 128 + 1)); // s15 < 2
        w.push(enc_sop2(0x10, 10, 14, 15)); // s_or_b32 -> bound 3
        w.push(enc_sop2(0x07, 15, 21, 128 + 4)); // s15 < 5
        w.push(enc_sop2(0x09, 10, 10, 15)); // s_max_u32 -> bound 5
    });
    assert_exact_bounded_heap_offsets(&out_or_max, 4, 5, "s_or_b32 + s_max_u32");

    // 5. `s_lshl_b32` (bound 3 << 1 -> max 4 -> bound 5)
    let out_lshl = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x07, 14, 20, 128 + 2)); // s14 < 3
        w.push(enc_sop2(0x1E, 10, 14, 128 + 1)); // s10 <= 4 -> bound 5
    });
    assert_exact_bounded_heap_offsets(&out_lshl, 4, 5, "s_lshl_b32");

    // 6. `s_mul_i32` (bound 3 * bound 3 -> max 4 -> bound 5)
    let out_mul = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x07, 14, 20, 128 + 2)); // s14 < 3
        w.push(enc_sop2(0x07, 15, 21, 128 + 2)); // s15 < 3
        w.push(enc_sop2(0x26, 10, 14, 15)); // s10 <= 4 -> bound 5
    });
    assert_exact_bounded_heap_offsets(&out_mul, 4, 5, "s_mul_i32");

    // 7. `s_lshl1_add_u32` ((bound 3 << 1) + bound 2 -> max 5 -> bound 6)
    let out_lshl_add = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x07, 14, 20, 128 + 2)); // s14 < 3
        w.push(enc_sop2(0x0E, 15, 21, 128 + 1)); // s15 < 2
        w.push(enc_sop2(0x2E, 10, 14, 15)); // (s14 << 1) + s15 <= 5 -> bound 6
    });
    assert_exact_bounded_heap_offsets(&out_lshl_add, 4, 6, "s_lshl1_add_u32");
}

#[test]
fn s91_gap2_sop1_and_sopk_upper_bound_propagation() {
    // 1. SOP1 chain: `s_movrels_b32` -> `s_bitset0_b32` -> `s_sext_i32_i8` -> `s_sext_i32_i16` -> `s_abs_i32`
    let out_sop1 = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x0E, 23, 20, 128 + 3)); // s23 < 4
        w.push(enc_sop1(0x03, 124, 128 + 1)); // m0 = 1 -> s[22 + 1] = s23
        w.push(enc_sop1(0x2E, 10, 22)); // s_movrels_b32 s10, s22 -> bound 4
        w.push(enc_sop1(0x1B, 10, 128 + 0)); // s_bitset0_b32 s10, 0 -> preserves 4
        w.push(enc_sop1(0x19, 10, 10)); // s_sext_i32_i8 -> preserves 4
        w.push(enc_sop1(0x1A, 10, 10)); // s_sext_i32_i16 -> preserves 4
        w.push(enc_sop1(0x34, 10, 10)); // s_abs_i32 -> preserves 4
    });
    assert_exact_bounded_heap_offsets(&out_sop1, 4, 4, "SOP1 bound preservation chain");

    // 2. SOPK chain: `s_and_b32(1)` (bound 2) -> `s_cmovk_i32(2)` (max(2,3)=3)
    //    -> `s_addk_i32(1)` (bound 4) -> `s_mulk_i32(2)` (max 6 -> bound 7)
    let out_sopk = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x0E, 10, 20, 128 + 1)); // s10 < 2
        w.push(enc_sopc(0x06, 21, 128)); // s_cmp_eq_u32 s21, 0
        w.push(enc_sopk(0x02, 10, 2)); // s_cmovk_i32 s10, 2 -> bound 3
        w.push(enc_sopk(0x0F, 10, 1)); // s_addk_i32 s10, 1 -> bound 4
        w.push(enc_sopk(0x10, 10, 2)); // s_mulk_i32 s10, 2 -> max 6 -> bound 7
    });
    assert_exact_bounded_heap_offsets(&out_sopk, 4, 7, "SOPK cmovk+addk+mulk chain");

    // 3. Soundness check: `s_addk_i32` exceeding MAX_BOUNDED_CBV_HEAP_ELEMS (8) must clear bound to 0.
    let out_overflow = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x0E, 10, 20, 128 + 7)); // s10 < 8
        w.push(enc_sopk(0x0F, 10, 2)); // 8 + 2 = 10 > 8 -> MUST clear bound!
    });
    assert!(
        out_overflow
            .bindings
            .iter()
            .any(|b| b.source.is_none()),
        "overflowing s_addk_i32 must clear bounded_sgprs instead of fabricating a bound: {:?}",
        out_overflow.bindings
    );
}

// ---------------------------------------------------------------------------
// Gap 3: Bounded CBV Indexing on 64-Bit `s_load_dword` & Read-Only `MUBUF` Loads
// ---------------------------------------------------------------------------

#[test]
fn s91_gap3_sload_dword_bounded_cbv_and_readonly_mubuf_dispatch() {
    // 1. Compute read-only `MUBUF` load (`buffer_load_dword`) with 64-bit `s_load_dword`
    //    using `BoundedByteOffset` (`s_and_b32 s10, s20, 3; s_lshl_b32 s11, s10, 2`).
    let mut w1 = Vec::new();
    w1.push(enc_sop2(0x26, 20, 8, 9)); // runtime Unknown s20
    w1.push(enc_sop2(0x0E, 10, 20, 128 + 3)); // s10 < 4
    w1.push(enc_sop2(0x1E, 11, 10, 128 + 2)); // s11 = BoundedByteOffset(s10, max=4)
    w1.extend_from_slice(&enc_smem(0x00, 12, 4 / 2, 11, 0, false, false)); // s_load_dword s12, s[4:5], s11
    w1.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5
    w1.extend_from_slice(&enc_smem(0x02, 16, 6 / 2, 12, 0, false, false)); // s_load_dwordx4 s[16:19], s[6:7], s12
    w1.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 16 / 4, 128)); // buffer_load_dword (read-only)
    w1.push(enc_sopp(0x01, 0));
    let out1 = translate_compute_validated(&w1);
    assert_exact_bounded_heap_offsets(&out1, 4, 4, "Compute read-only MUBUF BoundedCbvDword");

    // 2. Compute read-only `MUBUF` load with 64-bit `s_load_dword` using `ScaledUserSgpr { stride: 4 }`
    //    and CFG-bounded `user_sgpr` (`s_cmp_lt_u32 s8, 3; s_cbranch_scc0 exit`).
    let mut w2 = Vec::new();
    w2.push(enc_sopc(0x0A, 8, 128 + 3)); // s_cmp_lt_u32 s8, 3
    let branch_idx = w2.len();
    w2.push(enc_sopp(0x04, 0)); // placeholder s_cbranch_scc0 exit
    let body_start = w2.len();
    w2.push(enc_sop2(0x1E, 11, 8, 128 + 2)); // s11 = ScaledUserSgpr(s8, stride=4)
    w2.extend_from_slice(&enc_smem(0x00, 12, 4 / 2, 11, 0, false, false)); // s_load_dword s12, s[4:5], s11
    w2.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5
    w2.extend_from_slice(&enc_smem(0x02, 16, 6 / 2, 12, 0, false, false)); // s_load_dwordx4 s[16:19], s[6:7], s12
    w2.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 16 / 4, 128)); // buffer_load_dword
    let body_words = w2.len() - body_start;
    w2[branch_idx] = enc_sopp(0x04, body_words as u16);
    w2.push(enc_sopp(0x01, 0));
    let out2 = translate_compute_validated(&w2);
    assert_exact_bounded_heap_offsets(&out2, 4, 3, "Compute s_load_dword ScaledUserSgpr bounded");

    // 3. Compute read-only `MUBUF` load with `CbvIndexedHeapDescChoice` (`s_cselect_b32`).
    let mut w3 = Vec::new();
    w3.extend_from_slice(&enc_smem(0x01, 10, 4 / 2, 0x7D, 0, false, false)); // s_load_dwordx2 s[10:11], s[4:5], 0
    w3.push(enc_sopc(0x06, 8, 128)); // s_cmp_eq_u32 s8, 0
    w3.push(enc_sop2(0x0A, 12, 10, 11)); // s_cselect_b32 s12, s10, s11 -> CbvDwordChoice
    w3.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5 -> ScaledCbvDwordChoice
    w3.extend_from_slice(&enc_smem(0x02, 16, 6 / 2, 12, 0, false, false)); // s_load_dwordx4 s[16:19], s[6:7], s12
    w3.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 16 / 4, 128)); // buffer_load_dword
    w3.push(enc_sopp(0x01, 0));
    let out3 = translate_compute_validated(&w3);
    assert_exact_bounded_heap_offsets(&out3, 4, 2, "Compute read-only MUBUF CbvIndexedHeapDescChoice");

    // 4. Vertex stage read-only `MUBUF` loads for BOTH `BoundedCbvIndexedHeapDesc` and
    //    `CbvIndexedHeapDescChoice` (user SGPRs start at s8 in Vertex stage).
    let mut w4 = Vec::new();
    // 4a. BoundedCbvIndexedHeapDesc (3 arms from CBV s[8:9])
    w4.push(enc_sop2(0x07, 14, 12, 128 + 2)); // s14 < 3
    w4.push(enc_sop2(0x1E, 15, 14, 128 + 2)); // s15 = s14 << 2
    w4.extend_from_slice(&enc_smem(0x00, 16, 8 / 2, 15, 0, false, false)); // s_load_dword s16, s[8:9], s15
    w4.push(enc_sop2(0x1E, 16, 16, 128 + 5)); // s_lshl_b32 s16, s16, 5
    w4.extend_from_slice(&enc_smem(0x02, 20, 10 / 2, 16, 0, false, false)); // s_load_dwordx4 s[20:23], s[10:11], s16
    w4.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 1, 20 / 4, 128)); // buffer_load_dword v1
    // 4b. CbvIndexedHeapDescChoice (2 arms from CBV s[8:9] at offsets 16 and 20)
    // Derive runtime selector `s13` from `@builtin(vertex_index)` (`v0`) via `v_readfirstlane_b32`
    // so `s13 == 0` stays runtime-dynamic and neither arm can constant-fold away.
    w4.extend_from_slice(&enc_smem(0x01, 16, 8 / 2, 0x7D, 16, false, false)); // s_load_dwordx2 s[16:17], s[8:9], 16
    w4.push(enc_vop1(0x02, 13, 256)); // v_readfirstlane_b32 s13, v0 (vertex_index)
    w4.push(enc_sopc(0x06, 13, 128)); // s_cmp_eq_u32 s13, 0
    w4.push(enc_sop2(0x0A, 18, 16, 17)); // s_cselect_b32 s18, s16, s17
    w4.push(enc_sop2(0x1E, 18, 18, 128 + 5)); // s_lshl_b32 s18, s18, 5
    w4.extend_from_slice(&enc_smem(0x02, 24, 10 / 2, 18, 0, false, false)); // s_load_dwordx4 s[24:27], s[10:11], s18
    w4.extend_from_slice(&enc_mubuf(0x0C, 0, false, false, false, 0, 2, 24 / 4, 128)); // buffer_load_dword v2
    w4.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 1, 2])); // exp pos0, v1, v2, v1, v2 done
    w4.push(enc_sopp(0x01, 0));

    let out4 = translate_validated(&w4, Rdna2StageOverride::Vertex);
    assert_eq!(out4.stage, ShaderStage::Vertex);
    assert!(
        out4.vertex_inputs.is_empty(),
        "dispatched MUBUF storage loads in VS must not be misclassified as IA vertex fetches: {:?}",
        out4.vertex_inputs
    );
    assert!(
        out4.bindings.iter().all(|b| b.kind != "storage"),
        "vertex shader must only declare read-only storage buffers: {:?}",
        out4.bindings
    );
    assert_all_bindings_resolved(&out4, "VS read-only MUBUF bounded + 2-way dispatches");
    let mut vs_offsets: Vec<u32> = out4
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::CbvIndexedResourceHeap(h))
                if h.cbv == CbvRefSource::RootDescriptor { user_sgpr: 8 } =>
            {
                Some(h.byte_offset)
            }
            _ => None,
        })
        .collect();
    vs_offsets.sort_unstable();
    assert_eq!(
        vs_offsets,
        vec![0, 4, 8, 16, 20],
        "VS read-only MUBUF bounded + 2-way dispatches must emit exact CBV offsets: {:?}",
        out4.bindings
    );
}

// ---------------------------------------------------------------------------
// Gap 4: 64-Bit `s_bfe_u64` / `s_lshr_b64` / `s_lshl_b64` & 64-Bit Bounds
// ---------------------------------------------------------------------------

#[test]
fn s91_gap4_64bit_bfe_lshr_lshl_origin_tracking() {
    let mut w = Vec::new();
    // Load CBV dword pair `s[10:11]` from root CBV `s[4:5]` (byte_offset 0 and 4; `s11` is NON-ZERO!).
    w.extend_from_slice(&enc_smem(0x01, 10, 4 / 2, 0x7D, 0, false, false));

    // 1. `s_bfe_u64` with `off=4, width=12` (`off < 32 && width <= 32 - off`) while `s11` is NON-ZERO:
    //    must extract from `s10` (`byte_offset: 0, bit_offset: 4, mask: 0xFFF`).
    w.push(enc_sop2(0x29, 12, 10, 255));
    w.push((12u32 << 16) | 4);
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5));
    w.extend_from_slice(&enc_smem(0x02, 16, 6 / 2, 12, 0, false, false));

    // 2. `s_bfe_u64` with `off=36, width=8` (`32 <= off < 64`):
    //    must extract from `s11` (`byte_offset: 4, bit_offset: 4, mask: 0xFF`).
    w.push(enc_sop2(0x29, 12, 10, 255));
    w.push((8u32 << 16) | 36);
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5));
    w.extend_from_slice(&enc_smem(0x02, 20, 6 / 2, 12, 0, false, false));

    // 3. `s_lshr_b64` with `sh=40` (`33 <= sh < 64`):
    //    must extract `s11 >> 8` (`byte_offset: 4, bit_offset: 8, mask: 0x00FF_FFFF`).
    w.push(enc_sop2(0x21, 12, 10, 128 + 40));
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5));
    w.extend_from_slice(&enc_smem(0x02, 24, 6 / 2, 12, 0, false, false));

    // 4. `s_lshl_b64` with `sh=32` moves `s10` to `hi`, then `s_lshr_b64` with `sh=32` restores it!
    w.push(enc_sop2(0x1F, 12, 10, 128 + 32)); // s[12:13] = (0, s10)
    w.push(enc_sop2(0x21, 12, 12, 128 + 32)); // s[12:13] = (s10, 0)
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5));
    w.extend_from_slice(&enc_smem(0x02, 28, 6 / 2, 12, 0, false, false));

    // 5. `s_lshl_b64` with `sh=4` on masked `s14` (`mask = 0xFF`, `s15 = 0`) proves `hi == 0`,
    //    allowing `s_lshr_b64` by `4` to recover `CbvDword(byte_offset: 8, mask: 0xFF)`!
    w.extend_from_slice(&enc_smem(0x00, 14, 4 / 2, 0x7D, 8, false, false)); // s14 = CBV[8]
    w.push(enc_sop2(0x0E, 14, 14, 255));
    w.push(0xFF);
    w.push(enc_sop1(0x03, 15, 128 + 0)); // s15 = 0
    w.push(enc_sop2(0x1F, 12, 14, 128 + 4)); // hi proven 0 since (0xFF >> 28) == 0
    w.push(enc_sop2(0x21, 12, 12, 128 + 4)); // requires is_const_zero(s13) -> recovers s14!
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5));
    w.extend_from_slice(&enc_smem(0x02, 32, 6 / 2, 12, 0, false, false));

    for (idx, reg) in [16u8, 20, 24, 28, 32].into_iter().enumerate() {
        w.extend_from_slice(&enc_mubuf(
            0x0C,
            0,
            false,
            false,
            false,
            0,
            1 + idx as u8,
            reg / 4,
            128,
        ));
    }
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert_all_bindings_resolved(&out, "Gap 4 64-bit bfe/lshr/lshl origin tracking");
    let sources: Vec<WgslBindingSource> = out.bindings.iter().filter_map(|b| b.source).collect();
    let expected = [
        CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 0,
            shift: 5,
            bit_offset: 4,
            mask: 0xFFF,
            stride: 32,
            index_offset: None,
        },
        CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 4,
            shift: 5,
            bit_offset: 4,
            mask: 0xFF,
            stride: 32,
            index_offset: None,
        },
        CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 4,
            shift: 5,
            bit_offset: 8,
            mask: 0x00FF_FFFF,
            stride: 32,
            index_offset: None,
        },
        CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 0,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        },
        CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 8,
            shift: 5,
            bit_offset: 0,
            mask: 0xFF,
            stride: 32,
            index_offset: None,
        },
    ];
    for exp in expected {
        assert!(
            sources.contains(&WgslBindingSource::CbvIndexedResourceHeap(exp)),
            "expected {exp:?} in {sources:?}"
        );
    }
}

#[test]
fn s91_gap4_64bit_bounded_sgprs_propagation() {
    // 1. `s_bfe_u64` with `width = 2` (at `off = 35`) -> bound `4` on `s10`
    let out_bfe64 = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x29, 10, 20, 255));
        w.push((2u32 << 16) | 35);
    });
    assert_exact_bounded_heap_offsets(&out_bfe64, 4, 4, "s_bfe_u64 width=2");

    // 2. `s_lshr_b64` with `sh = 62` -> unconditional bound `4` on `s10`
    let out_lshr64 = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x21, 10, 20, 128 + 62));
    });
    assert_exact_bounded_heap_offsets(&out_lshr64, 4, 4, "s_lshr_b64 sh=62");

    // 3. `s_and_b64` with inline constant `3` -> bound `4` on `s10`
    let out_and64 = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x0F, 10, 20, 128 + 3));
    });
    assert_exact_bounded_heap_offsets(&out_and64, 4, 4, "s_and_b64 with 3");

    // 4. `s_andn2_b64` with `(!3, !0)` -> bound `4` on `s10`
    let out_andn2_64 = run_bounded_index_probe(|w| {
        w.push(enc_sop1(0x03, 14, 255));
        w.push(!3u32);
        w.push(enc_sop1(0x03, 15, 193)); // -1 (0xFFFF_FFFF)
        w.push(enc_sop2(0x15, 10, 20, 14)); // s[10:11] = s[20:21] & !s[14:15]
    });
    assert_exact_bounded_heap_offsets(&out_andn2_64, 4, 4, "s_andn2_b64 with (!3, -1)");

    // 5. `s_cselect_b64` between bound 2 and bound 5 -> bound 5 on `s10`
    let out_csel64 = run_bounded_index_probe(|w| {
        w.push(enc_sop2(0x0F, 14, 20, 128 + 1)); // s14 < 2
        w.push(enc_sop2(0x07, 16, 21, 128 + 4)); // s16 < 5
        w.push(enc_sop1(0x03, 17, 128 + 0));
        w.push(enc_sopc(0x06, 20, 128)); // s_cmp_eq_u32 s20, 0
        w.push(enc_sop2(0x0B, 10, 14, 16)); // s_cselect_b64 s[10:11], s[14:15], s[16:17] -> bound 5
    });
    assert_exact_bounded_heap_offsets(&out_csel64, 4, 5, "s_cselect_b64 bound 2 vs 5");
}
