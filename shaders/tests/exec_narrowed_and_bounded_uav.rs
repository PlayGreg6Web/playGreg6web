//! Integration tests for P0 shader binding resolution fixes (Refs #663, #2419):
//! 1. `exec_narrowed`: predicated `s_andn2_b32 exec_lo` + `v_mov_b32 v8, -1` + `s_mov_b32 exec_lo, sSaved`
//!    must NOT falsely constant-fold `v_readfirstlane_b32 s25, v8` -> `s_and_b32 0x3fff` -> `s_mulk_i32 116`
//!    to `1900428`, must preserve lane/dynamic provenance, and must never emit bogus `byte_offset > 1M`
//!    static `cbv_indexed_resource_heap` bindings.
//! 2. `ExeczScratch` VGPR merge: `v_lshlrev_b32 v8, 2, v8` inside `s_cbranch_execz` must NOT leak
//!    `shift=2` into a subsequent `s_lshl_b32 << 5` (`stride=128 > 64`).
//! 3. `BoundedCbvIndexedHeapDesc`: `CbvDword` + `sgpr_bound`, in-place `s_lshl_b32 sR, sR, 2` (`idx >> 2`),
//!    signed `s_cmp_lt_i32` negative-index safety, and read-only `image_load` alongside writable `image_store`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, Rdna2StageOverride,
    Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource, translate_rdna2_to_wgsl,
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
    (0b1011_1111_0u32 << 23) | (u32::from(op & 0x7F) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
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

fn enc_sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16 as u16)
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

fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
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

fn translate_compute(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("translation must succeed");
    assert!(out.naga_validated, "Naga failed:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

fn translate_pixel(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        },
    )
    .expect("translation must succeed");
    assert!(out.naga_validated, "Naga failed:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

#[test]
fn exec_narrowed_predicated_v_mov_sentinel_preserves_lane_provenance_and_blocks_bogus_static_offset() {
    // Reproduces the 254/400 large 3D compute shader pattern:
    //   1) Load table V# into s[32:35] from s[4:5] + 0x0, and table UAV into s[64:71] from s[4:5] + 0x40.
    //   2) Predicated if/else:
    //        s_and_saveexec_b32 s20, vcc_lo     // saves full EXEC in s20, sets exec_narrowed = true
    //        v_add_nc_u32 v8, v0, 1             // active lanes write per-lane v8 (Unknown)
    //        s_andn2_b32 exec_lo, s20, exec_lo  // flip to inactive lanes (exec_narrowed stays true)
    //        v_mov_b32 v8, -1                   // sentinel ONLY on inactive lanes! MUST NOT overwrite Unknown!
    //        s_mov_b32 exec_lo, s20             // restore full EXEC (exec_narrowed = false)
    //   3) Downstream waterfall:
    //        v_readfirstlane_b32 s25, v8        // MUST be LaneIndex, NOT ConstImmediate(-1)
    //        s_and_b32 s25, s25, 0x3fff
    //        s_mulk_i32 s25, 116                // MUST NOT constant-fold to 1900428!
    //      Path A (direct at s25 + 60):
    //        s_buffer_load_dword s26, s[32:35], s25, 0x3c -> << 5 -> s_load_dwordx8 -> image_load
    //      Path B (indirect dword -> & -4 -> x4 -> << 5):
    //        s_buffer_load_dword s28, s[32:35], s25, 0x40 -> s_and_b32 -4 -> s_buffer_load_dwordx4 -> << 5 -> s_load_dwordx8 -> image_load
    //   4) After full EXEC restore (`s_mov_b32 exec_lo, s20`), a subsequent uniform SGPR spill
    //      `v_mov_b32 v8, s64` + `v_readfirstlane_b32 s64, v8` MUST still restore the static Table UAV!
    let mut words = Vec::new();
    // s[32:35] = s_load_dwordx4 s[4:5], 0x0 (CBV V#)
    words.extend_from_slice(&enc_smem(0x02, 32, 2, 0x7D, 0x0));
    // s[64:71] = s_load_dwordx8 s[4:5], 0x40 (static UAV T#)
    words.extend_from_slice(&enc_smem(0x03, 64, 2, 0x7D, 0x40));

    // Straight-line predicated if/else flipping EXEC to inactive lanes
    words.push(enc_sop1(0x3C, 20, 106)); // s_and_saveexec_b32 s20, vcc_lo
    words.push(enc_vop2(0x25, 8, 0, 128 + 1)); // v_add_nc_u32 v8, 1, v0 -> Unknown
    words.push(enc_sop2(0x14, 126, 20, 126)); // s_andn2_b32 exec_lo, s20, exec_lo
    words.push(enc_vop1(0x01, 8, 193)); // v_mov_b32 v8, -1 (inactive lanes only!)
    words.push(enc_sop1(0x03, 126, 20)); // s_mov_b32 exec_lo, s20 (full EXEC restored)

    // Waterfall readfirstlane + mask + struct stride 116
    words.push(enc_vop1(0x02, 25, 256 + 8)); // v_readfirstlane_b32 s25, v8
    words.push(enc_sop2(0x0E, 25, 25, 255)); // s_and_b32 s25, s25, 0x3fff
    words.push(0x3FFF);
    words.push(enc_sopk(0x10, 25, 116)); // s_mulk_i32 s25, 116

    // Path A: direct s_buffer_load_dword at s25 + 0x3c (60) -> << 5 -> s_load_dwordx8 -> image_load
    words.extend_from_slice(&enc_smem(0x08, 26, 16, 25, 0x3C)); // s26 = cbv[s25 + 60]
    words.push(enc_sop2(0x1E, 26, 26, 128 + 5)); // s26 <<= 5
    words.extend_from_slice(&enc_smem(0x03, 40, 3, 26, 0x0)); // s[40:47] = heap(s[6:7])[s26]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 10, 10, 0)); // image_load v[10:13], v0, s[40:47]

    // Path B: s_buffer_load_dword at s25 + 0x40 -> & -4 -> s_buffer_load_dwordx4 -> << 5 -> s_load_dwordx8 -> image_load
    words.extend_from_slice(&enc_smem(0x08, 28, 16, 25, 0x40)); // s28 = cbv[s25 + 64]
    words.push(enc_sop2(0x0E, 28, 28, 196)); // s_and_b32 s28, s28, -4
    words.extend_from_slice(&enc_smem(0x0A, 28, 16, 28, 0x0)); // s[28:31] = cbv[s28]
    words.push(enc_sop2(0x1E, 28, 28, 128 + 5)); // s28 <<= 5
    words.extend_from_slice(&enc_smem(0x03, 48, 3, 28, 0x0)); // s[48:55] = heap(s[6:7])[s28]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 14, 12, 0)); // image_load v[14:17], v0, s[48:55]

    // Post-restore uniform spill of s64 into v8 and read back (verifies full EXEC restore cleared exec_narrowed)
    words.push(enc_vop1(0x01, 8, 64)); // v_mov_b32 v8, s64
    words.push(enc_vop1(0x02, 64, 256 + 8)); // v_readfirstlane_b32 s64, v8
    words.push(enc_vop2(0x03, 10, 14, 256 + 10)); // v_add_f32 v10, v10, v14
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 10, 16, 0)); // image_store v[10:13], v0, s[64:71]
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);

    // 1. ZERO unresolved bindings!
    let unresolved: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.source.is_none())
        .map(|b| (&b.name, &b.kind, &b.unresolved_reason))
        .collect();
    assert!(
        unresolved.is_empty(),
        "expected 0 unresolved bindings after exec_narrowed fix, got {unresolved:?}\nWGSL:\n{}",
        out.wgsl
    );

    // 2. NEVER emit any bogus static CbvIndexedResourceHeap with byte_offset > 1_000_000 (e.g. 1_900_488)!
    for b in &out.bindings {
        if let Some(WgslBindingSource::CbvIndexedResourceHeap(h)) = b.source {
            assert!(
                h.byte_offset < 1_000_000,
                "bogus constant-folded byte_offset {} on binding {}: {:?}",
                h.byte_offset,
                b.name,
                b.source
            );
        }
    }

    // 3. Both texture loads resolve as LaneIndexedResourceHeap (stride 32, shift 5).
    assert!(
        out.bindings.iter().any(|b| {
            b.kind == "texture_2d"
                && matches!(
                    b.source,
                    Some(WgslBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
                        shift: 5,
                        stride: 32,
                        ..
                    }))
                )
        }),
        "expected LaneIndexedResourceHeap texture binding, got: {:?}",
        out.bindings
    );

    // 4. Post-restore uniform VGPR spill preserved static Table(s4, 0x40) on the storage-texture UAV.
    assert!(
        out.bindings.iter().any(|b| {
            b.kind == "storage-texture"
                && b.source
                    == Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 0x40,
                    })
        }),
        "expected post-restore uniform VGPR spill to preserve Table(4, 0x40), got: {:?}",
        out.bindings
    );
}

#[test]
fn execz_scratch_vgpr_merge_does_not_leak_scaled_lane_index_shift() {
    // Reproduces the pixel P6 (0xc89e4427d37e9927) ExeczScratch stale-stride leak:
    //   - `v8` holds per-lane `Unknown` before `s_cbranch_execz L_MERGE`.
    //   - Inside the guarded block, `v_lshlrev_b32 v8, 2, v8` sets `ScaledLaneIndex(shift=2)`.
    //   - At `L_MERGE`, `ExeczScratch` merges with `ScaledLaneIndex(shift=2)`: MUST drop to `Unknown`,
    //     NOT preserve `shift=2`!
    //   - Downstream, `v_readfirstlane_b32 s10, v8` -> `s_lshl_b32 s10, s10, 5` -> `s_load_dwordx8`
    //     -> `image_load` must see `shift=5, stride=32` (NOT `shift=7, stride=128 > 64`)!
    let mut words = Vec::new();
    words.push(enc_vop2(0x25, 8, 0, 128 + 3)); // v_add_nc_u32 v8, 3, v0 (Unknown)
    let br_idx = words.len();
    words.push(0); // s_cbranch_execz L_MERGE
    words.push(enc_vop2(0x1A, 8, 8, 128 + 2)); // v_lshlrev_b32 v8, 2, v8 (ScaledLaneIndex shift=2)
    let merge_off = words.len() * 4;
    words[br_idx] = enc_sopp(0x08, branch_simm(br_idx * 4, merge_off));

    words.push(enc_vop1(0x02, 10, 256 + 8)); // v_readfirstlane_b32 s10, v8
    words.push(enc_sop2(0x1E, 10, 10, 128 + 5)); // s_lshl_b32 s10, s10, 5
    words.extend_from_slice(&enc_smem(0x03, 40, 4, 10, 0x0)); // s[40:47] = heap(s[8:9])[s10]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 10, 10, 0)); // image_load v[10:13], v0, s[40:47]
    // Export MRT0
    words.push(0xF800_080F); // exp mrt0 v10, v11, v12, v13 done
    words.push(10 | (11 << 8) | (12 << 16) | (13 << 24));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_pixel(&words);

    let unresolved: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.source.is_none())
        .map(|b| (&b.name, &b.kind, &b.unresolved_reason))
        .collect();
    assert!(
        unresolved.is_empty(),
        "ExeczScratch VGPR merge leaked stale shift=2 into stride=128: unresolved={unresolved:?}\nWGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.kind == "texture_2d"
                && matches!(
                    b.source,
                    Some(WgslBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
                        shift: 5,
                        stride: 32,
                        ..
                    }))
                )
        }),
        "expected shift=5, stride=32 LaneIndexedResourceHeap texture, got: {:?}",
        out.bindings
    );
}

#[test]
fn bounded_cbv_indexed_uav_store_and_ro_image_load_with_cbv_dword_inplace_shift_and_signed_cmp() {
    // Models the 6-element bounded mip/cascade compute shaders (0xa2e702020a793971 / 0xe4483ded35f2821c):
    //   - Guard 1: index SGPRs `s12` and `s9` are `CbvDword` loaded from a CBV (NOT only `Unknown`).
    //   - Guard 2: in-place `s_lshl_b32 s12, s12, 2` / `s_lshl_b32 s9, s9, 2` (`*sdst == *ssrc0`)
    //     guarded by signed `s_cmp_lt_i32 sR, 6` + `s_cbranch_scc0` -> WGSL switch shifts `>> 2u`
    //     and handles negative `i32` (e.g. `-1` -> `0xFFFF_FFFCu >> 2u = 0x3FFF_FFFFu`) via `default:`.
    //   - Guard 3: lowers BOTH read-only `image_load` (6 `texture_2d` bindings) AND writable
    //     `image_store` (6 `storage-texture` bindings) via `BoundedCbvIndexedHeapDesc`.
    let mut words = Vec::new();
    // s[20:23] = s_load_dwordx4 s[4:5], 0x20 (CBV holding dynamic indices s12 and s9)
    words.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x20));
    // s12 = s_buffer_load_dword s[20:23], 0x0 (CbvDword)
    words.extend_from_slice(&enc_smem(0x08, 12, 10, 0x7D, 0x0));
    // s9  = s_buffer_load_dword s[20:23], 0x4 (CbvDword)
    words.extend_from_slice(&enc_smem(0x08, 9, 10, 0x7D, 0x4));

    // --- Read-only bounded image_load (6 elements, signed s_cmp_lt_i32, in-place << 2) ---
    words.push(enc_sopc(0x04, 12, 128 + 6)); // s_cmp_lt_i32 s12, 6
    let br_ro = words.len();
    words.push(0); // s_cbranch_scc0 L_AFTER_RO
    words.extend_from_slice(&enc_smem(0x02, 24, 2, 0x7D, 0x0)); // s[24:27] = Table(s4, 0x0) CBV V#
    words.push(enc_sop2(0x1E, 12, 12, 128 + 2)); // s_lshl_b32 s12, s12, 2 (IN-PLACE!)
    words.extend_from_slice(&enc_smem(0x08, 12, 12, 12, 0x0)); // s_buffer_load_dword s12, s[24:27], s12
    words.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5
    words.extend_from_slice(&enc_smem(0x03, 24, 3, 12, 0x0)); // s_load_dwordx8 s[24:31], s[6:7], s12
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 2, 6, 0)); // image_load v[2:5], v0, s[24:31]
    let after_ro_off = words.len() * 4;
    words[br_ro] = enc_sopp(0x04, branch_simm(br_ro * 4, after_ro_off));

    // --- Writable bounded image_store (6 elements, signed s_cmp_lt_i32, in-place << 2) ---
    words.push(enc_sopc(0x04, 9, 128 + 6)); // s_cmp_lt_i32 s9, 6
    let br_rw = words.len();
    words.push(0); // s_cbranch_scc0 L_END
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x40)); // s[16:19] = Table(s4, 0x40) CBV V#
    words.push(enc_sop2(0x1E, 9, 9, 128 + 2)); // s_lshl_b32 s9, s9, 2 (IN-PLACE!)
    words.extend_from_slice(&enc_smem(0x08, 9, 8, 9, 0x0)); // s_buffer_load_dword s9, s[16:19], s9
    words.push(enc_sop2(0x1E, 9, 9, 128 + 5)); // s_lshl_b32 s9, s9, 5
    words.extend_from_slice(&enc_smem(0x03, 32, 3, 9, 0x0)); // s_load_dwordx8 s[32:39], s[6:7], s9
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 2, 8, 0)); // image_store v[2:5], v0, s[32:39]
    let end_off = words.len() * 4;
    words[br_rw] = enc_sopp(0x04, branch_simm(br_rw * 4, end_off));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);

    let unresolved: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.source.is_none())
        .map(|b| (&b.name, &b.kind, &b.unresolved_reason))
        .collect();
    assert!(
        unresolved.is_empty(),
        "expected 0 unresolved bindings for bounded image_load + image_store, got {unresolved:?}\nWGSL:\n{}",
        out.wgsl
    );

    // Expect 6 distinct read-only `texture_2d` bindings at byte offsets 0, 4, 8, 12, 16, 20.
    let mut ro_offsets: Vec<u32> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "texture_2d")
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv:
                    CbvRefSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 0x0,
                    },
                byte_offset,
                shift: 5,
                stride: 32,
                ..
            })) => Some(byte_offset),
            _ => None,
        })
        .collect();
    ro_offsets.sort();
    assert_eq!(ro_offsets, vec![0, 4, 8, 12, 16, 20], "WGSL:\n{}", out.wgsl);

    // Expect 6 distinct writable `storage-texture` bindings at byte offsets 0, 4, 8, 12, 16, 20.
    let mut rw_offsets: Vec<u32> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "storage-texture")
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv:
                    CbvRefSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 0x40,
                    },
                byte_offset,
                shift: 5,
                stride: 32,
                ..
            })) => Some(byte_offset),
            _ => None,
        })
        .collect();
    rw_offsets.sort();
    assert_eq!(rw_offsets, vec![0, 4, 8, 12, 16, 20], "WGSL:\n{}", out.wgsl);

    // Both switches MUST shift the in-place-scaled selector right by 2 (`(x << 2u) >> 2u`, which
    // `ir_opt` algebraically folds to `(x & 1073741823u)` / `0x3fff_ffffu`!) and have `default:`.
    let shift_or_folded = out.wgsl.matches(">> 2u").count()
        + out.wgsl.matches("& 1073741823u").count();
    assert!(
        shift_or_folded >= 2,
        "expected >= 2 shifted/folded bounded switch selectors (`>> 2u` or `& 1073741823u`), found {shift_or_folded}\nWGSL:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("<< 2u"),
        "in-place `<< 2u` must not reach the bounded switch unshifted:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.matches("default:").count() >= 2,
        "expected `default:` arms for negative signed index safety\nWGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn bounded_non_inplace_keeps_unshifted_switch_and_inplace_bias_clobber_rejects_soundly() {
    // 1. Positive: non-in-place `s_lshl_b32 s13, s12, 2` on a `CbvDword` bounded by 4 emits a
    //    4-arm bounded switch WITHOUT `>> 2u` (since `s12` still holds raw `0..4`).
    let mut pos = Vec::new();
    pos.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x20));
    pos.extend_from_slice(&enc_smem(0x08, 12, 10, 0x7D, 0x0)); // s12 = CbvDword
    pos.push(enc_sopc(0x0A, 12, 128 + 4)); // s_cmp_lt_u32 s12, 4
    let br = pos.len();
    pos.push(0); // s_cbranch_scc0 L_END
    pos.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x40));
    pos.push(enc_sop2(0x1E, 13, 12, 128 + 2)); // s_lshl_b32 s13, s12, 2 (NOT in-place!)
    pos.extend_from_slice(&enc_smem(0x08, 14, 8, 13, 0x0));
    pos.push(enc_sop2(0x1E, 14, 14, 128 + 5));
    pos.extend_from_slice(&enc_smem(0x03, 32, 3, 14, 0x0));
    pos.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 2, 8, 0));
    let end_off = pos.len() * 4;
    pos[br] = enc_sopp(0x04, branch_simm(br * 4, end_off));
    pos.push(enc_sopp(0x01, 0));

    let out_pos = translate_compute(&pos);
    assert!(
        out_pos.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings, got {:?}",
        out_pos.bindings
    );
    assert_eq!(
        out_pos
            .bindings
            .iter()
            .filter(|b| b.kind == "storage-texture")
            .count(),
        4
    );
    assert!(
        !out_pos.wgsl.contains(">> 2u"),
        "non-in-place shift must NOT emit `>> 2u` on raw index selector:\n{}",
        out_pos.wgsl
    );

    // 2. Negative soundness check: in-place `s_lshl_b32 s12, s12, 2` followed by an in-place
    //    `s_add_u32 s12, s12, 16` overwrites `s12` with `(idx << 2) + 16`, so `s12 >> 2` no longer
    //    equals `idx` — must safely drop instead of mis-indexing the bounded switch!
    let mut neg = Vec::new();
    neg.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x20));
    neg.extend_from_slice(&enc_smem(0x08, 12, 10, 0x7D, 0x0));
    neg.push(enc_sopc(0x0A, 12, 128 + 4)); // s_cmp_lt_u32 s12, 4
    let br2 = neg.len();
    neg.push(0);
    neg.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x40));
    neg.push(enc_sop2(0x1E, 12, 12, 128 + 2)); // s_lshl_b32 s12, s12, 2 (in-place)
    neg.push(enc_sop2(0x00, 12, 12, 128 + 16)); // s_add_u32 s12, s12, 16 (in-place bias clobber!)
    neg.extend_from_slice(&enc_smem(0x08, 14, 8, 12, 0x0));
    neg.push(enc_sop2(0x1E, 14, 14, 128 + 5));
    neg.extend_from_slice(&enc_smem(0x03, 32, 3, 14, 0x0));
    neg.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 2, 8, 0));
    let end_off2 = neg.len() * 4;
    neg[br2] = enc_sopp(0x04, branch_simm(br2 * 4, end_off2));
    neg.push(enc_sopp(0x01, 0));

    let out_neg = translate_compute(&neg);
    assert!(
        out_neg
            .bindings
            .iter()
            .any(|b| b.kind == "storage-texture" && b.source.is_none()),
        "in-place additive bias clobber on shifted idx_sgpr must NOT miscompile into bounded switch:\n{}",
        out_neg.wgsl
    );
}
