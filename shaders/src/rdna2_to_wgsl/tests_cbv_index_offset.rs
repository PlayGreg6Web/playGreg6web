//! Root-constant-offset CBV heap indices read by `s_buffer_load_dword` with an SGPR `soffset`
//! (`CBV[sgpr + k] << 5` / `CBV[sgpr] << 5`, #2419).

use super::alu_cfg::translate_as;
use super::*;

/// Compute stage: table pointer `s[10:11] = {s4, 0}`, heap base `s[12:13] = {s6, 0}`, CBV V#
/// `s[16:19]` loaded from `Table(s4, 672)`, root-constant index in `s8`. `index_seq` must leave
/// the CBV byte offset in `s20`; the dword is shifted by `shift` and used as the `s_load_dwordx8`
/// T# offset. The sampler is a static table descriptor.
fn heap_texture_from_cbv_index(index_seq: &[u32], shift: u8) -> Rdna2WgslOutput {
    heap_texture_from_cbv_index_at(index_seq, 20, shift)
}

/// [`heap_texture_from_cbv_index`] with the CBV byte offset in `soffset` instead of `s20`.
fn heap_texture_from_cbv_index_at(index_seq: &[u32], soffset: u8, shift: u8) -> Rdna2WgslOutput {
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 6));
    words.push(enc_sop1(0x03, 13, 128));
    // s_load_dwordx4 s[16:19], s[10:11], 672
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 672, false, false));
    words.extend_from_slice(index_seq);
    // s_buffer_load_dword s21, s[16:19], s<soffset>
    words.extend_from_slice(&enc_smem(0x08, 21, 8, soffset, 0, false, false));
    words.push(enc_sop2(0x1E, 21, 21, 128 + shift)); // s_lshl_b32 s21, s21, shift
    // s_load_dwordx8 s[32:39], s[12:13], s21
    words.extend_from_slice(&enc_smem(0x03, 32, 6, 21, 0, false, false));
    // s_load_dwordx4 s[40:43], s[10:11], 0x60 (static S#)
    words.extend_from_slice(&enc_smem(0x02, 40, 5, 0x7D, 0x60, false, false));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 8, 10));
    words.push(enc_vop2(0x25, 4, 256 + 8, 4));
    // UAV at Table(s4, 0x40)
    words.extend_from_slice(&enc_smem(0x02, 44, 5, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 11, 0x80));
    words.push(enc_sopp(0x01, 0));
    translate_as(&words, Rdna2StageOverride::Compute)
}

fn heap_texture(out: &Rdna2WgslOutput) -> &WgslBindingInfo {
    out.bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .unwrap_or_else(|| panic!("no texture binding: {:?}", out.bindings))
}

fn expected_source(byte_offset: u32) -> WgslBindingSource {
    WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 4,
            table_byte_offset: 672,
        },
        byte_offset,
        shift: 5,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 32,
        index_offset: Some(CbvRootIndexOffset {
            user_sgpr: 8,
            stride: 1,
        }),
    })
}

#[test]
fn cbv_at_root_constant_plus_k_resolves_heap_texture() {
    // s_add_i32 s20, s8, 16
    let out = heap_texture_from_cbv_index(&[enc_sop2(0x02, 20, 8, 128 + 16)], 5);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let tex = heap_texture(&out);
    assert_eq!(tex.source, Some(expected_source(16)), "{tex:?}");
}

#[test]
fn cbv_at_root_constant_plus_k_in_place_resolves_heap_texture() {
    // s_add_i32 s8, s8, 4; s_buffer_load_dword s21, s[16:19], s8
    let out = heap_texture_from_cbv_index_at(&[enc_sop2(0x02, 8, 8, 128 + 4)], 8, 5);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(heap_texture(&out).source, Some(expected_source(4)));
}

#[test]
fn cbv_at_root_constant_plus_k_reused_as_scratch_stays_unresolved() {
    // s_add_i32 s8, s8, 4; s_lshl_b32 s8, s8, 1: no longer `rc + k`.
    let out = heap_texture_from_cbv_index_at(
        &[enc_sop2(0x02, 8, 8, 128 + 4), enc_sop2(0x1E, 8, 8, 128 + 1)],
        8,
        5,
    );
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let tex = heap_texture(&out);
    // The lattice keeps no shape for it; the per-draw index chain carries it (#2419 N4).
    assert!(matches!(tex.source, Some(crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_))), "{tex:?}");
}

#[test]
fn cbv_at_root_constant_plus_k_via_s_add_u32_resolves_heap_texture() {
    // s_add_u32 s20, 48, s8 (constant first)
    let out = heap_texture_from_cbv_index(&[enc_sop2(0x00, 20, 128 + 48, 8)], 5);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(heap_texture(&out).source, Some(expected_source(48)));
}

#[test]
fn cbv_at_root_constant_resolves_heap_texture() {
    // s_mov_b32 s20, s8
    let out = heap_texture_from_cbv_index(&[enc_sop1(0x03, 20, 8)], 5);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(heap_texture(&out).source, Some(expected_source(0)));
}

#[test]
fn cbv_at_root_constant_plus_k_resolves_heap_sampler() {
    // Root-descriptor CBV `s[16:19] = {s4, 0, ...}`, `CBV[s8 + 32] << 4` -> heap S#.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 6));
    words.push(enc_sop1(0x03, 13, 128));
    words.push(enc_sop1(0x03, 16, 4));
    words.push(enc_sop1(0x03, 17, 128));
    words.push(enc_sop1(0x03, 18, 0xFF));
    words.push(0xFFFF_FFFF);
    words.push(enc_sop1(0x03, 19, 0xFF));
    words.push(0x3100_0000);
    words.push(enc_sop2(0x02, 20, 8, 128 + 32)); // s_add_i32 s20, s8, 32
    words.extend_from_slice(&enc_smem(0x08, 21, 8, 20, 0, false, false));
    words.push(enc_sop2(0x1E, 21, 21, 128 + 4)); // s_lshl_b32 s21, s21, 4
    // s_load_dwordx4 s[40:43], s[12:13], s21 (heap S#)
    words.extend_from_slice(&enc_smem(0x02, 40, 6, 21, 0, false, false));
    // s_load_dwordx8 s[32:39], s[10:11], 0x80 (static T#)
    words.extend_from_slice(&enc_smem(0x03, 32, 5, 0x7D, 0x80, false, false));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 8, 10));
    words.push(enc_vop2(0x25, 4, 256 + 8, 4));
    words.extend_from_slice(&enc_smem(0x02, 44, 5, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 11, 0x80));
    words.push(enc_sopp(0x01, 0));
    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let samp = out
        .bindings
        .iter()
        .find(|b| b.kind == "sampler")
        .unwrap_or_else(|| panic!("no sampler binding: {:?}", out.bindings));
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::CbvIndexedSamplerHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 32,
            shift: 4,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 16,
            index_offset: Some(CbvRootIndexOffset {
                user_sgpr: 8,
                stride: 1,
            }),
        })),
        "{samp:?}"
    );
}

#[test]
fn cbv_at_alignment_masked_root_constant_stays_unresolved() {
    // s_and_b32 s20, s8, -8; s_add_i32 s20, s20, 16: `rc & !7` is not `rc & !3`.
    let out = heap_texture_from_cbv_index(
        &[enc_sop2(0x0E, 20, 8, 200), enc_sop2(0x02, 20, 20, 128 + 16)],
        5,
    );
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let tex = heap_texture(&out);
    // The lattice keeps no shape for it; the per-draw index chain carries it (#2419 N4).
    assert!(matches!(tex.source, Some(crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_))), "{tex:?}");
}

#[test]
fn cbv_at_overwritten_user_sgpr_stays_unresolved() {
    // s_and_b32 s8, s8, -8 (in place, so s8 no longer holds the raw root constant);
    // s_mov_b32 s20, s8.
    let out = heap_texture_from_cbv_index(
        &[enc_sop2(0x0E, 8, 8, 200), enc_sop1(0x03, 20, 8)],
        5,
    );
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let tex = heap_texture(&out);
    // The lattice keeps no shape for it; the per-draw index chain carries it (#2419 N4).
    assert!(matches!(tex.source, Some(crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_))), "{tex:?}");
}

#[test]
fn cbv_at_root_constant_plus_unaligned_k_stays_unresolved() {
    // s_add_i32 s20, s8, 2: `(rc + 2) & !3` is not `(rc & !3) + const`.
    let out = heap_texture_from_cbv_index(&[enc_sop2(0x02, 20, 8, 128 + 2)], 5);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let tex = heap_texture(&out);
    // The lattice keeps no shape for it; the per-draw index chain carries it (#2419 N4).
    assert!(matches!(tex.source, Some(crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_))), "{tex:?}");
}
