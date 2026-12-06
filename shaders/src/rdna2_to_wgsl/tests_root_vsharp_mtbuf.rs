//! Regression tests for:
//! 1. Vertex-stage synthesized root V# descriptors (`UserTable` / `IndexedCbvPtr(RootDescriptor)`)
//!    with `idxen=1` on `MUBUF` and `MTBUF`, while keeping `VbDesc` vertex fetches as vertex inputs.
//! 2. Read-only `MTBUF` loads over `TableDescChoice`, `CbvIndexedHeapDescChoice`, and
//!    `BoundedCbvIndexedHeapDesc` emitting `read-only-storage` bindings and valid WGSL.

use super::*;
use crate::rdna2_to_wgsl::tests::{
    assert_naga_wgsl_valid, enc_exp, enc_smem, enc_sop1, enc_sop2, enc_sopp, enc_vop2,
    words_to_bytes,
};

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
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

#[allow(clippy::too_many_arguments)]
fn enc_mtbuf(
    op: u8,
    format: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111010u32 << 26)
        | (u32::from(format & 0x7F) << 19)
        | (u32::from(op & 0x07) << 16)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> u16 {
    let rel_bytes = target_byte_off as isize - (branch_byte_off as isize + 4);
    assert_eq!(rel_bytes % 4, 0);
    ((rel_bytes / 4) as i16) as u16
}

fn translate_stage(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
    translate_rdna2_to_wgsl(
        &words_to_bytes(words),
        &Rdna2TranslateOptions {
            stage,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("shader must translate cleanly")
}

#[test]
fn vertex_mubuf_and_mtbuf_idxen_synthesized_root_vsharp_resolve_and_preserve_vbdesc() {
    // Vertex shader with:
    //  1) Real IA VbDesc fetch from s[0:1] (`s_load_dwordx4 s[12:15], s[0:1], 0`) +
    //     `buffer_load_dwordx3 v[1:3], v0, s[12:15], 0 idxen offset:0` -> must stay @location(0).
    //  2) Synthesized root descriptor V# in s[16:19] from UserTable(s10) + ConstImmediate w2/w3,
    //     consumed by `buffer_load_dwordx4 v[4:7], v0, s[16:19], 0 idxen` -> RootDescriptor(10).
    //  3) Synthesized root descriptor V# in s[20:23] from UserTable(s12) + ConstImmediate w2/w3,
    //     consumed by `tbuffer_load_format_xyzw v[8:11], v0, s[20:23], 0 format:76 idxen` -> RootDescriptor(12).
    let mut words = Vec::new();
    // 1) Real VbDesc load from hardware VB table ptr s[0:1] into scratch s[24:27]
    words.extend_from_slice(&enc_smem(0x02, 24, 0, 0x7D, 0, false, false)); // s[24:27] = VbDesc(0)
    words.extend_from_slice(&enc_mubuf(0x0F, 0, false, true, 0, 1, 6, 0x80)); // buffer_load_dwordx3 idxen

    // 2) Synthesized root V# s[16:19] from user SGPR s10
    words.push(enc_sop1(0x03, 16, 10)); // s16 = s10 (UserTable 10)
    words.push(enc_sop1(0x03, 17, 0x80)); // s17 = 0
    words.push(enc_sop1(0x03, 18, 0xFF)); // s18 = 0xFFFFFFFF
    words.push(0xFFFF_FFFF);
    words.push(enc_sop1(0x03, 19, 0xFF)); // s19 = rsrc_word3
    words.push(0x3101_4000);
    words.extend_from_slice(&enc_mubuf(0x0E, 0, false, true, 0, 4, 4, 0x80)); // buffer_load_dwordx4 idxen

    // 3) Synthesized root V# s[20:23] from user SGPR s12
    words.push(enc_sop1(0x03, 20, 12)); // s20 = s12 (UserTable 12)
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    words.push(enc_sop1(0x03, 22, 0xFF)); // s22 = 0xFFFFFFFF
    words.push(0xFFFF_FFFF);
    words.push(enc_sop1(0x03, 23, 0xFF)); // s23 = rsrc_word3
    words.push(0x3101_4000);
    // MTBUF tbuffer_load_format_xyzw (op=3, format=76 = float32x4) idxen=1
    words.extend_from_slice(&enc_mtbuf(0x03, 76, 0, false, true, 0, 8, 5, 0x80));

    // Combine all three loads so none are dead-code eliminated, then export pos0.
    words.push(enc_vop2(0x03, 4, 256 + 1, 4)); // v4 += v1 (VbDesc attr)
    words.push(enc_vop2(0x03, 4, 256 + 8, 4)); // v4 += v8 (MTBUF root V#)
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "zero unresolved bindings expected: {:#?}",
        out.bindings
    );
    assert_eq!(
        out.binding_summary.vertex_input_mode, "attributes",
        "real VbDesc vertex fetch must remain vertex input"
    );
    assert_eq!(out.vertex_inputs.len(), 1, "vertex_inputs: {:?}", out.vertex_inputs);
    assert_eq!(out.vertex_inputs[0].vb_slot, 0);
    assert!(out.wgsl.contains("struct VsIn"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(0)"), "WGSL:\n{}", out.wgsl);

    for expected_sgpr in [10u32, 12u32] {
        let found = out.bindings.iter().find(|b| {
            b.source
                == Some(WgslBindingSource::RootDescriptor {
                    user_sgpr: expected_sgpr,
                    table_byte_offset: None,
                })
        });
        let b = found.unwrap_or_else(|| {
            panic!(
                "missing RootDescriptor(s{expected_sgpr}) binding: {:#?}",
                out.bindings
            )
        });
        assert_eq!(b.kind, "read-only-storage", "binding must be read-only-storage: {b:?}");
    }
}

#[test]
fn vertex_indexed_cbv_ptr_root_vsharp_with_idxen_resolves_mubuf_and_mtbuf() {
    // Vertex shader synthesizing V# from `IndexedCbvPtr { cbv: RootDescriptor { user_sgpr } }`
    // (dynamic scalar offset added to root descriptor base pointer) with `idxen=1`.
    let mut words = Vec::new();
    // s16 = s10 + (s14 * 48) -> IndexedCbvPtr(RootDescriptor(10))
    words.push(enc_sop2(0x2C, 24, 14, 128 + 48)); // s_mul_i32 s24, s14, 48
    words.push(enc_sop2(0x00, 16, 10, 24)); // s16 = s10 + s24
    words.push(enc_sop1(0x03, 17, 0x80)); // s17 = 0
    words.push(enc_sop1(0x03, 18, 0xFF)); // s18 = 0xFFFFFFFF
    words.push(0xFFFF_FFFF);
    words.push(enc_sop1(0x03, 19, 0xFF)); // s19 = rsrc_word3
    words.push(0x3101_4000);
    // MUBUF buffer_load_dwordx4 idxen=1
    words.extend_from_slice(&enc_mubuf(0x0E, 0, false, true, 0, 4, 4, 0x80));
    // MTBUF tbuffer_load_format_xyzw (format=76) idxen=1 using the same IndexedCbvPtr root V#
    words.extend_from_slice(&enc_mtbuf(0x03, 76, 16, false, true, 0, 8, 4, 0x80));
    words.push(enc_vop2(0x03, 4, 256 + 8, 4));
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "zero unresolved bindings expected: {:#?}",
        out.bindings
    );
    assert_eq!(out.binding_summary.vertex_input_mode, "vertex_index");
    assert!(out.vertex_inputs.is_empty(), "vertex_inputs: {:?}", out.vertex_inputs);
    let root10 = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::RootDescriptor {
                    user_sgpr: 10,
                    table_byte_offset: None,
                })
        })
        .unwrap_or_else(|| panic!("missing RootDescriptor(s10): {:#?}", out.bindings));
    assert_eq!(root10.kind, "read-only-storage");
}

#[test]
fn readonly_mtbuf_table_desc_choice_resolves_and_validates() {
    // Fragment shader: if/else loads a V# into s[24:27] from descriptor table s8+0x40 vs s8+0x60
    // (`TableDescChoice`), then performs a read-only `tbuffer_load_format_xyzw` (`op=3, format=76`).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 16, 8)); // s16 = s8 (descriptor table ptr)
    words.push(enc_sop1(0x03, 17, 0x80)); // s17 = 0
    // Condition from root constant s10
    words.push(enc_sopc(0x06, 10, 0x80)); // s_cmp_eq_u32 s10, 0
    let br_else_idx = words.len();
    words.push(0); // s_cbranch_scc0 ELSE
    // THEN: load V# from s8+0x40 -> s[24:27]
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x40, false, false));
    let br_join_idx = words.len();
    words.push(0); // s_branch JOIN
    // ELSE: load V# from s8+0x60 -> s[24:27]
    let else_off = words.len() * 4;
    words[br_else_idx] = enc_sopp(0x04, branch_simm(br_else_idx * 4, else_off));
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x60, false, false));
    // JOIN: read-only MTBUF load from s[24:27] (srsrc=6)
    let join_off = words.len() * 4;
    words[br_join_idx] = enc_sopp(0x02, branch_simm(br_join_idx * 4, join_off));
    words.extend_from_slice(&enc_mtbuf(0x03, 76, 0, true, false, 0, 4, 6, 0x80));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "TableDescChoice read-only MTBUF must have zero unresolved bindings: {:#?}",
        out.bindings
    );
    for off in [0x40u32, 0x60u32] {
        let b = out
            .bindings
            .iter()
            .find(|b| {
                b.source
                    == Some(WgslBindingSource::Table {
                        user_sgpr: 8,
                        table_byte_offset: off,
                    })
            })
            .unwrap_or_else(|| {
                panic!("missing Table(s8, 0x{off:x}) read-only MTBUF binding: {:#?}", out.bindings)
            });
        assert_eq!(b.kind, "read-only-storage", "binding must stay read-only: {b:?}");
    }
    assert!(
        !out.wgsl.contains("var<storage, read_write>"),
        "read-only MTBUF TableDescChoice must not emit read_write storage:\n{}",
        out.wgsl
    );
}

#[test]
fn readonly_mtbuf_cbv_indexed_heap_desc_choice_resolves_and_validates() {
    // Fragment shader: C5 `s_cselect_b32` between two CBV-loaded heap indices (cbv@0x08 vs cbv@0x0C)
    // -> `s_lshl_b32 5` -> `s_load_dwordx4` from heap `s10` -> read-only `tbuffer_load_format_xyzw`
    // (`op=3, format=56` = unorm8x4).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 16, 8)); // s16 = s8 (descriptor table ptr)
    words.push(enc_sop1(0x03, 17, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00, false, false)); // cbvA V# -> s[20:23]
    words.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x00, false, false)); // cond = cbvA[0x00]
    words.extend_from_slice(&enc_smem(0x08, 31, 10, 0x7D, 0x08, false, false)); // handle0 = cbvA[0x08]
    words.extend_from_slice(&enc_smem(0x08, 32, 10, 0x7D, 0x0C, false, false)); // handle1 = cbvA[0x0C]
    words.push(enc_sopc(0x07, 30, 0x80)); // s_cmp_lg_u32 s30, 0
    words.push(enc_sop2(0x0A, 33, 31, 32)); // s_cselect_b32 s33, s31, s32
    words.push(enc_sop2(0x1E, 33, 33, 128 + 5)); // s33 <<= 5 (32-byte heap stride)
    words.push(enc_sop1(0x03, 18, 10)); // s18 = s10 (resource heap base)
    words.push(enc_sop1(0x03, 19, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 40, 9, 33, 0x00, false, false)); // V# -> s[40:43]
    // Read-only MTBUF tbuffer_load_format_xyzw (op=3, format=56 unorm8x4) from s[40:43] (srsrc=10)
    words.extend_from_slice(&enc_mtbuf(0x03, 56, 0, true, false, 0, 4, 10, 0x80));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "CbvIndexedHeapDescChoice read-only MTBUF must have zero unresolved bindings: {:#?}",
        out.bindings
    );
    for off in [0x08u32, 0x0Cu32] {
        let b = out
            .bindings
            .iter()
            .find(|b| {
                matches!(
                    b.source,
                    Some(WgslBindingSource::CbvIndexedResourceHeap(h)) if h.byte_offset == off
                )
            })
            .unwrap_or_else(|| {
                panic!(
                    "missing CbvIndexedResourceHeap(0x{off:x}) read-only MTBUF binding: {:#?}",
                    out.bindings
                )
            });
        assert_eq!(b.kind, "read-only-storage", "binding must stay read-only: {b:?}");
    }
    assert!(
        !out.wgsl.contains("var<storage, read_write>"),
        "read-only MTBUF CbvIndexedHeapDescChoice must not emit read_write storage:\n{}",
        out.wgsl
    );
}

#[test]
fn readonly_mtbuf_bounded_cbv_indexed_heap_desc_resolves_and_validates() {
    // Compute shader: bounded CBV-indexed heap descriptor (`s0 < 3` -> `BoundedCbvIndexedHeapDesc`)
    // consumed by read-only `tbuffer_load_format_xyzw` (`op=3, format=24` = snorm16x2), then
    // written to a separate output UAV `s4+0x40` so the load stays live.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00, false, false)); // CBV V# @ s4+0 -> s[24:27]
    words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x40, false, false)); // Out UAV V# @ s4+0x40 -> s[32:35]

    // Guard: s0 < 3 -> BoundedCbvIndexedHeapDesc with 3 elements (cbv offsets 0x00, 0x04, 0x08)
    words.push(enc_sopc(0x0A, 0, 128 + 3)); // s_cmp_lt_u32 s0, 3
    let guard_idx = words.len();
    words.push(0); // s_cbranch_scc0 EXIT
    words.push(enc_sop2(0x1E, 28, 0, 128 + 2)); // s28 = s0 << 2
    words.extend_from_slice(&enc_smem(0x08, 29, 12, 28, 0, false, false)); // s29 = cbv[s0*4]
    words.push(enc_sop2(0x1E, 29, 29, 128 + 5)); // s29 <<= 5 (stride 32)
    words.extend_from_slice(&enc_smem(0x02, 40, 11, 29, 0, false, false)); // V# -> s[40:43]
    // Read-only MTBUF load (op=3, format=24 snorm16x2) from s[40:43] (srsrc=10)
    words.extend_from_slice(&enc_mtbuf(0x03, 24, 0, true, false, 0, 4, 10, 0x80));
    // Store loaded result to output UAV s[32:35] (srsrc=8)
    words.extend_from_slice(&enc_mubuf(0x1E, 0, true, false, 0, 4, 8, 0x80));
    let exit_off = words.len() * 4;
    words[guard_idx] = enc_sopp(0x04, branch_simm(guard_idx * 4, exit_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "BoundedCbvIndexedHeapDesc read-only MTBUF must have zero unresolved bindings: {:#?}",
        out.bindings
    );
    for off in [0x00u32, 0x04u32, 0x08u32] {
        let b = out
            .bindings
            .iter()
            .find(|b| {
                matches!(
                    b.source,
                    Some(WgslBindingSource::CbvIndexedResourceHeap(h)) if h.byte_offset == off
                )
            })
            .unwrap_or_else(|| {
                panic!(
                    "missing bounded CbvIndexedResourceHeap(0x{off:x}) read-only MTBUF binding: {:#?}",
                    out.bindings
                )
            });
        assert_eq!(b.kind, "read-only-storage", "bounded MTBUF arm must be read-only: {b:?}");
    }
    assert!(
        out.wgsl.contains("switch "),
        "bounded MTBUF load must emit switch dispatch:\n{}",
        out.wgsl
    );
}
