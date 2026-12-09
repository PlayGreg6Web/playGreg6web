//! Synthetic tests for the `dyn_heap` lowering (`dyn_heap.rs`, #2419).

use super::dyn_heap::{DYN_HEAP_PRELUDE_WGSL, StageDynHeap};
use super::types::{DynHeapBinding, Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource};
use super::{Rdna2WgslOutput, translate_rdna2_to_wgsl};

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26) | (u32::from(op) << 18) | (u32::from(sdata & 0x7F) << 6) | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mubuf(op: u8, offen: bool, vaddr: u8, vdata: u8, srsrc: u8, soffset: u8) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26) | (u32::from(op) << 18) | (u32::from(offen) << 12);
    let w1 = (u32::from(soffset) << 24) | (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

/// The instance-cull shape: a heap index read through a statically resolved heap V#, the V# at
/// that index loaded from the heap base SGPR (s5), then `s_buffer_load` and `buffer_load` through
/// it; the result is stored to a descriptor-table UAV so the loads stay live.
fn cull_like_program() -> Vec<u32> {
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 16, 5)); // s_mov_b32 s16, s5 (heap base)
    w.push(enc_sop1(0x03, 17, 0x80)); // s_mov_b32 s17, 0
    w.push(enc_sop2(0x1E, 14, 6, 128 + 5)); // s_lshl_b32 s14, s6, 5
    w.extend_from_slice(&enc_smem(0x02, 40, 8, 14, 0)); // s_load_dwordx4 s[40:43], s[16:17], s14
    w.extend_from_slice(&enc_smem(0x08, 20, 20, 0x7D, 0)); // s_buffer_load_dword s20, s[40:43], 0 (index from heap buffer data)
    w.push(enc_sop2(0x0E, 20, 20, 255)); // s_and_b32 s20, s20, 0xFFFFFF
    w.push(0x00FF_FFFF);
    w.push(enc_sop2(0x1E, 20, 20, 128 + 5)); // s_lshl_b32 s20, s20, 5
    w.extend_from_slice(&enc_smem(0x02, 44, 8, 20, 0)); // s_load_dwordx4 s[44:47], s[16:17], s20 (dynamic)
    w.extend_from_slice(&enc_smem(0x08, 24, 22, 0x7D, 4)); // s_buffer_load_dword s24, s[44:47], 4
    w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 11, 24)); // buffer_load_dword v4, v0, s[44:47], s24 offen
    w.push(enc_sop1(0x03, 18, 4)); // s_mov_b32 s18, s4 (descriptor table)
    w.push(enc_sop1(0x03, 19, 0x80)); // s_mov_b32 s19, 0
    w.extend_from_slice(&enc_smem(0x02, 48, 9, 0x7D, 96)); // s_load_dwordx4 s[48:51], s[18:19], 96
    w.extend_from_slice(&enc_mubuf(0x1C, true, 0, 4, 12, 0x80)); // buffer_store_dword v4, v0, s[48:51], 0 offen
    w.push(enc_sopp(0x01, 0)); // s_endpgm
    w
}

fn translate(words: &[u32], dyn_heap: bool) -> Rdna2WgslOutput {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            dyn_heap,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("RDNA2 translation should succeed")
}

fn assert_naga_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).expect("WGSL must parse in Naga");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .expect("WGSL must validate in Naga");
}

fn dyn_unresolved(out: &Rdna2WgslOutput) -> usize {
    out.bindings
        .iter()
        .filter(|b| b.unresolved_reason == Some("dynamic_offset_unbounded"))
        .count()
}

#[test]
fn without_the_option_the_cull_shape_keeps_unresolved_dummies() {
    let out = translate(&cull_like_program(), false);
    assert!(out.dyn_heap.is_none());
    assert!(dyn_unresolved(&out) >= 1, "bindings: {:?}", out.bindings);
    assert!(!out.wgsl.contains("pg6_dyn_"));
}

#[test]
fn dyn_heap_lowers_word_and_buffer_loads_and_reflects_the_view() {
    let out = translate(&cull_like_program(), true);
    assert_eq!(
        out.dyn_heap,
        Some(StageDynHeap {
            bases: vec![5],
            words: true,
            buffers: true,
        })
    );
    assert_eq!(dyn_unresolved(&out), 0, "bindings: {:?}", out.bindings);
    for part in [DynHeapBinding::Meta, DynHeapBinding::Arena, DynHeapBinding::Ctx] {
        let b = out
            .bindings
            .iter()
            .find(|b| b.source == Some(WgslBindingSource::DynHeap(part)))
            .unwrap_or_else(|| panic!("missing {part:?} binding: {:?}", out.bindings));
        assert_eq!((b.group, b.binding), (3, part.binding()));
    }
    // The heap base SGPR's root-descriptor uniform is gone; the static heap V# binding stays.
    assert!(out.bindings.iter().all(|b| !matches!(b.source, Some(WgslBindingSource::RootDescriptor { user_sgpr: 5, .. }))));
    assert!(out.bindings.iter().any(|b| matches!(b.source, Some(WgslBindingSource::ResourceHeap { base_user_sgpr: 5, .. }))));
    // Prelude inlined once, stubs stripped, calls renamed.
    assert_eq!(out.wgsl.matches("fn pg6_dyn_resolve(").count(), 1);
    assert!(!out.wgsl.contains("_stub"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pg6_dyn_word(0u, "), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pg6_dyn_word(0u, ("), "the dynamic V# fetch reads heap words at a run-time offset:
{}", out.wgsl);
    assert!(out.wgsl.matches("pg6_dyn_load32(").count() >= 3, "WGSL:\n{}", out.wgsl);
    assert_naga_roundtrip(&out.wgsl);
    let json = out.to_json();
    assert!(json.contains("\"dyn_heap\": {\"version\": 1, \"bases\": [{\"user_sgpr\": 5}], \"words\": true, \"buffers\": true}"));
    assert!(json.contains("{\"dyn_heap\": \"arena\"}"));
}

#[test]
fn the_buffer_load_reads_through_the_vsharp_registers() {
    // The MUBUF load resolves the V# in s[44:47] and adds the soffset register (s24) to v0.
    let out = translate(&cull_like_program(), true);
    let body = &out.wgsl[out.wgsl.find("fn cs_main").expect("entry point")..];
    let resolves = body.matches("pg6_dyn_resolve(").count();
    assert!(resolves >= 2, "one resolve per V# use (s_buffer_load, buffer_load):\n{body}");
}

#[test]
fn prelude_copy_matches_the_runtime_prelude() {
    // runtime/gpu/dyn_heap_arena.cpp is the owner (#3066); skipped where that file is absent.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../runtime/gpu/dyn_heap_arena.cpp");
    let Ok(src) = std::fs::read_to_string(path) else {
        return;
    };
    let start = src.find("R\"WGSL(").expect("prelude raw string") + "R\"WGSL(".len();
    let end = src[start..].find(")WGSL\"").expect("prelude end") + start;
    assert_eq!(&src[start..end].replace("\r\n", "\n"), DYN_HEAP_PRELUDE_WGSL);
}
