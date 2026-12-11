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
    for part in [
        DynHeapBinding::Meta,
        DynHeapBinding::Arena,
        DynHeapBinding::Ctx,
        DynHeapBinding::Arena1,
        DynHeapBinding::Arena2,
        DynHeapBinding::Arena3,
    ] {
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
    // Both s_buffer_load and buffer_load read through the same V# in s[44:47], so CSE collapses the
    // two identical pure `pg6_dyn_resolve(...)` lookups into one while both `pg6_dyn_load32` reads
    // reuse the resolved (base, len) pair (#3380).
    let out = translate(&cull_like_program(), true);
    let body = &out.wgsl[out.wgsl.find("fn cs_main").expect("entry point")..];
    let resolves = body.matches("pg6_dyn_resolve(").count();
    assert_eq!(resolves, 1, "identical V# resolves should be CSE'd to one:\n{body}");
    let loads = body.matches("pg6_dyn_load32(").count();
    assert_eq!(loads, 2, "both buffer loads still read through the resolved V#:\n{body}");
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

#[test]
fn prelude_vsharp_size_saturates_without_a_division() {
    // An integer division in pg6_dyn_vsharp_bytes failed the whole D3D12 pipeline on NVIDIA
    // (E_OUTOFMEMORY); the prelude computes num_records * stride from two 16-bit partial products.
    let code: String = DYN_HEAP_PRELUDE_WGSL.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
    assert!(!code.contains(" / "), "the prelude has no integer division");
    let prelude = |records: u32, stride: u32| -> u32 {
        let hi = (records >> 16).wrapping_mul(stride);
        let lo = (records & 0xffff).wrapping_mul(stride);
        if (hi >> 16) != 0 || (hi << 16) > u32::MAX - lo { u32::MAX } else { (hi << 16) + lo }
    };
    for stride in [1u32, 2, 3, 12, 16, 0x3fff] {
        let limit = u32::MAX / stride;
        for records in [0u32, 1, 0xffff, 0x10000, 0x12345, limit - 1, limit, limit.saturating_add(1), u32::MAX] {
            let want = u32::try_from(u64::from(records) * u64::from(stride)).unwrap_or(u32::MAX);
            assert_eq!(prelude(records, stride), want, "records {records:#x} stride {stride:#x}");
        }
    }
}

#[test]
fn fits_limits_accounts_for_ro_pack_direct_and_mesh_output() {
    use super::dyn_heap::fits_limits;
    use super::types::WgslBindingInfo;
    use crate::binding_pack::StageBindingLimits;

    let limits = StageBindingLimits::webgpu_d3d12(); // 16 storage, 12 uniform
    let mk_sb = |i: u32| WgslBindingInfo {
        group: 0,
        binding: i,
        kind: "read-only-storage",
        name: format!("sbuf{i}_"),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: None,
        unresolved_reason: None,
        sample_type: None,
    };
    let s10: Vec<_> = (0..10).map(mk_sb).collect();
    // 10 storage + 1 ro_pack.direct + 5 dyn_heap = 16 -> fits for compute, overflows for mesh (+1 ms_out = 17).
    assert!(fits_limits(&s10, 1, limits, false, false));
    assert!(!fits_limits(&s10, 1, limits, true, false));
    // 10 storage + 2 ro_pack.direct + 5 dyn_heap = 17 -> must reject (prevents layout_over_limit).
    assert!(!fits_limits(&s10, 2, limits, false, false));
    // 10 storage + 0 ro_pack.direct + 5 dyn_heap + 1 ms_out = 16 -> fits for mesh.
    assert!(fits_limits(&s10, 0, limits, true, false));
    // 5 storage + 5 dyn_heap + 6 rt_arena = 16 -> fits for RT+dyn_heap; 6 overflows (17).
    let s5: Vec<_> = (0..5).map(mk_sb).collect();
    let s6: Vec<_> = (0..6).map(mk_sb).collect();
    assert!(fits_limits(&s5, 0, limits, false, true));
    assert!(!fits_limits(&s6, 0, limits, false, true));
}

#[test]
fn lane_indexed_resource_heap_lowers_to_dyn_heap() {
    // SM 6.6 lane-indexed ResourceDescriptorHeap pattern:
    //   v_readfirstlane_b32 s33, v0       (VOP1 op=0x02, vdst=33, src0=256+0)
    //   s_lshl_b32 s33, s33, 5
    //   s_load_dwordx4 s[36:39], s[18:19], s33   (s[18:19] is implicit SM 6.6 heap base)
    //   buffer_load_dword v4, v0, s[36:39], 0 offen
    //   store v4 to descriptor-table UAV at s4+96 so the load stays live.
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 18, 0x80)); // s_mov_b32 s18, 0 (or non-table base)
    w.push(enc_sop1(0x03, 19, 0x80)); // s_mov_b32 s19, 0
    // VOP1: [31:25]=0b0111111, [24:17]=vdst(33), [16:9]=op(0x02=v_readfirstlane_b32), [8:0]=src0(256=v0)
    w.push((0b0111_111u32 << 25) | (33u32 << 17) | (0x02u32 << 9) | 256u32);
    w.push(enc_sop2(0x1E, 33, 33, 128 + 5)); // s_lshl_b32 s33, s33, 5
    w.extend_from_slice(&enc_smem(0x02, 36, 9, 33, 0)); // s_load_dwordx4 s[36:39], s[18:19], s33
    w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 9, 0x80)); // buffer_load_dword v4, v0, s[36:39], 0 offen
    w.push(enc_sop1(0x03, 20, 4)); // s_mov_b32 s20, s4
    w.push(enc_sop1(0x03, 21, 0x80)); // s_mov_b32 s21, 0
    w.extend_from_slice(&enc_smem(0x02, 48, 10, 0x7D, 96)); // s_load_dwordx4 s[48:51], s[20:21], 96
    w.extend_from_slice(&enc_mubuf(0x1C, true, 0, 4, 12, 0x80)); // buffer_store_dword v4, v0, s[48:51], 0 offen
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let without = translate(&w, false);
    assert!(without.dyn_heap.is_none());
    assert!(
        without.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(_))
        )),
        "expected LaneIndexedResourceHeap without dyn_heap, got {:?}",
        without.bindings
    );

    let with = translate(&w, true);
    assert_eq!(
        with.dyn_heap,
        Some(StageDynHeap {
            bases: vec![0],
            words: true,
            buffers: true,
        })
    );
    assert!(
        with.bindings.iter().all(|b| !matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(_))
        )),
        "lane-indexed read-only buffer binding should be pruned once redirected to dyn_heap: {:?}",
        with.bindings
    );
    assert!(with.wgsl.contains("pg6_dyn_word(0u, "), "WGSL:\n{}", with.wgsl);
    assert!(with.wgsl.contains("pg6_dyn_resolve("), "WGSL:\n{}", with.wgsl);
    assert!(with.wgsl.contains("pg6_dyn_load32("), "WGSL:\n{}", with.wgsl);
    assert_naga_roundtrip(&with.wgsl);
}

#[test]
fn mtbuf_lane_indexed_resource_heap_lowers_to_dyn_heap() {
    // MTBUF (`tbuffer_load_format_xyzw`, op=3, format=65 = `unorm16x4`).
    let enc_mtbuf = |op: u8, format: u8, offen: bool, idxen: bool, vaddr: u8, vdata: u8, srsrc: u8, soffset: u8| -> [u32; 2] {
        let w0 = (0b111010u32 << 26)
            | ((u32::from(format) & 0x7F) << 19)
            | ((u32::from(op) & 0x7) << 16)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12);
        let w1 = (u32::from(soffset) << 24)
            | ((u32::from(srsrc) & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr)
            | (((u32::from(op) >> 3) & 1) << 23);
        [w0, w1]
    };
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 18, 0x80));
    w.push(enc_sop1(0x03, 19, 0x80));
    w.push((0b0111_111u32 << 25) | (33u32 << 17) | (0x02u32 << 9) | 256u32); // v_readfirstlane_b32 s33, v0
    w.push(enc_sop2(0x1E, 33, 33, 128 + 5)); // s_lshl_b32 s33, s33, 5
    w.extend_from_slice(&enc_smem(0x02, 36, 9, 33, 0)); // s_load_dwordx4 s[36:39], s[18:19], s33
    w.extend_from_slice(&enc_mtbuf(3, 65, false, true, 0, 4, 9, 0x80)); // tbuffer_load_format_xyzw v[4:7], v0, s[36:39], 0 idxen format:65
    w.push(enc_sop1(0x03, 20, 4));
    w.push(enc_sop1(0x03, 21, 0x80));
    w.extend_from_slice(&enc_smem(0x02, 48, 10, 0x7D, 96));
    w.extend_from_slice(&enc_mubuf(0x1C, true, 0, 4, 12, 0x80)); // store v4 so load stays live
    w.push(enc_sopp(0x01, 0));

    let without = translate(&w, false);
    assert!(without.bindings.iter().any(|b| matches!(
        b.source,
        Some(WgslBindingSource::LaneIndexedResourceHeap(_))
    )));

    let with = translate(&w, true);
    assert_eq!(with.dyn_heap, Some(StageDynHeap { bases: vec![0], words: true, buffers: true }));
    assert!(
        with.bindings.iter().all(|b| !matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(_))
        )),
        "MTBUF lane-indexed binding should be pruned once redirected to dyn_heap: {:?}",
        with.bindings
    );
    assert!(with.wgsl.contains("pg6_dyn_load32("), "WGSL:\n{}", with.wgsl);
    assert_naga_roundtrip(&with.wgsl);
}

#[test]
fn global_load_saddr_null_gfx10_preserves_high_vgpr() {
    // GFX10.3 `global_load_dword v4, v[0:1], off` encodes `saddr = 0x7D` (SGPR_NULL).
    // Regression test: previously only `saddr == 0x7F` (GFX9) was treated as off, causing
    // 64-bit VGPR global loads in RT shaders to drop the high 32-bit address word `v1` to 0u!
    let mut w = Vec::new();
    // Seed v0 = 0x1000, v1 = 0x0000000a (40-bit Xbox GPU address 0x0a_0000_1000) via s_mov + v_mov.
    w.push(enc_sop1(0x03, 10, 0x80 + 10)); // s10 = 10 (0x0a)
    // v_mov_b32 v1, s10: VOP1 [31:25]=0b0111111, [24:17]=vdst(1), [16:9]=op(1=v_mov_b32), [8:0]=src0(10)
    w.push((0b0111_111u32 << 25) | (1u32 << 17) | (1u32 << 9) | 10u32);
    // global_load_dword v4, v[0:1], off (seg=2, op=0x0C, saddr=0x7D, addr=0, vdst=4)
    let w0 = (0b110111u32 << 26) | (0x0Cu32 << 18) | (2u32 << 14);
    let w1 = (4u32 << 24) | (0x7Du32 << 16) | 0u32;
    w.push(w0);
    w.push(w1);
    // Store v4 to descriptor-table UAV so the load stays live.
    w.push(enc_sop1(0x03, 20, 4));
    w.push(enc_sop1(0x03, 21, 0x80));
    w.extend_from_slice(&enc_smem(0x02, 48, 10, 0x7D, 96));
    w.extend_from_slice(&enc_mubuf(0x1C, true, 0, 4, 12, 0x80));
    w.push(enc_sopp(0x01, 0));

    let out = translate(&w, false);
    assert!(out.rt_arena, "global_load_dword should enable rt_arena");
    assert!(out.wgsl.contains("pg6_load32("), "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("< 0u"),
        "saddr=0x7D must NOT treat SGPR_NULL as SGPR base 0 + carry (< 0u); WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("10u"),
        "high 32-bit VGPR (v1 = 10u) must survive into pg6_load32(vec2<u32>(lo, hi)); WGSL:\n{}",
        out.wgsl
    );
}
