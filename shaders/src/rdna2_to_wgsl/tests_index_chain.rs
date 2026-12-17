//! Per-draw index chains for `dynamic_offset_unbounded` textures (`index_chain.rs`, #2419 N4).
//! Synthetic programs only.

use super::tests::{
    assert_naga_wgsl_valid, enc_exp, enc_mimg, enc_smem, enc_sop1, enc_sop2, enc_sopp, enc_vintrp,
    enc_vop1, words_to_bytes,
};
use super::{Rdna2TranslateOptions, WgslBindingSource, translate_rdna2_to_wgsl};

const NULL_SOFFSET: u8 = 0x7D;

/// Pixel shader: the T# is read from the heap (`s15`, a 32-bit pointer) at
/// `CB_A[CB_B[CB_A[16] * 12]] << 5`, two CBVs from the table at `s8` (+64, +96); the S# is a static
/// table entry. `first_index` replaces the first CBV read (the index source of the whole chain).
fn heap_texture_program(first_index: &[u32]) -> Vec<u8> {
    let mut w = vec![
        enc_sop1(0x03, 20, 15),  // s_mov_b32 s20, s15
        enc_sop1(0x03, 21, 128), // s_mov_b32 s21, 0
    ];
    w.extend_from_slice(&enc_smem(0x02, 24, 4, NULL_SOFFSET, 0x40, false, false)); // CB_A V#
    w.extend_from_slice(&enc_smem(0x02, 28, 4, NULL_SOFFSET, 0x60, false, false)); // CB_B V#
    w.extend_from_slice(&enc_smem(0x02, 44, 4, NULL_SOFFSET, 0x80, false, false)); // S#
    w.push(enc_sopp(0x0C, 0)); // s_waitcnt
    w.extend_from_slice(first_index);
    w.push(enc_sopp(0x0C, 0));
    w.push(enc_sop2(0x26, 0, 0, 128 + 12)); // s_mul_i32 s0, s0, 12
    w.extend_from_slice(&enc_smem(0x08, 1, 14, 0, 0, false, false)); // s_buffer_load_dword s1, CB_B, s0
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_smem(0x08, 2, 12, 1, 0, false, false)); // s_buffer_load_dword s2, CB_A, s1
    w.push(enc_sopp(0x0C, 0));
    w.push(enc_sop2(0x1E, 2, 2, 128 + 5)); // s_lshl_b32 s2, s2, 5
    w.extend_from_slice(&enc_smem(0x03, 32, 10, 2, 0, false, false)); // s_load_dwordx8 s[32:39], s[20:21], s2
    w.push(enc_vintrp(0, 2, 0, 0, 0));
    w.push(enc_vintrp(1, 2, 0, 0, 1));
    w.push(enc_vintrp(0, 3, 0, 1, 0));
    w.push(enc_vintrp(1, 3, 0, 1, 1));
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 32 / 4, 44 / 4)); // image_sample v[4:7], v[2:3]
    w.push(enc_sopp(0x0C, 0x3F70));
    w.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));
    words_to_bytes(&w)
}

fn texture_source(bytes: &[u8]) -> (Option<WgslBindingSource>, Option<&'static str>) {
    let out = translate_rdna2_to_wgsl(bytes, &Rdna2TranslateOptions::default()).expect("translates");
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").expect("texture binding");
    (tex.source, tex.unresolved_reason)
}

#[test]
fn cbv_chained_heap_texture_gets_an_index_chain() {
    let first = enc_smem(0x08, 0, 12, NULL_SOFFSET, 0x10, false, false); // s0 = CB_A[16]
    let (source, reason) = texture_source(&heap_texture_program(&first));
    assert_eq!(reason, None);
    assert_eq!(
        source,
        Some(WgslBindingSource::IndexChain(
            "{\"index_chain\": {\"version\": 1, \"heap\": \"resource\", \"cbvs\": [\
             {\"user_sgpr\": 8, \"table_byte_offset\": 64}, {\"user_sgpr\": 8, \"table_byte_offset\": 96}], \
             \"ops\": [[\"const\", 16], [\"cbv\", 0], [\"const\", 12], \"mul\", [\"cbv\", 1], [\"cbv\", 0], \
             [\"const\", 5], \"shl\"]}}"
        ))
    );
}

#[test]
fn heap_memory_index_gets_no_chain() {
    // s_load_dword s0, s[20:21], 0: the index is raw heap memory, not a CPU-visible constant.
    let first = enc_smem(0x00, 0, 10, NULL_SOFFSET, 0, false, false);
    let (source, reason) = texture_source(&heap_texture_program(&first));
    assert!(!matches!(source, Some(WgslBindingSource::IndexChain(_))), "{source:?}");
    assert!(source.is_some() || reason.is_some());
}

#[test]
fn lane_value_never_becomes_a_chain() {
    let first = [enc_vop1(0x02, 0, 256 + 2)]; // v_readfirstlane_b32 s0, v2
    let (source, _) = texture_source(&heap_texture_program(&first));
    assert!(!matches!(source, Some(WgslBindingSource::IndexChain(_))), "{source:?}");
}

#[test]
fn bindings_json_writes_the_chain_as_the_source() {
    let first = enc_smem(0x08, 0, 12, NULL_SOFFSET, 0x10, false, false);
    let out = translate_rdna2_to_wgsl(&heap_texture_program(&first), &Rdna2TranslateOptions::default())
        .expect("translates");
    let json = out.to_json();
    assert!(json.contains("\"source\": {\"index_chain\": {\"version\": 1, \"heap\": \"resource\""), "{json}");
    assert!(!json.contains("dynamic_offset_unbounded"), "{json}");
}

/// Pixel shader chaining `cbv_count` distinct CBVs (`1..=9`) from table `s8` to compute a
/// resource-heap T# byte offset (`CB_{n-1}[...CB_1[CB_0[16]]...] << 5`).
fn multi_cbv_heap_texture_program(cbv_count: usize) -> Vec<u8> {
    assert!((1..=9).contains(&cbv_count));
    let mut w = vec![
        enc_sop1(0x03, 20, 15),  // s_mov_b32 s20, s15 (heap base lo)
        enc_sop1(0x03, 21, 128), // s_mov_b32 s21, 0   (heap base hi)
    ];
    for i in 0..cbv_count {
        let sdata = 24 + (i as u8) * 4;
        let off = 0x40 + (i as i32) * 0x20;
        w.extend_from_slice(&enc_smem(0x02, sdata, 4, NULL_SOFFSET, off, false, false));
    }
    // Static sampler S# in s[64:67] (`ssamp = 16`) from table `s8` + 0x200.
    w.extend_from_slice(&enc_smem(0x02, 64, 4, NULL_SOFFSET, 0x200, false, false));
    w.push(enc_sopp(0x0C, 0)); // s_waitcnt
    // Alternating temp SGPRs `s0` / `s1` (non-user-data in Fragment stage).
    for i in 0..cbv_count {
        let cbv_sbase_pair = (24 + (i as u8) * 4) / 2;
        let dst = (i & 1) as u8;
        if i == 0 {
            w.extend_from_slice(&enc_smem(0x08, dst, cbv_sbase_pair, NULL_SOFFSET, 0x10, false, false));
        } else {
            let src = ((i - 1) & 1) as u8;
            w.extend_from_slice(&enc_smem(0x08, dst, cbv_sbase_pair, src, 0, false, false));
        }
        w.push(enc_sopp(0x0C, 0));
    }
    let last = ((cbv_count - 1) & 1) as u8;
    w.push(enc_sop2(0x1E, last, last, 128 + 5)); // s_lshl_b32 s[last], s[last], 5
    // T# into s[72:79] (`srsrc = 18`) from heap `s[20:21]` (`sbase_pair = 10`).
    w.extend_from_slice(&enc_smem(0x03, 72, 10, last, 0, false, false));
    w.push(enc_vintrp(0, 2, 0, 0, 0));
    w.push(enc_vintrp(1, 2, 0, 0, 1));
    w.push(enc_vintrp(0, 3, 0, 1, 0));
    w.push(enc_vintrp(1, 3, 0, 1, 1));
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 72 / 4, 64 / 4));
    w.push(enc_sopp(0x0C, 0x3F70));
    w.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));
    words_to_bytes(&w)
}

#[test]
fn five_and_eight_cbv_chains_resolve_and_nine_cbv_chain_stops_at_limit() {
    let (src5, reason5) = texture_source(&multi_cbv_heap_texture_program(5));
    assert_eq!(reason5, None);
    assert_eq!(
        src5,
        Some(WgslBindingSource::IndexChain(
            "{\"index_chain\": {\"version\": 1, \"heap\": \"resource\", \"cbvs\": [\
             {\"user_sgpr\": 8, \"table_byte_offset\": 64}, \
             {\"user_sgpr\": 8, \"table_byte_offset\": 96}, \
             {\"user_sgpr\": 8, \"table_byte_offset\": 128}, \
             {\"user_sgpr\": 8, \"table_byte_offset\": 160}, \
             {\"user_sgpr\": 8, \"table_byte_offset\": 192}], \
             \"ops\": [[\"const\", 16], [\"cbv\", 0], [\"cbv\", 1], [\"cbv\", 2], [\"cbv\", 3], \
             [\"cbv\", 4], [\"const\", 5], \"shl\"]}}"
        ))
    );

    let (src8, reason8) = texture_source(&multi_cbv_heap_texture_program(8));
    assert_eq!(reason8, None);
    match src8 {
        Some(WgslBindingSource::IndexChain(json)) => {
            assert!(json.contains("[\"cbv\", 7]"), "{json}");
        }
        other => panic!("expected 8-CBV IndexChain, got {other:?}"),
    }

    let (src9, _) = texture_source(&multi_cbv_heap_texture_program(9));
    assert!(
        !matches!(src9, Some(WgslBindingSource::IndexChain(_))),
        "9-CBV chain exceeds MAX_CBV_REFS=8 and must not emit IndexChain: {src9:?}"
    );
    // Fix D: non-CPU-evaluable 9-CBV chain with dynamic soffset routes cleanly through GPU-side TexBank!
    assert!(
        matches!(
            src9,
            Some(WgslBindingSource::TexBankSlot {
                kind: crate::reflect::TexBankKind::Tex2d,
                ..
            })
        ),
        "9-CBV chain should fall back to GPU-side TexBank instead of unresolved dummy: {src9:?}"
    );
}
