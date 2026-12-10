
use std::collections::BTreeSet;

use naga::ShaderStage as NagaStage;

use super::alu_cfg::{branch_simm, enc_sopc, enc_sopk, translate_as};
use super::*;
use crate::convert::ShaderStage;
use crate::rdna2::{SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE, decode_program};
use crate::rdna2_cfg::ControlFlowGraph;

#[test]
fn s40_never_fabricates_source_on_conflicting_select_or_loop_varying_pointer() {
    // Conflicting `s_cselect_b32` between two DIFFERENT table offsets (s8+32 vs s8+64) must
    // stay `source: None` (never arbitrarily pick one!).
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_sop2(0x00, 10, 8, 128 + 32)); // s10 = s8 + 32
    words.push(enc_sop2(0x00, 12, 8, 128 + 64)); // s12 = s8 + 64
    words.push(enc_sopc(0x06, 8, 128 + 0));
    words.push(enc_sop2(0x0A, 14, 10, 12)); // s_cselect_b32 s14, s10, s12 -> CONFLICT -> Unknown!
    words.push(enc_sop1(0x03, 15, 0x80));
    words.extend_from_slice(&enc_smem(0x03, 24, 7, 0x7D, 0x0, false, false)); // T# from ambiguous s[14:15]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 2, 4, 6, 0)); // image_load
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").unwrap();
    assert_eq!(
        tex.source, None,
        "conflicting s_cselect_b32 between two different offsets must NOT fabricate a source"
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Loop-varying table pointer (`s12 = s12 + 32` inside loop) must converge to `source: None`!
    let mut lwords = Vec::new();
    lwords.push(enc_sop1(0x03, 12, 8)); // s12 = s8 + 0
    lwords.push(enc_sop1(0x03, 13, 0x80));
    let loop_off = lwords.len() * 4;
    lwords.extend_from_slice(&enc_smem(0x03, 24, 6, 0x7D, 0x0, false, false)); // T# from loop-varying s[12:13]
    lwords.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 6, 0)); // image_load
    lwords.push(enc_sop2(0x00, 12, 12, 128 + 32)); // s12 += 32 each iteration!
    lwords.push(enc_sopc(0x0A, 12, 128 + 64));
    let back_pos = lwords.len() * 4;
    lwords.push(enc_sopp(0x05, branch_simm(back_pos, loop_off))); // s_cbranch_scc1 LOOP
    lwords.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    lwords.push(enc_sopp(0x01, 0));

    let lout = translate_as(&lwords, Rdna2StageOverride::Pixel);
    assert!(lout.naga_validated);
    assert_eq!(lout.unsupported_op_count, 0, "WGSL:\n{}", lout.wgsl);
    let ltex = lout.bindings.iter().find(|b| b.kind == "texture_2d").unwrap();
    assert_eq!(
        ltex.source, None,
        "loop-varying table pointer must NOT fabricate a fixed static offset"
    );
    assert_naga_wgsl_valid(&lout.wgsl);
}

#[test]
fn s40_synthesized_root_descriptor_vsharp_for_mubuf_emits_root_descriptor_source() {
    // Compute shader synthesizing a 4-dword V# from 64-bit Root SRV GPUVA in s[4:5]
    // (`s12 = s4; s13 = s5; s14 = 0xFFFFFFFF; s15 = 0x31014000`) and loading via MUBUF.
    let mut words = Vec::new();
    words.push(enc_sop1(0x04, 12, 4)); // s_mov_b64 s[12:13], s[4:5]
    words.push(enc_sop1(0x03, 14, 193)); // s_mov_b32 s14, -1 (num_records)
    words.push(enc_sop1(0x03, 15, 0xFF)); // s_mov_b32 s15, 0x31014000 (V# word 3)
    words.push(0x3101_4000);
    // buffer_load_dwordx4 v[4:7], v0, s[12:15], 0 offen (srsrc=3)
    let ld_w0 = (0b111000u32 << 26) | (0x0Eu32 << 18) | (1u32 << 12);
    let ld_w1 = (0x80u32 << 24) | (3u32 << 16) | (4u32 << 8);
    words.extend_from_slice(&[ld_w0, ld_w1]);
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .expect("expected read-only-storage binding");
    assert_eq!(
        sbuf.source,
        Some(WgslBindingSource::RootDescriptor {
            user_sgpr: 4,
            table_byte_offset: None,
        })
    );
    let json = out.to_json();
    assert!(
        json.contains("\"source\": {\"user_sgpr\": 4, \"root_descriptor\": true}"),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

// -- S41 (#917): Fix S40 vertex stage reflection regression --

#[test]
fn s41_vertex_split_s_mov_b64_self_overwrite_tainted_vsharp_and_root_descriptor_no_none_source()
{
    // Reproduces the exact GFX10.3 vertex shader pattern from Issue #917:
    //   - V# loaded from s17 + 0x40 into s[12:15]
    //   - s_buffer_load_dwordx2 s[22:23], s[12:15], 0x0
    //   - s_mov_b64 s[24:25], s12 (copies low 64 bits of V#)
    //   - s_buffer_load_dwordx2 s[12:13], s[12:15], s18 (reads s[12:15] AND overwrites s[12:13])
    //   - s_mov_b64 s[26:27], s14 (copies high 64 bits of V#)
    //   - scalar compare on V# word 2 (s26 / num_records) taints the V# load def
    //   - s_mov_b32 s12, s24 restores s12 before buffer_load_dword v2, v2, s[12:15], 0 offen
    //   - Synthesized RootDescriptor V# in s[12:15] from s[19:20] with s_buffer_load_* overwriting
    //     s17 and s19 while continuing to read s[12:15]
    //   - Subsequent table V# reloads from s16 + 0x40 and s17 + {0x0, 0x60, 0x80}
    //   - Final buffer_load_dword using the split-copied V# in s[24:27]
    //
    // Previously in S40, tainting def(s[12:15]) dropped indirect_smem_cbv_keys for the earlier
    // s_buffer_load_dwordx2 reads on s[12:15], emitting a `cb` binding with `source: None`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 17)); // s_mov_b32 s10, s17
    words.push(enc_sop1(0x03, 11, 0x80)); // s_mov_b32 s11, 0
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 0x7D, 0x40, false, false)); // s_load_dwordx4 s[12:15], s[10:11], 0x40
    words.extend_from_slice(&enc_smem(0x09, 22, 6, 0x7D, 0x0, false, false)); // s_buffer_load_dwordx2 s[22:23], s[12:15], 0x0
    words.push(enc_sop1(0x04, 24, 12)); // s_mov_b64 s[24:25], s[12:13]
    words.extend_from_slice(&enc_smem(0x09, 12, 6, 18, 0x0, false, false)); // s_buffer_load_dwordx2 s[12:13], s[12:15], s18
    words.push(enc_sop1(0x04, 26, 14)); // s_mov_b64 s[26:27], s[14:15]
    // Inspect V# word 2 (num_records) in s26 -> taints the V# load def!
    words.push(enc_sopc(0x06, 26, 128 + 0)); // s_cmp_eq_u32 s26, 0
    // Restore s12 from s24 and read storage buffer via s[12:15] (offen)
    words.push(enc_sop1(0x03, 12, 24)); // s_mov_b32 s12, s24
    let mubuf_s12_w0 = (0b111000u32 << 26) | (0x0Cu32 << 18) | (1u32 << 12); // buffer_load_dword offen
    let mubuf_s12_w1 = (0x80u32 << 24) | (3u32 << 16) | (2u32 << 8) | 2u32; // vdata=v2, vaddr=v2, srsrc=3 (s[12:15])
    words.extend_from_slice(&[mubuf_s12_w0, mubuf_s12_w1]);
    // Synthesize RootDescriptor V# in s[12:15] from s[19:20]
    words.push(enc_sop1(0x03, 12, 19)); // s_mov_b32 s12, s19
    words.push(enc_sop1(0x03, 13, 20)); // s_mov_b32 s13, s20
    words.push(enc_sop1(0x03, 14, 193)); // s_mov_b32 s14, -1
    words.push(enc_sop1(0x03, 15, 0xFF)); // s_mov_b32 s15, 0x31016fac
    words.push(0x3101_6FAC);
    words.extend_from_slice(&enc_smem(0x0B, 40, 6, 0x7D, 0x60, false, false)); // s_buffer_load_dwordx8 s[40:47], s[12:15], 0x60
    words.extend_from_slice(&enc_smem(0x08, 17, 6, 0x7D, 0x0, false, false)); // s_buffer_load_dword s17, s[12:15], 0x0
    words.extend_from_slice(&enc_smem(0x08, 19, 6, 0x7D, 0xC, false, false)); // s_buffer_load_dword s19, s[12:15], 0xc
    words.extend_from_slice(&enc_smem(0x08, 17, 6, 0x7D, 0x18, false, false)); // s_buffer_load_dword s17, s[12:15], 0x18
    // Reload table V# descriptors from s16 + 0x40 and s17 + {0x0, 0x60, 0x80}
    words.extend_from_slice(&enc_smem(0x02, 12, 8, 0x7D, 0x40, false, false)); // s_load_dwordx4 s[12:15], s[16:17], 0x40
    words.extend_from_slice(&enc_smem(0x08, 30, 6, 0x7D, 0x0, false, false)); // s_buffer_load_dword s30, s[12:15], 0x0
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x0, false, false)); // s_load_dwordx4 s[16:19], s[10:11], 0x0
    words.extend_from_slice(&enc_smem(0x08, 31, 8, 0x7D, 0x0, false, false)); // s_buffer_load_dword s31, s[16:19], 0x0
    words.extend_from_slice(&enc_smem(0x02, 40, 5, 0x7D, 0x60, false, false)); // s_load_dwordx4 s[40:43], s[10:11], 0x60
    words.extend_from_slice(&enc_smem(0x08, 32, 20, 0x7D, 0x0, false, false)); // s_buffer_load_dword s32, s[40:43], 0x0
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 0x7D, 0x80, false, false)); // s_load_dwordx4 s[12:15], s[10:11], 0x80
    words.extend_from_slice(&enc_smem(0x08, 33, 6, 0x7D, 0x0, false, false)); // s_buffer_load_dword s33, s[12:15], 0x0
    // Final buffer_load_dword using the split-copied V# in s[24:27] (srsrc=6)
    let mubuf_s24_w0 = (0b111000u32 << 26) | (0x0Cu32 << 18) | (1u32 << 12);
    let mubuf_s24_w1 = (0x80u32 << 24) | (6u32 << 16) | (3u32 << 8) | 2u32; // vdata=v3, vaddr=v2, srsrc=6 (s[24:27])
    words.extend_from_slice(&[mubuf_s24_w0, mubuf_s24_w1]);
    // Combine results and export pos0
    words.push(enc_vop2(0x03, 2, 22, 2)); // v2 += s22
    words.push(enc_vop2(0x03, 3, 30, 3)); // v3 += s30
    words.push(enc_vop2(0x03, 4, 31, 2)); // v4 = s31 + v2
    words.push(enc_vop2(0x03, 5, 32, 3)); // v5 = s32 + v3
    words.push(enc_vop2(0x03, 5, 33, 5)); // v5 += s33
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [2, 3, 4, 5]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a non-None reflected source (zero source: None): {:?}",
        out.bindings
    );

    let cbv_sources: Vec<WgslBindingSource> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "uniform")
        .map(|b| b.source.expect("uniform binding must have source"))
        .collect();
    assert_eq!(
        cbv_sources,
        vec![
            WgslBindingSource::Table {
                user_sgpr: 16,
                table_byte_offset: 0x40,
            },
            WgslBindingSource::Table {
                user_sgpr: 17,
                table_byte_offset: 0x0,
            },
            WgslBindingSource::Table {
                user_sgpr: 17,
                table_byte_offset: 0x40,
            },
            WgslBindingSource::Table {
                user_sgpr: 17,
                table_byte_offset: 0x60,
            },
            WgslBindingSource::Table {
                user_sgpr: 17,
                table_byte_offset: 0x80,
            },
            WgslBindingSource::RootDescriptor {
                user_sgpr: 19,
                table_byte_offset: None,
            },
            WgslBindingSource::RootConstants { user_sgpr: 18 },
        ],
        "bindings: {:?}",
        out.bindings
    );

    let sbufs: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "read-only-storage")
        .collect();
    assert_eq!(sbufs.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(
        sbufs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 17,
            table_byte_offset: 0x40,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s41_vsharp_word23_recovery_cfg_unwritten_scratch_and_merged_branch_defs() {
    // Exercises three additional S41 reflection fixes in one vertex shader:
    //   1. Dynamic base-address offset on V# words 0..1 (`s_add_u32 s12, s24, s22;
    //      s_addc_u32 s13, s25, 0`) while words 2..3 (`s14..s15`) still carry intact
    //      `TableDesc(s17, 0x40 + 8/12)` -> recovers `Table(s17, 0x40)` for both
    //      `s_buffer_load_dword` and `buffer_load_dword`.
    //   2. High scratch SGPR `s[40:43]` (`>= s32`, starts `Unwritten`) initialized inside
    //      an `if` branch (`s17 + 0x60`) and consumed after the merge -> keeps `Table(s17, 0x60)`
    //      instead of being wiped to `Unknown` by the unwritten skip edge.
    //   3. Two branches of an `if/else` diamond both load `s[44:47]` from `s17 + 0x80`
    //      at distinct instructions (`d1` and `d2`) and merge before `s_buffer_load_dword` ->
    //      BOTH `d1` and `d2` are suppressed (no leaked `RootDescriptor(s17)` CBV).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 17)); // s10 = s17
    words.push(enc_sop1(0x03, 11, 0x80)); // s11 = 0
    words.extend_from_slice(&enc_smem(0x02, 12, 5, 0x7D, 0x40, false, false)); // V# @ s17+0x40
    words.extend_from_slice(&enc_smem(0x09, 22, 6, 0x7D, 0x0, false, false)); // s[22:23] = dynamic data
    words.push(enc_sop1(0x04, 24, 12)); // s[24:25] = s[12:13]
    // Dynamic offset added to base_addr_lo/hi of s[12:15]; s[14:15] remain TableDesc(s17, 72/76)
    words.push(enc_sop2(0x00, 12, 24, 22)); // s_add_u32 s12, s24, s22 (Unknown!)
    words.push(enc_sop2(0x04, 13, 25, 128 + 0)); // s_addc_u32 s13, s25, 0 (Unknown!)
    words.extend_from_slice(&enc_smem(0x08, 28, 6, 0x7D, 0x0, false, false)); // s_buffer_load_dword s28, s[12:15], 0
    let mubuf_w0 = (0b111000u32 << 26) | (0x0Cu32 << 18) | (1u32 << 12);
    let mubuf_w1 = (0x80u32 << 24) | (3u32 << 16) | (2u32 << 8) | 2u32;
    words.extend_from_slice(&[mubuf_w0, mubuf_w1]); // buffer_load_dword v2, v2, s[12:15], 0 offen

    // 2. Skip-if initializing high scratch SGPR s[40:43] (`Unwritten` on skip path)
    words.push(enc_sopc(0x06, 22, 128 + 0));
    let skip_branch_idx = words.len();
    words.push(0); // s_cbranch_scc0 AFTER_INIT
    words.extend_from_slice(&enc_smem(0x02, 40, 5, 0x7D, 0x60, false, false)); // s[40:43] = V# @ s17+0x60
    let after_init_off = words.len() * 4;
    words[skip_branch_idx] = enc_sopp(0x04, branch_simm(skip_branch_idx * 4, after_init_off));
    words.extend_from_slice(&enc_smem(0x08, 29, 20, 0x7D, 0x0, false, false)); // s_buffer_load_dword s29, s[40:43], 0

    // 3. If/else diamond loading s[44:47] from s17+0x80 on BOTH branches (d1 and d2)
    words.push(enc_sopc(0x06, 23, 128 + 0));
    let diamond_cbranch_idx = words.len();
    words.push(0); // s_cbranch_scc0 ELSE
    words.extend_from_slice(&enc_smem(0x02, 44, 5, 0x7D, 0x80, false, false)); // d1: s[44:47] @ s17+0x80
    let diamond_sbranch_idx = words.len();
    words.push(0); // s_branch MERGE
    let else_off = words.len() * 4;
    words.extend_from_slice(&enc_smem(0x02, 44, 5, 0x7D, 0x80, false, false)); // d2: s[44:47] @ s17+0x80
    let merge_off = words.len() * 4;
    words[diamond_cbranch_idx] = enc_sopp(0x04, branch_simm(diamond_cbranch_idx * 4, else_off));
    words[diamond_sbranch_idx] = enc_sopp(0x02, branch_simm(diamond_sbranch_idx * 4, merge_off));
    words.extend_from_slice(&enc_smem(0x08, 30, 22, 0x7D, 0x0, false, false)); // s_buffer_load_dword s30, s[44:47], 0

    words.push(enc_vop2(0x03, 2, 28, 2));
    words.push(enc_vop2(0x03, 3, 29, 2));
    words.push(enc_vop2(0x03, 4, 30, 3));
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [2, 3, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a non-None reflected source: {:?}",
        out.bindings
    );

    let cbv_sources: Vec<WgslBindingSource> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "uniform")
        .map(|b| b.source.expect("uniform binding must have source"))
        .collect();
    assert_eq!(
        cbv_sources,
        vec![
            WgslBindingSource::Table {
                user_sgpr: 17,
                table_byte_offset: 0x40,
            },
            WgslBindingSource::Table {
                user_sgpr: 17,
                table_byte_offset: 0x60,
            },
            WgslBindingSource::Table {
                user_sgpr: 17,
                table_byte_offset: 0x80,
            },
        ],
        "merged branch V# defs must both be suppressed without leaking RootDescriptor(17): {:?}",
        out.bindings
    );
    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .expect("expected read-only-storage binding");
    assert_eq!(
        sbuf.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 17,
            table_byte_offset: 0x40,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s42_buffer_pulling_vertex_stage_emits_vertex_index_mode_and_no_bogus_locations() {
    // Reproduces #949 (1,687 buffer-pulling vertex stages):
    //   - Loads V# from user-data descriptor table `s8 + 0x20` (`TableDesc`)
    //   - Synthesizes a root descriptor V# from `s10` (`RootDescriptor`)
    //   - Pulls vertex data via MUBUF `buffer_load_dwordx4` using `v1` (SV_InstanceID /
    //     read-before-write VGPR >= 1) and `v0` (SV_VertexID)
    //   - Zero IA `VbDesc` vertex fetches!
    // Must emit `vertex_input_mode == "vertex_index"`, empty `vertex_inputs` (omitted in JSON),
    // `@builtin(vertex_index)` with NO unused `@location(...)` inputs on `vs_main`, and 100%
    // reflected binding sources.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0 (zero-extend table ptr s8)
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x20, false, false)); // TableDesc V# @ s8+0x20 -> s[12:15]
    // Synthesized root descriptor V# in s[16:19] from user SGPR s10
    words.push(enc_sop1(0x03, 16, 10)); // s16 = s10 (UserTable 10)
    words.push(enc_sop1(0x03, 17, 0x80)); // s17 = 0
    words.push(enc_sop1(0x03, 18, 0xFF)); // s18 = 0xFFFFFFFF (num_records)
    words.push(0xFFFF_FFFF);
    words.push(enc_sop1(0x03, 19, 0xFF)); // s19 = rsrc_word3
    words.push(0x3101_4000);
    // MUBUF buffer_load_dwordx4 (0x0E) offen=1 using vaddr=v1 (reads v1 before write!) from s[12:15]
    let mubuf1_w0 = (0b111000u32 << 26) | (0x0Eu32 << 18) | (1u32 << 12);
    let mubuf1_w1 = (0x80u32 << 24) | (3u32 << 16) | (4u32 << 8) | 1u32;
    words.extend_from_slice(&[mubuf1_w0, mubuf1_w1]);
    // MUBUF buffer_load_dwordx4 (0x0E) offen=1 using vaddr=v0 from root descriptor s[16:19]
    let mubuf2_w0 = (0b111000u32 << 26) | (0x0Eu32 << 18) | (1u32 << 12);
    let mubuf2_w1 = (0x80u32 << 24) | (4u32 << 16) | (8u32 << 8) | 0u32;
    words.extend_from_slice(&[mubuf2_w0, mubuf2_w1]);
    words.push(enc_vop2(0x03, 4, 256 + 4, 8)); // v4 += v8
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Vertex);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.binding_summary.vertex_input_mode, "vertex_index",
        "buffer-pulling VS with zero IA VbDesc fetches must NOT report vertex_input_mode=attributes"
    );
    assert!(out.vertex_inputs.is_empty(), "vertex_inputs: {:?}", out.vertex_inputs);
    assert!(
        out.wgsl.contains("@builtin(vertex_index)"),
        "WGSL must declare @builtin(vertex_index):\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("struct VsIn"),
        "buffer-pulling VS must not declare unused VsIn @location inputs:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("@location(0) position"),
        "buffer-pulling VS must not declare synthetic @location(0) position:\n{}",
        out.wgsl
    );
    assert_eq!(out.bindings.len(), 2, "bindings: {:?}", out.bindings);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );
    let json = out.to_json();
    assert!(
        json.contains("\"vertex_input_mode\": \"vertex_index\""),
        "JSON:\n{json}"
    );
    assert!(!json.contains("\"vertex_inputs\""), "JSON:\n{json}");
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s43_inline_sampler_sdwords_from_salu_const_ops_and_copies() {
    // Tests Timon's exact #950 inline S# sampler JSON contract:
    //   {"inline_sampler": {"sdwords": [d0, d1, d2, d3]}}
    // Constructs TWO real GFX10 S# descriptors using a broad mix of SALU constant ops:
    //   Sampler A = [0x92, 0x00F0_0000, 0x0850_0000, 0] (clamp-to-edge bilinear, max LOD 15)
    //     - d0 via s_movk_i32 + s_or_b32
    //     - d1 via s_bfm_b32
    //     - d2 via s_movk_i32 + s_pack_ll_b32_b16
    //     - d3 via self s_xor_b32 s23, s8, s8 -> 0
    //     - copied via s_mov_b64 into s[28:31] and reused (must deduplicate to 1 binding!)
    //   Sampler B = [0x3000, 0x00F0_0000, 0x0400_0000, 0] (comparison sampler)
    //     - d0/d1 seeded via s_bfm_b64 s[32:33], 4, 52 -> [0, 0x00F0_0000]
    //     - d0 overwritten via sign-extended negative s_movk_i32 (-16) -> s_not_b32 (0xF) ->
    //       s_lshl_b32 (, 12) (0xF000) -> s_sub_u32 (, 0xC000) -> 0x3000
    //     - d2 via inline float constant 244 (2.0f32 = 0x4000_0000) -> s_lshr_b32 (, 4) -> 0x0400_0000
    //     - d3 via s_bfe_u32 + s_add_u32 + s_and_b32 -> 0
    //   Also verifies s_pack_lh_b32_b16 and s_pack_hh_b32_b16 constant folding in Sampler C.
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x03, 40, 4, 0x7D, 0x00, false, false)); // T# @ s8+0 -> s[40:47]

    // Sampler A in s[20:23]: [0x92, 0x00F0_0000, 0x0850_0000, 0]
    words.push(enc_sopk(0x00, 20, 0x0090)); // s_movk_i32 s20, 0x0090
    words.push(enc_sop2(0x10, 20, 20, 128 + 2)); // s_or_b32 s20, s20, 2 -> 0x92
    words.push(enc_sop2(0x24, 21, 128 + 4, 128 + 20)); // s_bfm_b32 s21, 4, 20 -> 0x00F0_0000
    words.push(enc_sopk(0x00, 26, 0x0850)); // s_movk_i32 s26, 0x0850
    words.push(enc_sop2(0x32, 22, 128 + 0, 26)); // s_pack_ll_b32_b16 s22, 0, s26 -> 0x0850_0000
    words.push(enc_sop2(0x12, 23, 8, 8)); // s_xor_b32 s23, s8, s8 -> 0

    // Copy Sampler A into s[28:31] via s_mov_b64
    words.push(enc_sop1(0x04, 28, 20)); // s_mov_b64 s[28:29], s[20:21]
    words.push(enc_sop1(0x04, 30, 22)); // s_mov_b64 s[30:31], s[22:23]

    // Sampler B in s[32:35]: [0x3000, 0x00F0_0000, 0x0400_0000, 0]
    words.push(enc_sop2(0x25, 32, 128 + 4, 128 + 52)); // s_bfm_b64 s[32:33], 4, 52 -> [0, 0x00F0_0000]
    words.push(enc_sopk(0x00, 32, (-16i16) as u16)); // s_movk_i32 s32, -16 (0xFFFF_FFF0)
    words.push(enc_sop1(0x07, 32, 32)); // s_not_b32 s32, s32 -> 0xF
    words.push(enc_sop2(0x1E, 32, 32, 128 + 12)); // s_lshl_b32 s32, s32, 12 -> 0xF000
    words.push(enc_sop2(0x01, 32, 32, 0xFF)); // s_sub_u32 s32, s32, 0xC000 -> 0x3000
    words.push(0x0000_C000);
    words.push(enc_sop1(0x03, 34, 244)); // s_mov_b32 s34, 2.0 (0x4000_0000)
    words.push(enc_sop2(0x20, 34, 34, 128 + 4)); // s_lshr_b32 s34, s34, 4 -> 0x0400_0000
    words.push(enc_sop1(0x03, 35, 0xFF)); // s_mov_b32 s35, 0x1234_5678
    words.push(0x1234_5678);
    words.push(enc_sop2(0x27, 35, 35, 0xFF)); // s_bfe_u32 s35, s35, off=8/w=4 -> 0x6
    words.push(0x0004_0008);
    words.push(enc_sop2(0x00, 35, 35, 128 + 10)); // s_add_u32 s35, s35, 10 -> 0x10
    words.push(enc_sop2(0x0E, 35, 35, 128 + 0)); // s_and_b32 s35, s35, 0 -> 0

    // Sampler C in s[36:39]: exercises s_pack_lh_b32_b16 and s_pack_hh_b32_b16
    words.push(enc_sop1(0x03, 36, 0xFF));
    words.push(0x1111_0092);
    words.push(enc_sop1(0x03, 37, 0xFF));
    words.push(0x00F0_2222);
    words.push(enc_sop2(0x33, 36, 36, 37)); // s_pack_lh_b32_b16 -> 0x00F0_0092
    words.push(enc_sop2(0x34, 37, 36, 37)); // s_pack_hh_b32_b16 -> 0x00F0_00F0
    words.push(enc_sop1(0x03, 38, 128 + 0));
    words.push(enc_sop1(0x03, 39, 128 + 0));

    // Sample with Sampler A (s[20:23]), copied Sampler A (s[28:31]), Sampler B (s[32:35]), Sampler C (s[36:39])
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 4, 10, 5)); // ssamp=5 -> s[20:23]
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 8, 10, 7)); // ssamp=7 -> s[28:31] (dup of A!)
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 12, 10, 8)); // ssamp=8 -> s[32:35]
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 16, 10, 9)); // ssamp=9 -> s[36:39]
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 4, 256 + 4, 12));
    words.push(enc_vop2(0x03, 4, 256 + 4, 16));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);

    let samps: Vec<_> = out.bindings.iter().filter(|b| b.kind == "sampler").collect();
    assert_eq!(
        samps.len(),
        3,
        "copied Sampler A quad must deduplicate; expected 3 distinct inline samplers: {:?}",
        samps
    );
    let sources: Vec<WgslBindingSource> = samps
        .iter()
        .map(|s| s.source.expect("sampler must have reflected source"))
        .collect();
    assert!(sources.contains(&WgslBindingSource::InlineSampler {
        sdwords: [0x92, 0x00F0_0000, 0x0850_0000, 0],
    }));
    assert!(sources.contains(&WgslBindingSource::InlineSampler {
        sdwords: [0x3000, 0x00F0_0000, 0x0400_0000, 0],
    }));
    assert!(sources.contains(&WgslBindingSource::InlineSampler {
        sdwords: [0x00F0_0092, 0x00F0_00F0, 0, 0],
    }));

    let json = out.to_json();
    assert!(
        json.contains("\"inline_sampler\": {\"sdwords\": [146, 15728640, 139460608, 0]}"),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"inline_sampler\": {\"sdwords\": [12288, 15728640, 67108864, 0]}"),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s43_inline_sampler_with_unknown_word_falls_back_to_static_sampler() {
    // When word 0 is ConstImmediate but another word in s[20:23] is dynamic/ambiguous
    // (e.g. s_cselect_b32 between two different constants -> value: None), we must NOT
    // fabricate sdwords — fall back cleanly to StaticSampler { index: 0 }.
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x00, false, false)); // T# @ s8+0
    words.push(enc_sop1(0x03, 20, 128 + 1)); // s20 = 1 (known const)
    words.push(enc_sopc(0x06, 8, 128 + 0)); // s_cmp_eq_u32 s8, 0
    words.push(enc_sop2(0x0A, 21, 128 + 2, 128 + 3)); // s_cselect_b32 s21, 2, 3 -> value: None!
    words.push(enc_sop1(0x03, 22, 128 + 0));
    words.push(enc_sop1(0x03, 23, 128 + 0));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 4, 6, 5)); // ssamp=5 -> s[20:23]
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let samp = out.bindings.iter().find(|b| b.kind == "sampler").unwrap();
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::StaticSampler { index: 0 })
    );
    let json = out.to_json();
    assert!(json.contains("\"static_sampler\": 0"), "JSON:\n{json}");
    assert!(!json.contains("\"inline_sampler\""), "JSON:\n{json}");
    assert_naga_wgsl_valid(&out.wgsl);
}

// -- S44 (#482): High SGPR descriptors (s[100:107]/s[104:107]+vcc), Wave32 v_cmp,
//                high-bit masked ResourceHeap index, T# word-pair recovery & 3-XOR swap --

#[test]
fn s44_descriptors_and_inline_sampler_spanning_s104_to_vcc_hi() {
    // GFX10.3 descriptor loads & inline samplers can span s104..s105 + vcc_lo(106)/vcc_hi(107):
    //   1. T# via `s_load_dwordx8 s[100:107], s[8:9], 0x40` -> Table(s8, 0x40)
    //   2. S# via `s_load_dwordx4 s[104:107], s[10:11], 0x60` -> Table(s10, 0x60)
    //   3. Inline S# via `s_bfm_b64 s[104:105], 2, 54` + `s_mov_b64 vcc, 0x18500000`
    //      -> InlineSampler([0, 0x00C0_0000, 0x1850_0000, 0])
    //   4. Subsequent `v_cmp_lt_f32 vcc, 0, v4` clears vcc_lo/vcc_hi so reusing s[104:107]
    //      cannot leak stale vcc constants into an InlineSampler (falls back to StaticSampler).
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.push(enc_sop1(0x03, 11, 0x80)); // s11 = 0
    words.extend_from_slice(&enc_smem(0x03, 100, 4, 0x7D, 0x40, false, false)); // T#0 @ s8+0x40 -> s[100:107]
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x20, false, false)); // S#0 @ s10+0x20 -> s[16:19]
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 4, 25, 4)); // srsrc=25 (s[100:107]), ssamp=4 (s[16:19])

    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x80, false, false)); // T#1 @ s8+0x80 -> s[24:31]
    words.extend_from_slice(&enc_smem(0x02, 104, 5, 0x7D, 0x60, false, false)); // S#1 @ s10+0x60 -> s[104:107]
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 8, 6, 26)); // srsrc=6 (s[24:31]), ssamp=26 (s[104:107])

    // Materialize inline S# in s[104:105] + vcc (106..=107)
    words.push(enc_sop2(0x25, 104, 128 + 2, 128 + 54)); // s_bfm_b64 s[104:105], 2, 54 -> [0, 0x00C0_0000]
    words.push(enc_sop1(0x04, 106, 0xFF)); // s_mov_b64 vcc, 0x1850_0000 -> [0x1850_0000, 0]
    words.push(0x1850_0000);
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 12, 6, 26)); // ssamp=26 -> InlineSampler!

    // Clobber vcc via VOPC v_cmp_lt_f32 vcc, 0, v4 -> must invalidate origins[106..=107]
    words.push(enc_vopc(0x01, 128 + 0, 4));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 16, 6, 26)); // ssamp=26 -> StaticSampler fallback

    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 4, 256 + 4, 12));
    words.push(enc_vop2(0x03, 4, 256 + 4, 16));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );

    let tex_sources: Vec<WgslBindingSource> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "texture_2d")
        .map(|b| b.source.unwrap())
        .collect();
    assert!(tex_sources.contains(&WgslBindingSource::Table {
        user_sgpr: 8,
        table_byte_offset: 0x40,
    }));
    assert!(tex_sources.contains(&WgslBindingSource::Table {
        user_sgpr: 8,
        table_byte_offset: 0x80,
    }));

    let samp_sources: Vec<WgslBindingSource> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "sampler")
        .map(|b| b.source.unwrap())
        .collect();
    assert!(samp_sources.contains(&WgslBindingSource::Table {
        user_sgpr: 10,
        table_byte_offset: 0x20,
    }));
    assert!(samp_sources.contains(&WgslBindingSource::Table {
        user_sgpr: 10,
        table_byte_offset: 0x60,
    }));
    assert!(samp_sources.contains(&WgslBindingSource::InlineSampler {
        sdwords: [0, 0x00C0_0000, 0x1850_0000, 0],
    }));
    assert!(samp_sources.contains(&WgslBindingSource::StaticSampler { index: 0 }));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s44_wave32_vcmp_does_not_clobber_adjacent_tsharp_or_table_ptr() {
    // Wave32 shader using `s_mov_b32 s10, exec_lo` and `s_wqm_b32 exec_lo, exec_lo`:
    //   - `v_cmp_gt_i32 s11, 3, v0` writes ONLY 32-bit `s11` and must NOT clobber `s12`
    //     (holding `UserTable(s9)`).
    //   - `v_cmp_le_u32 s39, 10, v0` writes ONLY 32-bit `s39` and must NOT clobber `s40`
    //     (word 0 of T# `s[40:47]`).
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_sop1(0x03, 12, 9)); // s12 = s9 (UserTable 9)
    words.push(enc_sop1(0x03, 13, 0x80)); // s13 = 0
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.push(enc_sop1(0x03, 10, 126)); // s_mov_b32 s10, exec_lo (Wave32 signal)
    words.push(enc_sop1(0x09, 126, 126)); // s_wqm_b32 exec_lo, exec_lo (Wave32 signal)
    words.extend_from_slice(&enc_smem(0x03, 40, 4, 0x7D, 0x40, false, false)); // T# @ s8+0x40 -> s[40:47]
    // Wave32 32-bit VOP3 compares into odd SGPRs immediately preceding s12 and s40:
    words.extend_from_slice(&enc_vop3(0x84, 11, 128 + 3, 256 + 2, 0, false, 0, 0, 0)); // v_cmp_gt_i32 s11, 3, v2
    words.extend_from_slice(&enc_vop3(0xC3, 39, 128 + 10, 256 + 2, 0, false, 0, 0, 0)); // v_cmp_le_u32 s39, 10, v2
    // Use s[12:13] to load a CBV V# and s[40:47] for image_load:
    words.extend_from_slice(&enc_smem(0x02, 24, 6, 0x7D, 0x60, false, false)); // V# @ s9+0x60 -> s[24:27]
    words.extend_from_slice(&enc_smem(0x08, 15, 12, 0x7D, 0x10, false, false)); // s_buffer_load_dword s15, s[24:27], 0x10
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 2, 4, 10, 0)); // image_load v4, v2, s[40:47]
    words.push(enc_vop2(0x03, 4, 15, 4)); // v4 += s15
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "Wave32 v_cmp must not clobber adjacent s12/s40: {:?}",
        out.bindings
    );
    let cbv = out.bindings.iter().find(|b| b.kind == "uniform").unwrap();
    assert_eq!(
        cbv.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 9,
            table_byte_offset: 0x60,
        })
    );
    let texs: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "texture_2d")
        .collect();
    assert_eq!(texs.len(), 1, "expected 1 texture binding: {:?}", texs);
    assert_eq!(
        texs[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x40,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s44_high_bit_masked_root_constant_resource_heap_and_tsharp_recovery() {
    // Vertex shader exercising:
    //   1. `s_and_b32 s13, s14, 0x7fffffff` (strips high flag bit 31) followed by
    //      `s_lshl_b32 s13, s13, 5` (shifts bits 31..27 out of 32-bit soffset) ->
    //      `s_load_dwordx4 s[16:19], s[18:19], s13` -> both `s_buffer_load_dwordx2` and
    //      `buffer_load_dword` emit `ResourceHeap { base_user_sgpr: 18, stride: 32, index: s14 << 5 }`,
    //      suppress the V# load (no leaked `RootDescriptor(s18)`), and keep `vertex_input_mode == "vertex_index"`.
    //   2. T# word-0 overwrite recovery via `resolve_tsharp_origin` (words 2..7 intact).
    let mut words = Vec::new();
    words.push(enc_sop2(0x0E, 13, 14, 0xFF)); // s_and_b32 s13, s14, 0x7fffffff
    words.push(0x7FFF_FFFF);
    words.push(enc_sop1(0x03, 19, 0x80)); // s19 = 0
    words.push(enc_sop2(0x1E, 13, 13, 128 + 5)); // s_lshl_b32 s13, s13, 5
    words.extend_from_slice(&enc_smem(0x02, 16, 9, 13, 0, false, false)); // s_load_dwordx4 s[16:19], s[18:19], s13
    words.extend_from_slice(&enc_smem(0x09, 20, 8, 0x7D, 0, false, false)); // s_buffer_load_dwordx2 s[20:21], s[16:19], 0
    let mubuf_w0 = (0b111000u32 << 26) | (0x0Cu32 << 18) | (1u32 << 12); // buffer_load_dword offen
    let mubuf_w1 = (0x80u32 << 24) | (4u32 << 16) | (4u32 << 8) | 0u32; // vdata=v4, vaddr=v0, srsrc=4 (s[16:19])
    words.extend_from_slice(&[mubuf_w0, mubuf_w1]);

    // T# loaded from s8+0x60 into s[32:39], then word 0 (s32) overwritten by dynamic s20
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x03, 32, 4, 0x7D, 0x60, false, false)); // T# @ s8+0x60
    words.push(enc_sop1(0x03, 32, 20)); // overwrite T# word 0 with dynamic data from CBV
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 4, 8, 8, 0)); // image_load v8, v4, s[32:39]
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 4, 21, 4));
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.binding_summary.vertex_input_mode, "vertex_index");
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );
    let expected_heap = WgslBindingSource::ResourceHeap {
        base_user_sgpr: 18,
        stride: 32,
        index_user_sgpr: 14,
        index_shift: 5,
    };
    let cbv = out.bindings.iter().find(|b| b.kind == "uniform").unwrap();
    assert_eq!(cbv.source, Some(expected_heap));
    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .unwrap();
    assert_eq!(sbuf.source, Some(expected_heap));
    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").unwrap();
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x60,
        })
    );
    assert!(
        !out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::RootDescriptor { user_sgpr: 18, .. })
        )),
        "must not leak bogus RootDescriptor(s18): {:?}",
        out.bindings
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Negative guard: masking with 0x0000FFFF clears bits 31..16 which are NOT all shifted out
    // by `<< 5`, so it must NOT promote to ResourceHeap.
    let mut neg = Vec::new();
    neg.push(enc_sop2(0x0E, 13, 14, 0xFF)); // s_and_b32 s13, s14, 0x0000ffff
    neg.push(0x0000_FFFF);
    neg.push(enc_sop1(0x03, 19, 0x80));
    neg.push(enc_sop2(0x1E, 13, 13, 128 + 5)); // s_lshl_b32 s13, s13, 5
    neg.extend_from_slice(&enc_smem(0x02, 16, 9, 13, 0, false, false));
    neg.extend_from_slice(&enc_smem(0x09, 20, 8, 0x7D, 0, false, false));
    neg.push(enc_vop2(0x03, 4, 20, 0));
    neg.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    neg.push(enc_sopp(0x01, 0));
    let neg_out = translate_as(&neg, Rdna2StageOverride::Vertex);
    assert!(
        !neg_out
            .bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::ResourceHeap { .. }))),
        "must not fabricate ResourceHeap when non-shifted bits are masked: {:?}",
        neg_out.bindings
    );
}

#[test]
fn s44_three_xor_in_place_sgpr_swap_preserves_root_descriptor_origin() {
    // Reproduces the 3-XOR in-place register swap used to pack a 64-bit RootDescriptor VA
    // from s[11:12] into s[12:13] without a temp SGPR:
    //   s13 = s11; s14 = -1; s15 = 0x31016fac;
    //   s13 ^= s12; s12 ^= s13; s13 ^= s12; -> s[12:13] = (s11, s12)
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 13, 11)); // s13 = s11 (UserTable 11)
    words.push(enc_sop1(0x03, 14, 193)); // s14 = -1
    words.push(enc_sop1(0x03, 15, 0xFF)); // s15 = 0x31016fac
    words.push(0x3101_6FAC);
    words.push(enc_sop2(0x12, 13, 13, 12)); // s_xor_b32 s13, s13, s12
    words.push(enc_sop2(0x12, 12, 13, 12)); // s_xor_b32 s12, s13, s12 -> s12 = UserTable(11)
    words.push(enc_sop2(0x12, 13, 13, 12)); // s_xor_b32 s13, s13, s12 -> s13 = UserTable(12)
    words.extend_from_slice(&enc_smem(0x08, 24, 6, 0x7D, 0x0, false, false)); // s_buffer_load_dword s24, s[12:15], 0
    words.push(enc_vop2(0x03, 4, 24, 0));
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let cbv = out.bindings.iter().find(|b| b.kind == "uniform").unwrap();
    assert_eq!(
        cbv.source,
        Some(WgslBindingSource::RootDescriptor {
            user_sgpr: 11,
            table_byte_offset: None,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

// -- S45 (#1041, #482): 64-bit 3-XOR pair swap (`s_xor_b64`), 64-bit carry/borrow pointer
//                       arithmetic (`s_addc_u32`/`s_subb_u32`/`src_scc`), `DynamicHeapDesc`
//                       constant offsets, GFX10.3 `PatchedDescWord` V# (1,3)/(1,2) recovery,
//                       idempotent self-AND/OR/MIN/MAX, and `s_cselect_b32`/`s_cselect_b64` --

#[test]
fn s45_sixty_four_bit_three_xor_pair_swap_preserves_tsharp_origin() {
    // Reproduces 4 chained 64-bit 3-XOR in-place swaps (`s_xor_b64`, SOP2 0x13) exchanging
    // two 8-SGPR T# descriptors s[24:31] (s8+0x40) <-> s[32:39] (s8+0x80) without temps.
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.push(enc_sop1(0x03, 11, 0x80)); // s11 = 0
    words.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x40, false, false)); // T#A @ s8+0x40 -> s[24:31]
    words.extend_from_slice(&enc_smem(0x03, 32, 4, 0x7D, 0x80, false, false)); // T#B @ s8+0x80 -> s[32:39]
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x20, false, false)); // S# @ s10+0x20 -> s[16:19]

    // 4x 3-XOR 64-bit swaps: s[24+2k : 25+2k] <-> s[32+2k : 33+2k]
    for k in 0..4u8 {
        let a = 24 + 2 * k;
        let b = 32 + 2 * k;
        words.push(enc_sop2(0x13, a, a, b)); // s_xor_b64 a, a, b
        words.push(enc_sop2(0x13, b, a, b)); // s_xor_b64 b, a, b -> b gets original a
        words.push(enc_sop2(0x13, a, a, b)); // s_xor_b64 a, a, b -> a gets original b
    }

    // Sample ONLY swapped s[24:31] (originally T#A @ 0x40, now T#B @ 0x80) to prove the
    // 4x 64-bit 3-XOR swap genuinely exchanged T#A and T#B rather than leaving 0x40 in place.
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 4, 6, 4)); // srsrc=6 (s[24:31]), ssamp=4 (s[16:19])
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );
    let texs: Vec<WgslBindingSource> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "texture_2d")
        .map(|b| b.source.unwrap())
        .collect();
    assert_eq!(
        texs,
        vec![WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x80,
        }],
        "s_xor_b64 3-XOR pair swap must move T#B (0x80) into s[24:31]: {:?}",
        texs
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Negative guard: incomplete 1-step `s_xor_b64` across all 4 pairs corrupts the descriptor
    // and must NOT fabricate a Table source.
    let mut neg = Vec::new();
    neg.push(enc_vintrp(0, 2, 0, 0, 0));
    neg.push(enc_vintrp(0, 3, 0, 1, 0));
    neg.push(enc_sop1(0x03, 9, 0x80));
    neg.extend_from_slice(&enc_smem(0x03, 24, 4, 0x7D, 0x40, false, false));
    neg.extend_from_slice(&enc_smem(0x03, 32, 4, 0x7D, 0x80, false, false));
    for k in 0..4u8 {
        let a = 24 + 2 * k;
        let b = 32 + 2 * k;
        neg.push(enc_sop2(0x13, a, a, b)); // single XOR only — NOT a completed swap!
    }
    neg.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 2, 4, 6, 0)); // image_load from s[24:31]
    neg.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    neg.push(enc_sopp(0x01, 0));
    let neg_out = translate_as(&neg, Rdna2StageOverride::Pixel);
    let neg_tex = neg_out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .unwrap();
    assert_eq!(
        neg_tex.source, None,
        "incomplete s_xor_b64 must not fabricate provenance: {:?}",
        neg_tex
    );
}

#[test]
fn s45_addc_subb_and_src_scc_high_word_pointer_arithmetic_and_dynamic_heap_offset() {
    // Exercises sound 64-bit pointer arithmetic:
    //   1. `s_add_u32 s10, s8, 0x40` + `s_addc_u32 s11, s9, 0` -> Table(s8, +0x40);
    //      `s_load_dwordx4 s[16:19], s[10:11], 0x20` -> CBV @ Table(s8, 0x60).
    //   2. `s_sub_u32 s12, s10, 0x20` + `s_subb_u32 s13, s11, 0` -> Table(s8, +0x20);
    //      `s_load_dwordx4 s[20:23], s[12:13], 0x10` -> CBV @ Table(s8, 0x30).
    //   3. `s_add_u32 s16, s16, 0x40` + `s_add_u32 s17, s17, src_scc (253)` on TableDesc V#
    //      high word -> preserves Table(s8, 0x60) for `s_buffer_load_dword`.
    //   4. `DynamicHeapDesc` constant offset: `s_load_dwordx4 s[24:27], s[18:19], s14<<5` +
    //      `s_add_u32 s24, s24, 0x40` + `s_addc_u32 s25, s25, 0` -> preserves ResourceHeap.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.push(enc_sop1(0x03, 19, 0x80)); // s19 = 0

    // 1. 64-bit add with carry: s[10:11] = s[8:9] + 0x40
    words.push(enc_sop2(0x00, 10, 8, 128 + 64)); // s_add_u32 s10, s8, 64
    words.push(enc_sop2(0x04, 11, 9, 128 + 0)); // s_addc_u32 s11, s9, 0
    words.extend_from_slice(&enc_smem(0x02, 32, 5, 0x7D, 0x20, false, false)); // s[32:35] @ s[10:11]+0x20 -> s8+0x60

    // 2. 64-bit sub with borrow: s[12:13] = s[10:11] - 0x20
    words.push(enc_sop2(0x01, 12, 10, 128 + 32)); // s_sub_u32 s12, s10, 32
    words.push(enc_sop2(0x05, 13, 11, 128 + 0)); // s_subb_u32 s13, s11, 0
    words.extend_from_slice(&enc_smem(0x02, 36, 6, 0x7D, 0x10, false, false)); // s[36:39] @ s[12:13]+0x10 -> s8+0x30

    // 3. 64-bit base bump on TableDesc V# s[32:35] using `src_scc` (253) on word 1
    words.push(enc_sop2(0x00, 32, 32, 128 + 64)); // s_add_u32 s32, s32, 64
    words.push(enc_sop2(0x00, 33, 33, 253)); // s_add_u32 s33, s33, scc
    words.extend_from_slice(&enc_smem(0x08, 28, 16, 0x7D, 0, false, false)); // s_buffer_load_dword s28, s[32:35], 0
    words.extend_from_slice(&enc_smem(0x08, 29, 18, 0x7D, 0, false, false)); // s_buffer_load_dword s29, s[36:39], 0

    // 4. DynamicHeapDesc V# with constant byte offset + carry on word 1 (s[18:19] untouched)
    words.push(enc_sop2(0x1E, 15, 14, 128 + 5)); // s_lshl_b32 s15, s14, 5
    words.extend_from_slice(&enc_smem(0x02, 24, 9, 15, 0, false, false)); // s_load_dwordx4 s[24:27], s[18:19], s15
    words.push(enc_sop2(0x00, 24, 24, 128 + 64)); // s_add_u32 s24, s24, 64
    words.push(enc_sop2(0x04, 25, 25, 128 + 0)); // s_addc_u32 s25, s25, 0
    let mubuf_w0 = (0b111000u32 << 26) | (0x0Cu32 << 18) | (1u32 << 12); // buffer_load_dword offen
    let mubuf_w1 = (0x80u32 << 24) | (6u32 << 16) | (4u32 << 8) | 0u32; // srsrc=6 (s[24:27]), vdata=v4, vaddr=v0
    words.extend_from_slice(&[mubuf_w0, mubuf_w1]);

    words.push(enc_vop2(0x03, 4, 28, 4));
    words.push(enc_vop2(0x03, 4, 29, 4));
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );
    let sources: Vec<WgslBindingSource> = out
        .bindings
        .iter()
        .filter_map(|b| b.source)
        .collect();
    assert!(sources.contains(&WgslBindingSource::Table {
        user_sgpr: 8,
        table_byte_offset: 0x60,
    }));
    assert!(sources.contains(&WgslBindingSource::Table {
        user_sgpr: 8,
        table_byte_offset: 0x30,
    }));
    assert!(sources.contains(&WgslBindingSource::ResourceHeap {
        base_user_sgpr: 18,
        stride: 32,
        index_user_sgpr: 14,
        index_shift: 5,
    }));
    assert_naga_wgsl_valid(&out.wgsl);

    // Negative guard: standalone `s_addc_u32 s10, s8, 0` on the LOW pointer word (no paired
    // low-word carry) adds an unknown SCC bit to the byte address -> must NOT preserve `s8`.
    let mut neg = Vec::new();
    neg.push(enc_sop1(0x03, 11, 0x80)); // s11 = 0
    neg.push(enc_sopc(0x06, 14, 128 + 0)); // s_cmp_eq_u32 s14, 0 (sets unknown SCC)
    neg.push(enc_sop2(0x04, 10, 8, 128 + 0)); // s_addc_u32 s10, s8, 0 (low word!)
    neg.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0x20, false, false)); // s_load_dwordx4 s[16:19], s[10:11], 0x20
    neg.extend_from_slice(&enc_smem(0x08, 28, 8, 0x7D, 0, false, false));
    neg.push(enc_vop2(0x03, 4, 28, 0));
    neg.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    neg.push(enc_sopp(0x01, 0));
    let neg_out = translate_as(&neg, Rdna2StageOverride::Vertex);
    let neg_cbv = neg_out
        .bindings
        .iter()
        .find(|b| b.kind == "uniform")
        .unwrap();
    assert_eq!(
        neg_cbv.source, None,
        "standalone s_addc_u32 on low pointer word must not fabricate provenance: {:?}",
        neg_cbv
    );
}

#[test]
fn s45_structured_buffer_vsharp_word13_patch_and_idempotent_self_ops() {
    // Exercises:
    //   1. GFX10.3 raw-mode V# patching where w0 & w2 are dynamically overwritten while
    //      w1 (`& 0xC000_FFFF`) and w3 (`& 0xCFFF_FFFF | 0x2000_0000`) retain `PatchedDescWord`
    //      provenance and recover `Table(s8, 0x40)` via the `(1, 3)` word pair.
    //   2. Idempotent self-copy ops (`s_or_b32 x,x,x`, `s_and_b32 x,x,x`, `s_or_b64 x,x,x`,
    //      `s_min_u32 x,x,x`) preserve pointer/descriptor provenance.
    //   3. Negative guard: `PatchedDescWord` used as `sbase` in `s_load_dwordx4` is never
    //      dereferenceable as a table pointer.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    // Load CBV V# from s8+0x00 -> s[12:15] to supply dynamic data for w0/w2 overwrite
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x00, false, false));
    // Idempotent self-ops on s[12:15] before CBV read
    words.push(enc_sop2(0x10, 12, 12, 12)); // s_or_b32 s12, s12, s12
    words.push(enc_sop2(0x0E, 13, 13, 13)); // s_and_b32 s13, s13, s13
    words.push(enc_sop2(0x11, 14, 14, 14)); // s_or_b64 s[14:15], s[14:15], s[14:15]
    words.push(enc_sop2(0x07, 12, 12, 12)); // s_min_u32 s12, s12, s12
    words.extend_from_slice(&enc_smem(0x09, 28, 6, 0x7D, 0x00, false, false)); // s_buffer_load_dwordx2 s[28:29], s[12:15], 0

    // Load structured-buffer V# from s8+0x40 -> s[20:23]
    words.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0x40, false, false));
    // Overwrite w0 (s20) and w2 (s22) with dynamic CBV values; patch w1 (s21) and w3 (s23)
    words.push(enc_sop1(0x03, 20, 28)); // w0 = dynamic
    words.push(enc_sop1(0x03, 22, 29)); // w2 = dynamic
    words.push(enc_sop2(0x0E, 21, 21, 0xFF)); // s_and_b32 s21, s21, 0xC000_FFFF
    words.push(0xC000_FFFF);
    words.push(enc_sop2(0x0E, 23, 23, 0xFF)); // s_and_b32 s23, s23, 0xCFFF_FFFF
    words.push(0xCFFF_FFFF);
    words.push(enc_sop2(0x10, 23, 23, 0xFF)); // s_or_b32 s23, s23, 0x2000_0000
    words.push(0x2000_0000);

    let mubuf_w0 = (0b111000u32 << 26) | (0x0Cu32 << 18) | (1u32 << 12); // buffer_load_dword offen
    let mubuf_w1 = (0x80u32 << 24) | (5u32 << 16) | (4u32 << 8) | 0u32; // srsrc=5 (s[20:23]), vdata=v4, vaddr=v0
    words.extend_from_slice(&[mubuf_w0, mubuf_w1]);
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every binding must have a reflected source: {:?}",
        out.bindings
    );
    let cbv = out.bindings.iter().find(|b| b.kind == "uniform").unwrap();
    assert_eq!(
        cbv.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x00,
        })
    );
    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .unwrap();
    assert_eq!(
        sbuf.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x40,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Negative guard: PatchedDescWord used as `sbase` in `s_load_dwordx4` must NOT be
    // treated as a dereferenceable table pointer.
    let mut neg = Vec::new();
    neg.push(enc_sop1(0x03, 9, 0x80));
    neg.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0x40, false, false)); // s[20:23] = TableDesc
    neg.push(enc_sop2(0x0E, 20, 21, 0xFF)); // s20 = PatchedDescWord
    neg.push(0xC000_FFFF);
    neg.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    neg.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x10, false, false)); // s_load_dwordx4 s[24:27], s[20:21], 0x10
    neg.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0x00, false, false));
    neg.push(enc_vop2(0x03, 4, 28, 0));
    neg.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    neg.push(enc_sopp(0x01, 0));
    let neg_out = translate_as(&neg, Rdna2StageOverride::Vertex);
    assert!(
        neg_out
            .bindings
            .iter()
            .any(|b| b.kind == "uniform" && b.source.is_none()),
        "PatchedDescWord dereferenced as sbase must yield source=None: {:?}",
        neg_out.bindings
    );
    assert!(
        !neg_out.bindings.iter().any(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::Table {
                    user_sgpr: 8,
                    table_byte_offset: 0x50 | 0x54,
                })
            )
        }),
        "PatchedDescWord must not be dereferenced as a nested table pointer: {:?}",
        neg_out.bindings
    );
}

#[test]
fn s45_cselect_b32_and_b64_shared_provenance_fallback_and_patched_desc_word() {
    // Exercises:
    //   1. `s_cselect_b64` selecting between two identical-provenance `UserTable` copies
    //      (`s[10:11]` and `s[12:13]`, both `s8 + 0x20`) -> preserves `UserTable(s8, +0x20)`.
    //   2. `s_cselect_b32` with constant-zero fallback (`s_cselect_b32 s20, s16, 0`) and
    //      selecting between two matching `PatchedDescWord` copies -> preserves `Table(s8, 0x40)`.
    //   3. Negative guard: `s_cselect_b64` between two *different* user tables (`s[8:9]` vs
    //      `s[10:11]`) must NOT pick one arbitrarily -> `source == None`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    // Two copies of UserTable(s8, +0x20)
    words.push(enc_sop2(0x00, 10, 8, 128 + 32)); // s10 = s8 + 0x20
    words.push(enc_sop2(0x04, 11, 9, 128 + 0)); // s11 = s9 + carry
    words.push(enc_sop2(0x00, 12, 8, 128 + 32)); // s12 = s8 + 0x20
    words.push(enc_sop2(0x04, 13, 9, 128 + 0)); // s13 = s9 + carry
    words.push(enc_sopc(0x06, 14, 128 + 0)); // s_cmp_eq_u32 s14, 0
    words.push(enc_sop2(0x0B, 14, 10, 12)); // s_cselect_b64 s[14:15], s[10:11], s[12:13]
    // Load V# @ s[14:15]+0x20 -> Table(s8, 0x40) into s[16:19]
    words.extend_from_slice(&enc_smem(0x02, 16, 7, 0x7D, 0x20, false, false));

    // Build s[20:23] via s_cselect_b32 with constant-0 fallback and PatchedDescWord merge
    words.push(enc_sop2(0x0A, 20, 16, 128 + 0)); // s_cselect_b32 s20, s16, 0 (fallback)
    words.push(enc_sop2(0x0E, 21, 17, 0xFF)); // s21 = PatchedDescWord(w1)
    words.push(0xC000_FFFF);
    words.push(enc_sop2(0x0E, 25, 17, 0xFF)); // s25 = PatchedDescWord(w1)
    words.push(0xC000_FFFF);
    words.push(enc_sop2(0x0A, 21, 21, 25)); // s_cselect_b32 s21, s21, s25 (same PatchedDescWord)
    words.push(enc_sop2(0x0A, 22, 18, 128 + 0)); // s_cselect_b32 s22, s18, 0
    words.push(enc_sop2(0x0A, 23, 19, 128 + 0)); // s_cselect_b32 s23, s19, 0

    words.extend_from_slice(&enc_smem(0x08, 28, 10, 0x7D, 0, false, false)); // s_buffer_load_dword s28, s[20:23], 0
    words.push(enc_vop2(0x03, 4, 28, 0));
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let cbv = out.bindings.iter().find(|b| b.kind == "uniform").unwrap();
    assert_eq!(
        cbv.source,
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x40,
        })
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Negative guard: conflicting `s_cselect_b64` between `s[8:9]` and `s[10:11]` -> None.
    let mut neg = Vec::new();
    neg.push(enc_sop1(0x03, 9, 0x80));
    neg.push(enc_sop1(0x03, 11, 0x80));
    neg.push(enc_sopc(0x06, 14, 128 + 0));
    neg.push(enc_sop2(0x0B, 12, 8, 10)); // s_cselect_b64 s[12:13], s[8:9], s[10:11] (conflicting!)
    neg.extend_from_slice(&enc_smem(0x02, 16, 6, 0x7D, 0x20, false, false));
    neg.extend_from_slice(&enc_smem(0x08, 28, 8, 0x7D, 0, false, false));
    neg.push(enc_vop2(0x03, 4, 28, 0));
    neg.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
    neg.push(enc_sopp(0x01, 0));
    let neg_out = translate_as(&neg, Rdna2StageOverride::Vertex);
    let neg_cbv = neg_out
        .bindings
        .iter()
        .find(|b| b.kind == "uniform")
        .unwrap();
    assert_eq!(
        neg_cbv.source, None,
        "conflicting s_cselect_b64 between different user tables must not fabricate provenance: {:?}",
        neg_cbv
    );
}

// -----------------------------------------------------------------------
// S60: Determinism, checked register/descriptor bounds, LF normalization
//      & post-emit WGSL structural validation
// -----------------------------------------------------------------------

#[test]
fn s60_empty_truncated_and_malformed_inputs_never_panic_and_roundtrip_naga() {
    let stages = [
        Rdna2StageOverride::Auto,
        Rdna2StageOverride::Vertex,
        Rdna2StageOverride::Pixel,
        Rdna2StageOverride::Compute,
    ];

    // 1. Empty and misaligned short byte slices across all stage overrides.
    let malformed_slices: [&[u8]; 9] = [
        &[],
        &[0x00],
        &[0xFF, 0xFF],
        &[0xDE, 0xAD, 0xBE],
        &[0x00, 0x00, 0x00, 0x00],
        &[0xFF, 0xFF, 0xFF, 0xFF],
        &[0x01, 0x02, 0x03, 0x04, 0x05],
        // Truncated 64-bit SMEM header (missing second dword)
        &enc_smem(0x02, 16, 4, 0x7D, 0, false, false)[0].to_le_bytes(),
        // Truncated 64-bit MIMG header (missing second dword)
        &enc_mimg(0x20, 0xF, 1, 0, 4, 2, 1)[0].to_le_bytes(),
    ];

    for stage in stages {
        let opts = Rdna2TranslateOptions {
            stage,
            ..Rdna2TranslateOptions::default()
        };
        for bytes in malformed_slices {
            let out = translate_rdna2_to_wgsl(bytes, &opts)
                .unwrap_or_else(|e| panic!("failed on {stage:?} len={}: {e}", bytes.len()));
            assert!(out.naga_validated);
            assert!(!out.wgsl.contains('\r'), "emitted WGSL must be LF-only");
            assert!(out.wgsl.ends_with('\n'));
            validate_emitted_wgsl_structure(&out.wgsl, &out.entry_point)
                .expect("post-emit structural check must pass");
            assert_naga_wgsl_valid(&out.wgsl);
        }
    }

    // 2. Deterministic pseudo-random malformed 64-byte payload across all stages.
    let mut fuzz_bytes = [0u8; 64];
    let mut state = 0x5EED_CAFE_1234_5678u64;
    for b in &mut fuzz_bytes {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (state >> 56) as u8;
    }
    for stage in stages {
        let out = translate_rdna2_to_wgsl(
            &fuzz_bytes,
            &Rdna2TranslateOptions {
                stage,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("arbitrary malformed fuzz bytes must never panic or fail");
        assert!(out.naga_validated);
        assert!(!out.wgsl.contains('\r'));
        validate_emitted_wgsl_structure(&out.wgsl, &out.entry_point)
            .expect("fuzz output must satisfy structural invariants");
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[test]
fn s60_out_of_range_vgpr_sgpr_and_descriptor_indices_never_panic() {
    // Compute shader combining boundary & out-of-range SGPR, VGPR, and descriptor indices:
    // - SMEM s_load_dwordx16 with sdata=104 (spans past s105), sdata=120 (>105), sbase=63 (63*2=126>107)
    // - SOP1/SOP2 64-bit pair writes at sdst=105 and sdst=124
    // - VOP3 64-bit pair writes at vdst=255 (255+1 overflows u8)
    // - MIMG image_sample with vaddr=255, vdata=254, srsrc=31 (31*4=124>107), ssamp=31, dim=5 (2D-array)
    // - MUBUF load/store dwordx4 with vaddr=255 (offen+idxen), vdata=254, srsrc=31, soffset=120
    // - DS read/write b128 with addr=255, data0=254, vdst=254
    // - workgroup_id_sgpr_base=Some(105) and Some(255)
    let mut cs_words = Vec::new();
    cs_words.extend_from_slice(&enc_smem(0x04, 104, 63, 120, 0x20, false, false));
    cs_words.extend_from_slice(&enc_smem(0x04, 120, 63, 120, 0x00, false, false));
    cs_words.push(enc_sop1(0x04, 105, 105)); // s_mov_b64 s[105:106], s[105:106]
    cs_words.push(enc_sop1(0x04, 124, 127)); // s_mov_b64 null, exec_hi
    cs_words.push(enc_sop2(0x0E, 105, 105, 255)); // s_and_b32 s105, s105, lit
    cs_words.push(0x1234_5678);
    cs_words.extend_from_slice(&enc_vop3(
        0x2FF,
        255,
        128 + 1,
        256 + 255,
        0,
        false,
        0,
        0,
        0,
    )); // v_lshlrev_b64 v[255:256], 1, v[255:256]
    cs_words.extend_from_slice(&enc_vop3(
        0x364,
        255,
        256 + 255,
        256 + 255,
        0,
        false,
        0,
        0,
        0,
    )); // v_add_f64 v[255:256], v[255:256], v[255:256]
    cs_words.extend_from_slice(&enc_mimg(0x20, 0xF, 5, 255, 254, 31, 31));
    cs_words.extend_from_slice(&enc_mubuf_full(0x0F, 0, true, true, 255, 254, 31, 120)); // buffer_load_dwordx4
    cs_words.extend_from_slice(&enc_mubuf_full(0x1F, 0, true, true, 255, 254, 31, 120)); // buffer_store_dwordx4
    cs_words.extend_from_slice(&enc_ds(0xDF, 0, 0, 255, 254, 255, 254)); // ds_write_b128
    cs_words.extend_from_slice(&enc_ds(0xFF, 0, 0, 255, 254, 255, 254)); // ds_read_b128
    cs_words.push(enc_sopp(0x01, 0));

    let cs_bytes = words_to_bytes(&cs_words);
    for wg_base in [Some(105u8), Some(255u8)] {
        let out = translate_rdna2_to_wgsl(
            &cs_bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                workgroup_id_sgpr_base: wg_base,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("out-of-range compute register/descriptor indices must not panic");
        assert!(out.naga_validated);
        assert!(!out.wgsl.contains('\r'));
        assert!(
            !out.wgsl.contains("var s_106") && !out.wgsl.contains("var s_120"),
            "out-of-range SGPRs (>105) must never be declared:\n{}",
            out.wgsl
        );
        validate_emitted_wgsl_structure(&out.wgsl, &out.entry_point)
            .expect("structural check must pass");
        assert_naga_wgsl_valid(&out.wgsl);
    }

    // Fragment shader with out-of-range VINTRP attr (63) and out-of-range MRT export (target=7, 15).
    let mut ps_words = Vec::new();
    ps_words.push(enc_vintrp(0, 255, 63, 3, 0));
    ps_words.extend_from_slice(&enc_exp(7, 0xF, false, false, true, [255, 255, 255, 255]));
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [255, 255, 255, 255]));
    ps_words.push(enc_sopp(0x01, 0));
    let ps_out = translate_as(&ps_words, Rdna2StageOverride::Pixel);
    assert!(ps_out.naga_validated);
    assert!(!ps_out.wgsl.contains('\r'));
    assert_naga_wgsl_valid(&ps_out.wgsl);

    // Checked helper unit invariants.
    assert_eq!(checked_vgpr_reg(255, 0), Some(255));
    assert_eq!(checked_vgpr_reg(255, 1), None);
    assert_eq!(checked_sgpr_reg(105, 0), Some(105));
    assert_eq!(checked_sgpr_reg(105, 1), None);
    assert_eq!(checked_sgpr_reg(200, 0), None);
    assert_eq!(checked_descriptor_sgpr(26, 4), Some(104));
    assert_eq!(checked_descriptor_sgpr(27, 4), None);
    assert_eq!(checked_descriptor_sgpr(64, 4), None);
    assert_eq!(checked_descriptor_sgpr(54, 2), None);
}

#[test]
fn s60_deterministic_repeated_codegen_bindings_and_json() {
    // Multi-resource compute shader with multiple CBVs, sampled texture + sampler,
    // read-only & read-write storage buffers, storage texture, LDS, and a conditional branch.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 12, 8, 0x7D, 0x00, false, false)); // cbA
    words.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0x10, false, false)); // cbB
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 6, 3)); // sample tex/samp
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0)); // image_store uav_tex
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 8, 5, 0x7D)); // ro storage buf
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 8, 7, 0x7D)); // rw storage buf
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 8, 0, 0)); // ds_write_b32
    words.extend_from_slice(&enc_ds(0x36, 0, 0, 0, 0, 0, 9)); // ds_read_b32
    words.push(enc_sopc(0x06, 12, 16)); // s_cmp_eq_u32
    words.push(enc_sopp(0x04, 1)); // s_cbranch_scc0 +1
    words.push(enc_vop2(0x03, 9, 256 + 8, 9)); // v_add_f32
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };

    let baseline = translate_rdna2_to_wgsl(&bytes, &opts).expect("baseline translation");
    let baseline_json = baseline.to_json();
    assert!(!baseline.wgsl.contains('\r'));
    assert_naga_wgsl_valid(&baseline.wgsl);

    // Verify strictly sorted, collision-free (group, binding) ordering.
    let mut prev_key: Option<(u32, u32)> = None;
    for b in &baseline.bindings {
        let key = (b.group, b.binding);
        if let Some(prev) = prev_key {
            assert!(
                prev < key,
                "bindings must be strictly ascending without duplicates: {:?}",
                baseline.bindings
            );
        }
        prev_key = Some(key);
    }

    // Repeat 10 times and assert byte-for-byte determinism across WGSL, bindings, and JSON.
    for run in 0..10 {
        let again = translate_rdna2_to_wgsl(&bytes, &opts)
            .unwrap_or_else(|e| panic!("run {run} failed: {e}"));
        assert_eq!(again.wgsl, baseline.wgsl, "WGSL diverged on run {run}");
        assert_eq!(
            again.bindings, baseline.bindings,
            "bindings diverged on run {run}"
        );
        assert_eq!(
            again.binding_summary, baseline.binding_summary,
            "binding_summary diverged on run {run}"
        );
        assert_eq!(
            again.to_json(),
            baseline_json,
            "JSON summary diverged on run {run}"
        );
    }
}

#[test]
fn s60_sanitize_wgsl_ident_handles_digits_keywords_and_reserved_prefixes() {
    // Leading digits must never produce a digit-prefixed WGSL identifier.
    assert_eq!(sanitize_wgsl_ident("123abc", "cs_main"), "abc");
    assert_eq!(sanitize_wgsl_ident("12345", "cs_main"), "cs_main");
    assert_eq!(sanitize_wgsl_ident("", "vs_main"), "vs_main");
    assert_eq!(sanitize_wgsl_ident("_", "fs_main"), "fs_main");
    assert_eq!(sanitize_wgsl_ident("__reserved", "cs_main"), "cs_main");
    assert_eq!(sanitize_wgsl_ident("let", "cs_main"), "cs_main");
    assert_eq!(sanitize_wgsl_ident("fn", "vs_main"), "vs_main");
    assert_eq!(sanitize_wgsl_ident("Rdna2Cbv", "cs_main"), "cs_main");
    assert_eq!(
        sanitize_wgsl_ident("custom-entry.v2", "cs_main"),
        "custom_entry_v2"
    );
    assert_eq!(sanitize_wgsl_ident("my-entry!", "cs_main"), "my_entry");
    assert_eq!(sanitize_wgsl_ident("_leading", "cs_main"), "leading");

    // End-to-end check: adversarial custom entry_point names still emit valid WGSL
    // that round-trips through Naga WGSL front-end parsing.
    let bytes = words_to_bytes(&[enc_sopp(0x01, 0)]);
    for bad_name in [
        "123abc",
        "999",
        "__bad",
        "_leading",
        "let",
        "fn",
        "struct",
        "my-entry!",
    ] {
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                entry_point: Some(bad_name.to_string()),
                ..Rdna2TranslateOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("entry_point '{bad_name}' failed: {e}"));
        assert!(out.naga_validated);
        validate_emitted_wgsl_structure(&out.wgsl, &out.entry_point)
            .expect("sanitized entry point must pass structural check");
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[test]
fn s60_lf_newline_normalization_and_post_emit_structural_validator() {
    // LF newline normalization & leading/blank-line compaction.
    assert_eq!(compact_wgsl_whitespace(""), "");
    assert_eq!(
        compact_wgsl_whitespace("line1\r\nline2\rline3"),
        "line1\nline2\nline3\n"
    );
    assert_eq!(compact_wgsl_whitespace("already_lf\n"), "already_lf\n");
    assert_eq!(
        compact_wgsl_whitespace("    fn f() {\r\n\r\n        return;\t  \n    }\n"),
        "fn f() {\nreturn;\n}\n"
    );

    // Positive structural case: nested comments & function-scope `let` are allowed.
    let good = "// let ignored_in_line_comment = 1;\n\
                /* outer /* nested let { ( [ */ comment */\n\
                @compute @workgroup_size(1, 1, 1)\n\
                fn cs_main() {\n\
                    let local_ok = 1u;\n\
                    return;\n\
                }\n";
    assert!(validate_emitted_wgsl_structure(good, "cs_main").is_ok());

    // Negative cases caught deterministically by post-emit structural validator.
    assert!(validate_emitted_wgsl_structure("", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() {\r\n return;\r\n}\r\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() { return; \n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() { return; }}\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main( { return; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() { var a: array<u32, 1; }\n", "cs_main").is_ok()); // angle brackets are not []
    assert!(validate_emitted_wgsl_structure("fn cs_main() { var x = a[0; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("/* unterminated fn cs_main() { return; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("let bad_global = 1u;\nfn cs_main() { return; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn other_main() { return; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() { /* empty body */ }\n", "cs_main").is_err());
}

#[test]
fn s60_naga_wgsl_frontend_roundtrip_all_stages_and_structured_cf() {
    // 1. Vertex shader with CBV + attribute fetch + position/param export.
    let mut vs_words = Vec::new();
    vs_words.extend_from_slice(&enc_mubuf(0x0E, 0, 1, 0, 0, true)); // buffer_load_dwordx3 v[1:3]
    vs_words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0, false, false)); // s_load_dwordx4 s[12:15]
    vs_words.push(enc_vop2(0x03, 1, 12, 1)); // v_add_f32 v1, s12, v1
    vs_words.push(enc_vop1(0x01, 4, 242)); // v4 = 1.0
    vs_words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 3, 4]));
    vs_words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [1, 2, 0, 0]));
    vs_words.push(enc_sopp(0x01, 0));

    // 2. Fragment shader with VINTRP + MIMG + MRT0 + depth export.
    let mut ps_words = Vec::new();
    ps_words.push(enc_vintrp(0, 2, 0, 0, 0));
    ps_words.push(enc_vintrp(1, 2, 0, 0, 1));
    ps_words.push(enc_vintrp(0, 3, 0, 1, 0));
    ps_words.push(enc_vintrp(1, 3, 0, 1, 1));
    ps_words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    ps_words.extend_from_slice(&enc_exp(8, 0x1, false, false, false, [4, 0, 0, 0])); // MrtZ
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    ps_words.push(enc_sopp(0x01, 0));

    // 3. Compute shader with structured if/else + loop + LDS + storage buffer.
    let mut cs_words = Vec::new();
    cs_words.push(enc_sop1(0x03, 4, 128 + 4)); // s4 = 4
    cs_words.push(enc_sopc(0x06, 4, 128 + 0)); // s_cmp_eq_u32 s4, 0
    cs_words.push(enc_sopp(0x05, 3)); // s_cbranch_scc1 +3 -> skip loop
    cs_words.push(enc_sop2(0x01, 4, 4, 128 + 1)); // s4 -= 1
    cs_words.push(enc_sopc(0x07, 4, 128 + 0)); // s_cmp_lg_u32 s4, 0
    cs_words.push(enc_sopp(0x05, (-3i16) as u16)); // back-edge loop
    cs_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 0, 0, 0)); // ds_write_b32
    cs_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 0, 4, 0x7D)); // buffer_store_dword
    cs_words.push(enc_sopp(0x01, 0));

    let cases = [
        (&vs_words[..], Rdna2StageOverride::Vertex, NagaStage::Vertex, "vs_main"),
        (&ps_words[..], Rdna2StageOverride::Pixel, NagaStage::Fragment, "fs_main"),
        (&cs_words[..], Rdna2StageOverride::Compute, NagaStage::Compute, "cs_main"),
    ];

    for (words, stage_override, expected_naga_stage, expected_ep) in cases {
        let out = translate_as(words, stage_override);
        assert!(out.naga_validated);
        assert_eq!(out.entry_point, expected_ep);
        assert!(!out.wgsl.contains('\r'));
        validate_emitted_wgsl_structure(&out.wgsl, &out.entry_point)
            .expect("emitted WGSL must pass structural validation");

        // Explicit Naga WGSL front-end round-trip parse + baseline WebGPU validation.
        let reparsed = naga::front::wgsl::parse_str(&out.wgsl)
            .unwrap_or_else(|e| panic!("WGSL round-trip parse failed for {expected_ep}:\n{}\n{}", e.emit_to_string(&out.wgsl), out.wgsl));
        let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
        validator
            .validate(&reparsed)
            .unwrap_or_else(|e| panic!("WGSL round-trip validate failed for {expected_ep}:\n{}\n{}", e.emit_to_string(&out.wgsl), out.wgsl));

        assert_eq!(reparsed.entry_points.len(), 1);
        assert_eq!(reparsed.entry_points[0].name, expected_ep);
        assert_eq!(reparsed.entry_points[0].stage, expected_naga_stage);

        let reparsed_binding_count = reparsed
            .global_variables
            .iter()
            .filter(|(_, gv)| gv.binding.is_some())
            .count();
        assert_eq!(
            reparsed_binding_count,
            out.bindings.len(),
            "reparsed @group/@binding count must match reflected bindings for {expected_ep}"
        );
    }
}

// -- S61 (#482 / #651 / #691): CB-indexed heaps (#1383), v2 root_descriptor table_byte_offset (#1471), sparse dmask & d16 MIMG --

#[test]
fn s61_cbv_indexed_resource_and_sampler_heap_from_root_table_and_constants() {
    // Fragment shader exercising all 3 CBV index origins from #1383 / #482:
    //   1. Root CBV (`s[10:11]`): `s_load_dword s12, s[10:11], 0x10` -> `s_lshl_b32 << 5`
    //      -> `s_load_dwordx8 s[24:31], s[8:9], s12` -> `image_sample` (cbv_indexed_resource_heap)
    //   2. Table CBV (`s8 + 0x40` V#): `s_buffer_load_dword s13, s[32:35], 0x4`
    //      -> `s_bfe_u32` (bit_offset=16, width=16) -> `s_lshl_b32 << 4`
    //      -> `s_load_dwordx4 s[36:39], s[16:17], s13` -> `image_sample` (cbv_indexed_sampler_heap)
    //   3. Root constants (`s14`): `s_lshr_b32 >> 8` -> `s_and_b32 & 0xFF` -> `s_lshl_b32 << 5`
    //      -> `s_add_u32 s20, s18, s15` -> `s_load_dwordx4 s[40:43], s[20:21], 0`
    //      -> `buffer_load_dword` (cbv_indexed_resource_heap storage buffer)
    //   4. 2-level Table CBV (`s8 + 0x60` ptr -> `s_load_dword` +0x8 -> `s_lshl_b32 << 5`
    //      -> `s_load_dwordx4` V# -> `s_buffer_load_dword` CBV)
    let mut words = Vec::new();
    // Keep s8 (table ptr) intact via s[48:49] = (s8, 0)
    words.push(enc_sop1(0x03, 48, 8)); // s48 = s8
    words.push(enc_sop1(0x03, 49, 0x80)); // s49 = 0

    // 1) Root CBV index at s[10:11] + 0x10 -> T# in s[24:31] from heap base s[18:19]
    words.push(enc_sop1(0x03, 50, 18)); // s50 = s18 (heap base)
    words.push(enc_sop1(0x03, 51, 0x80)); // s51 = 0
    words.extend_from_slice(&enc_smem(0x00, 12, 5, 0x7D, 0x10, false, false)); // s_load_dword s12, s[10:11], 0x10
    words.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5
    words.extend_from_slice(&enc_smem(0x03, 24, 25, 12, 0, false, false)); // s_load_dwordx8 s[24:31], s[50:51], s12

    // 2) Table CBV V# at s8 + 0x40 -> s_buffer_load_dword +0x4 -> bfe(off=16,w=16) -> << 4 -> S# in s[36:39]
    words.extend_from_slice(&enc_smem(0x02, 32, 24, 0x7D, 0x40, false, false)); // V# @ s8+0x40 -> s[32:35]
    words.extend_from_slice(&enc_smem(0x08, 13, 16, 0x7D, 0x04, false, false)); // s_buffer_load_dword s13, s[32:35], 4
    words.push(enc_sop2(0x27, 13, 13, 0xFF)); // s_bfe_u32 s13, s13, (16<<16)|16
    words.push((16u32 << 16) | 16u32);
    words.push(enc_sop2(0x1E, 13, 13, 128 + 4)); // s_lshl_b32 s13, s13, 4
    words.push(enc_sop1(0x03, 52, 16)); // s52 = s16 (sampler heap base)
    words.push(enc_sop1(0x03, 53, 0x80)); // s53 = 0
    words.extend_from_slice(&enc_smem(0x02, 36, 26, 13, 0, false, false)); // s_load_dwordx4 s[36:39], s[52:53], s13

    // 3) Root constants s14: (s14 >> 8) & 0xFF << 5 -> s_add_u32 with heap base s18 -> V# in s[40:43]
    words.push(enc_sop2(0x20, 15, 14, 128 + 8)); // s_lshr_b32 s15, s14, 8
    words.push(enc_sop2(0x0E, 15, 15, 0xFF)); // s_and_b32 s15, s15, 0xFF
    words.push(0xFF);
    words.push(enc_sop2(0x1E, 15, 15, 128 + 5)); // s_lshl_b32 s15, s15, 5
    words.push(enc_sop2(0x00, 20, 18, 15)); // s_add_u32 s20, s18, s15
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    words.extend_from_slice(&enc_smem(0x02, 40, 10, 0x7D, 0, false, false)); // s_load_dwordx4 s[40:43], s[20:21], 0

    // 4) 2-level Table CBV at s8 + 0x60 -> s_load_dword +0x8 -> << 5 -> V# in s[56:59] -> s_buffer_load_dword
    words.extend_from_slice(&enc_smem(0x01, 54, 24, 0x7D, 0x60, false, false)); // ptr @ s8+0x60 -> s[54:55]
    words.extend_from_slice(&enc_smem(0x00, 60, 27, 0x7D, 0x08, false, false)); // idx @ +0x8 -> s60
    words.push(enc_sop2(0x1E, 60, 60, 128 + 5)); // s_lshl_b32 s60, s60, 5
    words.extend_from_slice(&enc_smem(0x02, 56, 25, 60, 0, false, false)); // V# -> s[56:59]
    words.extend_from_slice(&enc_smem(0x08, 61, 28, 0x7D, 0x0, false, false)); // s_buffer_load_dword s61, s[56:59], 0

    // Sample texture + load storage buffer + combine & export
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 6, 9)); // srsrc=6 (s[24:31]), ssamp=9 (s[36:39])
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 2, 8, 10, 0x7D)); // buffer_load_dword v8, v2, s[40:43]
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 5, 61, 5));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "all bindings must be reflected: {:?}",
        out.bindings
    );

    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").unwrap();
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 10 },
            byte_offset: 16,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        }))
    );
    let samp = out.bindings.iter().find(|b| b.kind == "sampler").unwrap();
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::CbvIndexedSamplerHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 8,
                table_byte_offset: 64,
            },
            byte_offset: 4,
            shift: 4,
            bit_offset: 16,
            mask: 0xFFFF,
            stride: 16,
            index_offset: None,
        }))
    );
    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .unwrap();
    assert_eq!(
        sbuf.source,
        Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::RootConstants { user_sgpr: 14 },
            byte_offset: 0,
            shift: 5,
            bit_offset: 8,
            mask: 0xFF,
            stride: 32,
            index_offset: None,
        }))
    );
    let cbv_indexed_cbv = out.bindings.iter().find(|b| {
        b.kind == "uniform"
            && b.source
                == Some(WgslBindingSource::CbvIndexedResourceHeap(
                    CbvIndexedHeapSource {
                        cbv: CbvRefSource::Table {
                            user_sgpr: 8,
                            table_byte_offset: 96,
                        },
                        byte_offset: 8,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: None,
                    },
                ))
    });
    assert!(
        cbv_indexed_cbv.is_some(),
        "expected CB-indexed CBV from 2-level table CBV: {:?}",
        out.bindings
    );

    let json = out.to_json();
    assert!(
        json.contains(
            "\"source\": {\"cbv_indexed_resource_heap\": {\"cbv\": {\"user_sgpr\": 10, \"root_descriptor\": true}, \"byte_offset\": 16, \"shift\": 5, \"stride\": 32}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"cbv_indexed_sampler_heap\": {\"cbv\": {\"user_sgpr\": 8, \"table_byte_offset\": 64}, \"byte_offset\": 4, \"shift\": 4, \"bit_offset\": 16, \"mask\": 65535, \"stride\": 16}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"cbv_indexed_resource_heap\": {\"cbv\": {\"user_sgpr\": 14, \"root_constants\": true}, \"byte_offset\": 0, \"shift\": 5, \"bit_offset\": 8, \"mask\": 255, \"stride\": 32}}"
        ),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s61_v2_root_descriptor_table_byte_offset_vs_raw_root_cbv_and_contiguous_memory() {
    // Exercises all 3 RootDescriptor shapes (#1471 / #482):
    //   1. 32-bit descriptor-table ptr (`s8`, `s9 = 0`) loading a 4-dword slot at `0x40`
    //      (unsuppressed because consumed by VALU) -> emits v2 `table_byte_offset: 64`.
    //   2. True 64-bit Root CBV (`s[10:11]`, high SGPR is UserTable(11)) reading at `0x40`
    //      -> omits `table_byte_offset`.
    //   3. 32-bit pointer (`s12`, `s13 = 0`) reading contiguous memory at `0x00` and `0x10`
    //      (non-32-byte boundary) -> omits `table_byte_offset`.
    let mut words = Vec::new();
    // 1) 32-bit table ptr s8 (s9 = 0) at 32-byte-aligned slot 0x40
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0x40, false, false)); // s_load_dwordx4 s[20:23], s[8:9], 0x40
    // 2) Real 64-bit Root CBV s[10:11] at 0x40
    words.extend_from_slice(&enc_smem(0x02, 24, 5, 0x7D, 0x40, false, false)); // s_load_dwordx4 s[24:27], s[10:11], 0x40
    // 3) 32-bit pointer s12 (s13 = 0) reading contiguous offsets 0x00 and 0x10
    words.push(enc_sop1(0x03, 13, 0x80)); // s13 = 0
    words.extend_from_slice(&enc_smem(0x02, 28, 6, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_smem(0x02, 32, 6, 0x7D, 0x10, false, false));
    // Consume all loaded values into MRT0
    words.push(enc_vop2(0x03, 0, 20, 0));
    words.push(enc_vop2(0x03, 1, 24, 0));
    words.push(enc_vop2(0x03, 2, 28, 0));
    words.push(enc_vop2(0x03, 3, 32, 0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);

    let sources: Vec<_> = out.bindings.iter().filter_map(|b| b.source).collect();
    assert_eq!(
        sources,
        vec![
            WgslBindingSource::RootDescriptor {
                user_sgpr: 8,
                table_byte_offset: Some(64),
            },
            WgslBindingSource::RootDescriptor {
                user_sgpr: 10,
                table_byte_offset: None,
            },
            WgslBindingSource::RootDescriptor {
                user_sgpr: 12,
                table_byte_offset: None,
            },
        ],
        "bindings: {:?}",
        out.bindings
    );

    let json = out.to_json();
    assert!(
        json.contains("\"source\": {\"user_sgpr\": 8, \"root_descriptor\": true, \"table_byte_offset\": 64}"),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"source\": {\"user_sgpr\": 10, \"root_descriptor\": true}"),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"source\": {\"user_sgpr\": 12, \"root_descriptor\": true}"),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s61_mimg_sparse_dmask_alpha_only_a8_unorm_and_d16_packing() {
    // #691 A8_UNORM font atlas textured quad pixel shader:
    //   - image_sample with dmask:0x8 (alpha-only!) must read `.w` into v[vdata+0] (NOT `.x`)
    //   - sparse dmasks 0x9 (RA), 0x5 (RB), 0xC (BA) must pack consecutively into v[vdata+0..1]
    //   - d16=1 image_sample with dmask:0x8 must pack `.w` into lo16 via pack2x16float(vec2(s.w, 0.0))
    //   - d16=1 image_sample with dmask:0xC must pack (`.z`, `.w`) into v[vdata+0] via pack2x16float
    let enc_mimg_d16 =
        |op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8| -> [u32; 2] {
            let mut w = enc_mimg(op, dmask, dim, vaddr, vdata, srsrc, ssamp);
            w[1] |= 1u32 << 31; // d16 = 1
            w
        };

    // Case 1: 32-bit A8_UNORM alpha-only sample (`dmask = 0x8`) -> exports v4 as alpha.
    let mut a8_words = Vec::new();
    a8_words.push(enc_vintrp(0, 2, 0, 0, 0));
    a8_words.push(enc_vintrp(1, 2, 0, 0, 1));
    a8_words.push(enc_vintrp(0, 3, 0, 1, 0));
    a8_words.push(enc_vintrp(1, 3, 0, 1, 1));
    a8_words.extend_from_slice(&enc_mimg(0x20, 0x8, 1, 2, 4, 2, 1)); // dmask:0x8 -> v4 = sample.w
    a8_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 4, 4, 4]));
    a8_words.push(enc_sopp(0x01, 0));

    let a8_out = translate_as(&a8_words, Rdna2StageOverride::Pixel);
    assert!(a8_out.naga_validated);
    assert_eq!(a8_out.unsupported_op_count, 0, "WGSL:\n{}", a8_out.wgsl);
    assert!(
        a8_out.wgsl.contains(".w;") || a8_out.wgsl.contains(".w,") || a8_out.wgsl.contains(".w)"),
        "dmask=0x8 must extract .w (alpha) into v4:\n{}",
        a8_out.wgsl
    );
    // Ensure the sampled texel does NOT read .x/.y/.z into v4 (only .w)
    assert!(
        !a8_out.wgsl.contains("v4 = _e")
            || a8_out.wgsl.contains(".w;")
            || a8_out.wgsl.contains(".w,"),
        "WGSL:\n{}",
        a8_out.wgsl
    );
    assert_naga_wgsl_valid(&a8_out.wgsl);

    // Case 2: Sparse dmasks 0x9 (RA -> v6,v7), 0x5 (RB -> v8,v9), 0xC (BA -> v10,v11)
    // plus d16=1 alpha-only (dmask=0x8 -> v12) and d16=1 BA (dmask=0xC -> v13).
    let mut sparse_words = Vec::new();
    sparse_words.push(enc_vintrp(0, 2, 0, 0, 0));
    sparse_words.push(enc_vintrp(1, 2, 0, 0, 1));
    sparse_words.push(enc_vintrp(0, 3, 0, 1, 0));
    sparse_words.push(enc_vintrp(1, 3, 0, 1, 1));
    sparse_words.extend_from_slice(&enc_mimg(0x20, 0x9, 1, 2, 6, 2, 1)); // RA -> v6, v7
    sparse_words.extend_from_slice(&enc_mimg(0x20, 0x5, 1, 2, 8, 2, 1)); // RB -> v8, v9
    sparse_words.extend_from_slice(&enc_mimg(0x20, 0xC, 1, 2, 10, 2, 1)); // BA -> v10, v11
    sparse_words.extend_from_slice(&enc_mimg_d16(0x20, 0x8, 1, 2, 12, 2, 1)); // d16 A -> v12.lo16
    sparse_words.extend_from_slice(&enc_mimg_d16(0x20, 0xC, 1, 2, 13, 2, 1)); // d16 BA -> v13.{lo16,hi16}
    sparse_words.push(enc_vop1(0x0B, 14, 256 + 12)); // v_cvt_f32_f16 v14, v12 (reads lo16!)
    sparse_words.push(enc_vop2(0x03, 6, 256 + 6, 7));
    sparse_words.push(enc_vop2(0x03, 8, 256 + 8, 9));
    sparse_words.push(enc_vop2(0x03, 10, 256 + 10, 11));
    sparse_words.push(enc_vop2(0x03, 14, 256 + 14, 13));
    sparse_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 8, 10, 14]));
    sparse_words.push(enc_sopp(0x01, 0));

    let sparse_out = translate_as(&sparse_words, Rdna2StageOverride::Pixel);
    assert!(sparse_out.naga_validated);
    assert_eq!(
        sparse_out.unsupported_op_count, 0,
        "WGSL:\n{}",
        sparse_out.wgsl
    );
    // Verify pack2x16float is emitted for d16 samples (both odd 1-comp and even 2-comp)
    let unpack_calls = sparse_out.wgsl.matches("unpack2x16float(").count();
    let pack_calls = sparse_out
        .wgsl
        .matches("pack2x16float(")
        .count()
        .saturating_sub(unpack_calls);
    assert_eq!(
        pack_calls,
        2,
        "expected 2 pack2x16float calls for the two d16 MIMG samples:\n{}",
        sparse_out.wgsl
    );
    assert!(
        unpack_calls >= 1,
        "expected unpack2x16float call for v_cvt_f32_f16 (got {unpack_calls}):\n{}",
        sparse_out.wgsl
    );
    assert!(
        sparse_out.wgsl.contains(".z") && sparse_out.wgsl.contains(".w"),
        "sparse dmasks 0x9/0x5/0xC must access .z and .w:\n{}",
        sparse_out.wgsl
    );
    assert_naga_wgsl_valid(&sparse_out.wgsl);

    // Case 3: Compute shader d16=1 image_store with sparse dmask=0xC (unpack2x16float).
    let mut st_words = Vec::new();
    st_words.push(enc_vop1(0x01, 0, 128 + 1));
    st_words.push(enc_vop1(0x01, 1, 128 + 2));
    st_words.push(enc_vop1(0x01, 4, 242)); // v4 = 1.0
    st_words.extend_from_slice(&enc_mimg_d16(0x08, 0xC, 1, 0, 4, 2, 0)); // image_store dmask:0xc d16
    st_words.push(enc_sopp(0x01, 0));
    let st_out = translate_as(&st_words, Rdna2StageOverride::Compute);
    assert!(st_out.naga_validated);
    assert_eq!(st_out.unsupported_op_count, 0, "WGSL:\n{}", st_out.wgsl);
    assert!(
        st_out.wgsl.contains("unpack2x16float("),
        "d16 image_store must unpack f16 channels via unpack2x16float:\n{}",
        st_out.wgsl
    );
    assert_naga_wgsl_valid(&st_out.wgsl);
}

#[test]
fn translates_mesh_shader_to_compute_matching_runtime_contract() {
    // Synthetic GFX10.3 mesh shader:
    // - Loads a CBV V# from mesh descriptor table at user SGPR s16 (`kMeshUserDataBase = 16`,
    //   +0 bytes) -> s[20:23]
    // - Loads 4 dwords from CBV -> s[24:27]
    // - Sets m0 = (1 << 12) | 3 (3 vertices, 1 triangle) and emits s_sendmsg(MSG_GS_ALLOC_REQ)
    // - Exports pos0 (v0..v3), param0 (v4..v7), and prim (v8, packed 3x10-bit indices)
    // - Emits s_sendmsg(MSG_GS_DONE) and s_endpgm
    let mut words = Vec::new();
    // s_load_dwordx4 s[20:23], s[16:17], 0x0 (descriptor table at mesh user SGPR s16)
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0, false, false));
    // s_buffer_load_dwordx4 s[24:27], s[20:23], 0x0 (CBV read)
    words.extend_from_slice(&enc_smem(0x0A, 24, 10, 0x7D, 0, false, false));
    // s_mov_b32 m0, 0x00001003 (3 vertices, 1 primitive)
    words.push(enc_sop1(0x03, 124, 0xFF));
    words.push((1u32 << 12) | 3u32);
    // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    // v_mov_b32 v1..v8 from CBV SGPRs & inline constants
    words.push(enc_vop1(0x01, 1, 24)); // v1 = s24
    words.push(enc_vop1(0x01, 2, 25)); // v2 = s25
    words.push(enc_vop1(0x01, 3, 242)); // v3 = 1.0
    words.push(enc_vop1(0x01, 4, 26)); // v4 = s26
    words.push(enc_vop1(0x01, 5, 27)); // v5 = s27
    words.push(enc_vop1(0x01, 6, 242)); // v6 = 1.0
    words.push(enc_vop1(0x01, 7, 242)); // v7 = 1.0
    // v_mov_b32 v8, (2 << 20) | (1 << 10) | 0 (triangle indices 0, 1, 2)
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    // exp pos0 v0, v1, v2, v3
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3]));
    // exp param0 v4, v5, v6, v7
    words.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [4, 5, 6, 7]));
    // exp prim v8, off, off, off done
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    // s_sendmsg sendmsg(MSG_GS_DONE)
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    // s_endpgm
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Mesh,
        workgroup_size: [32, 4, 2], // Y/Z must normalize to 1 for 1D mesh workgroup
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("mesh translation must succeed");

    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.entry_point, "cs_main");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("enable "), "must not emit WGSL enable extensions");
    assert!(
        out.wgsl.contains("@compute @workgroup_size(32, 1, 1)"),
        "expected clamped 1D @workgroup_size(32, 1, 1):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@group(3) @binding(0)"),
        "expected runtime output buffer at @group(3) @binding(0):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("var<storage, read_write> ms_out: array<u32>;"),
        "expected ms_out storage buffer declaration:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@builtin(local_invocation_index)"),
        "expected local_invocation_index builtin:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("511u") || out.wgsl.contains("0x1ff"),
        "expected 9-bit index mask (stripping edge-flag bits) for exp prim unpacking:\n{}",
        out.wgsl
    );

    // Runtime contract: group 3 must NOT appear in reflected bindings, and mesh user
    // data starts at s16 (`kMeshUserDataBase = 16`, s8..s15 are NGG/mesh system values).
    assert_eq!(out.bindings.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(out.bindings[0].group, 0);
    assert_eq!(
        out.bindings[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 16,
            table_byte_offset: 0,
        })
    );
    assert!(out.bindings.iter().all(|b| b.group < MESH_OUTPUT_GROUP));

    let expected_layout = MeshOutputLayout {
        max_vertices: 3,
        max_primitives: 1,
        vertex_words: 8,
        root_len_phase: false,
    };
    assert_eq!(out.mesh_output, Some(expected_layout));
    assert!(expected_layout.is_valid());
    assert_eq!(expected_layout.group_record_words(), 4 + 3 * 8 + 3);
    assert_eq!(expected_layout.index_base_words(), 4 + 3 * 8);
    assert_eq!(
        mesh_compute_pack_key(0x0123_4567_89ab_cdef),
        0x0123_4567_89ab_cdef ^ 0x4d53_4353_0000_0000
    );

    let json = out.to_json();
    assert!(
        json.contains(
            "\"mesh_output\": {\"max_vertices\": 3, \"max_primitives\": 1, \"vertex_words\": 8}"
        ),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Dynamic m0 + workgroupBarrier (s_barrier) + oversized workgroup clamped to 256.
    let mut dyn_words = Vec::new();
    dyn_words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0 (dynamic!)
    dyn_words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    dyn_words.push(enc_sopp(0x0A, 0)); // s_barrier -> workgroupBarrier()
    dyn_words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3]));
    dyn_words.extend_from_slice(&enc_exp(34, 0xF, false, false, false, [4, 5, 6, 7])); // param2 -> 3 attrs -> 16 words
    dyn_words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    dyn_words.push(enc_sopp(0x01, 0));

    let dyn_bytes = words_to_bytes(&dyn_words);
    let dyn_opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Mesh,
        workgroup_size: [512, 1, 1], // clamped to 256
        ..Rdna2TranslateOptions::default()
    };
    let dyn_out =
        translate_rdna2_to_wgsl(&dyn_bytes, &dyn_opts).expect("dynamic mesh must translate");
    assert!(dyn_out.naga_validated);
    assert_eq!(dyn_out.unsupported_op_count, 0, "WGSL:\n{}", dyn_out.wgsl);
    assert!(dyn_out.wgsl.contains("@compute @workgroup_size(256, 1, 1)"));
    assert!(dyn_out.wgsl.contains("workgroupBarrier()"));
    assert_eq!(
        dyn_out.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 256,
            max_primitives: 256,
            vertex_words: 16, // 4 + 4 * 3 (param2 -> locations 0..2)
            root_len_phase: false,
        })
    );
    assert_naga_wgsl_valid(&dyn_out.wgsl);
}

// -- S63 (#482 / #1394 / #1413): per-lane (VGPR / v_readfirstlane_b32 waterfall) bindless heaps --

#[test]
fn s63_lane_indexed_resource_and_sampler_heap_waterfall_and_window_base() {
    // Fragment shader exercising all S63 lane-indexed heap shapes (#482 / #1394):
    //   1. Unclamped `v_readfirstlane_b32` + `s_lshl_b32 << 5` + `s_load_dwordx8` T#
    //      -> `lane_indexed_resource_heap` { max_count: 64, shift: 5, stride: 32 }
    //   2. VALU-masked `v_and_b32 & 0xF` + `v_readfirstlane_b32` + `s_lshl_b32 << 4` + `s_load_dwordx4` S#
    //      -> `lane_indexed_sampler_heap` { max_count: 16, shift: 4, stride: 16 }
    //   3. Root CBV `window_base` (`s[10:11] + 0x8`) added in SALU to SALU-masked `v_readfirstlane_b32`
    //      (`s_and_b32 & 0x1F` -> max_count: 32) + `s_lshl_b32 << 5` + `s_add_u32` heap ptr -> V# storage buf
    //   4. Table CBV `window_base` (`s8 + 0x40` V#, `s_buffer_load_dword +0x4`, `s_bfe_u32` off=8 w=8)
    //      added in VALU (`v_add_nc_u32`) to `v_min_u32(v3, 7)` (max_count: 8) -> `v_readfirstlane_b32`
    //      -> `s_lshl_b32 << 5` -> `s_load_dwordx4` V# -> `s_buffer_load_dword` CBV
    let mut words = Vec::new();
    // Interpolate per-lane VGPRs v2, v3
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));

    // Keep descriptor table ptr s8 in s[48:49], resource heap base s18 in s[50:51],
    // sampler heap base s16 in s[52:53].
    words.push(enc_sop1(0x03, 48, 8));
    words.push(enc_sop1(0x03, 49, 0x80));
    words.push(enc_sop1(0x03, 50, 18));
    words.push(enc_sop1(0x03, 51, 0x80));
    words.push(enc_sop1(0x03, 52, 16));
    words.push(enc_sop1(0x03, 53, 0x80));

    // 1) Unclamped T# from ResourceDescriptorHeap: v_readfirstlane_b32 s12, v2; s_lshl_b32 << 5; s_load_dwordx8
    words.push(enc_vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
    words.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s_lshl_b32 s12, s12, 5
    words.extend_from_slice(&enc_smem(0x03, 24, 25, 12, 0, false, false)); // s_load_dwordx8 s[24:31], s[50:51], s12

    // 2) Masked S# from SamplerDescriptorHeap: v_and_b32 v10, 15, v3; v_readfirstlane_b32 s13, v10; << 4; s_load_dwordx4
    words.push(enc_vop2(0x1B, 10, 128 + 15, 3)); // v_and_b32 v10, 15, v3 -> max_count = 16
    words.push(enc_vop1(0x02, 13, 256 + 10)); // v_readfirstlane_b32 s13, v10
    words.push(enc_sop2(0x1E, 13, 13, 128 + 4)); // s_lshl_b32 s13, s13, 4
    words.extend_from_slice(&enc_smem(0x02, 36, 26, 13, 0, false, false)); // s_load_dwordx4 s[36:39], s[52:53], s13

    // 3) Root CBV window_base (s[10:11] + 0x8) + SALU-masked lane idx (& 31 -> max_count = 32)
    //    -> << 5 -> s_add_u32 with heap base s18 -> s_load_dwordx4 V# -> buffer_load_dword
    words.extend_from_slice(&enc_smem(0x00, 14, 5, 0x7D, 0x08, false, false)); // s_load_dword s14, s[10:11], 0x8
    words.push(enc_vop1(0x02, 15, 256 + 2)); // v_readfirstlane_b32 s15, v2
    words.push(enc_sop2(0x0E, 15, 15, 128 + 31)); // s_and_b32 s15, s15, 31 -> max_count = 32
    words.push(enc_sop2(0x00, 15, 15, 14)); // s_add_u32 s15, s15, s14 (+ window_base)
    words.push(enc_sop2(0x1E, 15, 15, 128 + 5)); // s_lshl_b32 s15, s15, 5
    words.push(enc_sop2(0x00, 20, 18, 15)); // s_add_u32 s20, s18, s15
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    words.extend_from_slice(&enc_smem(0x02, 40, 10, 0x7D, 0, false, false)); // s_load_dwordx4 s[40:43], s[20:21], 0

    // 4) Table CBV window_base (s8 + 0x40 V#, +0x4, bfe off=8 width=8) added in VALU to
    //    v_min_u32(7, v3) (max_count = 8) -> v_readfirstlane_b32 -> << 5 -> V# -> s_buffer_load_dword
    words.extend_from_slice(&enc_smem(0x02, 32, 24, 0x7D, 0x40, false, false)); // V# @ s8+0x40 -> s[32:35]
    words.extend_from_slice(&enc_smem(0x08, 54, 16, 0x7D, 0x04, false, false)); // s_buffer_load_dword s54, s[32:35], 4
    words.push(enc_sop2(0x27, 54, 54, 0xFF)); // s_bfe_u32 s54, s54, (8<<16)|8
    words.push((8u32 << 16) | 8u32);
    words.push(enc_vop2(0x13, 11, 128 + 7, 3)); // v_min_u32 v11, 7, v3 -> max_count = 8
    words.push(enc_vop2(0x25, 11, 54, 11)); // v_add_nc_u32 v11, s54, v11 (+ window_base)
    words.push(enc_vop1(0x02, 55, 256 + 11)); // v_readfirstlane_b32 s55, v11
    words.push(enc_sop2(0x1E, 55, 55, 128 + 5)); // s_lshl_b32 s55, s55, 5
    words.extend_from_slice(&enc_smem(0x02, 56, 25, 55, 0, false, false)); // V# -> s[56:59]
    words.extend_from_slice(&enc_smem(0x08, 60, 28, 0x7D, 0x0, false, false)); // s_buffer_load_dword s60, s[56:59], 0

    // Consume T#, S#, storage buffer V#, and CBV V#, then export
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 6, 9)); // srsrc=6 (s[24:31]), ssamp=9 (s[36:39])
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 2, 8, 10, 0x7D)); // buffer_load_dword v8, v2, s[40:43]
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 5, 60, 5));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "all bindings must have reflected sources: {:?}",
        out.bindings
    );

    let tex = out.bindings.iter().find(|b| b.kind == "texture_2d").unwrap();
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::LaneIndexedResourceHeap(
            LaneIndexedHeapSource {
                max_count: DEFAULT_LANE_INDEXED_WINDOW,
                shift: 5,
                stride: 32,
                window_base: None,
            }
        ))
    );

    let samp = out.bindings.iter().find(|b| b.kind == "sampler").unwrap();
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::LaneIndexedSamplerHeap(
            LaneIndexedHeapSource {
                max_count: 16,
                shift: 4,
                stride: 16,
                window_base: None,
            }
        ))
    );

    let sbuf = out
        .bindings
        .iter()
        .find(|b| b.kind == "read-only-storage")
        .unwrap();
    assert_eq!(
        sbuf.source,
        Some(WgslBindingSource::LaneIndexedResourceHeap(
            LaneIndexedHeapSource {
                max_count: 32,
                shift: 5,
                stride: 32,
                window_base: Some(CbvDwordSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 10 },
                    byte_offset: 8,
                    bit_offset: 0,
                    mask: u32::MAX,
                    index_offset: None,
                }),
            }
        ))
    );

    let lane_cbv = out.bindings.iter().find(|b| {
        b.kind == "uniform"
            && b.source
                == Some(WgslBindingSource::LaneIndexedResourceHeap(
                    LaneIndexedHeapSource {
                        max_count: 8,
                        shift: 5,
                        stride: 32,
                        window_base: Some(CbvDwordSource {
                            cbv: CbvRefSource::Table {
                                user_sgpr: 8,
                                table_byte_offset: 64,
                            },
                            byte_offset: 4,
                            bit_offset: 8,
                            mask: 0xFF,
                            index_offset: None,
                        }),
                    },
                ))
    });
    assert!(
        lane_cbv.is_some(),
        "expected lane-indexed CBV with table window_base: {:?}",
        out.bindings
    );

    let json = out.to_json();
    assert!(
        json.contains(
            "\"source\": {\"lane_indexed_resource_heap\": {\"max_count\": 64, \"shift\": 5, \"stride\": 32}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"lane_indexed_sampler_heap\": {\"max_count\": 16, \"shift\": 4, \"stride\": 16}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"lane_indexed_resource_heap\": {\"max_count\": 32, \"shift\": 5, \"stride\": 32, \"window_base\": {\"cbv\": {\"user_sgpr\": 10, \"root_descriptor\": true}, \"byte_offset\": 8}}}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "\"source\": {\"lane_indexed_resource_heap\": {\"max_count\": 8, \"shift\": 5, \"stride\": 32, \"window_base\": {\"cbv\": {\"user_sgpr\": 8, \"table_byte_offset\": 64}, \"byte_offset\": 4, \"bit_offset\": 8, \"mask\": 255}}}"
        ),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn s63_lane_indexed_heap_compute_waterfall_loop_mul_stride_and_cbv_guard() {
    // Compute shader (user data starts at s4) testing:
    //   1. True GFX10.3 waterfall loop with backedge (`v_readfirstlane_b32` + `v_cmp_eq_u32` +
    //      `s_and_saveexec_b32` + `s_mul_i32 * 24` non-pow2 stride + `s_load_dwordx4` V# +
    //      `buffer_load_dword` + `s_xor_b32 exec_lo` + `s_cbranch_execnz` loop)
    //      -> `lane_indexed_resource_heap` { max_count: 64, shift: 0, stride: 24 }
    //   2. `s_lshl4_add_u32` sampler heap addressing from `v_readfirstlane_b32` -> S#
    //      + `v_lshl_add_u32` T# in VALU -> `image_sample_lz`
    //   3. Dynamic VGPR-indexed `s_load_dwordx4` from Root CBV `s[6:7]` consumed by VALU
    //      -> must remain `RootDescriptor { user_sgpr: 6 }` (ZERO false-positive lane heap!)
    //   4. Uniform VGPR spill (`v_mov_b32 v20, s8; v_readfirstlane_b32 s20, v20`)
    //      -> must still restore `Table` (not `LaneIndex`)!
    let mut words = Vec::new();
    // Heap bases: resource heap in s4 (s[32:33]), sampler heap in s5 (s[34:35]), table ptr in s8
    words.push(enc_sop1(0x03, 32, 4));
    words.push(enc_sop1(0x03, 33, 0x80));
    words.push(enc_sop1(0x03, 34, 5));
    words.push(enc_sop1(0x03, 35, 0x80));

    // 1) Waterfall loop over v0 (thread id) with non-pow2 stride 24 (`s_mul_i32`)
    words.push(enc_sop1(0x03, 30, 126)); // s30 = exec_lo
    let loop_start = words.len();
    words.push(enc_vop1(0x02, 12, 256 + 0)); // v_readfirstlane_b32 s12, v0
    words.push(enc_vopc(0x02, 12, 0)); // v_cmp_eq_u32 vcc_lo, s12, v0
    words.push(enc_sop1(0x3C, 31, 106)); // s_and_saveexec_b32 s31, vcc_lo
    words.push(enc_sop2(0x26, 13, 12, 128 + 24)); // s_mul_i32 s13, s12, 24
    words.extend_from_slice(&enc_smem(0x02, 40, 16, 13, 0, false, false)); // s_load_dwordx4 s[40:43], s[32:33], s13
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 4, 10, 0x7D)); // buffer_load_dword v4, v0, s[40:43]
    words.push(enc_sop2(0x12, 126, 126, 31)); // s_xor_b32 exec_lo, exec_lo, s31
    let branch_idx = words.len();
    let rel = (loop_start as i32) - ((branch_idx + 1) as i32);
    words.push(enc_sopp(0x09, (rel as i16) as u16)); // s_cbranch_execnz loop_start
    words.push(enc_sop1(0x03, 126, 30)); // s_mov_b32 exec_lo, s30

    // 2) Sampler via `s_lshl4_add_u32` (shift 4, stride 16) + T# via `v_bfe_u32` (width 5 -> max_count 32)
    //    + `v_lshl_add_u32` (`(v1 << 5) + s4`) + `v_readfirstlane_b32`
    words.push(enc_vop1(0x02, 14, 256 + 0)); // v_readfirstlane_b32 s14, v0
    words.push(enc_sop2(0x31, 44, 14, 5)); // s_lshl4_add_u32 s44, s14, s5 (sampler heap ptr)
    words.push(enc_sop1(0x03, 45, 0x80)); // s45 = 0
    words.extend_from_slice(&enc_smem(0x02, 48, 22, 0x7D, 0, false, false)); // S# -> s[48:51]
    words.extend_from_slice(&enc_vop3(
        0x148,
        1,
        256 + 0,
        128 + 0,
        128 + 5,
        false,
        0,
        0,
        0,
    )); // v_bfe_u32 v1, v0, 0, 5 -> max_count = 32
    words.extend_from_slice(&enc_vop3(
        0x346,
        2,
        256 + 1,
        128 + 5,
        4,
        false,
        0,
        0,
        0,
    )); // v_lshl_add_u32 v2, v1, 5, s4
    words.push(enc_vop1(0x02, 52, 256 + 2)); // v_readfirstlane_b32 s52, v2
    words.push(enc_sop1(0x03, 53, 0x80)); // s53 = 0
    words.extend_from_slice(&enc_smem(0x03, 56, 26, 0x7D, 0, false, false)); // T# -> s[56:63]
    words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 8, 14, 12)); // image_sample_lz v[8:11], v[0:1], s[56:63], s[48:51]

    // 3) Normal dynamically indexed Root CBV s[6:7] consumed by VALU -> MUST stay RootDescriptor(6)
    words.push(enc_vop1(0x02, 16, 256 + 0)); // v_readfirstlane_b32 s16, v0
    words.push(enc_sop2(0x1E, 16, 16, 128 + 4)); // s_lshl_b32 s16, s16, 4
    words.extend_from_slice(&enc_smem(0x02, 64, 3, 16, 0, false, false)); // s_load_dwordx4 s[64:67], s[6:7], s16
    words.push(enc_vop2(0x03, 4, 64, 4)); // v_add_f32 v4, s64, v4 (VALU consumer!)

    // 4) Uniform VGPR spill of table ptr s8 -> v_readfirstlane_b32 must restore Table(s8, 0x20)
    words.push(enc_vop1(0x01, 20, 8)); // v_mov_b32 v20, s8
    words.push(enc_vop1(0x02, 20, 256 + 20)); // v_readfirstlane_b32 s20, v20
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    words.extend_from_slice(&enc_smem(0x02, 68, 10, 0x7D, 0x20, false, false)); // V# @ s8+0x20 -> s[68:71]
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 17, 0x7D)); // buffer_store_dword v4, v0, s[68:71]
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);

    let sources: Vec<_> = out.bindings.iter().filter_map(|b| b.source).collect();
    assert!(
        sources.contains(&WgslBindingSource::LaneIndexedResourceHeap(
            LaneIndexedHeapSource {
                max_count: DEFAULT_LANE_INDEXED_WINDOW,
                shift: 0,
                stride: 24,
                window_base: None,
            }
        )),
        "expected non-pow2 stride 24 lane-indexed storage buffer: {:?}",
        out.bindings
    );
    assert!(
        sources.contains(&WgslBindingSource::LaneIndexedSamplerHeap(
            LaneIndexedHeapSource {
                max_count: DEFAULT_LANE_INDEXED_WINDOW,
                shift: 4,
                stride: 16,
                window_base: None,
            }
        )),
        "expected s_lshl4_add_u32 lane-indexed sampler: {:?}",
        out.bindings
    );
    assert!(
        sources.contains(&WgslBindingSource::LaneIndexedResourceHeap(
            LaneIndexedHeapSource {
                max_count: 32,
                shift: 5,
                stride: 32,
                window_base: None,
            }
        )),
        "expected v_bfe_u32 + v_lshl_add_u32 lane-indexed texture: {:?}",
        out.bindings
    );
    assert!(
        sources.contains(&WgslBindingSource::RootDescriptor {
            user_sgpr: 6,
            table_byte_offset: None,
        }),
        "normal dynamic Root CBV consumed by VALU must stay RootDescriptor(6): {:?}",
        out.bindings
    );
    assert!(
        sources.contains(&WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 32,
        }),
        "uniform VGPR spill via v_readfirstlane_b32 must stay Table(8, 32): {:?}",
        out.bindings
    );

    let json = out.to_json();
    assert!(
        json.contains(
            "\"source\": {\"lane_indexed_resource_heap\": {\"max_count\": 64, \"shift\": 0, \"stride\": 24}}"
        ),
        "JSON:\n{json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

// -- S68 (#1209 / #482): Structural WGSL validator & binding hygiene unit tests --

#[test]
fn s68_validate_emitted_wgsl_structure_module_scope_let_and_hygiene() {
    // Valid: identifiers starting with `let`, comments containing `let` / `nan` / `enable f16`,
    // function-scope `let`, and distinct `@group`/`@binding` pairs across groups 0..3.
    let valid = "\
// let ignored = 1u; enable f16; nan inf
/* nested /* let x = 0; */ comment */
const letter: u32 = 1u;
const let_x: u32 = 2u;
@group(0) @binding(0) var<uniform> cb0: vec4<u32>;
@binding(1) @group(0) var tex0: texture_2d<f32>;
@group(3) @binding(0) var<storage, read_write> ms_out: array<u32>;
@compute @workgroup_size(1, 1, 1)
fn cs_main() {
let ok_local = letter + let_x;
var info: u32 = ok_local;
ms_out[0] = info;
return;
}
";
    assert!(
        validate_emitted_wgsl_structure(valid, "cs_main").is_ok(),
        "valid WGSL must pass structural check"
    );

    // Module-scope `let` in various forms (plain, after comment, after attribute, after `;`).
    for bad_let in [
        "let x = 1u;\nfn cs_main() { return; }\n",
        "/* comment */let x = 1u;\nfn cs_main() { return; }\n",
        "// comment\nlet x = 1u;\nfn cs_main() { return; }\n",
        "@diagnostic(off, derivative_uniformity) let x = 1u;\nfn cs_main() { return; }\n",
        "const a = 1u; let b = 2u;\nfn cs_main() { return; }\n",
    ] {
        assert!(
            validate_emitted_wgsl_structure(bad_let, "cs_main").is_err(),
            "must reject module-scope `let`: {bad_let}"
        );
    }

    // Duplicate `@group(g) @binding(b)` declarations (both same order and swapped order).
    let dup_same = "\
@group(0) @binding(2) var<uniform> a: vec4<u32>;
@group(0) @binding(2) var<uniform> b: vec4<u32>;
fn cs_main() { return; }
";
    assert!(validate_emitted_wgsl_structure(dup_same, "cs_main").is_err());

    let dup_swapped = "\
@group(1) @binding(0u) var<uniform> a: vec4<u32>;
@binding(0x0) @group(1) var<uniform> b: vec4<u32>;
fn cs_main() { return; }
";
    assert!(validate_emitted_wgsl_structure(dup_swapped, "cs_main").is_err());

    // `@group(4)` exceeds WebGPU baseline maxBindGroups = 4.
    let group_oob = "\
@group(4) @binding(0) var<uniform> a: vec4<u32>;
fn cs_main() { return; }
";
    assert!(validate_emitted_wgsl_structure(group_oob, "cs_main").is_err());

    // Orphaned `@group` or `@binding`.
    assert!(
        validate_emitted_wgsl_structure(
            "@group(0) var<uniform> a: vec4<u32>;\nfn cs_main() { return; }\n",
            "cs_main"
        )
        .is_err()
    );
    assert!(
        validate_emitted_wgsl_structure(
            "@binding(0) var<uniform> a: vec4<u32>;\nfn cs_main() { return; }\n",
            "cs_main"
        )
        .is_err()
    );

    // Stray `enable f16;` at module scope.
    assert!(
        validate_emitted_wgsl_structure(
            "enable f16;\nfn cs_main() { return; }\n",
            "cs_main"
        )
        .is_err()
    );

    // Non-finite float tokens outside comments (`nan`, `inf`, `Infinity`).
    for bad_float in [
        "fn cs_main() { let x = nan; return; }\n",
        "fn cs_main() { let x = -inf; return; }\n",
        "fn cs_main() { let x = Infinity; return; }\n",
    ] {
        assert!(
            validate_emitted_wgsl_structure(bad_float, "cs_main").is_err(),
            "must reject non-finite token: {bad_float}"
        );
    }

    // CR `\r`, empty body, missing entry point, unbalanced delimiters & block comments.
    assert!(validate_emitted_wgsl_structure("", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() {\r\nreturn;\r\n}\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() { }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn vs_main() { return; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() { return; \n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main( { return; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("fn cs_main() { var a = b[0; }\n", "cs_main").is_err());
    assert!(validate_emitted_wgsl_structure("/* open fn cs_main() { return; }\n", "cs_main").is_err());
}

#[test]
fn s68_validate_emitted_bindings_and_alloc_group_binding_invariants() {
    // Wrap-around safety when preferred == u32::MAX.
    let mut used = BTreeSet::new();
    assert_eq!(alloc_group0_binding(&mut used, u32::MAX), u32::MAX);
    assert_eq!(alloc_group0_binding(&mut used, u32::MAX), 0);
    assert_eq!(alloc_group0_binding(&mut used, 0), 1);

    let good_cbv = WgslBindingInfo {
        group: 0,
        binding: 0,
        kind: "uniform",
        name: "cb0".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: Some(32),
        highest_vec4_offset: Some(1),
        source: None,
        unresolved_reason: None,
        sample_type: None,
    };
    assert!(validate_emitted_bindings(std::slice::from_ref(&good_cbv), ShaderStage::Vertex).is_ok());

    // Duplicate (group, binding) rejected.
    assert!(
        validate_emitted_bindings(&[good_cbv.clone(), good_cbv.clone()], ShaderStage::Fragment)
            .is_err()
    );

    // Group >= 4 rejected.
    let mut bad_group = good_cbv.clone();
    bad_group.group = 4;
    assert!(validate_emitted_bindings(&[bad_group], ShaderStage::Compute).is_err());

    // Non-16-byte-aligned or zero uniform size rejected.
    let mut bad_align = good_cbv.clone();
    bad_align.min_binding_size_bytes = Some(12);
    assert!(validate_emitted_bindings(&[bad_align], ShaderStage::Compute).is_err());

    let mut bad_zero = good_cbv.clone();
    bad_zero.min_binding_size_bytes = Some(0);
    assert!(validate_emitted_bindings(&[bad_zero], ShaderStage::Compute).is_err());

    // highest_vec4_offset >= vec4_count rejected.
    let mut bad_offset = good_cbv;
    bad_offset.highest_vec4_offset = Some(2); // vec4_count = 32 / 16 = 2
    assert!(validate_emitted_bindings(&[bad_offset], ShaderStage::Compute).is_err());

    // Vertex stage writable storage / storage-texture rejected.
    let uav_buf = WgslBindingInfo {
        group: 0,
        binding: 3,
        kind: "storage",
        name: "uav_buf0".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: None,
        unresolved_reason: None,
        sample_type: None,
    };
    assert!(validate_emitted_bindings(std::slice::from_ref(&uav_buf), ShaderStage::Compute).is_ok());
    assert!(validate_emitted_bindings(&[uav_buf], ShaderStage::Vertex).is_err());
}

#[test]
fn v3_fragment_with_reflected_and_unresolved_readonly_uses_disjoint_offset_64() {
    // Sidecar v3 fragment stage:
    // - cb0 loaded via reflected user SGPR table `s8 + 0x00` (`source: Some(Table)`)
    // - tex0 + samp0 read-only bindings with unresolved sources (`source: None`, raw s[32:39] / s[40:43])
    // Because all writable bindings have sources (none exist) and at least one binding is
    // reflected, this v3-eligible PS MUST emit all `@group(0)` bindings at `64+` (NEVER `0`
    // or `16`), preventing `join_pipeline_layout` collisions with VS `@binding(0..63)`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x00, false, false)); // CBV0 V# @ s8+0
    words.extend_from_slice(&enc_smem(0x0A, 4, 6, 0x7D, 0x00, false, false)); // cb0 read
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 8, 10)); // unresolved tex0/samp0
    words.push(enc_vop2(0x03, 4, 4, 4)); // v4 = s4 + v4
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let cb0 = out.bindings.iter().find(|b| b.name == "cb0").unwrap();
    let tex0 = out.bindings.iter().find(|b| b.name == "tex0").unwrap();
    let samp0 = out.bindings.iter().find(|b| b.name == "samp0").unwrap();
    assert!(cb0.source.is_some(), "cb0 must be reflected: {cb0:?}");
    assert!(tex0.source.is_none(), "tex0 must be unresolved: {tex0:?}");
    assert!(samp0.source.is_none(), "samp0 must be unresolved: {samp0:?}");
    assert!(
        out.bindings.iter().all(|b| b.binding >= FRAGMENT_REFLECTED_BINDING_OFFSET),
        "v3-eligible PS with unresolved read-only bindings must use offset >= {FRAGMENT_REFLECTED_BINDING_OFFSET}: {:?}",
        out.bindings
    );
    assert_eq!(cb0.binding, FRAGMENT_REFLECTED_BINDING_OFFSET);
    assert_eq!(tex0.binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 1);
    assert_eq!(samp0.binding, FRAGMENT_REFLECTED_BINDING_OFFSET + 2);
    assert_naga_wgsl_valid(&out.wgsl);

    // Contrast: a fragment shader with a sourceless writable UAV storage buffer is NOT
    // v3-sidecar-eligible (rejected by `reflect.rs:3927-3931`), so it stays on legacy base 0.
    let mut uav_words = Vec::new();
    uav_words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0
    uav_words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x00, false, false)); // CBV0 V# @ s8+0
    uav_words.extend_from_slice(&enc_smem(0x0A, 4, 6, 0x7D, 0x00, false, false)); // cb0 read
    uav_words.push(enc_vop1(0x01, 0, 4)); // v0 = s4
    // buffer_store_dword v0, v1, s[32:35], 0 (srsrc = 8 -> unresolved writable storage buffer)
    uav_words.extend_from_slice(&enc_mubuf(0x1C, 0, 0, 1, 8, false));
    uav_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 0, 0, 0]));
    uav_words.push(enc_sopp(0x01, 0));

    let uav_out = translate_as(&uav_words, Rdna2StageOverride::Pixel);
    let uav_cb0 = uav_out.bindings.iter().find(|b| b.name == "cb0").unwrap();
    let uav_buf0 = uav_out.bindings.iter().find(|b| b.kind == "storage").unwrap();
    assert!(uav_buf0.source.is_none());
    assert_eq!(uav_cb0.binding, 0);
    assert_eq!(uav_buf0.binding, FRAGMENT_EXTRA_BINDING_BASE);
    assert_naga_wgsl_valid(&uav_out.wgsl);
}

#[test]
fn mubuf_raw_dword_and_gfx103_mtbuf_vertex_loads_emit_fetch_format() {
    // Vertex shader fetching raw untyped MUBUF dwords (0x0C..=0x0F) plus a formatted MUBUF
    // load (0x03 `buffer_load_format_xyzw`) and GFX10.3 MTBUF formats (64, 69, 70, 71, 74, 77).
    let mut words = Vec::new();
    words.push(enc_sop1(0x04, 12, 0)); // s[12:13] = s[0:1] (VB table)
    words.extend_from_slice(&enc_smem(0x02, 12, 6, 0x7D, 0, false, false)); // VB slot 0 V#
    // Raw dword MUBUF loads -> explicit float32 / float32x2 / float32x3 / float32x4 fetch_format
    words.extend_from_slice(&enc_mubuf(0x0C, 8, 4, 0, 3, true)); // buffer_load_dword   @ 8
    words.extend_from_slice(&enc_mubuf(0x0D, 4, 5, 0, 3, true)); // buffer_load_dwordx2 @ 4
    words.extend_from_slice(&enc_mubuf(0x0F, 20, 7, 0, 3, true)); // buffer_load_dwordx3 @ 20
    words.extend_from_slice(&enc_mubuf(0x0E, 32, 10, 0, 3, true)); // buffer_load_dwordx4 @ 32
    // Formatted MUBUF load -> fetch_format remains None (format comes from D3D12 input layout)
    words.extend_from_slice(&enc_mubuf(0x03, 48, 14, 0, 3, true)); // buffer_load_format_xyzw @ 48
    // GFX10.3 MTBUF formats matching runtime/gpu/gfx10_descriptors.cpp
    words.extend_from_slice(&enc_mtbuf(0x01, 64, 64, 18, 0, 3, true)); // 32_32_FLOAT       @ 64
    words.extend_from_slice(&enc_mtbuf(0x03, 69, 72, 20, 0, 3, true)); // 16_16_16_16_UINT  @ 72
    words.extend_from_slice(&enc_mtbuf(0x03, 70, 80, 24, 0, 3, true)); // 16_16_16_16_SINT  @ 80
    words.extend_from_slice(&enc_mtbuf(0x03, 71, 88, 28, 0, 3, true)); // 16_16_16_16_FLOAT @ 88
    words.extend_from_slice(&enc_mtbuf(0x02, 74, 96, 32, 0, 3, true)); // 32_32_32_FLOAT    @ 96
    words.extend_from_slice(&enc_mtbuf(0x03, 77, 108, 36, 0, 3, true)); // 32_32_32_32_FLOAT @ 108
    words.push(enc_vop2(0x03, 4, 256 + 4, 5));
    words.push(enc_vop2(0x03, 4, 256 + 4, 7));
    words.push(enc_vop2(0x03, 4, 256 + 4, 10));
    words.push(enc_vop2(0x03, 4, 256 + 4, 14));
    words.push(enc_vop2(0x03, 4, 256 + 4, 18));
    words.push(enc_vop1(0x06, 20, 256 + 20));
    words.push(enc_vop1(0x05, 24, 256 + 24));
    words.push(enc_vop2(0x03, 4, 256 + 4, 20));
    words.push(enc_vop2(0x03, 4, 256 + 4, 24));
    words.push(enc_vop2(0x03, 4, 256 + 4, 28));
    words.push(enc_vop2(0x03, 4, 256 + 4, 32));
    words.push(enc_vop2(0x03, 4, 256 + 4, 36));
    words.extend_from_slice(&enc_exp(12, 0xF, true, false, false, [4, 5, 7, 10]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);

    let by_off = |off: u32| {
        out.vertex_inputs
            .iter()
            .find(|v| v.byte_offset == off)
            .unwrap_or_else(|| panic!("missing vertex input at offset {off}: {:?}", out.vertex_inputs))
    };
    assert_eq!(by_off(8).fetch_format, Some("float32"));
    assert_eq!(by_off(8).components, 1);
    assert_eq!(by_off(4).fetch_format, Some("float32x2"));
    assert_eq!(by_off(4).components, 2);
    assert_eq!(by_off(20).fetch_format, Some("float32x3"));
    assert_eq!(by_off(20).components, 3);
    assert_eq!(by_off(32).fetch_format, Some("float32x4"));
    assert_eq!(by_off(32).components, 4);
    assert_eq!(by_off(48).fetch_format, None);
    assert_eq!(by_off(64).fetch_format, Some("float32x2"));
    assert_eq!(by_off(72).fetch_format, Some("uint16x4"));
    assert_eq!(by_off(72).component_type, "u32");
    assert_eq!(by_off(80).fetch_format, Some("sint16x4"));
    assert_eq!(by_off(80).component_type, "i32");
    assert_eq!(by_off(88).fetch_format, Some("float16x4"));
    assert_eq!(by_off(96).fetch_format, Some("float32x3"));
    assert_eq!(by_off(108).fetch_format, Some("float32x4"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn live_on_entry_sgpr_analysis_excludes_scratch_and_seeds_mesh_from_s16() {
    // 1) Graphics PS where `s12` and `s14` are scratch SGPRs written before any read at entry
    //    (even though `s12` and `s14` ARE read later in the program!). Only `s8` (live-on-entry)
    //    should be seeded as `UserTable`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 9, 0x80)); // s9 = 0 (writes s9 before read -> NOT live-on-entry)
    words.push(enc_sop1(0x03, 12, 0x80)); // s12 = 0 (scratch: written before read)
    words.push(enc_sop1(0x03, 14, 8)); // s14 = s8 (reads s8 live-on-entry, writes s14)
    words.push(enc_sop2(0x00, 16, 12, 14)); // s16 = s12 + s14 (reads s12, s14 AFTER write)
    words.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0x00, false, false)); // V# @ s8+0 -> s[20:23]
    words.extend_from_slice(&enc_smem(0x0A, 4, 10, 0x7D, 0x00, false, false)); // cb0 read
    words.push(enc_vop2(0x03, 0, 4, 16));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 0, 0, 0]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let decoded = decode_program(&bytes);
    let cfg = ControlFlowGraph::from_instructions(&decoded);
    let unref = compute_unreferenced_initial_user_sgprs(
        &decoded,
        &cfg,
        ShaderStage::Fragment,
        false,
        true,
    );
    assert!(!unref[8], "s8 is read live-on-entry and must stay seeded as UserTable");
    assert!(unref[9], "s9 is written before read at entry -> must NOT be seeded as UserTable");
    assert!(unref[12], "s12 is scratch written before read -> must NOT be seeded as UserTable");
    assert!(unref[14], "s14 is scratch written before read -> must NOT be seeded as UserTable");
    assert!(unref[16], "s16 is scratch written before read -> must NOT be seeded as UserTable");
    assert!(unref[20], "s20 is written by SMEM load before read -> must NOT be seeded as UserTable");

    let entry_state = OriginState::initial(ShaderStage::Fragment, false, &unref);
    assert_eq!(
        entry_state.sgpr_origin(8),
        SgprOrigin::UserTable {
            user_sgpr: 8,
            byte_offset: 0,
        }
    );
    assert_eq!(entry_state.sgpr_origin(12), SgprOrigin::Unwritten);
    assert_eq!(entry_state.sgpr_origin(14), SgprOrigin::Unwritten);
    assert_eq!(entry_state.sgpr_origin(16), SgprOrigin::Unwritten);
    assert_eq!(entry_state.sgpr_origin(20), SgprOrigin::Unwritten);

    // 2) Mesh stage seeds user data strictly from s16 (`kMeshUserDataBase = 16`):
    //    s8..s15 are NGG/mesh system values (`Unknown`), NOT `UserTable`, while live `s16` is `UserTable`.
    let mut mesh_words = Vec::new();
    mesh_words.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0, false, false)); // reads s[8:9] (sys!)
    mesh_words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0, false, false)); // reads s[16:17] (user!)
    mesh_words.push(enc_sopp(0x01, 0));

    let mesh_bytes = words_to_bytes(&mesh_words);
    let mesh_decoded = decode_program(&mesh_bytes);
    let mesh_cfg = ControlFlowGraph::from_instructions(&mesh_decoded);
    let mesh_unref = compute_unreferenced_initial_user_sgprs(
        &mesh_decoded,
        &mesh_cfg,
        ShaderStage::Compute,
        true,
        true,
    );
    let mesh_entry = OriginState::initial(ShaderStage::Compute, true, &mesh_unref);
    for sys_reg in 0..16u8 {
        assert_eq!(
            mesh_entry.sgpr_origin(sys_reg),
            SgprOrigin::Unknown,
            "mesh s{sys_reg} must be system Unknown, not UserTable"
        );
    }
    assert_eq!(
        mesh_entry.sgpr_origin(16),
        SgprOrigin::UserTable {
            user_sgpr: 16,
            byte_offset: 0,
        }
    );
    assert_eq!(
        mesh_entry.sgpr_origin(20),
        SgprOrigin::Unwritten,
        "mesh s20 written by SMEM before any read must be Unwritten"
    );
}

#[test]
fn divergent_branch_sampler_desc_loads_do_not_leak_root_descriptor_in_mesh_compute_vertex() {
    // 1) Mesh shader (`Rdna2StageOverride::Mesh`, user data starts at `s16`, implicit sampler
    //    heap at `s24`) exercising all three divergent sampler-load suppression paths (#663):
    //    (a) 16-byte-stride `if/else` loading `s[0:3]` from `s24 + 1024` vs `s24 + 1072`
    //        -> `DivergentDesc` consumed by `image_sample_lz`.
    //    (b) 32-byte-aligned `if/else` loading `s[4:7]` from `s24 + 1024` vs `s24 + 1056`
    //        -> `TableDescChoice` consumed by non-store `image_sample_lz`.
    //    (c) Divergent VGPR-spilled sampler (`s24 + 1040` vs `s24 + 1072`) restored inside a
    //        non-uniform waterfall loop (`v_readfirstlane_b32` + `v_cmp_eq_u64` +
    //        `s_and_saveexec_b64` + `image_sample_lz`): `v_cmp_eq_u64` must NOT taint the
    //        spilled sampler defs.
    //    Plus a normal static sampler at `s24 + 1024` and a T# at `s16 + 0x20`.
    //    Must produce zero leaked `RootDescriptor { user_sgpr: 24 }` uniform binding, valid
    //    `mesh_output`, and Naga-validated WGSL.
    let mut mesh_words = Vec::new();
    // s[40:41] = {s16, 0} (resource table ptr), s[42:43] = {s24, 0} (sampler heap ptr)
    mesh_words.push(enc_sop1(0x03, 40, 16));
    mesh_words.push(enc_sop1(0x03, 41, 0x80));
    mesh_words.push(enc_sop1(0x03, 42, 24));
    mesh_words.push(enc_sop1(0x03, 43, 0x80));
    // Load T# at s16 + 0x20 into s[48:55]
    mesh_words.extend_from_slice(&enc_smem(0x03, 48, 20, 0x7D, 0x20, false, false));
    // Static sampler at s24 + 1024 into s[56:59] -> gives s24 a reflected sampler binding
    mesh_words.extend_from_slice(&enc_smem(0x02, 56, 21, 0x7D, 1024, false, false));
    mesh_words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 10, 12, 14)); // image_sample_lz v[10:13], v[0:1], s[48:55], s[56:59]

    // (a) if/else loading s[0:3] from s24 + 1024 vs s24 + 1072
    mesh_words.push(enc_sopc(0x06, 17, 128 + 0)); // s_cmp_eq_u32 s17, 0
    let cbr_a = mesh_words.len();
    mesh_words.push(0); // s_cbranch_scc0 ELSE_A
    mesh_words.extend_from_slice(&enc_smem(0x02, 0, 21, 0x7D, 1024, false, false));
    let br_a = mesh_words.len();
    mesh_words.push(0); // s_branch MERGE_A
    let else_a = mesh_words.len() * 4;
    mesh_words.extend_from_slice(&enc_smem(0x02, 0, 21, 0x7D, 1072, false, false));
    let merge_a = mesh_words.len() * 4;
    mesh_words[cbr_a] = enc_sopp(0x04, branch_simm(cbr_a * 4, else_a));
    mesh_words[br_a] = enc_sopp(0x02, branch_simm(br_a * 4, merge_a));
    mesh_words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 14, 12, 0)); // ssamp=0 (s[0:3])

    // (b) if/else loading s[4:7] from s24 + 1024 vs s24 + 1056 (32B-aligned TableDescChoice)
    mesh_words.push(enc_sopc(0x06, 17, 128 + 1)); // s_cmp_eq_u32 s17, 1
    let cbr_b = mesh_words.len();
    mesh_words.push(0);
    mesh_words.extend_from_slice(&enc_smem(0x02, 4, 21, 0x7D, 1024, false, false));
    let br_b = mesh_words.len();
    mesh_words.push(0);
    let else_b = mesh_words.len() * 4;
    mesh_words.extend_from_slice(&enc_smem(0x02, 4, 21, 0x7D, 1056, false, false));
    let merge_b = mesh_words.len() * 4;
    mesh_words[cbr_b] = enc_sopp(0x04, branch_simm(cbr_b * 4, else_b));
    mesh_words[br_b] = enc_sopp(0x02, branch_simm(br_b * 4, merge_b));
    mesh_words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 18, 12, 1)); // ssamp=1 (s[4:7])

    // (c) Divergent VGPR-spilled sampler + v_readfirstlane_b32 + v_cmp_eq_u64 waterfall
    mesh_words.push(enc_sopc(0x06, 17, 128 + 2)); // s_cmp_eq_u32 s17, 2
    let cbr_c = mesh_words.len();
    mesh_words.push(0);
    mesh_words.extend_from_slice(&enc_smem(0x02, 60, 21, 0x7D, 1040, false, false));
    let br_c = mesh_words.len();
    mesh_words.push(0);
    let else_c = mesh_words.len() * 4;
    mesh_words.extend_from_slice(&enc_smem(0x02, 60, 21, 0x7D, 1072, false, false));
    let merge_c = mesh_words.len() * 4;
    mesh_words[cbr_c] = enc_sopp(0x04, branch_simm(cbr_c * 4, else_c));
    mesh_words[br_c] = enc_sopp(0x02, branch_simm(br_c * 4, merge_c));
    for k in 0..4u8 {
        mesh_words.push(enc_vop1(0x01, 30 + k, u16::from(60 + k))); // v_mov_b32 v[30+k], s[60+k]
    }
    for k in 0..4u8 {
        mesh_words.push(enc_vop1(0x02, 64 + k, 256 + u16::from(30 + k))); // v_readfirstlane_b32 s[64+k], v[30+k]
    }
    // v_cmp_eq_u64 vcc, s[64:65], v[30:31] (VOPC 0xE2) and VOP3 v_cmp_eq_u64 s[6:7], s[66:67], v[32:33]
    mesh_words.push(enc_vopc(0xE2, 64, 30));
    mesh_words.extend_from_slice(&enc_vop3(
        0xE2,
        6,
        66,
        256 + 32,
        0,
        false,
        0,
        0,
        0,
    ));
    mesh_words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 22, 12, 16)); // ssamp=16 (s[64:67])

    // Mesh output exports so `mesh_output` is emitted cleanly
    mesh_words.push(enc_sop1(0x03, 124, 0xFF));
    mesh_words.push((1u32 << 12) | 3u32);
    mesh_words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    mesh_words.push(enc_vop2(0x03, 10, 256 + 10, 14));
    mesh_words.push(enc_vop2(0x03, 10, 256 + 10, 18));
    mesh_words.push(enc_vop2(0x03, 10, 256 + 10, 22));
    mesh_words.push(enc_vop1(0x01, 8, 0xFF));
    mesh_words.push((2u32 << 20) | (1u32 << 10));
    mesh_words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [10, 11, 12, 13]));
    mesh_words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    mesh_words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    mesh_words.push(enc_sopp(0x01, 0));

    let mesh_bytes = words_to_bytes(&mesh_words);
    let mesh_opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Mesh,
        ..Rdna2TranslateOptions::default()
    };
    let mesh_out =
        translate_rdna2_to_wgsl(&mesh_bytes, &mesh_opts).expect("mesh translation must succeed");
    assert!(mesh_out.naga_validated);
    assert_eq!(
        mesh_out.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 3,
            max_primitives: 1,
            vertex_words: 4,
            root_len_phase: false,
        })
    );
    assert!(
        !mesh_out.bindings.iter().any(|b| {
            b.kind == "uniform"
                && matches!(
                    b.source,
                    Some(WgslBindingSource::RootDescriptor { user_sgpr: 24, .. })
                )
        }),
        "must NOT leak RootDescriptor(s24) uniform binding: {:?}",
        mesh_out.bindings
    );
    assert!(
        mesh_out.bindings.iter().any(|b| {
            b.kind == "sampler"
                && b.source
                    == Some(WgslBindingSource::Table {
                        user_sgpr: 24,
                        table_byte_offset: 1024,
                    })
        }),
        "expected reflected sampler at s24+1024: {:?}",
        mesh_out.bindings
    );
    assert_naga_wgsl_valid(&mesh_out.wgsl);

    // 2) Compute shader (`s11` sampler heap, user data starts at `s4`):
    //    if/else selecting `s11 + 1024` vs `s11 + 1072` + `s_cselect_b64` selecting T#s.
    let mut cs_words = Vec::new();
    cs_words.push(enc_sop1(0x03, 30, 4));
    cs_words.push(enc_sop1(0x03, 31, 0x80));
    cs_words.push(enc_sop1(0x03, 32, 11));
    cs_words.push(enc_sop1(0x03, 33, 0x80));
    // Static sampler on s11 + 1024 + divergent T# selected via s_cselect_b64
    cs_words.extend_from_slice(&enc_smem(0x03, 40, 15, 0x7D, 0x20, false, false)); // T#0 @ s4+0x20
    cs_words.extend_from_slice(&enc_smem(0x03, 48, 15, 0x7D, 0x60, false, false)); // T#1 @ s4+0x60
    cs_words.push(enc_sopc(0x06, 5, 128 + 0));
    cs_words.push(enc_sop2(0x0B, 40, 40, 48)); // s_cselect_b64 s[40:41], s[40:41], s[48:49]
    cs_words.push(enc_sop2(0x0B, 42, 42, 50));
    cs_words.push(enc_sop2(0x0B, 44, 44, 52));
    cs_words.push(enc_sop2(0x0B, 46, 46, 54));
    let cs_cbr = cs_words.len();
    cs_words.push(0);
    cs_words.extend_from_slice(&enc_smem(0x02, 56, 16, 0x7D, 1024, false, false));
    let cs_br = cs_words.len();
    cs_words.push(0);
    let cs_else = cs_words.len() * 4;
    cs_words.extend_from_slice(&enc_smem(0x02, 56, 16, 0x7D, 1072, false, false));
    let cs_merge = cs_words.len() * 4;
    cs_words[cs_cbr] = enc_sopp(0x04, branch_simm(cs_cbr * 4, cs_else));
    cs_words[cs_br] = enc_sopp(0x02, branch_simm(cs_br * 4, cs_merge));
    cs_words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 10, 14)); // T#=s[40:47], S#=s[56:59]
    // Store result via UAV V# at s4 + 0x100
    cs_words.extend_from_slice(&enc_smem(0x02, 60, 15, 0x7D, 0x100, false, false));
    cs_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 15, 0x7D));
    cs_words.push(enc_sopp(0x01, 0));

    let cs_out = translate_as(&cs_words, Rdna2StageOverride::Compute);
    assert!(cs_out.naga_validated);
    assert_eq!(cs_out.unsupported_op_count, 0, "WGSL:\n{}", cs_out.wgsl);
    assert!(
        !cs_out.bindings.iter().any(|b| {
            b.kind == "uniform"
                && matches!(
                    b.source,
                    Some(WgslBindingSource::RootDescriptor {
                        user_sgpr: 4 | 11,
                        ..
                    })
                )
        }),
        "compute must NOT leak RootDescriptor(s4/s11) uniform binding: {:?}",
        cs_out.bindings
    );
    assert_naga_wgsl_valid(&cs_out.wgsl);

    // 3) Vertex shader (`s19` sampler heap, user data starts at `s8`) + negative tests:
    //    (a) Divergent sampler on `s19` (`1024` vs `1072`) -> MUST be suppressed (zero leak).
    //    (b) Genuine `RootDescriptor` CBV on `s[8:9]` loaded across `if/else` (`+0` vs `+16`)
    //        and consumed by VALU (`v_add_f32`) -> MUST NOT be suppressed!
    //    (c) Disjoint-branch register reuse: branch 1 loads CBV floats from `s[10:11] + 0`
    //        into `s[24:27]` and consumes `s24` in VALU (tainted!), branch 2 loads sampler
    //        from `s19 + 1040` into `s[24:27]` (untainted!), after merge `image_sample_lz`
    //        consumes `s[24:27]` -> `s10` CBV MUST stay, `s19` sampler MUST be suppressed!
    let mut vs_words = Vec::new();
    vs_words.push(enc_sop1(0x03, 30, 12)); // s30 = s12 (resource table ptr)
    vs_words.push(enc_sop1(0x03, 31, 0x80));
    vs_words.push(enc_sop1(0x03, 32, 19)); // s32 = s19 (sampler heap ptr)
    vs_words.push(enc_sop1(0x03, 33, 0x80));
    vs_words.extend_from_slice(&enc_smem(0x03, 40, 15, 0x7D, 0x20, false, false)); // T# @ s12+0x20

    // (a) Divergent sampler on s19 (1024 vs 1072)
    vs_words.push(enc_sopc(0x06, 13, 128 + 0));
    let vs_cbr_a = vs_words.len();
    vs_words.push(0);
    vs_words.extend_from_slice(&enc_smem(0x02, 48, 16, 0x7D, 1024, false, false));
    let vs_br_a = vs_words.len();
    vs_words.push(0);
    let vs_else_a = vs_words.len() * 4;
    vs_words.extend_from_slice(&enc_smem(0x02, 48, 16, 0x7D, 1072, false, false));
    let vs_merge_a = vs_words.len() * 4;
    vs_words[vs_cbr_a] = enc_sopp(0x04, branch_simm(vs_cbr_a * 4, vs_else_a));
    vs_words[vs_br_a] = enc_sopp(0x02, branch_simm(vs_br_a * 4, vs_merge_a));
    vs_words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 10, 12)); // T#=s[40:47], S#=s[48:51]

    // (b) Genuine RootDescriptor CBV on s[8:9] across if/else (+0 vs +16) -> consumed by VALU
    vs_words.push(enc_sopc(0x06, 13, 128 + 1));
    let vs_cbr_b = vs_words.len();
    vs_words.push(0);
    vs_words.extend_from_slice(&enc_smem(0x02, 52, 4, 0x7D, 0, false, false)); // s[8:9] + 0
    let vs_br_b = vs_words.len();
    vs_words.push(0);
    let vs_else_b = vs_words.len() * 4;
    vs_words.extend_from_slice(&enc_smem(0x02, 52, 4, 0x7D, 16, false, false)); // s[8:9] + 16
    let vs_merge_b = vs_words.len() * 4;
    vs_words[vs_cbr_b] = enc_sopp(0x04, branch_simm(vs_cbr_b * 4, vs_else_b));
    vs_words[vs_br_b] = enc_sopp(0x02, branch_simm(vs_br_b * 4, vs_merge_b));
    vs_words.push(enc_vop2(0x03, 4, 52, 4)); // v4 = s52 + v4 (VALU consumer!)

    // (c) Mixed disjoint-branch register reuse on s[24:27]:
    //     branch 1: CBV load from s[10:11]+0 -> consumed by v_add_f32 (tainted!)
    //     branch 2: sampler load from s19+1040 (untainted!)
    //     after merge: image_sample_lz reads s[24:27]
    // Compare runtime CBV dword `s52` so both arms remain live after post-ir_opt compaction.
    vs_words.push(enc_sopc(0x06, 52, 128 + 2));
    let vs_cbr_c = vs_words.len();
    vs_words.push(0);
    vs_words.extend_from_slice(&enc_smem(0x02, 24, 5, 0x7D, 0, false, false)); // s[10:11] + 0
    vs_words.push(enc_vop2(0x03, 5, 24, 5)); // v5 = s24 + v5 (taints s[10:11] load!)
    let vs_br_c = vs_words.len();
    vs_words.push(0);
    let vs_else_c = vs_words.len() * 4;
    vs_words.extend_from_slice(&enc_smem(0x02, 24, 16, 0x7D, 1040, false, false)); // s19 + 1040
    let vs_merge_c = vs_words.len() * 4;
    vs_words[vs_cbr_c] = enc_sopp(0x04, branch_simm(vs_cbr_c * 4, vs_else_c));
    vs_words[vs_br_c] = enc_sopp(0x02, branch_simm(vs_br_c * 4, vs_merge_c));
    vs_words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 8, 10, 6)); // S#=s[24:27]

    vs_words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    vs_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 6, 7]));
    vs_words.push(enc_sopp(0x01, 0));

    let vs_out = translate_as(&vs_words, Rdna2StageOverride::Vertex);
    assert!(vs_out.naga_validated);
    assert_eq!(vs_out.unsupported_op_count, 0, "WGSL:\n{}", vs_out.wgsl);
    assert!(
        !vs_out.bindings.iter().any(|b| {
            b.kind == "uniform"
                && matches!(
                    b.source,
                    Some(WgslBindingSource::RootDescriptor { user_sgpr: 19, .. })
                )
        }),
        "vertex must NOT leak RootDescriptor(s19) uniform binding: {:?}",
        vs_out.bindings
    );
    assert!(
        vs_out.bindings.iter().any(|b| {
            b.kind == "uniform"
                && b.source
                    == Some(WgslBindingSource::RootDescriptor {
                        user_sgpr: 8,
                        table_byte_offset: None,
                    })
        }),
        "genuine RootDescriptor CBV s[8:9] consumed by VALU across branches must NOT be suppressed: {:?}",
        vs_out.bindings
    );
    assert!(
        vs_out.bindings.iter().any(|b| {
            b.kind == "uniform"
                && b.source
                    == Some(WgslBindingSource::RootDescriptor {
                        user_sgpr: 10,
                        table_byte_offset: None,
                    })
        }),
        "tainted CBV s[10:11] in disjoint-branch reuse must NOT be suppressed: {:?}",
        vs_out.bindings
    );
    assert_naga_wgsl_valid(&vs_out.wgsl);
}

#[test]
fn right_shifted_2level_cbv_ptr_is_not_tainted_and_patched_two_way_vsharp_recovers() {
    // 1. 2-level CBV pointer loaded from Table(s4, 0x20), packed via `s_lshr_b64 ..., 8` and
    //    restored via `s_lshl_b64 ..., 8` -> inner `s_load_dwordx4` resolves to Table(s4, 0x20)
    //    AND the outer pointer load is suppressed (zero leaked RootDescriptor(s4) CBV!).
    // 2. Two-way diamond loading Table(s4, 0x40) vs Table(s4, 0x60) into s[24:27], followed by
    //    dynamic base offset `s_add_u32 s24, s24, s0` on word 0 -> `resolve_vsharp_origin`
    //    recovers `TableDescChoice` from intact words 2..3 so `buffer_store_dword` emits both
    //    static Table UAV bindings with zero unresolved bindings.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4)); // s10 = s4
    words.push(enc_sop1(0x03, 11, 128)); // s11 = 0
    // 1) 2-level CBV pointer -> s[16:17], pack/unpack via s_lshr_b64/s_lshl_b64 by 8
    words.extend_from_slice(&enc_smem(0x01, 16, 5, 0x7D, 0x20, false, false));
    words.push(enc_sop2(0x21, 16, 16, 128 + 8)); // s_lshr_b64 s[16:17], s[16:17], 8
    words.push(enc_sop1(0x03, 17, 128)); // s17 = 0
    words.push(enc_sop2(0x1F, 16, 16, 128 + 8)); // s_lshl_b64 s[16:17], s[16:17], 8
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0, false, false)); // CBV data -> s[20:23]

    // 2) Two-way TableDescChoice on s[24:27]: s4+0x40 vs s4+0x60
    words.push(enc_sopc(0x06, 20, 128)); // compare runtime CBV dword s20 == 0
    let cbr = words.len();
    words.push(0); // s_cbranch_scc0 L_ELSE
    words.extend_from_slice(&enc_smem(0x02, 24, 5, 0x7D, 0x40, false, false));
    let br = words.len();
    words.push(0); // s_branch L_MERGE
    let else_off = words.len() * 4;
    words.extend_from_slice(&enc_smem(0x02, 24, 5, 0x7D, 0x60, false, false));
    let merge_off = words.len() * 4;
    words[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, else_off));
    words[br] = enc_sopp(0x02, branch_simm(br * 4, merge_off));
    // Dynamically offset word 0 of s[24:27] -> forces TableDescChoice word-pair recovery!
    words.push(enc_sop2(0x00, 24, 24, 0));
    words.push(enc_vop1(0x01, 4, 20));
    let st_w0 = (0b111000u32 << 26) | (0x1Cu32 << 18) | (1u32 << 12);
    let st_w1 = (0x80u32 << 24) | (6u32 << 16) | (4u32 << 8); // srsrc=6 (s[24:27])
    words.extend_from_slice(&[st_w0, st_w1]);
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "all bindings must resolve cleanly: {:?}",
        out.bindings
    );
    assert!(
        !out.bindings.iter().any(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::RootDescriptor { user_sgpr: 4, .. })
            )
        }),
        "RightShiftedPtr outer pointer load must be suppressed (no leaked RootDescriptor(s4)): {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.kind == "uniform"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x20,
                })
    }));
    assert!(out.bindings.iter().any(|b| {
        b.kind == "storage"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x40,
                })
    }));
    assert!(out.bindings.iter().any(|b| {
        b.kind == "storage"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x60,
                })
    }));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn split_heap_tsharp_in_slot_offset_resolves_and_rejects_cross_slot_offset() {
    // Compute shader loading an 8-dword T# (`b1` SRVtex) from a CBV-indexed resource heap
    // via two split `s_load_dwordx4` instructions (`+0` for words 0..3, `| 16` for words 4..7),
    // with word 0 aligned/patched by a 4 KiB page mask (`0xFFFFF000`) + OR (`0x100`).
    // Both split loads must be suppressed (zero leaked CBV) and T# must resolve cleanly.
    let mut words = Vec::new();
    // s[10:11] = {s4, 0} (CBV table / root CBV), s[12:13] = {s6, 0} (heap base)
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 6));
    words.push(enc_sop1(0x03, 13, 128));
    // Load CBV heap index dword from RootDescriptor(s4) + 0x10 into s14
    words.extend_from_slice(&enc_smem(0x00, 14, 5, 0x7D, 0x10, false, false));
    // s15 = s14 << 5 (32-byte T# slot stride)
    words.push(enc_sop2(0x1E, 15, 14, 128 + 5));
    // s[16:17] = s[12:13] + s15 (ptr to T# words 0..3)
    words.push(enc_sop2(0x00, 16, 12, 15));
    words.push(enc_sop2(0x04, 17, 13, 128));
    // s[18:19] = (s16 | 16, s17) (LLVM `or disjoint` in-slot +16 for T# words 4..7)
    words.push(enc_sop2(0x10, 18, 16, 128 + 16));
    words.push(enc_sop1(0x03, 19, 17));
    // Split 8-dword T# fetch into s[24:31]
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_smem(0x02, 28, 9, 0x7D, 0, false, false));
    // Patch word 0 with 4 KiB align mask + attribute bits so words 4..7 & PatchedDescWord recovery run
    words.push(enc_sop2(0x0E, 24, 24, 0xFF));
    words.push(0xFFFF_F000);
    words.push(enc_sop2(0x10, 24, 24, 0xFF));
    words.push(0x0000_0100);
    // image_load v[4:7], v[0:1], s[24:31] (srsrc = 6 => s[24:31])
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 6, 0));
    // Also split-load a DynamicHeap T# using `s_lshl{4}` + `+16` in-slot offset on `s7 << 5`
    words.push(enc_sop2(0x1E, 20, 7, 128 + 5)); // s20 = s7 << 5
    words.push(enc_sop2(0x00, 21, 20, 128 + 16)); // s21 = (s7 << 5) + 16 (in-slot!)
    words.extend_from_slice(&enc_smem(0x02, 32, 6, 20, 0, false, false)); // s[32:35] = s6[s20]
    words.extend_from_slice(&enc_smem(0x02, 36, 6, 21, 0, false, false)); // s[36:39] = s6[s21]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 8, 0)); // srsrc = 8 => s[32:39]
    // Store result via UAV V# at s4 + 0x40
    words.extend_from_slice(&enc_smem(0x02, 40, 5, 0x7D, 0x40, false, false));
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 10, 0x7D));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "split heap T# loads with in-slot +16/|16 must resolve with zero unresolved bindings: {:?}",
        out.bindings
    );
    assert!(
        !out.bindings.iter().any(|b| {
            b.kind == "uniform"
                && matches!(
                    b.source,
                    Some(WgslBindingSource::RootDescriptor { user_sgpr: 6, .. })
                )
        }),
        "split heap T# loads must NOT leak RootDescriptor(s6) CBV: {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.kind == "texture_2d"
            && b.source
                == Some(WgslBindingSource::CbvIndexedResourceHeap(
                    CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                        byte_offset: 0x10,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: None,
                    }
                ))
    }));
    assert!(out.bindings.iter().any(|b| {
        b.kind == "texture_2d"
            && b.source
                == Some(WgslBindingSource::ResourceHeap {
                    base_user_sgpr: 6,
                    stride: 32,
                    index_user_sgpr: 7,
                    index_shift: 5,
                })
    }));
    assert_naga_wgsl_valid(&out.wgsl);

    // Negative soundness test: `+32` on `(idx << 5)` crosses into the NEXT descriptor slot (`idx+1`),
    // so it must NOT resolve to `CbvIndexedResourceHeap` and MUST emit a sanitized unresolved reason.
    let mut bad_words = Vec::new();
    bad_words.push(enc_sop1(0x03, 10, 4));
    bad_words.push(enc_sop1(0x03, 11, 128));
    bad_words.push(enc_sop1(0x03, 12, 6));
    bad_words.push(enc_sop1(0x03, 13, 128));
    bad_words.extend_from_slice(&enc_smem(0x00, 14, 5, 0x7D, 0x10, false, false));
    bad_words.push(enc_sop2(0x1E, 15, 14, 128 + 5)); // idx << 5
    bad_words.push(enc_sop2(0x00, 15, 15, 128 + 32)); // +32 crosses slot boundary -> Unknown!
    bad_words.push(enc_sop2(0x00, 16, 12, 15));
    bad_words.push(enc_sop2(0x04, 17, 13, 128));
    bad_words.extend_from_slice(&enc_smem(0x03, 24, 8, 0x7D, 0, false, false));
    bad_words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 6, 0));
    bad_words.extend_from_slice(&enc_smem(0x02, 40, 5, 0x7D, 0x40, false, false));
    bad_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 10, 0x7D));
    bad_words.push(enc_sopp(0x01, 0));

    let bad_out = translate_as(&bad_words, Rdna2StageOverride::Compute);
    let bad_tex = bad_out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert_eq!(
        bad_tex.source, None,
        "cross-slot +32 offset must NOT fabricate a heap binding"
    );
    assert!(
        bad_tex.unresolved_reason.is_some(),
        "unresolved cross-slot binding must carry a sanitized diagnostic reason"
    );
}

#[test]
fn two_level_table_synthesized_vsharp_and_sibling_cbv_dword_recovery() {
    // Compute shader exercising two 2-level synthesized V# patterns:
    // 1) `s_load_dwordx2` from 2-level table pointer (Table(s4, 0x40) + inner 0x20 = 0x60),
    //    word 0 dynamically offset (`s_add_u32 s16, s16, s0`), word 1 masked with `0xFFFF`
    //    and stride-packed via `s_pack_lh_b32_b16` (2-level `CbvRefSource::Table`!), w2/w3 const.
    // 2) `s_load_dwordx2` from Table(s4, 0x80), word 0 dynamically offset (`PatchedDescWord`),
    //    word 1 masked with `0xFFFF` (`CbvDword`, no `s_or_b32`), dynamic w2 (`s1`), w3 const ->
    //    word-pair recovery pairs `PatchedDescWord(w0)` with sibling `CbvDword(w1)`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    // Outer 2-level table pointer at s4 + 0x40 -> s[12:13]
    words.extend_from_slice(&enc_smem(0x01, 12, 5, 0x7D, 0x40, false, false));
    // Inner VA load at +0x20 -> s[16:17] (total offset 0x60)
    words.extend_from_slice(&enc_smem(0x01, 16, 6, 0x7D, 0x20, false, false));
    words.push(enc_sop2(0x00, 16, 16, 0)); // dynamic VA offset on w0 -> PatchedDescWord(Table(4, 0x60))
    words.push(enc_sop2(0x0E, 17, 17, 0xFF)); // s17 &= 0xFFFF -> CbvDword(Table(4, 0x40), inner 0x24)
    words.push(0x0000_FFFF);
    words.push(enc_sop2(0x33, 17, 17, 0xFF)); // s_pack_lh_b32_b16 s17, s17, 0x0010_0000 (stride=16)
    words.push(0x0010_0000);
    words.push(enc_sop1(0x03, 18, 0xFF)); // w2 = 0x1000
    words.push(0x0000_1000);
    words.push(enc_sop1(0x03, 19, 0xFF)); // w3 = 0x0002_0000
    words.push(0x0002_0000);
    // buffer_load_dword v4, v0, s[16:19], 0 (srsrc = 4 => s[16:19])
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 4, 4, 0x80));

    // Pattern 2: Table(s4, 0x80) -> s[20:21], w0 PatchedDescWord, w1 bare CbvDword (& 0xFFFF),
    // w2 dynamic s1 (non-const), w3 const.
    words.extend_from_slice(&enc_smem(0x01, 20, 5, 0x7D, 0x80, false, false));
    words.push(enc_sop2(0x00, 20, 20, 0)); // w0 -> PatchedDescWord(Table(4, 0x80))
    words.push(enc_sop2(0x0E, 21, 21, 0xFF)); // w1 -> CbvDword(RootDescriptor(4), 0x84)
    words.push(0x0000_FFFF);
    words.push(enc_sop1(0x03, 22, 1)); // w2 = dynamic s1 (Unknown)
    words.push(enc_sop1(0x03, 23, 0xFF)); // w3 = 0x0002_0000
    words.push(0x0002_0000);
    // buffer_load_dword v5, v0, s[20:23], 0 (srsrc = 5 => s[20:23])
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 5, 5, 0x80));

    // Store sum to UAV V# at s4 + 0xA0
    words.extend_from_slice(&enc_smem(0x02, 24, 5, 0x7D, 0xA0, false, false));
    words.push(enc_vop2(0x25, 4, 256 + 4, 5));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 6, 0x80));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "both 2-level synthesized V# and sibling-CbvDword V# must resolve cleanly: {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.kind == "read-only-storage"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x60,
                })
    }));
    assert!(out.bindings.iter().any(|b| {
        b.kind == "read-only-storage"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x80,
                })
    }));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn right_shifted_ptr_32bit_salu_unpack_and_bounded_singleton_readonly_consumers() {
    // 1) 2-level CBV pointer at Table(s4, 0x20) packed via `s_lshr_b64 ..., 8`, then unpacked
    //    via 32-bit SALU (`s_lshl_b32 lo, packed, 8; s_lshr_b32 hi, packed, 24`).
    // 2) `s_cmp_eq_u32 s8, 0` establishes `s8 < 1` (`max_elems == 1`) -> `BoundedCbvIndexedHeapDesc`
    //    consumed by read-only `s_buffer_load_dword` (CBV), `buffer_load_dword` (MUBUF SRV),
    //    and `image_load` (MIMG SRVtex): all three must resolve directly to `CbvIndexedResourceHeap`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    // 1) 2-level CBV pointer -> s[16:17], pack via s_lshr_b64 by 8, unpack via 32-bit SALU
    words.extend_from_slice(&enc_smem(0x01, 16, 5, 0x7D, 0x20, false, false));
    words.push(enc_sop2(0x21, 16, 16, 128 + 8)); // s_lshr_b64 s[16:17], s[16:17], 8
    words.push(enc_sop2(0x1E, 18, 16, 128 + 8)); // s_lshl_b32 s18, s16, 8  -> TableDesc(4, 0x20)
    words.push(enc_sop2(0x20, 19, 16, 128 + 24)); // s_lshr_b32 s19, s16, 24 -> TableDesc(4, 0x24)
    words.extend_from_slice(&enc_smem(0x02, 20, 9, 0x7D, 0, false, false)); // CBV data -> s[20:23]

    // 2) Guard `s8 == 0` -> in fallthrough (`scc1` branch skipped), `s8 < 1` (`max_elems = 1`)
    words.push(enc_sopc(0x06, 8, 128)); // s_cmp_eq_u32 s8, 0 -> in-bounds when scc == 1
    let cbr = words.len();
    words.push(0); // s_cbranch_scc0 L_EXIT
    // s12 = s8 << 2 (BoundedByteOffset max_elems=1)
    words.push(enc_sop2(0x1E, 12, 8, 128 + 2));
    // Synthesized RootDescriptor V# at s[24:27] for s4 CBV
    words.push(enc_sop1(0x03, 24, 4));
    words.push(enc_sop1(0x03, 25, 5));
    words.push(enc_sop1(0x03, 26, 0xFF));
    words.push(0x0000_1000);
    words.push(enc_sop1(0x03, 27, 0xFF));
    words.push(0x0002_0000);
    // Load bounded heap index from RootDescriptor(s4) + (s8 * 4 + 0x10) -> s13
    words.extend_from_slice(&enc_smem(0x08, 13, 12, 12, 0x10, false, false));
    // Scale by << 5 -> BoundedScaledCbvDword(max_elems=1, shift=5)
    words.push(enc_sop2(0x1E, 14, 13, 128 + 5));
    // Heap base in s[28:29] = {s6, 0}
    words.push(enc_sop1(0x03, 28, 6));
    words.push(enc_sop1(0x03, 29, 128));
    // Load V# -> s[32:35] and T# -> s[40:47] from heap
    words.extend_from_slice(&enc_smem(0x02, 32, 14, 14, 0, false, false));
    words.extend_from_slice(&enc_smem(0x03, 40, 14, 14, 0, false, false));
    // Read-only SMEM CBV consumer on s[32:35]
    words.extend_from_slice(&enc_smem(0x08, 48, 16, 0x7D, 0, false, false));
    // Read-only MUBUF SRV consumer on s[32:35]
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 4, 8, 0x80));
    // Read-only MIMG SRVtex consumer on s[40:47]
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 10, 0));
    // Combine and store to static UAV at s4 + 0x60
    words.push(enc_vop2(0x25, 4, 48, 4));
    words.push(enc_vop2(0x25, 4, 20, 4));
    words.push(enc_vop2(0x25, 4, 256 + 8, 4));
    words.extend_from_slice(&enc_smem(0x02, 52, 5, 0x7D, 0x60, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 13, 0x80));
    let exit_off = words.len() * 4;
    words[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, exit_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "32-bit RightShiftedPtr unpack & singleton BoundedCbvIndexedHeapDesc read-only consumers must all resolve: {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.kind == "uniform"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x20,
                })
    }));
    let expected_heap = WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
        cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
        byte_offset: 0x10,
        shift: 5,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 32,
        index_offset: None,
    });
    assert!(out.bindings.iter().any(|b| b.kind == "uniform" && b.source == Some(expected_heap)));
    assert!(
        out.bindings
            .iter()
            .any(|b| b.kind == "read-only-storage" && b.source == Some(expected_heap))
    );
    assert!(
        out.bindings
            .iter()
            .any(|b| b.kind == "texture_2d" && b.source == Some(expected_heap))
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn wave32_vcc_lo_and_odd_src2_prevent_false_clobber_and_s_buffer_load_heap_desc() {
    // 1) Wave32 compute shader signaled ONLY via `s_and_b32 vcc_lo, vcc_lo, s10` (no `exec_lo` ops):
    //    `v_cmp_eq_u32_e64 s22, v0, v1` must write ONLY `s22` and preserve live table pointer `s23`!
    // 2) Synthesized root V# at `s[4:7]` (`s4` = heap base, `s5` = heap hi, `s6` = 0xFFFFFFFF,
    //    `s7` = 0x00020000) fetched via `s_buffer_load_dwordx4 s[24:27], s[4:7], (cbv_idx << 5)`
    //    and consumed by `buffer_load_dword` -> resolves to `CbvIndexedResourceHeap` and suppresses
    //    the heap V# load (zero leaked `RootDescriptor(s4)`).
    let mut words = Vec::new();
    // Wave32 signal via 32-bit bitwise op on vcc_lo (106)
    words.push(enc_sop2(0x0E, 106, 106, 128 + 1)); // s_and_b32 vcc_lo, vcc_lo, 1
    // Also place live table pointer `s8` in odd SGPR `s23` right after even `s22`
    words.push(enc_sop1(0x03, 23, 8));
    // v_cmp_eq_u32_e64 s22, v0, v1 (VOP3 op=0xC2, vdst=22 -> writes s22 ONLY in Wave32!)
    words.extend_from_slice(&enc_vop3(0xC2, 22, 256, 257, 0, false, 0, 0, 0));
    // Copy s23 into s[12:13] = {s23, 0} and load CBV index at s8 + 0x08 -> s14
    words.push(enc_sop1(0x03, 12, 23));
    words.push(enc_sop1(0x03, 13, 128));
    words.extend_from_slice(&enc_smem(0x00, 14, 6, 0x7D, 0x08, false, false));
    // Scale index << 5 -> s15
    words.push(enc_sop2(0x1E, 15, 14, 128 + 5));
    // Synthesized root V# in s[16:19] for heap base `s[4:5]`
    words.push(enc_sop1(0x03, 16, 4));
    words.push(enc_sop1(0x03, 17, 5));
    words.push(enc_sop1(0x03, 18, 0xFF));
    words.push(0xFFFF_FFFF);
    words.push(enc_sop1(0x03, 19, 0xFF));
    words.push(0x0002_0000);
    // s_buffer_load_dwordx4 s[24:27], s[16:19], s15 (op=0x0A, sbase=8 => s[16:19], soffset=15)
    words.extend_from_slice(&enc_smem(0x0A, 24, 8, 15, 0, false, false));
    // Consume s[24:27] via buffer_load_dword v4, v0, s[24:27], 0
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 4, 6, 0x80));
    // Store v4 via UAV V# at s8 + 0x40
    words.extend_from_slice(&enc_smem(0x02, 28, 6, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 7, 0x80));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "Wave32 vcc_lo detection + s_buffer_load_dwordx4 heap V# must resolve cleanly: {:?}",
        out.bindings
    );
    assert!(
        !out.bindings.iter().any(|b| {
            b.kind == "uniform"
                && matches!(
                    b.source,
                    Some(WgslBindingSource::RootDescriptor { user_sgpr: 4, .. })
                )
        }),
        "s_buffer_load_dwordx4 heap descriptor fetch must be suppressed (no leaked RootDescriptor(s4)): {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.kind == "read-only-storage"
            && b.source
                == Some(WgslBindingSource::CbvIndexedResourceHeap(
                    CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 8 },
                        byte_offset: 0x08,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: None,
                    }
                ))
    }));
    assert_naga_wgsl_valid(&out.wgsl);

    // Also verify `detect_wave32_program` directly for odd `src2` on `v_cndmask_b32_e64` (0x101).
    let odd_src2_words = [
        enc_vop3(0x101, 2, 256, 257, 21, false, 0, 0, 0)[0],
        enc_vop3(0x101, 2, 256, 257, 21, false, 0, 0, 0)[1],
        enc_sopp(0x01, 0),
    ];
    let decoded = decode_program(&words_to_bytes(&odd_src2_words));
    assert!(
        detect_wave32_program(&decoded),
        "v_cndmask_b32_e64 with odd src2 SGPR must be detected as Wave32"
    );
}

#[test]
fn index_doubling_disjoint_or_execz_vgpr_writelane_movreld_carry_and_unresolved_reason() {
    // Compute shader combining:
    // 1) `TableDesc(cbv_dword)` self-add doubling (`idx + idx`) + `<< 4` + `s_or_b32` disjoint-OR
    //    with heap base `s6` -> `CbvIndexedResourceHeap(shift: 5, stride: 32)`.
    // 2) `v_mov_b32 v10, s_desc0; v_writelane_b32 v10, s0, 1; v_readfirstlane_b32 s_out, v10`
    //    preserving uniform lane 0 across a non-zero lane spill.
    // 3) `s_cbranch_execz` bypass merging a VGPR-spilled descriptor with stale VGPR scratch.
    // 4) `s_mov_b32` carry-lo propagation (`s_add_u32 s20, s4, 0x40; s_mov_b32 s22, s20;
    //    s_mulk_i32 s9, 4; s_addc_u32 s23, s5, 0`) + `s_movk_i32 m0, 2; s_movreld_b64 s[28:29], s[22:23]`
    //    writing `s[30:31]`.
    // 5) Genuine unresolved SRV from system SGPR `s[0:1]` -> verifies sanitized reason string
    //    `Some("system_or_unmapped_sgpr")` (never `None`).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    // 1) Load CBV index from s4 + 0x10 -> s12, double via self-add, shift << 4, OR with s6
    words.extend_from_slice(&enc_smem(0x00, 12, 5, 0x7D, 0x10, false, false));
    words.push(enc_sop2(0x00, 12, 12, 12)); // idx * 2 (shift=1)
    words.push(enc_sop2(0x1E, 12, 12, 128 + 4)); // idx * 32 (shift=5)
    words.push(enc_sop2(0x10, 14, 6, 12)); // s14 = s6 | (idx << 5) (or disjoint)
    words.push(enc_sop1(0x03, 15, 128));
    words.extend_from_slice(&enc_smem(0x02, 16, 7, 0x7D, 0, false, false)); // V# -> s[16:19]
    // 2) Spill s16 into v10 via v_mov_b32, clobber lane 1 via v_writelane_b32, read lane 0 back
    words.push(enc_vop1(0x01, 10, 16));
    words.extend_from_slice(&enc_vop3(0x361, 10, 0, 128 + 1, 0, false, 0, 0, 0)); // v_writelane_b32 v10, s0, 1
    words.push(enc_vop1(0x02, 16, 256 + 10)); // v_readfirstlane_b32 s16, v10 -> restored!
    // 3) Stale VGPR v11 before `s_cbranch_execz` merge, written on active path with s16..s19
    words.push(enc_vop1(0x01, 11, 0)); // v11 = s0 (Unknown)
    let execz_br = words.len();
    words.push(0); // s_cbranch_execz L_MERGE
    words.push(enc_vop1(0x01, 11, 16)); // active path: v11 = s16 (CbvIndexedHeapDesc)
    let merge_off = words.len() * 4;
    words[execz_br] = enc_sopp(0x08, branch_simm(execz_br * 4, merge_off));
    words.push(enc_vop1(0x02, 16, 256 + 11)); // s16 = readfirstlane(v11) -> ExeczScratch yields!
    // Consume s[16:19] via buffer_load_dword v4
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 4, 4, 0x80));

    // 4) Carry-lo move + s_mulk_i32 (SCC-preserving) + s_addc_u32
    words.push(enc_sop2(0x00, 20, 4, 128 + 0x40)); // s20 = s4 + 0x40 (sets carry_lo = 20)
    words.push(enc_sop1(0x03, 22, 20)); // s22 = s20 (propagates carry_lo = 22)
    words.push(enc_sopk(0x10, 9, 4)); // s_mulk_i32 s9, 4 (must NOT clear carry_lo!)
    words.push(enc_sop2(0x04, 23, 5, 128)); // s_addc_u32 s23, s5, 0
    // Load UAV V# from s[22:23] (Table(s4, 0x40)) into s[32:35]
    words.extend_from_slice(&enc_smem(0x02, 32, 11, 0x7D, 0, false, false));

    // 5) Genuine unresolved SRV from system SGPR s[0:1] -> s[36:39]
    words.extend_from_slice(&enc_smem(0x02, 36, 0, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 5, 9, 0x80));
    words.push(enc_vop2(0x25, 4, 256 + 4, 5));
    // Store v4 to UAV V# s[32:35] (srsrc=8)
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 8, 0x80));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.bindings.iter().any(|b| {
        b.kind == "read-only-storage"
            && b.source
                == Some(WgslBindingSource::CbvIndexedResourceHeap(
                    CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                        byte_offset: 0x10,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: None,
                    }
                ))
    }));
    assert!(out.bindings.iter().any(|b| {
        b.kind == "storage"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x40,
                })
    }));
    let unresolved = out
        .bindings
        .iter()
        .find(|b| b.source.is_none())
        .expect("expected genuine unresolved binding from s[0:1]");
    assert_eq!(
        unresolved.unresolved_reason,
        Some("loaded_from_unknown_ptr"),
        "unresolved s_load_dwordx4 from s[0:1] must emit sanitized reason string: {unresolved:?}"
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // 6) Verify `s_movk_i32 m0, 2` + `s_movreld_b64 s[28:29], s[22:23]` propagates table pointer
    //    into `s[30:31]` in origin analysis.
    let mut movreld_words = Vec::new();
    movreld_words.push(enc_sop2(0x00, 22, 4, 128 + 0x40));
    movreld_words.push(enc_sop1(0x03, 23, 128));
    movreld_words.push(enc_sopk(0x00, 124, 2)); // m0 = 2
    movreld_words.push(enc_sop1(0x31, 28, 22)); // s_movreld_b64 s[28+2 : 29+2] <- s[22:23]
    movreld_words.extend_from_slice(&enc_smem(0x02, 32, 15, 0x7D, 0, false, false)); // s[30:31] -> s[32:35]
    movreld_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 8, 0x80));
    movreld_words.push(enc_sopp(0x01, 0));
    let movreld_out = translate_as(&movreld_words, Rdna2StageOverride::Compute);
    assert!(movreld_out.bindings.iter().any(|b| {
        b.kind == "storage"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x40,
                })
    }));
}

#[test]
fn right_shifted_ptr_64bit_pack_unpack_preserves_hi_word_offset_and_resolves_cbv() {
    // Load 64-bit CBV VA s[16:17] from Table(s4, 0x40), pack via s_lshr_b64(_, 8), unpack via
    // s_lshl_b64(_, 8) (keeping non-zero hi word `is_hi: true` and restoring hi offset `0x44`),
    // add a dynamic byte offset (`s_add_u32` + `s_addc_u32`), then read CBV via `s_load_dwordx4`.
    let mut words = Vec::new();
    // s_load_dwordx2 s[16:17], s[4:5], 0x40
    words.extend_from_slice(&enc_smem(0x01, 16, 2, 0x7D, 0x40, false, false));
    // s_lshr_b64 s[18:19], s[16:17], 8
    words.push(enc_sop2(0x21, 18, 16, 128 + 8));
    // s_lshl_b64 s[20:21], s[18:19], 8
    words.push(enc_sop2(0x1F, 20, 18, 128 + 8));
    // Dynamic byte offset in s22 (unknown scalar from v_readfirstlane_b32 of v0)
    words.push(enc_vop1(0x02, 22, 256)); // v_readfirstlane_b32 s22, v0
    words.push(enc_sop2(0x00, 20, 20, 22)); // s_add_u32 s20, s20, s22 (PatchedDescWord w0)
    words.push(enc_sop2(0x04, 21, 21, 128)); // s_addc_u32 s21, s21, 0 (TableDesc off 0x44)
    // s_load_dwordx4 s[24:27], s[20:21], 0 -> CBV data read from Table(s4, 0x40)
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0, false, false));
    // Consume s24 into a buffer store so the CBV load stays live and tainted.
    words.extend_from_slice(&enc_smem(0x02, 28, 2, 0x7D, 0x80, false, false)); // V# at Table(s4, 0x80)
    words.push(enc_vop1(0x01, 1, 24)); // v_mov_b32 v1, s24
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, false, 0, 1, 7, 0x80)); // buffer_store_dword
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected zero unresolved bindings after 64-bit RightShiftedPtr round-trip: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x40,
                })
        }),
        "expected CBV binding from Table(4, 0x40): {:?}",
        out.bindings
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn divergent_w0_with_intact_same_def_sibling_recovers_vsharp_and_cbv_but_rejects_two_buffer_diamond()
{
    // Part A + B: Both a 64-bit CBV VA (w0=DivergentDesc, w1=PatchedDescWord same def) and a
    // 4-word V# (w0/w1=DivergentDesc, w2=Unknown, w3=PatchedDescWord same def) recover cleanly.
    let mut words = Vec::new();
    // Load 64-bit CBV VA s[16:17] from Table(s4, 0x40) and 4-word V# s[20:23] from Table(s4, 0x80)
    words.extend_from_slice(&enc_smem(0x01, 16, 2, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x80, false, false));
    // Load a CBV dword index s14 from a root CBV at Table(s4, 0x00) to trigger CbvIndexedHeapPtr on add
    words.extend_from_slice(&enc_smem(0x02, 24, 2, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_smem(0x08, 14, 6, 0x7D, 0, false, false));
    words.push(enc_sop2(0x1E, 14, 14, 128 + 4)); // s14 = cbv_dword << 4 (ScaledCbvDword)
    // Branch on s6 != 0: in taken/fallthrough branch mutate s16 (CBV w0 -> CbvIndexedHeapPtr),
    // and mutate s20/s21/s22 of V# (leaving s23 intact PatchedDescWord from the exact same def).
    words.push(enc_sopc(0x00, 6, 128)); // s_cmp_eq_i32 s6, 0
    words.push(enc_sopp(0x05, 5)); // s_cbranch_scc1 +5 dwords -> skip mutation block
    words.push(enc_sop2(0x00, 16, 16, 14)); // s16 = TableDesc + ScaledCbvDword -> CbvIndexedHeapPtr
    words.push(enc_sop2(0x04, 17, 17, 128)); // s17 stays TableDesc(off 0x44)
    words.push(enc_sop2(0x00, 20, 20, 14)); // s20 -> CbvIndexedHeapPtr
    words.push(enc_sop2(0x04, 21, 21, 14)); // s21 -> PatchedDescWord / Unknown
    words.push(enc_vop1(0x02, 22, 256)); // s22 -> LaneIndex (Unknown at V# w2)
    // Merge block: s16 is DivergentDesc(d0) with s17 intact TableDesc/PatchedDescWord(d0, 0x44);
    // s20 is DivergentDesc(d1) with s23 intact TableDesc(d1, 0x8C).
    words.extend_from_slice(&enc_smem(0x02, 28, 8, 0x7D, 0, false, false)); // s_load_dwordx4 s[28:31], s[16:17], 0
    words.push(enc_vop1(0x01, 1, 28)); // v_mov_b32 v1, s28
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, false, 0, 1, 5, 0x80)); // store via s[20:23]
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected zero unresolved bindings for same-def sibling recovery: {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.source
            == Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x40,
            })
    }));
    assert!(out.bindings.iter().any(|b| {
        b.kind == "storage"
            && b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x80,
                })
    }));
    assert_naga_wgsl_valid(&out.wgsl);

    // Part C (negative soundness guard): genuine two-buffer diamond across distinct user_sgprs
    // (s[4:5] vs s[6:7]) writes all 4 words on both arms, so no sibling word stays intact and the
    // buffer use MUST remain unresolved with `cfg_join_conflict`.
    let mut neg = Vec::new();
    neg.push(enc_sopc(0x00, 8, 128)); // s_cmp_eq_i32 s8, 0
    neg.push(enc_sopp(0x05, 3)); // s_cbranch_scc1 +3 -> arm B
    neg.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x40, false, false)); // arm A: s[4:5]+0x40
    neg.push(enc_sopp(0x02, 2)); // s_branch +2 -> merge
    neg.extend_from_slice(&enc_smem(0x02, 20, 3, 0x7D, 0x80, false, false)); // arm B: s[6:7]+0x80
    // Merge: store via s[20:23]
    neg.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, false, 0, 1, 5, 0x80));
    neg.push(enc_sopp(0x01, 0));

    let neg_out = translate_as(&neg, Rdna2StageOverride::Compute);
    let unres = neg_out
        .bindings
        .iter()
        .find(|b| b.source.is_none())
        .expect("genuine two-buffer diamond across distinct tables must stay unresolved");
    assert_eq!(unres.unresolved_reason, Some("cfg_join_conflict"));
    assert_naga_wgsl_valid(&neg_out.wgsl);
}

#[test]
fn loop_strided_table_desc_join_and_lane_const_join_resolve() {
    // Part A: Loop-strided 64-bit CBV VA (`TableDesc(ao=0) | TableDesc(ao=64) -> PatchedDescWord`)
    // resolves cleanly through `s_load_dwordx4` while `w1` holds `TableDesc(off+4)`.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x01, 16, 2, 0x7D, 0x40, false, false)); // s[16:17]
    words.push(enc_sopc(0x00, 6, 128));
    words.push(enc_sopp(0x05, 2)); // s_cbranch_scc1 +2
    words.push(enc_sop2(0x00, 16, 16, 128 + 64)); // s16 += 64 -> TableDesc(ao=64)
    words.push(enc_sop2(0x04, 17, 17, 128)); // s17 += 0 + SCC
    // Merge: s16 joins ao=0 and ao=64 -> PatchedDescWord(Table(4, 0x40))
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0, false, false)); // CBV load from s[16:17]
    // Part B: CFG join of bounded `LaneIndex` with a small `ConstImmediate(3)` preserves
    // `LaneIndex` and resolves to `LaneIndexedResourceHeap` after `<< 5`.
    words.push(enc_vop1(0x02, 24, 256)); // v_readfirstlane_b32 s24, v0 -> LaneIndex
    words.push(enc_sop2(0x0E, 24, 24, 128 + 7)); // s24 &= 7 -> LaneIndex(max_count: 8)
    words.push(enc_sopc(0x00, 6, 128));
    words.push(enc_sopp(0x05, 1)); // s_cbranch_scc1 +1
    words.push(enc_sop1(0x03, 24, 128 + 3)); // s24 = 3 (ConstImmediate(3))
    // Merge: LaneIndex(max_count: 8) | ConstImmediate(3) -> LaneIndex(max_count: 8)
    words.push(enc_sop2(0x1E, 24, 24, 128 + 5)); // s24 <<= 5 (32B stride)
    words.extend_from_slice(&enc_smem(0x02, 28, 4, 24, 0, false, false)); // s_load_dwordx4 s[28:31], s[8:9], s24
    words.push(enc_vop1(0x01, 1, 20)); // v1 = s20 (keeps CBV load live)
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, false, 0, 1, 7, 0x80)); // store via s[28:31]
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected zero unresolved bindings for TableDesc stride join and LaneIndex|Const join: {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.source
            == Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x40,
            })
    }));
    assert!(out.bindings.iter().any(|b| {
        matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(h))
                if h.max_count == 8 && h.shift == 5 && h.stride == 32
        )
    }));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn non_pow2_cbv_stride_and_exact_salu_transfers_resolve() {
    // Part A: Non-power-of-two `CbvDword` stride via `s_mul_i32(_, 48)` and via
    // `s_lshl1_add_u32(idx, idx)` (*3) followed by `s_lshl_b32(_, 4)` (*16 = 48).
    let mut words = Vec::new();
    // V# CBV at Table(s4, 0x00)
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x00, false, false));
    // Load two CBV dwords from s[16:19] (SMEM sbase = 16 / 2 = 8): s20 (off 0) and s21 (off 4)
    words.extend_from_slice(&enc_smem(0x08, 20, 8, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_smem(0x08, 21, 8, 0x7D, 4, false, false));
    // Path 1: `s_mul_i32 s22, s20, 48` -> heap fetch via s[8:9] (sbase = 4)
    words.push(enc_sop2(0x26, 22, 20, 128 + 48));
    words.extend_from_slice(&enc_smem(0x02, 24, 4, 22, 0, false, false)); // s[24:27]
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, false, false, 0, 1, 6, 0x80)); // buffer_load_dword via s[24:27]
    // Path 2: exact SALU chain on non-negative bounded CBV dword s21:
    // mask 0x7F -> s_max_u32(_, 0) -> s_min_u32(_, 0xFFFF_FFFF) -> s_sext_i32_i8 -> s_sext_i32_i16
    // -> s_abs_i32 -> s_ashr_i32(_, 1) -> s_bfe_i32(_, off=0, width=7) -> s_xor_b32(_, 0)
    // -> s_bitset0_b32(_, 0) -> s_lshl1_add_u32(x, x) (*3) -> s_lshl_b32(_, 4) (*48)
    words.push(enc_sop2(0x0E, 21, 21, 0xFF));
    words.push(0x7F);
    words.push(enc_sop2(0x09, 21, 21, 128)); // s_max_u32 s21, s21, 0
    words.push(enc_sop2(0x07, 21, 21, 193)); // s_min_u32 s21, s21, -1 (u32::MAX)
    words.push(enc_sop1(0x19, 21, 21)); // s_sext_i32_i8 (proven <= 0x7F)
    words.push(enc_sop1(0x1A, 21, 21)); // s_sext_i32_i16 (proven <= 0x7FFF)
    words.push(enc_sop1(0x34, 21, 21)); // s_abs_i32 (proven non-negative)
    words.push(enc_sop2(0x22, 21, 21, 128 + 1)); // s_ashr_i32 s21, s21, 1
    words.push(enc_sop2(0x28, 21, 21, 0xFF)); // s_bfe_i32 s21, s21, (width=7 << 16 | off=0)
    words.push(7 << 16);
    words.push(enc_sop2(0x12, 21, 21, 128)); // s_xor_b32 s21, s21, 0
    words.push(enc_sop1(0x1B, 21, 128)); // s_bitset0_b32 s21, 0
    words.push(enc_sop2(0x2E, 21, 21, 21)); // s_lshl1_add_u32 s21, s21, s21 (*3)
    words.push(enc_sop2(0x1E, 21, 21, 128 + 4)); // s_lshl_b32 s21, s21, 4 (*48)
    words.extend_from_slice(&enc_smem(0x02, 28, 4, 21, 0, false, false)); // s[28:31]
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, false, 0, 1, 7, 0x80)); // store via s[28:31]
    // Part B: `s_bcnt1_i32_b32` + `s_ff1_i32_b32` + `s_andn2_b32(x, x)` + `s_movrelsd_2_b32` (0x49)
    // + `s_lshr_b64(_, 32)` + `s_bfe_u64` + `s_bitset0_b64` preserving the untouched half.
    words.push(enc_sop1(0x0F, 32, 128 + 0x0F)); // s_bcnt1_i32_b32 s32, 0x0F -> 4
    words.push(enc_sop1(0x13, 33, 128 + 16)); // s_ff1_i32_b32 s33, 16 -> 4
    words.push(enc_sop2(0x1E, 32, 32, 33)); // s_lshl_b32 s32, 4, 4 -> 64 (0x40)
    words.push(enc_sop2(0x14, 33, 6, 6)); // s_andn2_b32 s33, s6, s6 -> 0
    words.push(enc_sop2(0x00, 34, 4, 32)); // s34 = s4 + 0x40
    words.push(enc_sop1(0x03, 35, 5)); // s35 = s5
    // Copy s34 -> s36 via s_movrelsd_2_b32 with m0 = (src_off=2 << 16) | (dst_off=4)
    words.push(enc_sop1(0x03, 124, 0xFF)); // s_mov_b32 m0, (2 << 16) | 4
    words.push((2u32 << 16) | 4u32);
    words.push(enc_sop1(0x49, 32, 32)); // s[32+4] = s[32+2] -> s36 = s34 (UserTable(4, 0x40))
    words.push(enc_sop1(0x03, 37, 35)); // s37 = s5
    // Pack into pair s[38:39] = (0, s36), clear bit 0 in lo via s_bitset0_b64 (leaves hi intact!),
    // then extract hi via s_lshr_b64(_, 32).
    words.push(enc_sop1(0x03, 38, 128)); // s38 = 0
    words.push(enc_sop1(0x03, 39, 36)); // s39 = UserTable(4, 0x40)
    words.push(enc_sop1(0x1C, 38, 128)); // s_bitset0_b64 s[38:39], 0 -> s39 untouched!
    words.push(enc_sop2(0x21, 40, 38, 128 + 32)); // s_lshr_b64 s[40:41], s[38:39], 32 -> s40 = UserTable(4, 0x40)
    words.push(enc_sop1(0x03, 41, 35)); // s41 = s5
    words.extend_from_slice(&enc_smem(0x02, 44, 20, 0x7D, 0, false, false)); // s_load_dwordx4 s[44:47], s[40:41], 0
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, false, 0, 1, 11, 0x80)); // store via s[44:47]
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected zero unresolved bindings for non-pow2 CBV stride and exact SALU ops: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::CbvIndexedResourceHeap(h))
                    if h.byte_offset == 0 && h.stride == 48 && h.shift == 0
            )
        }),
        "expected CbvIndexedResourceHeap with stride=48 for s_mul_i32(_, 48): {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::CbvIndexedResourceHeap(h))
                    if h.byte_offset == 4 && h.stride == 48 && h.shift == 0 && h.bit_offset == 1
            )
        }),
        "expected CbvIndexedResourceHeap with stride=48, bit_offset=1 after exact SALU chain: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x40,
                })
        }),
        "expected Table(4, 0x40) after bitcount/movrelsd_2/bitset0_b64/lshr_b64 chain: {:?}",
        out.bindings
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn exec_mask_bound_propagation_resolves_non_inplace_bounded_cbv_heap_and_guards_inplace() {
    // Part A (positive): `s_cmp_lt_i32 s10, 4` -> `s_cselect_b64 s[14:15], -1, 0` ->
    // `s_and_b64 exec, s[14:15], vcc` -> `s_cbranch_execz +exit` -> non-in-place
    // `s_lshl_b32 s12, s10, 2` -> `s_buffer_load_dword` -> `<< 5` -> `s_load_dwordx4` -> store.
    let build_shader = |in_place_shift: bool| {
        let mut w = Vec::new();
        // Load V# for CBV index array from Table(s4, 0x00) into s[16:19]
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x00, false, false));
        // Produce a runtime dynamic index in s10 (unknown scalar from s6 + s7)
        w.push(enc_sop2(0x00, 10, 6, 7)); // s_add_u32 s10, s6, s7
        w.push(enc_sopc(0x04, 10, 128 + 4)); // s_cmp_lt_i32 s10, 4
        w.push(enc_sop2(0x0B, 14, 193, 128)); // s_cselect_b64 s[14:15], -1, 0
        w.push(enc_sop2(0x0F, 126, 14, 126)); // s_and_b64 exec, s[14:15], exec
        w.push(enc_sopp(0x08, 8)); // s_cbranch_execz +8 dwords -> s_endpgm
        let off_reg = if in_place_shift { 10 } else { 12 };
        w.push(enc_sop2(0x1E, off_reg, 10, 128 + 2)); // s_lshl_b32 off_reg, s10, 2
        w.extend_from_slice(&enc_smem(0x08, 20, 8, off_reg, 0, false, false)); // s_buffer_load_dword s20, s[16:19], off_reg
        w.push(enc_sop2(0x1E, 20, 20, 128 + 5)); // s20 <<= 5
        w.extend_from_slice(&enc_smem(0x02, 24, 4, 20, 0, false, false)); // s_load_dwordx4 s[24:27], s[8:9], s20
        w.extend_from_slice(&enc_mubuf_full(0x1C, 0, false, false, 0, 1, 6, 0x80)); // store via s[24:27]
        w.push(enc_sopp(0x01, 0));
        w
    };

    let ok_out = translate_as(&build_shader(false), Rdna2StageOverride::Compute);
    assert!(
        ok_out.bindings.iter().all(|b| b.source.is_some()),
        "expected EXEC-guarded non-in-place bounded CBV heap store to resolve with 0 unresolved: {:?}",
        ok_out.bindings
    );
    let bounded_heap_count = ok_out
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::CbvIndexedResourceHeap(h))
                    if h.cbv
                        == CbvRefSource::Table {
                            user_sgpr: 4,
                            table_byte_offset: 0,
                        }
                        && h.shift == 5
                        && [0, 4, 8, 12].contains(&h.byte_offset)
            )
        })
        .count();
    assert_eq!(
        bounded_heap_count, 4,
        "expected all 4 bounded CBV heap slots (byte offsets 0,4,8,12) to be reflected: {:?}",
        ok_out.bindings
    );
    assert_naga_wgsl_valid(&ok_out.wgsl);

    // Part B (negative soundness guard): In-place `s_lshl_b32 s10, s10, 2` clobbers `s10` before
    // `s_buffer_load_dword`, so we MUST NOT emit `CopySgpr(10)` reading `orig * 4` as the index.
    let inplace_out = translate_as(&build_shader(true), Rdna2StageOverride::Compute);
    let unres = inplace_out
        .bindings
        .iter()
        .find(|b| b.source.is_none())
        .expect("in-place overwritten index SGPR must stay conservatively unresolved");
    assert_eq!(unres.unresolved_reason, Some("dynamic_offset_unbounded"));
    assert_naga_wgsl_valid(&inplace_out.wgsl);
}

#[test]
fn s_getpc_b64_rodata_pool_mubuf_and_smem_inline_sampler_resolve_losslessly() {
    // End-to-end compute shader exercising all `s_getpc_b64` `.rodata` constant-pool patterns:
    // 1) Synthesized 4-dword `.rodata` V# (`s_getpc_b64` + `s_add_u32` + `s_addc_u32` +
    //    `s_movk_i32 16` + `s_mov_b32 0x00027fac`) read dynamically via `buffer_load_dword`
    //    (exact `b6` writer `unsupported_salu_op` pattern) -> lowers to `var<private> pg6_rodata_0`.
    // 2) Dynamic-offset SMEM `.rodata` read (`s_load_dword s20, s[12:13], s8`) -> shares `pg6_rodata`.
    // 3) Constant-offset SMEM `.rodata` read (`s_load_dwordx4 s[24:27], s[12:13], 16`) loading a
    //    4-dword inline static sampler S# -> folds to `ConstImmediate` and resolves `image_sample`
    //    sampler directly to `InlineSampler { sdwords }` with 0 unresolved bindings!
    let mut words = Vec::new();
    // inst 0 (pc=0, next_pc=4): s_getpc_b64 s[12:13] (SOP1 op=0x1F)
    words.push(enc_sop1(0x1F, 12, 0));
    let add_lit_idx = words.len() + 1;
    // s_add_u32 s12, s12, <rel_off>
    words.push(enc_sop2(0x00, 12, 12, 0xFF));
    words.push(0); // patched once code size is known
    // s_addc_u32 s13, s13, 0
    words.push(enc_sop2(0x04, 13, 13, 128));
    // s_movk_i32 s14, 16 (num_records = 16 bytes = 4 dwords)
    words.push(enc_sopk(0x00, 14, 16));
    // s_mov_b32 s15, 0x00027fac (raw untyped V# flags)
    words.push(enc_sop1(0x03, 15, 0xFF));
    words.push(0x0002_7FAC);
    // 1) buffer_load_dword v4, v0, s[12:15], 0 offen (srsrc = 3 => s[12:15])
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 4, 3, 0x80));
    // 2) Dynamic-offset SMEM read from `.rodata` via `s8` (root constant) -> s20
    words.extend_from_slice(&enc_smem(0x00, 20, 6, 8, 0, false, false));
    // 3) Constant-offset SMEM read of 4-dword static sampler S# at `.rodata + 16` -> s[24:27]
    words.extend_from_slice(&enc_smem(0x02, 24, 6, 0x7D, 16, false, false));
    // Load T# from Table(s4, 0x20) -> s[32:39] and sample using inline sampler s[24:27]
    words.extend_from_slice(&enc_smem(0x03, 32, 2, 0x7D, 0x20, false, false));
    // image_sample_lz v[8:11], v[0:1], s[32:39], s[24:27] (op=0x27, srsrc=8, ssamp=6)
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 8, 6));
    // Combine v4 + s20 + v8 and store to UAV at Table(s4, 0x40)
    words.push(enc_vop2(0x25, 4, 20, 4));
    words.push(enc_vop2(0x25, 4, 256 + 8, 4));
    words.extend_from_slice(&enc_smem(0x02, 40, 2, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 10, 0x80));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    // Embedded `.rodata` starts immediately after `s_endpgm`:
    let rodata_byte_offset = (words.len() * 4) as u32;
    // Patch `rel_off = rodata_byte_offset - next_pc` where `next_pc = 4`
    words[add_lit_idx] = rodata_byte_offset - 4;
    // First 16 bytes: lookup table read by MUBUF + dynamic SMEM
    let lut_dwords = [0xDEAD_BEEFu32, 0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0];
    words.extend_from_slice(&lut_dwords);
    // Next 16 bytes (offset +16): inline static sampler S# read by constant SMEM
    let samp_dwords = [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    words.extend_from_slice(&samp_dwords);

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "all bindings must resolve with zero unsupported_salu_op: {:?}",
        out.bindings
    );
    assert!(
        !out.bindings.iter().any(|b| b.kind == "read-only-storage" || b.kind == "uniform"),
        ".rodata MUBUF/SMEM pools must lower to var<private>, not @group/@binding buffers: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.kind == "sampler"
                && b.source
                    == Some(WgslBindingSource::InlineSampler {
                        sdwords: samp_dwords,
                    })
        }),
        "constant SMEM load from .rodata must fold into InlineSampler: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("const pg6_rodata_0") || out.wgsl.contains("var<private> pg6_rodata_0"),
        "expected const or var<private> .rodata pool in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("3735928559u") || out.wgsl.contains("0xdeadbeefu"),
        "expected exact .rodata LUT dword 0xDEAD_BEEF in WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn root_constant_indexed_336_byte_cbv_struct_array_resolves_heap_descriptors() {
    // End-to-end compute shader covering the exact `b6` writer root-constant-indexed 336-byte
    // CBV struct-array patterns (59/60 `dynamic_offset_unbounded` bindings):
    // 1) `s_mul_i32 s20, s8, 336` + `s_add_u32 s20, s20, 48` + `s_buffer_load_dword` on
    //    `Table(s4, 672)` -> `<< 5` -> `s_load_dwordx4` -> `buffer_load_dword` (SRV buffer).
    // 2) Shift-add decomposition of `336 = ((s8*4 + s8)*4 + s8) << 4` via `s_lshl2_add_u32` x2
    //    + `s_lshl_b32 4` + disjoint `s_or_b32 8` + `s_buffer_load_dword(..., imm_off=16)`
    //    (effective `byte_offset = 24`) -> `<< 5` -> `s_load_dwordx8` -> `image_sample_lz` (T#).
    // 3) Base-pointer addition `s28 = s4 + (s8 * 336)` (`IndexedCbvPtr` on `RootDescriptor(s4)`)
    //    + `s_addc_u32 s29, s5, 0` + `s_load_dword(..., 0x20)` -> `<< 4` -> `s_load_dwordx4` (S#).
    let mut words = Vec::new();
    // Heap base in s[6:7] = {s6, 0}; table pointer in s[4:5] = {s4, 0}
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.push(enc_sop1(0x03, 12, 6));
    words.push(enc_sop1(0x03, 13, 128));

    // Load CBV V# from Table(s4, 672) into s[16:19] (sbase=5 => s[10:11])
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 672, false, false));

    // Pattern 1: s_mul_i32 s20, s8, 336; s_add_u32 s20, s20, 48
    words.push(enc_sop2(0x26, 20, 8, 0xFF));
    words.push(336);
    words.push(enc_sop2(0x00, 20, 20, 128 + 48));
    // s_buffer_load_dword s21, s[16:19], s20 (sbase=8 => s[16:19])
    words.extend_from_slice(&enc_smem(0x08, 21, 8, 20, 0, false, false));
    words.push(enc_sop2(0x1E, 21, 21, 128 + 5)); // s21 <<= 5
    // Fetch V# from heap s[12:13] at s21 -> s[24:27]
    words.extend_from_slice(&enc_smem(0x02, 24, 6, 21, 0, false, false));
    // Consume s[24:27] via buffer_load_dword v4 (srsrc=6)
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 4, 6, 0x80));

    // Pattern 2: shift-add `336 = ((s8*4 + s8)*4 + s8) << 4` + disjoint `| 8` + imm_off 16 => 24
    words.push(enc_sop2(0x2F, 22, 8, 8)); // s_lshl2_add_u32 s22, s8, s8 => s8 * 5
    words.push(enc_sop2(0x2F, 22, 22, 8)); // s_lshl2_add_u32 s22, s22, s8 => s8 * 21
    words.push(enc_sop2(0x1E, 22, 22, 128 + 4)); // s_lshl_b32 s22, s22, 4 => s8 * 336
    words.push(enc_sop2(0x10, 23, 22, 128 + 8)); // s_or_b32 s23, s22, 8 => s8 * 336 + 8
    words.extend_from_slice(&enc_smem(0x08, 23, 8, 23, 16, false, false)); // eff byte_offset = 24
    words.push(enc_sop2(0x1E, 23, 23, 128 + 5)); // s23 <<= 5
    // Fetch T# from heap s[12:13] at s23 -> s[32:39]
    words.extend_from_slice(&enc_smem(0x03, 32, 6, 23, 0, false, false));

    // Pattern 3: base-pointer addition `s[28:29] = s[10:11] + (s8 * 336)` (`IndexedCbvPtr`)
    words.push(enc_sop2(0x00, 28, 10, 22)); // s28 = s4 + (s8 * 336)
    words.push(enc_sop2(0x04, 29, 11, 128)); // s29 = 0 + carry
    // s_load_dword s30, s[28:29], 0x20 (sbase=14 => s[28:29])
    words.extend_from_slice(&enc_smem(0x00, 30, 14, 0x7D, 0x20, false, false));
    words.push(enc_sop2(0x1E, 30, 30, 128 + 4)); // s30 <<= 4
    // Fetch S# from heap s[12:13] at s30 -> s[40:43]
    words.extend_from_slice(&enc_smem(0x02, 40, 6, 30, 0, false, false));

    // Sample T# s[32:39] with S# s[40:43] -> v[8:11]
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 8, 10));
    words.push(enc_vop2(0x25, 4, 256 + 8, 4));
    // Store to UAV at Table(s4, 0x40)
    words.extend_from_slice(&enc_smem(0x02, 44, 5, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 11, 0x80));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "all 336-byte root-constant-indexed CBV struct-array bindings must resolve with 0 dynamic_offset_unbounded: {:?}",
        out.bindings
    );

    let expected_idx = Some(CbvRootIndexOffset {
        user_sgpr: 8,
        stride: 336,
    });
    assert!(
        out.bindings.iter().any(|b| {
            b.kind == "read-only-storage"
                && b.source
                    == Some(WgslBindingSource::CbvIndexedResourceHeap(
                        CbvIndexedHeapSource {
                            cbv: CbvRefSource::Table {
                                user_sgpr: 4,
                                table_byte_offset: 672,
                            },
                            byte_offset: 48,
                            shift: 5,
                            bit_offset: 0,
                            mask: u32::MAX,
                            stride: 32,
                            index_offset: expected_idx,
                        }
                    ))
        }),
        "expected Pattern 1 SRV with Table(4, 672) +48 + s8*336: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.kind == "texture_2d"
                && b.source
                    == Some(WgslBindingSource::CbvIndexedResourceHeap(
                        CbvIndexedHeapSource {
                            cbv: CbvRefSource::Table {
                                user_sgpr: 4,
                                table_byte_offset: 672,
                            },
                            byte_offset: 24,
                            shift: 5,
                            bit_offset: 0,
                            mask: u32::MAX,
                            stride: 32,
                            index_offset: expected_idx,
                        }
                    ))
        }),
        "expected Pattern 2 texture with shift-add+disjoint-OR Table(4, 672) +24 + s8*336: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.kind == "sampler"
                && b.source
                    == Some(WgslBindingSource::CbvIndexedSamplerHeap(
                        CbvIndexedHeapSource {
                            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                            byte_offset: 0x20,
                            shift: 4,
                            bit_offset: 0,
                            mask: u32::MAX,
                            stride: 16,
                            index_offset: expected_idx,
                        }
                    ))
        }),
        "expected Pattern 3 sampler with IndexedCbvPtr RootDescriptor(4) +0x20 + s8*336: {:?}",
        out.bindings
    );

    let json = out.to_json();
    assert!(
        json.contains(r#""index_offset": {"user_sgpr": 8, "stride": 336}"#),
        "reflection JSON must serialize index_offset cleanly: {json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn deep_min3_max3_and_binary_chains_stay_under_tint_parser_depth_limit() {
    // Compute shader with 220 chained `v_min3_f32` / `v_max3_f32` instructions feeding into
    // a single output VGPR (which without expression-depth flattening produces > 400 nested
    // parentheses and fails Dawn Tint's 128-bracket parser recursion limit).
    let mut words = Vec::new();
    // Load input buffer V# from Table(s4, 0x00) -> s[16:19] and output V# from Table(s4, 0x20) -> s[20:23]
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x20, false, false));
    // buffer_load_dwordx4 v[4:7], v0, s[16:19], 0 offen
    words.extend_from_slice(&enc_mubuf_full(0x0E, 0, true, false, 0, 4, 4, 0x80));
    for i in 0..220u32 {
        let op = if i % 2 == 0 { 0x151 } else { 0x154 }; // v_min3_f32 / v_max3_f32
        // v4 = min3/max3(v4, v5, v6)
        words.extend_from_slice(&enc_vop3(op, 4, 256 + 4, 256 + 5, 256 + 6, false, 0, 0, 0));
    }
    // buffer_store_dword v4, v0, s[20:23], 0 offen
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 5, 0x80));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
    let max_depth = crate::ir_opt::wgsl_max_nesting_depth(&out.wgsl);
    assert!(
        max_depth <= 64,
        "emitted WGSL nesting depth {max_depth} must stay well under Tint's 128 limit:\n{}",
        out.wgsl
    );
}
