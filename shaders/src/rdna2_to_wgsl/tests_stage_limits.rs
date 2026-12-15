use std::collections::BTreeSet;

use super::*;
use crate::binding_pack::{StageBindingCounts, StageBindingLimitAudit, StageBindingLimits};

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

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> u16 {
    let rel_bytes = target_byte_off as isize - (branch_byte_off as isize + 4);
    assert_eq!(rel_bytes % 4, 0);
    ((rel_bytes / 4) as i16) as u16
}

fn translate_compute(words: &[u32]) -> Rdna2WgslOutput {
    translate_rdna2_to_wgsl(
        &words_to_bytes(words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("compute shader must translate cleanly")
}

#[test]
fn post_ir_opt_prunes_dead_constant_folded_storage_textures_from_10_to_8() {
    // 8 live `image_store` storage textures + 2 dead `image_store` storage textures gated behind
    // a constant-false condition (`s_mov_b32 s10, 0; s_cmp_eq_u32 s10, 1; s_cbranch_scc0 SKIP`).
    // Before `ir_opt`, all 10 are reachable in the CFG; `ir_opt` folds the constant-false branch,
    // and post-`ir_opt` `compact_module_bindings` prunes the 2 dead storage textures down to 8.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // s20 = s4 (descriptor table ptr)
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0

    // 8 live storage-texture UAVs at offsets 0x00..0xE0.
    for i in 0..8i32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, i * 32, false, false)); // T# -> s[32:39]
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0)); // image_store (srsrc=8)
    }

    // Constant-false branch guarding 2 dead storage textures at offsets 0x100 and 0x120.
    words.push(enc_sop1(0x03, 10, 128)); // s10 = 0
    words.push(enc_sopc(0x06, 10, 128 + 1)); // s_cmp_eq_u32 s10, 1 -> always 0
    let cbr_idx = words.len();
    words.push(0); // s_cbranch_scc0 L_DONE
    for i in 8..10i32 {
        words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, i * 32, false, false)); // T# -> s[40:47]
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 10, 0)); // dead image_store (srsrc=10)
    }
    let done_off = words.len() * 4;
    words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, done_off));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);

    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit within D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert!(
        out.binding_pack.dead_bindings_pruned >= 2,
        "expected >= 2 post-ir_opt dead storage textures pruned, got {:?}",
        out.binding_pack
    );
}

#[test]
fn post_ir_opt_prunes_dead_storage_buffer_and_triggers_uniform_spillover_to_12() {
    // 13 live CBVs + 15 live storage buffers + 1 dead storage buffer inside a constant-false
    // `if` branch eliminated by `ir_opt` (total 16 storage buffers pre-ir_opt).
    // Post-ir_opt compaction prunes the dead storage buffer (16 -> 15), opening the exact 1 slot
    // needed to promote the 13th uniform buffer to `read-only-storage` (12 UB, 16 SB).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // s20 = s4 (descriptor table ptr)
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0

    // 13 live CBVs at table offsets 0x000..0x180, accumulated into v4 so every load stays live.
    for i in 0..13i32 {
        words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, i * 32, false, false)); // V# -> s[24:27]
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false)); // s_buffer_load_dword s28
        words.push(enc_vop2(0x03, 4, 28, 4)); // v4 += s28
    }

    // 15 live storage buffers at table offsets 0x200..0x3C0.
    for i in 0..15i32 {
        words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x200 + i * 32, false, false)); // V# -> s[32:35]
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 8, 0x7D)); // buffer_store_dword
    }

    // 16th storage buffer ONLY inside a constant-false branch folded by `ir_opt`.
    words.push(enc_sop1(0x03, 10, 128)); // s10 = 0
    words.push(enc_sopc(0x06, 10, 128 + 1)); // s_cmp_eq_u32 s10, 1 -> always 0
    let cbr_idx = words.len();
    words.push(0); // s_cbranch_scc0 L_DONE
    words.extend_from_slice(&enc_smem(0x02, 36, 10, 0x7D, 0x500, false, false)); // V# -> s[36:39]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 9, 0x7D)); // dead buffer_store_dword
    let done_off = words.len() * 4;
    words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, done_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);

    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit within D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 16);
    assert!(
        out.binding_pack.dead_bindings_pruned >= 1,
        "dead storage buffer must be pruned post-ir_opt: {:?}",
        out.binding_pack
    );
    assert!(
        out.binding_pack.uniform_promoted_to_storage >= 1,
        "13th uniform must spill to read-only-storage once dead storage buffer is pruned: {:?}",
        out.binding_pack
    );
}

#[test]
fn tighter_bitmask_min_and_eq_zero_bound_inference_prevents_overbroad_storage_texture_fanout() {
    // (a) Outer guard `s_cmp_lt_u32 s0, 8` tightened by `s_and_b32 s0, s0, 3` -> 4 bounded UAVs
    //     + 2 direct UAVs = 6 <= 8 (zero trimming required).
    {
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 32, 4)); // Table s4
        words.push(enc_sop1(0x03, 33, 0x80));
        words.push(enc_sop1(0x03, 34, 6)); // ResourceHeap s6
        words.push(enc_sop1(0x03, 35, 0x80));
        // 2 direct storage textures at s4+0x40 and s4+0x60.
        words.extend_from_slice(&enc_smem(0x03, 56, 16, 0x7D, 0x40, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
        words.extend_from_slice(&enc_smem(0x03, 56, 16, 0x7D, 0x60, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
        // CBV V# at s4+0x20.
        words.extend_from_slice(&enc_smem(0x02, 40, 16, 0x7D, 0x20, false, false));
        // Outer guard s0 < 8, tightened via `s_and_b32 s46, s0, 3` -> bound 4!
        words.push(enc_sopc(0x0A, 0, 128 + 8)); // s_cmp_lt_u32 s0, 8
        let guard_idx = words.len();
        words.push(0); // s_cbranch_scc0 EXIT
        words.push(enc_sop2(0x0E, 46, 0, 128 + 3)); // s_and_b32 s46, s0, 3 (max_elems = 4)
        words.push(enc_sop2(0x1E, 44, 46, 128 + 2)); // s_lshl_b32 s44, s46, 2
        words.extend_from_slice(&enc_smem(0x08, 45, 20, 44, 0, false, false));
        words.push(enc_sop2(0x1E, 45, 45, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 48, 17, 45, 0, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0));
        let exit_off = words.len() * 4;
        words[guard_idx] = enc_sopp(0x04, branch_simm(guard_idx * 4, exit_off));
        words.push(enc_sopp(0x01, 0));

        let out = translate_compute(&words);
        assert!(out.naga_validated);
        assert_naga_wgsl_valid(&out.wgsl);
        let counts = StageBindingCounts::from_wgsl_bindings(&out.bindings, out.rt_arena, false);
        assert_eq!(counts.storage_textures, 6, "2 direct + 4 bitmask-bounded = 6: {:?}", out.bindings);
        assert!(out.bindings.iter().all(|b| b.source.is_some()));
    }

    // (b) `s_min_u32 s46, s0, 5` (no prior cmp needed) -> 6 bounded UAVs + 2 direct = 8 <= 8.
    {
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 32, 4));
        words.push(enc_sop1(0x03, 33, 0x80));
        words.push(enc_sop1(0x03, 34, 6));
        words.push(enc_sop1(0x03, 35, 0x80));
        words.extend_from_slice(&enc_smem(0x03, 56, 16, 0x7D, 0x40, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
        words.extend_from_slice(&enc_smem(0x03, 56, 16, 0x7D, 0x60, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
        words.extend_from_slice(&enc_smem(0x02, 40, 16, 0x7D, 0x20, false, false));
        words.push(enc_sop2(0x07, 46, 0, 128 + 5)); // s_min_u32 s46, s0, 5 (max_elems = 6)
        words.push(enc_sop2(0x1E, 44, 46, 128 + 2));
        words.extend_from_slice(&enc_smem(0x08, 45, 20, 44, 0, false, false));
        words.push(enc_sop2(0x1E, 45, 45, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 48, 17, 45, 0, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0));
        words.push(enc_sopp(0x01, 0));

        let out = translate_compute(&words);
        assert!(out.naga_validated);
        assert_naga_wgsl_valid(&out.wgsl);
        let counts = StageBindingCounts::from_wgsl_bindings(&out.bindings, out.rt_arena, false);
        assert_eq!(counts.storage_textures, 8, "2 direct + 6 min-bounded = 8: {:?}", out.bindings);
        assert!(out.bindings.iter().all(|b| b.source.is_some()));
    }

    // (c) `s_cmp_eq_u32 s0, 0` collapses to 1 direct `CbvIndexedResourceHeap` storage texture
    //     without emitting a switch statement.
    {
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 32, 4));
        words.push(enc_sop1(0x03, 33, 0x80));
        words.push(enc_sop1(0x03, 34, 6));
        words.push(enc_sop1(0x03, 35, 0x80));
        words.extend_from_slice(&enc_smem(0x02, 40, 16, 0x7D, 0x20, false, false));
        words.push(enc_sopc(0x06, 0, 128)); // s_cmp_eq_u32 s0, 0 -> bound = 1 on scc == 1
        let guard_idx = words.len();
        words.push(0); // s_cbranch_scc0 EXIT
        words.push(enc_sop2(0x1E, 44, 0, 128 + 2));
        words.extend_from_slice(&enc_smem(0x08, 45, 20, 44, 0, false, false));
        words.push(enc_sop2(0x1E, 45, 45, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 48, 17, 45, 0, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0));
        let exit_off = words.len() * 4;
        words[guard_idx] = enc_sopp(0x04, branch_simm(guard_idx * 4, exit_off));
        words.push(enc_sopp(0x01, 0));

        let out = translate_compute(&words);
        assert!(out.naga_validated);
        assert_naga_wgsl_valid(&out.wgsl);
        let stex: Vec<_> = out.bindings.iter().filter(|b| b.kind == "storage-texture").collect();
        assert_eq!(stex.len(), 1, "bound == 1 must emit single direct UAV: {:?}", out.bindings);
        assert!(!out.wgsl.contains("switch "), "bound == 1 must not emit switch:\n{}", out.wgsl);
    }
}

#[test]
fn bounded_indexed_storage_texture_fanout_over_8_trims_to_d3d12_limit_preserving_direct_uavs() {
    // 2 live direct Table `image_store` UAVs + 1 live `BoundedIndexed` (`s_cmp_lt_u32 s0, 8`)
    // = 10 raw storage textures (> 8 D3D12 limit).
    // Step 9 (`st_spill`, `@group(3) @binding(6)`) losslessly spills the 2 highest-slot UAVs
    // while keeping both direct Table UAVs and the first 6 CbvIndexedResourceHeap slots direct,
    // all 100% reflected with zero dropped writes.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 32, 4)); // Table s4
    words.push(enc_sop1(0x03, 33, 0x80));
    words.push(enc_sop1(0x03, 34, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 35, 0x80));
    // 2 direct storage textures at s4+0x40 and s4+0x60.
    words.extend_from_slice(&enc_smem(0x03, 56, 16, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
    words.extend_from_slice(&enc_smem(0x03, 56, 16, 0x7D, 0x60, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
    // CBV V# at s4+0x20.
    words.extend_from_slice(&enc_smem(0x02, 40, 16, 0x7D, 0x20, false, false));
    // Guard s0 < 8 -> speculative 8-element BoundedIndexed fan-out (2 + 8 = 10 > 8).
    words.push(enc_sopc(0x0A, 0, 128 + 8));
    let guard_idx = words.len();
    words.push(0); // s_cbranch_scc0 EXIT
    words.push(enc_sop2(0x1E, 44, 0, 128 + 2));
    words.extend_from_slice(&enc_smem(0x08, 45, 20, 44, 0, false, false));
    words.push(enc_sop2(0x1E, 45, 45, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 48, 17, 45, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0));
    let exit_off = words.len() * 4;
    words[guard_idx] = enc_sopp(0x04, branch_simm(guard_idx * 4, exit_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);

    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit within D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "every surviving binding must stay reflected: {:?}",
        out.bindings
    );
    // Both direct Table UAVs must survive intact, and the 2 overflow UAVs must be losslessly
    // spilled into `@group(3) @binding(6)` (`st_spill`) with zero dropped writes.
    assert!(out.bindings.iter().any(|b| b.kind == "storage-texture"
        && b.source == Some(WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x40 })));
    assert!(out.bindings.iter().any(|b| b.kind == "storage-texture"
        && b.source == Some(WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x60 })));
    let sp = out
        .st_spill
        .as_ref()
        .expect("st_spill must losslessly spill the 2 overflow UAVs into @group(3) @binding(6)");
    assert_eq!((sp.group, sp.binding), (3, 6));
    assert_eq!(sp.entries.len(), 2);
    assert!(sp.entries.iter().all(|e| e.source.is_some()));
}

#[test]
fn storage_texture_canonicalization_folds_nested_cbv_ref_aliases_from_9_to_8() {
    // 6 direct Table storage textures + 1 direct `CbvIndexedResourceHeap` whose CBV is
    // `CbvRefSource::RootDescriptor { user_sgpr: 4 }` at `byte_offset: 0` + 1 `BoundedIndexed`
    // (`s0 < 2`) whose CBV is `CbvRefSource::Table { user_sgpr: 4, table_byte_offset: 0 }` at
    // `byte_offset: 0` and `4` = 9 raw keys before canonicalization.
    // Because `s4` is a descriptor table, nested `CbvRefSource::RootDescriptor(4)` canonicalizes
    // to `CbvRefSource::Table(4, 0)` and folds the alias from 9 -> 8!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    // CBV V# @ s4+0x00 -> s[24:27]
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00, false, false));

    // 6 distinct direct Table storage textures at s4+0x20..0xC0.
    for i in 1..=6i32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0));
    }

    // 7th storage texture via direct `s_load_dword` from `s[20:21]+0` (`RootDescriptor(4)`).
    words.extend_from_slice(&enc_smem(0x00, 28, 10, 0x7D, 0x00, false, false));
    words.push(enc_sop2(0x1E, 28, 28, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 28, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 10, 0));

    // BoundedIndexed (`s0 < 2`) via `s_buffer_load_dword` from `s[24:27]` (`Table(4, 0)`):
    // `byte_offset: 0` aliases the 7th storage texture above, leaving 8 total (6 + 1 + 1).
    words.push(enc_sopc(0x0A, 0, 128 + 2)); // s_cmp_lt_u32 s0, 2
    let guard_idx = words.len();
    words.push(0); // s_cbranch_scc0 EXIT
    words.push(enc_sop2(0x1E, 29, 0, 128 + 2)); // s29 = s0 << 2
    words.extend_from_slice(&enc_smem(0x08, 30, 12, 29, 0, false, false));
    words.push(enc_sop2(0x1E, 30, 30, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 48, 11, 30, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0));
    let exit_off = words.len() * 4;
    words[guard_idx] = enc_sopp(0x04, branch_simm(guard_idx * 4, exit_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "alias must fold cleanly to <= 8: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert!(out.binding_pack.duplicate_bindings_folded >= 1);
    assert!(out.bindings.iter().all(|b| b.source.is_some()));
}

#[test]
fn image_load_stays_sampled_texture_and_never_consumes_storage_texture_slots() {
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4));
    words.push(enc_sop1(0x03, 21, 0x80));

    // 8 distinct `image_store` UAVs at offsets 0x00..0xE0.
    for i in 0..8i32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0));
    }
    // 4 `image_load` SRVs (including one reusing offset 0x00 and 3 at 0x100..0x140).
    for off in [0x00i32, 0x100, 0x120, 0x140] {
        words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, off, false, false));
        words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 10, 0)); // image_load
    }
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "audit must pass: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.sampled_textures, 4);
}

#[test]
fn auto_inferred_mesh_stage_plan_preserves_mesh_output_and_vertex_stage_isolation() {
    // Auto-inferred Mesh shader (`s_sendmsg(MSG_GS_ALLOC_REQ)` + `exp prim` + `exp pos0`).
    let mut ms_words = Vec::new();
    ms_words.push(enc_sop1(0x03, 124, 128 + 3)); // m0 = 3 verts
    ms_words.push(enc_sop2(0x10, 124, 124, 255)); // m0 |= (1 << 12) (1 prim)
    ms_words.push(1u32 << 12);
    ms_words.push(enc_sopp(0x10, 3)); // s_sendmsg(MSG_GS_ALLOC_REQ)
    ms_words.extend_from_slice(&enc_exp(20, 0x1, false, false, false, [0, 0, 0, 0])); // exp prim
    ms_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 3, 4])); // exp pos0 done
    ms_words.push(enc_sopp(0x01, 0));

    let ms_out = translate_rdna2_to_wgsl(&words_to_bytes(&ms_words), &Rdna2TranslateOptions::default())
        .expect("auto-inferred mesh shader must translate");
    assert!(ms_out.naga_validated);
    assert_naga_wgsl_valid(&ms_out.wgsl);
    assert_eq!(ms_out.stage, ShaderStage::Compute);
    assert!(ms_out.mesh_output.is_some());

    // Regular Vertex shader (`exp pos0` only) stays Vertex with `mesh_output: None`.
    let mut vs_words = Vec::new();
    vs_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 3, 4]));
    vs_words.push(enc_sopp(0x01, 0));

    let vs_out = translate_rdna2_to_wgsl(&words_to_bytes(&vs_words), &Rdna2TranslateOptions::default())
        .expect("vertex shader must translate");
    assert!(vs_out.naga_validated);
    assert_naga_wgsl_valid(&vs_out.wgsl);
    assert_eq!(vs_out.stage, ShaderStage::Vertex);
    assert!(vs_out.mesh_output.is_none());
}

fn enc_flat_load_dword(seg: u8, vdst: u8, addr: u8, saddr: u8) -> [u32; 2] {
    // GFX10.3 FLAT (`0b110111 << 26`), op=0x0C (`flat_load_dword` / `global_load_dword`),
    // seg=2 (`global`), lds=0.
    let w0 = (0b110111u32 << 26) | (0x0Cu32 << 18) | (u32::from(seg & 0x3) << 14);
    let w1 = (u32::from(vdst) << 24) | (u32::from(saddr & 0x7F) << 16) | u32::from(addr);
    [w0, w1]
}

#[test]
fn unreachable_flat_load_does_not_enable_rt_arena_or_overflow_storage_buffer_limit() {
    // 14 live storage buffers + an unreachable CFG block after `s_branch L_LIVE` containing a
    // `global_load_dword` (`Flat` load). Without CFG-reachability filtering in `plan.rs`, the
    // dead `Flat` load falsely set `rt_arena = true` (+6 group-3 storage buffers -> 20 > 16!).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // s20 = s4 (descriptor table ptr)
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0

    let branch_idx = words.len();
    words.push(0); // s_branch L_LIVE

    // Unreachable block with `global_load_dword`:
    words.extend_from_slice(&enc_flat_load_dword(2, 10, 0, 0x7F));

    let live_off = words.len() * 4;
    words[branch_idx] = enc_sopp(0x02, branch_simm(branch_idx * 4, live_off));

    // 14 live storage buffers at table offsets 0x00..0x1A0.
    for i in 0..14i32 {
        words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, i * 32, false, false)); // V# -> s[32:35]
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 8, 0x7D)); // buffer_store_dword
    }
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        !out.rt_arena,
        "unreachable flat_load must not falsely claim 6 rt_arena storage buffers"
    );
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.storage_buffers, 14);
}

#[test]
fn compute_storage_buffers_over_16_fold_nested_cbv_ref_aliases_to_16() {
    // 14 direct Table UAVs + 2 CBV-indexed ResourceHeap UAVs whose CBV is `Table(s4, 0)`
    // + 2 duplicate aliases whose CBV is `RootDescriptor(s4)` (same table base `s4`)
    // = 18 raw keys (> 16) -> canonicalizes cleanly to 16 <= 16, 100% reflected & Naga validated.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    // CBV V# @ s4+0x00 -> s[24:27] (`Table(4, 0)`)
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00, false, false));

    // 14 distinct direct Table UAV buffers at s4+0x20..0x1C0.
    for i in 1..=14i32 {
        words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 8, 0x7D));
    }

    // 2 CBV-indexed ResourceHeap UAVs via `s_buffer_load_dword` (`Table(4, 0)`) and 2 duplicate
    // aliases via direct `s_load_dword` from `s[20:21]` (`RootDescriptor(4)`).
    for cb_off in [0x00i32, 0x04i32] {
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, cb_off, false, false));
        words.push(enc_sop2(0x1E, 28, 28, 128 + 5));
        words.extend_from_slice(&enc_smem(0x02, 40, 11, 28, 0, false, false));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 10, 0x7D));

        words.extend_from_slice(&enc_smem(0x00, 29, 10, 0x7D, cb_off, false, false));
        words.push(enc_sop2(0x1E, 29, 29, 128 + 5));
        words.extend_from_slice(&enc_smem(0x02, 44, 11, 29, 0, false, false));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 11, 0x7D));
    }
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit 16 storage buffers: {audit:?}");
    assert_eq!(audit.counts.storage_buffers, 16);
    assert!(
        out.binding_pack.duplicate_bindings_folded >= 2,
        "expected >= 2 nested CBV-ref aliases folded, got {:?}",
        out.binding_pack
    );
    assert!(out.bindings.iter().all(|b| b.source.is_some()));
}

#[test]
fn compute_sampled_textures_over_16_fold_aliases_and_prune_dead_constant_false_branch() {
    // 14 direct Table `image_load` SRVs + 2 `Table(4, 0)` CBV-indexed `image_load` SRVs
    // + 2 duplicate `RootDescriptor(4)` aliases + 2 dead SRVs behind a constant-false branch
    // = 20 raw sampled textures (> 16 D3D12 limit) -> folds + prunes cleanly to 16 <= 16.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00, false, false)); // CBV V# @ s4+0

    // 14 direct Table SRV textures at s4+0x20..0x1C0, accumulated into v4 so every load stays live.
    for i in 1..=14i32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 8, 8, 0)); // image_load -> v8
        words.push(enc_vop2(0x03, 4, 256 + 8, 4)); // v4 += v8
    }

    // 2 CBV-indexed textures via `Table(4, 0)` + 2 aliases via `RootDescriptor(4)`.
    for cb_off in [0x00i32, 0x04i32] {
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, cb_off, false, false));
        words.push(enc_sop2(0x1E, 28, 28, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 40, 11, 28, 0, false, false));
        words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 8, 10, 0));
        words.push(enc_vop2(0x03, 4, 256 + 8, 4));

        words.extend_from_slice(&enc_smem(0x00, 29, 10, 0x7D, cb_off, false, false));
        words.push(enc_sop2(0x1E, 29, 29, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 48, 11, 29, 0, false, false));
        words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 8, 12, 0));
        words.push(enc_vop2(0x03, 4, 256 + 8, 4));
    }

    // 2 dead sampled textures inside a constant-false branch folded by `ir_opt`.
    words.push(enc_sop1(0x03, 10, 128)); // s10 = 0
    words.push(enc_sopc(0x06, 10, 128 + 1)); // s_cmp_eq_u32 s10, 1 -> always 0
    let cbr_idx = words.len();
    words.push(0);
    for off in [0x200i32, 0x220i32] {
        words.extend_from_slice(&enc_smem(0x03, 56, 10, 0x7D, off, false, false));
        words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 8, 14, 0));
        words.push(enc_vop2(0x03, 4, 256 + 8, 4));
    }
    let done_off = words.len() * 4;
    words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, done_off));

    // Store accumulated result into one live UAV buffer so all 16 live texture loads stay live.
    words.extend_from_slice(&enc_smem(0x02, 64, 10, 0x7D, 0x300, false, false));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 16, 0x7D));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit 16 sampled textures: {audit:?}");
    assert_eq!(audit.counts.sampled_textures, 16);
    assert!(out.binding_pack.duplicate_bindings_folded >= 2);
    assert!(out.binding_pack.dead_bindings_pruned >= 2);
}

#[test]
fn compute_storage_textures_over_8_fold_nested_cbv_ref_aliases_without_trimming() {
    // 7 distinct direct Table storage textures + 1 CBV-indexed storage texture via `Table(4, 0)`
    // + 1 duplicate alias via `RootDescriptor(4)` = 9 raw storage textures -> folds cleanly to 8 <= 8.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00, false, false)); // CBV V# @ s4+0

    for i in 1..=7i32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0));
    }

    // 8th UAV via `Table(4, 0)`
    words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0x00, false, false));
    words.push(enc_sop2(0x1E, 28, 28, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 28, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 10, 0));

    // Duplicate of 8th UAV via `RootDescriptor(4)`
    words.extend_from_slice(&enc_smem(0x00, 29, 10, 0x7D, 0x00, false, false));
    words.push(enc_sop2(0x1E, 29, 29, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 48, 11, 29, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit 8 storage textures: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert!(out.binding_pack.duplicate_bindings_folded >= 1);
    assert_eq!(out.binding_pack.dead_bindings_pruned, 0);
}

#[test]
fn non_dword_mubuf_store_bounded_dispatch_only_reserves_primary_storage_buffer() {
    // 15 direct Table UAV buffers + 1 `buffer_store_byte` (MUBUF op 0x18) on a `BoundedIndexed`
    // (`s0 < 4`) CBV-indexed descriptor. Because `mem_buffer_lds.rs` only emits a single-slot
    // fallback (`keys[0]`) for non-dword stores, `plan.rs` must not reserve 3 unused storage
    // buffer slots (which would inflate 15 + 4 = 19 > 16).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00, false, false)); // CBV V# @ s4+0

    for i in 1..=15i32 {
        words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 8, 0x7D));
    }

    // BoundedIndexed (`s0 < 4`) `buffer_store_byte` (op 0x18)
    words.push(enc_sopc(0x0A, 0, 128 + 4)); // s_cmp_lt_u32 s0, 4
    let guard_idx = words.len();
    words.push(0); // s_cbranch_scc0 EXIT
    words.push(enc_sop2(0x1E, 28, 0, 128 + 2)); // s28 = s0 << 2
    words.extend_from_slice(&enc_smem(0x08, 29, 12, 28, 0, false, false));
    words.push(enc_sop2(0x1E, 29, 29, 128 + 5));
    words.extend_from_slice(&enc_smem(0x02, 40, 11, 29, 0, false, false));
    words.extend_from_slice(&enc_mubuf(0x18, 0, true, false, 0, 4, 10, 0x7D)); // buffer_store_byte
    let exit_off = words.len() * 4;
    words[guard_idx] = enc_sopp(0x04, branch_simm(guard_idx * 4, exit_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit 16 storage buffers: {audit:?}");
    assert_eq!(audit.counts.storage_buffers, 16);
}

#[test]
fn compute_uniform_buffers_over_12_merge_same_source_storage_and_prune_dead_at_16_storage_ceiling() {
    // 13 live CBVs + 16 live storage buffers (zero storage headroom!) where CBV #12 shares the
    // exact same canonical source (`Table { s4, 0x200 }`) as storage buffer #0, PLUS 2 dead CBVs
    // behind a constant-false branch = 15 raw CBVs (> 12) + 16 storage buffers.
    // Must cleanly compact to 12 UB + 16 SB with zero over-limit overflow!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));

    // 12 standalone live CBVs at s4+0x000..0x160.
    for i in 0..12i32 {
        words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
        words.push(enc_vop2(0x03, 4, 28, 4)); // v4 += s28
    }

    // 13th live CBV at s4+0x200 (exact same Table slot as storage buffer #0 below).
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x200, false, false));
    words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
    words.push(enc_vop2(0x03, 4, 28, 4));

    // 2 dead CBVs inside a constant-false branch.
    words.push(enc_sop1(0x03, 10, 128));
    words.push(enc_sopc(0x06, 10, 128 + 1));
    let cbr_idx = words.len();
    words.push(0);
    for off in [0x600i32, 0x620i32] {
        words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, off, false, false));
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
        words.push(enc_vop2(0x03, 4, 28, 4));
    }
    let done_off = words.len() * 4;
    words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, done_off));

    // 16 live storage buffers at s4+0x200..0x3E0.
    for i in 0..16i32 {
        words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x200 + i * 32, false, false));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 8, 0x7D));
    }
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit 12 UB + 16 SB: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 16);
    assert!(out.binding_pack.cbv_merged_into_storage >= 1);
    assert!(out.binding_pack.dead_bindings_pruned >= 2);
}

fn sidecar_input_from_output<'a>(
    hash: u64,
    out: &'a Rdna2WgslOutput,
) -> crate::reflect::SidecarStageInput<'a> {
    crate::reflect::SidecarStageInput {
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
    }
}

#[test]
fn unreachable_cfg_uav_store_does_not_pollute_writable_bindings_or_sidecar() {
    use crate::reflect::{SidecarBuildOptions, StageReflectionSidecar};

    // Reachable entry loads a Table read-only buffer (s4+0x00), a RawSlot(9) read-only buffer
    // (s[36:39], never initialized), and stores to a Table UAV storage texture (s4+0x20), then
    // branches unconditionally over a CFG-unreachable block containing:
    //   - `buffer_store_dword` on the SAME RawSlot(9) as the reachable read-only buffer
    //   - `image_store` on an unreachable RawSlot(12)
    // The unreachable store on RawSlot(9) MUST NOT flip the reachable read-only buffer writable,
    // and the dead RawSlot(12) UAV must be pruned so `StageReflectionSidecar::build` emits the stage.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // s20 = s4 (descriptor table ptr)
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    // Reachable read-only SRV buffer @ s4+0x00 into s[32:35] (srsrc=8)
    words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, 0, 4, 8, 0x7D)); // buffer_load_dword -> v4
    // Reachable read-only SRV buffer on uninitialized RawSlot(9) -> v5, combined into v4
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, 0, 5, 9, 0x7D)); // buffer_load_dword -> v5
    words.push(enc_vop2(0x03, 4, 256 + 5, 4)); // v4 += v5
    // Reachable UAV storage texture @ s4+0x20 into s[40:47] (srsrc=10)
    words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x20, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 10, 0)); // image_store
    // Unconditional s_branch jumping directly to EXIT, leaving the block below CFG-unreachable.
    let br_idx = words.len();
    words.push(0); // s_branch EXIT
    // CFG-unreachable island:
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 9, 0x7D)); // unreachable store on RawSlot(9)!
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0)); // unreachable RawSlot(12) UAV tex
    let exit_off = words.len() * 4;
    words[br_idx] = enc_sopp(0x02, branch_simm(br_idx * 4, exit_off)); // s_branch
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);

    // Both reachable SRV buffers stay read-only; no writable storage buffer is emitted;
    // unreachable RawSlot(12) UAV storage texture is pruned.
    assert_eq!(
        out.bindings
            .iter()
            .filter(|b| b.kind == "read-only-storage")
            .count(),
        2,
        "both reachable SRV buffers must stay read-only: {:?}",
        out.bindings
    );
    assert_eq!(
        out.bindings
            .iter()
            .filter(|b| b.kind == "storage")
            .count(),
        0,
        "unreachable store must not promote RawSlot(9) to writable storage: {:?}",
        out.bindings
    );
    assert_eq!(
        out.bindings
            .iter()
            .filter(|b| b.kind == "storage-texture")
            .count(),
        1,
        "only the reachable Table UAV storage texture may survive: {:?}",
        out.bindings
    );

    let input = sidecar_input_from_output(0x1111_2222_3333_4444, &out);
    let sidecar = StageReflectionSidecar::build(&[input], &SidecarBuildOptions::default());
    assert_eq!(sidecar.census.emitted_stages, 1);
    assert_eq!(sidecar.census.skipped_writable_without_source, 0);
    assert_eq!(sidecar.census.unresolved_bindings, 1);
    assert!(
        sidecar.validate().is_empty(),
        "sidecar must validate cleanly: {:?}",
        sidecar.validate()
    );
}

#[test]
fn mixed_dim_two_way_and_bounded_indexed_image_store_validates_naga() {
    use crate::reflect::{SidecarBuildOptions, StageReflectionSidecar};

    // Exercises both `TwoWayChoice` and `BoundedIndexed` `image_store` dispatches where one arm's
    // merged `TexDim` differs from the other arm (`D2Array` vs `D2`, and `D3` vs `D2`).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x80, false, false)); // CBV V# @ s4+0x80

    // Direct 2D-array (`dim=5`) store to Table(s4, 0x00) upgrades arm 0 to `D2Array`.
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 5, 0, 4, 8, 0));

    // TwoWayChoice between Table(s4, 0x00) [D2Array] and Table(s4, 0x20) [D2], then 2D store.
    words.push(enc_sopc(0x06, 0, 128)); // s_cmp_eq_u32 s0, 0
    let cbr_idx = words.len();
    words.push(0); // s_cbranch_scc0 ELSE
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false));
    let br_join_idx = words.len();
    words.push(0); // s_branch JOIN
    let else_off = words.len() * 4;
    words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, else_off));
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x20, false, false));
    let join_off = words.len() * 4;
    words[br_join_idx] = enc_sopp(0x02, branch_simm(br_join_idx * 4, join_off));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0)); // 2D image_store on mixed-dim choice

    // Direct 3D (`dim=2`) store to CbvIndexedResourceHeap(byte_offset=0) upgrades bounded arm 0 to `D3`.
    words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
    words.push(enc_sop2(0x1E, 28, 28, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 28, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 2, 0, 4, 10, 0));

    // BoundedIndexed (`s1 < 2`) CbvIndexedResourceHeap store: arm 0 is `D3`, arm 1 is `D2`.
    words.push(enc_sopc(0x0A, 1, 128 + 2)); // s_cmp_lt_u32 s1, 2
    let bnd_idx = words.len();
    words.push(0); // s_cbranch_scc0 DONE
    words.push(enc_sop2(0x1E, 28, 1, 128 + 2)); // s28 = s1 << 2
    words.extend_from_slice(&enc_smem(0x08, 29, 12, 28, 0, false, false));
    words.push(enc_sop2(0x1E, 29, 29, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 29, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 10, 0)); // 2D image_store on mixed-dim switch
    let done_off = words.len() * 4;
    words[bnd_idx] = enc_sopp(0x04, branch_simm(bnd_idx * 4, done_off));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        out.wgsl.contains("texture_storage_2d<"),
        "expected 2D storage texture in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("texture_storage_2d_array<"),
        "expected 2D-array storage texture in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("texture_storage_3d<"),
        "expected 3D storage texture in WGSL:\n{}",
        out.wgsl
    );

    let input = sidecar_input_from_output(0x5555_6666_7777_8888, &out);
    let sidecar = StageReflectionSidecar::build(&[input], &SidecarBuildOptions::default());
    assert_eq!(sidecar.census.emitted_stages, 1);
    assert_eq!(sidecar.census.skipped_writable_without_source, 0);
    assert!(
        sidecar.validate().is_empty(),
        "mixed-dim UAV sidecar must validate cleanly: {:?}",
        sidecar.validate()
    );
}

#[test]
fn smem_and_mubuf_m0_and_inline_soffset_lower_cleanly() {
    use crate::reflect::{SidecarBuildOptions, StageReflectionSidecar};

    // Exercises `soffset = m0` (124) on both `s_buffer_load_dword` and `buffer_store_dword`,
    // plus an inline integer constant `soffset = 128 + 16` (+16 bytes) on `buffer_load_dword`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0 (wg_id.x)

    // Dynamic CBV @ s4+0x00 loaded with `soffset = m0` (124) -> promoted to read-only storage
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_smem(0x08, 28, 12, 124, 0, false, false));

    // Read-only SRV buffer @ s4+0x20 loaded with inline constant `soffset = 128 + 16` (+16B)
    words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x20, false, false));
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, 0, 5, 8, 128 + 16));

    // Combine loaded values and store into UAV buffer @ s4+0x40 with `soffset = m0` (124)
    words.push(enc_vop2(0x25, 4, 28, 5)); // v4 = s28 + v5 (v_add_nc_u32)
    words.extend_from_slice(&enc_smem(0x02, 36, 10, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 9, 124)); // buffer_store_dword soffset=m0
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    assert!(
        out.wgsl.contains("wg_id.x"),
        "m0 = s0 (wg_id.x) must propagate into SMEM/MUBUF dynamic byte offsets:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("+ 16u"),
        "MUBUF inline soffset (128+16) must add 16u to byte address:\n{}",
        out.wgsl
    );

    // Dynamic CBV at Table(s4, 0x00) using m0 must be promoted to read-only storage.
    let dyn_cbv = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x00,
                })
        })
        .expect("m0-indexed CBV at Table(s4, 0x00) must be emitted");
    assert_eq!(dyn_cbv.kind, "read-only-storage");

    let input = sidecar_input_from_output(0x9999_AAAA_BBBB_CCCC, &out);
    let sidecar = StageReflectionSidecar::build(&[input], &SidecarBuildOptions::default());
    assert_eq!(sidecar.census.emitted_stages, 1);
    assert!(sidecar.stride_violations.is_empty());
    assert!(
        sidecar.validate().is_empty(),
        "m0/inline-soffset sidecar must validate cleanly: {:?}",
        sidecar.validate()
    );
}

#[test]
fn compute_indexed_heap_uav_and_prescaled_offsets_translate_and_roundtrip_sidecar() {
    use crate::reflect::{SidecarBuildOptions, StageReflectionSidecar};

    // Exercises root-constant ResourceHeap (shifted + pre-scaled stride=1, shift=0),
    // CbvIndexedResourceHeap (SRV texture + UAV storage_texture + UAV storage buffer),
    // and CbvIndexedSamplerHeap (shifted), verifying Naga WGSL validation and clean sidecar
    // validation (zero false stride violations on pre-scaled byte offsets).
    // Compute user-data SGPRs start at s4 (s0..s3 are system SGPRs).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));
    words.push(enc_sop1(0x03, 22, 6)); // ResourceHeap s6
    words.push(enc_sop1(0x03, 23, 0x80));
    words.push(enc_sop1(0x03, 24, 8)); // SamplerHeap s8
    words.push(enc_sop1(0x03, 25, 0x80));

    // Pre-scaled byte-offset ResourceHeap SRV buffer: s[22:23] + s10 (shift=0, stride=1) -> s[28:31]
    words.extend_from_slice(&enc_smem(0x02, 28, 11, 10, 0, false, false));
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, 0, 4, 7, 0x7D)); // buffer_load_dword

    // CBV V# @ Table(s4, 0x00) -> s[32:35]
    words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x00, false, false));

    // CbvIndexedResourceHeap SRV texture (cbv[0] << 5) -> s[40:47] (srsrc=10)
    words.extend_from_slice(&enc_smem(0x08, 36, 16, 0x7D, 0x00, false, false));
    words.push(enc_sop2(0x1E, 36, 36, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 36, 0, false, false));

    // CbvIndexedSamplerHeap sampler (cbv[4] << 4) -> s[48:51] (ssamp=12)
    words.extend_from_slice(&enc_smem(0x08, 37, 16, 0x7D, 0x04, false, false));
    words.push(enc_sop2(0x1E, 37, 37, 128 + 4));
    words.extend_from_slice(&enc_smem(0x02, 48, 12, 37, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 5, 10, 12)); // image_sample_lz -> v[5..8]
    words.push(enc_vop2(0x03, 4, 256 + 5, 4)); // v4 = v5 + v4 (keeps pre-scaled SRV load live)

    // CbvIndexedResourceHeap UAV storage_texture (cbv[8] << 5) -> s[56:63] (srsrc=14)
    words.extend_from_slice(&enc_smem(0x08, 38, 16, 0x7D, 0x08, false, false));
    words.push(enc_sop2(0x1E, 38, 38, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 56, 11, 38, 0, false, false));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0)); // image_store

    // Shifted ResourceHeap UAV buffer (s12 << 5) -> s[64:67] (srsrc=16)
    words.push(enc_sop2(0x1E, 39, 12, 128 + 5));
    words.extend_from_slice(&enc_smem(0x02, 64, 11, 39, 0, false, false));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 16, 0x7D)); // buffer_store_dword
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);

    assert!(
        out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::ResourceHeap {
                stride: 1,
                index_shift: 0,
                ..
            })
        )),
        "expected pre-scaled ResourceHeap binding: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| b.kind == "storage-texture"
            && matches!(b.source, Some(WgslBindingSource::CbvIndexedResourceHeap(_)))),
        "expected CbvIndexedResourceHeap storage_texture UAV: {:?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| b.kind == "sampler"
            && matches!(b.source, Some(WgslBindingSource::CbvIndexedSamplerHeap(_)))),
        "expected CbvIndexedSamplerHeap sampler: {:?}",
        out.bindings
    );

    let input = sidecar_input_from_output(0xCAFE_BABE_1234_5678, &out);
    let sidecar = StageReflectionSidecar::build(&[input], &SidecarBuildOptions::default());
    assert_eq!(sidecar.census.emitted_stages, 1);
    assert_eq!(sidecar.census.skipped_writable_without_source, 0);
    assert!(
        sidecar.stride_violations.is_empty(),
        "pre-scaled + shifted heap bindings must have zero stride violations: {:?}",
        sidecar.stride_violations
    );
    assert!(
        sidecar.validate().is_empty(),
        "indexed-heap sidecar must validate cleanly: {:?}",
        sidecar.validate()
    );
    let json = sidecar.render_json();
    assert!(json.contains("\"cbv_indexed_resource_heap\""));
    assert!(json.contains("\"cbv_indexed_sampler_heap\""));
    assert!(json.contains("\"resource_heap\""));
    assert!(json.contains("\"storage_texture\""));
}

fn assert_module_wgsl_and_sidecar_parity(
    stage: ShaderStage,
    module: &naga::Module,
    bindings: &[WgslBindingInfo],
    rt_arena: bool,
    mesh_output: Option<MeshOutputLayout>,
) -> String {
    use crate::reflect::{SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar};
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validate failed:\n{}", e.emit_to_string("")));
    let emitted = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("naga WGSL emit must succeed");
    let reparsed = naga::front::wgsl::parse_str(&emitted)
        .unwrap_or_else(|e| panic!("WGSL reparse failed:\n{}\nWGSL:\n{emitted}", e.emit_to_string(&emitted)));
    let mut rev = Validator::new(ValidationFlags::all(), Capabilities::empty());
    rev.validate(&reparsed)
        .unwrap_or_else(|e| panic!("WGSL revalidate failed:\n{}\nWGSL:\n{emitted}", e.emit_to_string(&emitted)));

    let wgsl_slots: BTreeSet<(u32, u32)> = reparsed
        .global_variables
        .iter()
        .filter_map(|(_, v)| {
            let rb = v.binding?;
            (rb.group != 3).then_some((rb.group, rb.binding))
        })
        .collect();
    let refl_slots: BTreeSet<(u32, u32)> = bindings.iter().map(|b| (b.group, b.binding)).collect();
    assert_eq!(
        wgsl_slots, refl_slots,
        "WGSL @group/@binding slots must match bindings 1:1.\nWGSL:\n{emitted}\nbindings: {bindings:?}"
    );

    let hash = 0xDEAD_BEEF_CAFE_0001u64;
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash,
            stage,
            bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output,
            rt_arena,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        }],
        &SidecarBuildOptions::default(),
    );
    assert!(
        sidecar.validate().is_empty(),
        "sidecar validation errors: {:?}",
        sidecar.validate()
    );
    if let Some(entry) = sidecar.stages.get(&hash) {
        let sidecar_slots: BTreeSet<(u32, u32)> =
            entry.bindings.iter().map(|b| (b.group, b.binding)).collect();
        assert_eq!(sidecar_slots, refl_slots);
    }

    emitted
}

fn assert_output_wgsl_and_sidecar_parity(out: &Rdna2WgslOutput) {
    assert!(out.naga_validated);
    assert_naga_wgsl_valid(&out.wgsl);
    let parsed = naga::front::wgsl::parse_str(&out.wgsl).expect("parse translated WGSL");
    let _ = assert_module_wgsl_and_sidecar_parity(
        out.stage,
        &parsed,
        &out.bindings,
        out.rt_arena,
        out.mesh_output,
    );
}

#[test]
fn fragment_ub_overflow_promotes_to_storage_and_dedups_same_source_with_index_offset() {
    use crate::binding_pack::compact_module_bindings;
    use std::fmt::Write as _;

    // Part A: End-to-end RDNA2 Fragment shader reading 16 distinct Table CBVs + 2 duplicate
    // Table CBVs + 2 dead CBVs whose loaded SGPRs are never used before `exp mrt0 done`.
    // Must cleanly compact to <= 12 UBs + read-only-storage promotion within D3D12 limits.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 8)); // s20 = s8 (graphics descriptor table ptr)
    words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    for i in 0..16i32 {
        words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
        words.push(enc_vop2(0x03, 4, 28, 4)); // v4 += s28
    }
    // 2 duplicate reloads of slots 0 and 1 into different SGPR quads:
    for i in 0..2i32 {
        words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 29, 16, 0x7D, 0, false, false));
        words.push(enc_vop2(0x03, 4, 29, 4));
    }
    // 2 dead CBVs loaded into s30 (never reaches exp mrt0):
    for i in 20..22i32 {
        words.extend_from_slice(&enc_smem(0x02, 36, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 30, 18, 0x7D, 0, false, false));
    }
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, false, [4, 4, 4, 4])); // exp mrt0 done
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("fragment shader must translate cleanly");
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_output_wgsl_and_sidecar_parity(&out);

    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "fragment stage must fit D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert!(audit.counts.storage_buffers <= 16);
    assert!(
        out.bindings.iter().any(|b| b.kind == "read-only-storage"),
        "excess fragment UBs must promote to read-only-storage: {:?}",
        out.bindings
    );

    // Part B: Direct Fragment Naga module with 15 `var<uniform>` bindings including:
    //  - Two `CbvIndexedResourceHeap` bindings sharing the exact same `index_offset`
    //  - One `CbvIndexedResourceHeap` with zero-stride `index_offset` aliasing `index_offset: None`
    //  - One `var<uniform> Rdna2Cbv` aliasing an existing `var<storage, read> Rdna2Cbv`
    //  - Remaining excess UBs promoted to `var<storage, read>`.
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
    let mut bindings = Vec::new();
    let idx_off_336 = CbvRootIndexOffset {
        user_sgpr: 12,
        stride: 336,
    };
    let shared_indexed = CbvIndexedHeapSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0,
        },
        byte_offset: 16,
        shift: 5,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 0,
        index_offset: Some(idx_off_336),
    };
    let rc_offset_indexed = CbvIndexedHeapSource {
        cbv: CbvRefSource::RootConstants { user_sgpr: 10 },
        byte_offset: 8,
        shift: 5,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 0,
        index_offset: None,
    };
    let shifted_rc_indexed = CbvIndexedHeapSource {
        cbv: CbvRefSource::RootConstants { user_sgpr: 12 },
        byte_offset: 0,
        shift: 5,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 32,
        index_offset: None,
    };

    for i in 0..15u32 {
        let b = 128 + i;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<uniform> cb{i}: Rdna2Cbv;");
        let source = match i {
            0 | 1 => WgslBindingSource::CbvIndexedResourceHeap(shared_indexed),
            2 => WgslBindingSource::CbvIndexedResourceHeap(rc_offset_indexed),
            3 => WgslBindingSource::CbvIndexedResourceHeap(shifted_rc_indexed),
            14 => WgslBindingSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x300, // exact same source as `ro_cb` below
            },
            _ => WgslBindingSource::Table {
                user_sgpr: 8,
                table_byte_offset: (i + 1) * 32,
            },
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(0),
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str("@group(0) @binding(160) var<storage, read> ro_cb: Rdna2Cbv;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 160,
        kind: "read-only-storage",
        name: "ro_cb".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x300,
        }),
        unresolved_reason: None,
        sample_type: None,
    });
    wgsl.push_str("@fragment\nfn fs_main() -> @location(0) vec4<f32> {\n  var acc: u32 = ro_cb.data[0].x;\n");
    for i in 0..15u32 {
        let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
    }
    wgsl.push_str("  return vec4<f32>(bitcast<f32>(acc), 0.0, 0.0, 1.0);\n}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse fragment wgsl");
    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "fragment module must fit D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 1);
    assert!(stats.duplicate_bindings_folded >= 2);
    assert_eq!(stats.cbv_merged_into_storage, 1);
    let _ = assert_module_wgsl_and_sidecar_parity(ShaderStage::Fragment, &module, &bindings, false, None);
}

#[test]
fn vertex_ub_overflow_promotes_to_readonly_storage_without_writable_violation() {
    // Vertex shader (`exp pos0 done`) reading 15 distinct Table CBVs:
    // excess 3 UBs must promote to `"read-only-storage"` (legal in Vertex!) with 0 writable storage.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 8)); // graphics descriptor table ptr s8
    words.push(enc_sop1(0x03, 21, 0x80));
    for i in 0..15i32 {
        words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
        words.push(enc_vop2(0x03, 4, 28, 4));
    }
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4])); // exp pos0 done
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("vertex shader must translate cleanly");
    assert_eq!(out.stage, ShaderStage::Vertex);
    assert_output_wgsl_and_sidecar_parity(&out);

    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "vertex stage must fit D3D12 limits: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 3);
    assert!(out.bindings.iter().all(|b| b.kind != "storage"));
    assert_eq!(
        out.bindings.iter().filter(|b| b.kind == "read-only-storage").count(),
        3
    );
}

#[test]
fn compute_sb_overflow_reduced_via_dedup_cbv_offset_coalescing_and_dead_read_pruning() {
    use crate::binding_pack::compact_module_bindings;
    use std::fmt::Write as _;

    // Compute module with 23 storage buffers (> 16 D3D12 limit):
    //  - 1 live writable UAV output buffer (`out_buf`, binding 0)
    //  - 14 distinct live read-only storage buffers (`sb0..sb13`)
    //  - 2 duplicate read-only storage buffers aliasing `sb0` & `sb1` via
    //    `ResourceHeap` <-> `CbvIndexedResourceHeap(RootConstants)`
    //  - 4 small read-only storage CBVs (`rc0..rc3`, `array<u32>` + `Rdna2Cbv`) from the same
    //    `RootConstants` block at `s4`, `s8`, `s12`, `s16` -> coalesced into 1 buffer (`+4u`, `+8u`, `+12u`)!
    //  - 2 transitively dead read-only storage buffers (`dead_sb0`, `dead_sb1`) whose loads flow
    //    only into dead locals that never reach `out_buf`!
    // Total: 1 + 14 + 2 + 4 + 2 = 23 storage buffers -> compacts cleanly to 16 <= 16!
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 2> }\n");
    let mut bindings = Vec::new();

    wgsl.push_str("@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 0,
        kind: "storage",
        name: "out_buf".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0,
        }),
        unresolved_reason: None,
        sample_type: None,
    });

    for i in 0..14u32 {
        let b = 1 + i;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> sb{i}: array<u32>;");
        let source = if i == 0 {
            WgslBindingSource::ResourceHeap {
                base_user_sgpr: 6,
                stride: 0,
                index_user_sgpr: 20,
                index_shift: 5,
            }
        } else if i == 1 {
            WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv: CbvRefSource::RootConstants { user_sgpr: 22 },
                byte_offset: 0,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 0,
                index_offset: None,
            })
        } else {
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: (i + 1) * 32,
            }
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "read-only-storage",
            name: format!("sb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }

    // 2 alias duplicates of sb0 and sb1:
    wgsl.push_str("@group(0) @binding(15) var<storage, read> dup_sb0: array<u32>;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 15,
        kind: "read-only-storage",
        name: "dup_sb0".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::RootConstants { user_sgpr: 20 },
            byte_offset: 0,
            shift: 0,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        })),
        unresolved_reason: None,
        sample_type: None,
    });
    wgsl.push_str("@group(0) @binding(16) var<storage, read> dup_sb1: array<u32>;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 16,
        kind: "read-only-storage",
        name: "dup_sb1".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr: 6,
            stride: 32,
            index_user_sgpr: 22,
            index_shift: 0,
        }),
        unresolved_reason: None,
        sample_type: None,
    });

    // 4 small read-only storage CBVs from the same `RootConstants` block at s4, s8, s12, s16:
    wgsl.push_str("@group(0) @binding(17) var<storage, read> rc0: array<u32>;\n");
    wgsl.push_str("@group(0) @binding(18) var<storage, read> rc1: Rdna2Cbv;\n");
    wgsl.push_str("@group(0) @binding(19) var<storage, read> rc2: array<u32>;\n");
    wgsl.push_str("@group(0) @binding(20) var<storage, read> rc3: Rdna2Cbv;\n");
    for (idx, (b, sgpr)) in [(17u32, 4u32), (18, 8), (19, 12), (20, 16)].into_iter().enumerate() {
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "read-only-storage",
            name: format!("rc{idx}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::RootConstants { user_sgpr: sgpr }),
            unresolved_reason: None,
            sample_type: None,
        });
    }

    // 2 transitively dead read-only storage buffers:
    for d in 0..2u32 {
        let b = 21 + d;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> dead_sb{d}: array<u32>;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "read-only-storage",
            name: format!("dead_sb{d}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x500 + d * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }

    wgsl.push_str(
        "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
         var dead_v0: u32 = dead_sb0[gid.x];\n\
         var dead_v1: u32 = dead_v0 + dead_sb1[0];\n\
         dead_v1 = dead_v1 ^ 7u;\n\
         var acc: u32 = dup_sb0[0] + dup_sb1[0] + rc0[0] + rc1.data[0].y + rc2[gid.x] + rc3.data[1].x;\n",
    );
    for i in 0..14u32 {
        let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
    }
    wgsl.push_str("  out_buf[0] = acc;\n}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse compute wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "compute module must fit <= 16 SBs: {audit:?}");
    assert_eq!(audit.counts.storage_buffers, 16);
    assert!(stats.dead_bindings_pruned >= 2, "dead SBs must prune: {stats:?}");
    assert!(stats.duplicate_bindings_folded >= 5, "2 aliases + 3 offset-coalesced: {stats:?}");
    assert!(!bindings.iter().any(|b| b.name.starts_with("dead_sb")));
    assert!(!bindings.iter().any(|b| b.name == "dup_sb0" || b.name == "dup_sb1"));
    assert!(!bindings.iter().any(|b| b.name == "rc1" || b.name == "rc2" || b.name == "rc3"));

    // Verify Naga validation + WGSL round-trip + sidecar 1:1 parity (Note: RootConstants on
    // ReadOnlyStorage is tested for WGSL/Naga parity directly here; verify rc0 offset addition).
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator.validate(&module).expect("compacted module must validate");
    let emitted = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("WGSL emit must succeed");
    assert_naga_wgsl_valid(&emitted);
    assert!(emitted.contains("+ 8u"), "rc2[gid.x] must shift by + 8u:\n{emitted}");
    assert!(emitted.contains("16u"), "rc3.data[1].x (offset 12 + 4 = 16u) must appear:\n{emitted}");
    let reparsed = naga::front::wgsl::parse_str(&emitted).expect("reparse");
    let wgsl_slots: BTreeSet<(u32, u32)> = reparsed
        .global_variables
        .iter()
        .filter_map(|(_, v)| v.binding.map(|rb| (rb.group, rb.binding)))
        .collect();
    let refl_slots: BTreeSet<(u32, u32)> = bindings.iter().map(|b| (b.group, b.binding)).collect();
    assert_eq!(wgsl_slots, refl_slots);
}

#[test]
fn compute_static_cb_buf_reverse_spills_to_uniform_when_storage_over_16_and_uniform_has_headroom() {
    use crate::binding_pack::compact_module_bindings;
    use std::fmt::Write as _;

    // 4 uniform buffers (8 slots headroom) + 16 live UAV storage buffers + 2 static-only
    // promoted `cb_buf0`/`cb_buf1` (`var<storage, read>: array<u32>` with `arrayLength` guards)
    // = 18 storage buffers (> 16). Must reverse-spill both `cb_buf*` back to `var<uniform>`!
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 2> }\n");
    let mut bindings = Vec::new();
    for i in 0..4u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(32),
            highest_vec4_offset: Some(1),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..16u32 {
        let b = 10 + i;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read_write> uav{i}: array<u32>;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "storage",
            name: format!("uav{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x200 + i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..2u32 {
        let b = 30 + i;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> cb_buf{i}: array<u32>;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "read-only-storage",
            name: format!("cb_buf{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x600 + i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str(
        "@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n\
         let l0 = arrayLength(&cb_buf0);\n\
         let m0 = max(l0, 1u) - 1u;\n\
         acc = acc + select(0u, cb_buf0[min(5u, m0)], 5u < l0);\n\
         let l1 = arrayLength(&cb_buf1);\n\
         let m1 = max(l1, 1u) - 1u;\n\
         acc = acc + select(0u, cb_buf1[min(2u, m1)], 2u < l1);\n",
    );
    for i in 0..4u32 {
        let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
    }
    for i in 0..16u32 {
        let _ = writeln!(wgsl, "  uav{i}[0] = acc;");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let _ = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "stage must fit 6 UB + 16 SB: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 6);
    assert_eq!(audit.counts.storage_buffers, 16);
    let b0 = bindings.iter().find(|b| b.name == "cb_buf0").expect("cb_buf0");
    assert_eq!(b0.kind, "uniform");
    assert_eq!(b0.min_binding_size_bytes, Some(32)); // word 5 -> vec4 idx 1 -> 2 vec4s = 32 B
    assert_eq!(b0.highest_vec4_offset, Some(1));
    let b1 = bindings.iter().find(|b| b.name == "cb_buf1").expect("cb_buf1");
    assert_eq!(b1.kind, "uniform");
    assert_eq!(b1.min_binding_size_bytes, Some(16)); // word 2 -> vec4 idx 0 -> 1 vec4 = 16 B
    assert_eq!(b1.highest_vec4_offset, Some(0));
    let _ = assert_module_wgsl_and_sidecar_parity(ShaderStage::Compute, &module, &bindings, false, None);
}

#[test]
fn sampled_texture_overflow_reduced_via_same_source_dim_dedup_and_dead_texture_pruning() {
    use crate::binding_pack::compact_module_bindings;
    use std::fmt::Write as _;

    // Part A: End-to-end RDNA2 Compute shader with 20 raw sampled textures (18 post-dedup > 16):
    //  - 15 live Table `image_load` SRVs accumulated into `v4` and stored to a live UAV buffer
    //  - 2 duplicate Table/RootDescriptor SGPR copies aliasing live textures
    //  - 3 dead sampled textures (`image_sample_lz` with dead sampler + two dead `image_load`s)
    //    whose loaded VGPRs never reach the live UAV store!
    // Must compact cleanly to 15 <= 16 sampled textures and prune the dead sampler too.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 4)); // Table s4
    words.push(enc_sop1(0x03, 21, 0x80));

    // 15 distinct live textures at s4+0x00..0x1C0:
    for i in 0..15i32 {
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 8, 8, 0)); // image_load -> v8
        words.push(enc_vop2(0x03, 4, 256 + 8, 4)); // v4 += v8
    }

    // 2 duplicate SGPR copies of slots 0 and 1:
    for i in 0..2i32 {
        words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 9, 10, 0));
        words.push(enc_vop2(0x03, 4, 256 + 9, 4));
    }

    // 3 dead sampled textures whose results NEVER reach the live UAV store:
    //  1) dead `image_sample_lz` + dead sampler at s4+0x200 / s4+0x280 -> v12 (never read)
    words.extend_from_slice(&enc_smem(0x03, 48, 10, 0x7D, 0x200, false, false));
    words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0x280, false, false)); // S# -> s[24:27]
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 12, 12, 6)); // image_sample_lz -> v[12..15]
    //  2) dead `image_load` at s4+0x220 -> v16 (never read)
    words.extend_from_slice(&enc_smem(0x03, 56, 10, 0x7D, 0x220, false, false));
    words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 16, 14, 0));
    //  3) dead `image_load` at s4+0x240 -> v17 (never read)
    words.extend_from_slice(&enc_smem(0x03, 64, 10, 0x7D, 0x240, false, false));
    words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 17, 16, 0));

    // Store live `v4` to a live UAV buffer at s4+0x300:
    words.extend_from_slice(&enc_smem(0x02, 72, 10, 0x7D, 0x300, false, false));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 18, 0x7D));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert_output_wgsl_and_sidecar_parity(&out);

    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must fit <= 16 sampled textures: {audit:?}");
    assert_eq!(audit.counts.sampled_textures, 15);
    assert_eq!(audit.counts.samplers, 0, "dead sampler must also be pruned: {:?}", out.bindings);
    assert!(out.binding_pack.dead_bindings_pruned >= 4);

    // Part B: Direct Naga WGSL verifying:
    //  - Same-source `ResourceHeap` <-> `CbvIndexedResourceHeap(RootConstants)` dedup for compatible
    //    `texture_2d<f32>`
    //  - Incompatible `texture_2d<u32>` sharing the same source is NOT merged with `texture_2d<f32>`
    //  - Dead `textureDimensions` (`ImageQuery`), dead `textureSampleLevel` (`ImageSample`) + dead
    //    sampler, and dead `textureLoad` (`ImageLoad`) are all pruned when over 16 sampled textures.
    let mut wgsl = String::new();
    let mut bindings = Vec::new();

    for i in 0..15u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var srv{i}: texture_2d<f32>;");
        let source = if i == 0 {
            WgslBindingSource::ResourceHeap {
                base_user_sgpr: 2,
                index_user_sgpr: 8,
                index_shift: 0,
                stride: 32,
            }
        } else {
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "texture_2d",
            name: format!("srv{i}"),
            view_dimension: Some("2d"),
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    // Compatible alias of srv0 via CbvIndexedResourceHeap(RootConstants { user_sgpr: 8 }) -> deduped!
    wgsl.push_str("@group(0) @binding(20) var srv0_alias: texture_2d<f32>;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 20,
        kind: "texture_2d",
        name: "srv0_alias".to_string(),
        view_dimension: Some("2d"),
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::CbvIndexedResourceHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::RootConstants { user_sgpr: 8 },
                byte_offset: 0,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                shift: 0,
                index_offset: None,
            },
        )),
        unresolved_reason: None,
        sample_type: None,
    });
    // Incompatible `texture_2d<u32>` with the SAME source as srv0 -> must NOT be merged!
    wgsl.push_str("@group(0) @binding(21) var srv0_uint: texture_2d<u32>;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 21,
        kind: "texture_2d",
        name: "srv0_uint".to_string(),
        view_dimension: Some("2d"),
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::ResourceHeap {
            base_user_sgpr: 2,
            index_user_sgpr: 8,
            index_shift: 0,
            stride: 32,
        }),
        unresolved_reason: None,
        sample_type: None,
    });
    // 3 dead sampled textures + 1 dead sampler:
    wgsl.push_str(
        "@group(0) @binding(22) var dead_query_tex: texture_2d<f32>;\n\
         @group(0) @binding(23) var dead_sample_tex: texture_2d<f32>;\n\
         @group(0) @binding(24) var dead_samp: sampler;\n\
         @group(0) @binding(25) var dead_load_tex: texture_2d<f32>;\n\
         @group(0) @binding(26) var<storage, read_write> out_buf: array<u32>;\n",
    );
    for (binding, name, kind, dim, off) in [
        (22u32, "dead_query_tex", "texture_2d", Some("2d"), 0x200u32),
        (23, "dead_sample_tex", "texture_2d", Some("2d"), 0x220),
        (24, "dead_samp", "sampler", None, 0x240),
        (25, "dead_load_tex", "texture_2d", Some("2d"), 0x260),
        (26, "out_buf", "storage", None, 0x280),
    ] {
        bindings.push(WgslBindingInfo {
            group: 0,
            binding,
            kind,
            name: name.to_string(),
            view_dimension: dim,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }

    wgsl.push_str(
        "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
         let p = vec2<i32>(i32(gid.x), i32(gid.y));\n\
         var dead_q = textureDimensions(dead_query_tex);\n\
         var dead_s = textureSampleLevel(dead_sample_tex, dead_samp, vec2<f32>(0.5, 0.5), 0.0);\n\
         var dead_l = textureLoad(dead_load_tex, p, 0);\n\
         var acc = textureLoad(srv0_alias, p, 0).x;\n",
    );
    for i in 0..15u32 {
        let _ = writeln!(wgsl, "  acc = acc + textureLoad(srv{i}, p, 0).x;");
    }
    wgsl.push_str(
        "  let u = textureLoad(srv0_uint, p, 0).x;\n\
         out_buf[0] = bitcast<u32>(acc) ^ u;\n\
         }\n",
    );

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let report = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );
    let audit_b = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit_b.within_limits(), "Part B must fit <= 16 sampled textures: {audit_b:?}");
    assert_eq!(audit_b.counts.sampled_textures, 16); // 15 f32 + 1 u32
    assert_eq!(audit_b.counts.samplers, 0);
    assert!(report.duplicate_bindings_folded >= 1);
    assert!(report.dead_bindings_pruned >= 4);
    assert!(bindings.iter().any(|b| b.name == "srv0_uint"), "distinct ImageClass must stay separate");
    assert!(!bindings.iter().any(|b| b.name == "srv0_alias"));
    assert!(!bindings.iter().any(|b| b.name.starts_with("dead_")));
    let _ = assert_module_wgsl_and_sidecar_parity(ShaderStage::Compute, &module, &bindings, false, None);
}

#[test]
fn readonly_storage_texture_folds_into_existing_sampled_texture_at_16_sampled_ceiling() {
    use crate::binding_pack::compact_module_bindings;
    use std::fmt::Write as _;

    // 16 live sampled textures (ZERO sampled headroom!) + 8 writable storage textures + 1
    // read-only storage texture (`textureLoad`) aliasing sampled texture #0 = 9 storage textures (> 8).
    // Phase 1 of `demote_readonly_storage_textures` folds the 9th storage texture directly into
    // sampled texture #0 (0 extra sampled slots!) -> 8 ST + 16 sampled textures!
    let mut wgsl = String::new();
    let mut bindings = Vec::new();

    for i in 0..16u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var srv{i}: texture_2d<f32>;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "texture_2d",
            name: format!("srv{i}"),
            view_dimension: Some("2d"),
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..8u32 {
        let b = 20 + i;
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "storage-texture",
            name: format!("uav{i}"),
            view_dimension: Some("2d"),
            storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x300 + i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    // 9th storage texture (read-only) with the EXACT same canonical source as `srv0`:
    wgsl.push_str("@group(0) @binding(30) var ro_stex: texture_storage_2d<rgba8unorm, read>;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 30,
        kind: "storage-texture",
        name: "ro_stex".to_string(),
        view_dimension: Some("2d"),
        storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::RootDescriptor {
            user_sgpr: 4,
            table_byte_offset: None,
        }),
        unresolved_reason: None,
        sample_type: None,
    });

    wgsl.push_str(
        "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
         let p = vec2<i32>(i32(gid.x), i32(gid.y));\n\
         var c = textureLoad(ro_stex, p);\n",
    );
    for i in 0..16u32 {
        let _ = writeln!(wgsl, "  c = c + textureLoad(srv{i}, p, 0);");
    }
    for i in 0..8u32 {
        let _ = writeln!(wgsl, "  textureStore(uav{i}, p, c);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let _ = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "stage must fit 8 ST + 16 sampled textures: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.sampled_textures, 16);
    assert!(!bindings.iter().any(|b| b.name == "ro_stex"));
    let _ = assert_module_wgsl_and_sidecar_parity(ShaderStage::Compute, &module, &bindings, false, None);
}

#[test]
fn translate_and_pack_json_emit_stage_level_ro_pack_and_st_spill_end_to_end() {
    use crate::rdna2_pack::{Rdna2BlobInput, Rdna2PackOptions, pack_rdna2_blobs};
    use crate::reflect::{SidecarBuildOptions, StageReflectionSidecar};

    // 1) Compute shader with 15 live CBVs + 15 live RW storage buffers -> triggers `ro_pack`
    //    at `@group(3) @binding(5)` (15 RW SB leave 1 SB slot, so 3 excess CBVs pack into `ro_pack`
    //    bringing the stage to 12 UB + 16 SB).
    let mut ro_words = Vec::new();
    ro_words.push(enc_sop1(0x03, 20, 4)); // s20 = s4 (descriptor table ptr)
    ro_words.push(enc_sop1(0x03, 21, 0x80)); // s21 = 0
    for i in 0..15i32 {
        ro_words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, i * 32, false, false));
        ro_words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
        ro_words.push(enc_vop2(0x03, 4, 28, 4));
    }
    for i in 0..15i32 {
        ro_words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x200 + i * 32, false, false));
        ro_words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 8, 0x7D));
    }
    ro_words.push(enc_sopp(0x01, 0));

    // 2) Compute shader with 10 live `image_store` storage textures -> triggers `st_spill`
    //    at `@group(3) @binding(6)`.
    let mut st_words = Vec::new();
    st_words.push(enc_sop1(0x03, 20, 4));
    st_words.push(enc_sop1(0x03, 21, 0x80));
    for i in 0..10i32 {
        st_words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, i * 32, false, false));
        st_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0));
    }
    st_words.push(enc_sopp(0x01, 0));

    let ro_out = translate_compute(&ro_words);
    assert!(ro_out.naga_validated);
    let rp = ro_out
        .ro_pack
        .as_ref()
        .expect("15 CBVs + 15 RW storage buffers must trigger ro_pack");
    assert!(!rp.entries.is_empty());
    let ro_translate_json = ro_out.to_json();
    assert!(
        ro_translate_json.contains("  \"ro_pack\": {\n    \"group\": 3,\n    \"binding\": 5,"),
        "translate-rdna2 JSON missing ro_pack:\n{ro_translate_json}"
    );
    assert!(
        !ro_translate_json.contains("  \"st_spill\":"),
        "translate-rdna2 JSON should omit absent st_spill:\n{ro_translate_json}"
    );

    let st_out = translate_compute(&st_words);
    assert!(st_out.naga_validated);
    let sp = st_out
        .st_spill
        .as_ref()
        .expect("10 live image_store UAVs must trigger st_spill");
    assert!(!sp.entries.is_empty());
    let st_translate_json = st_out.to_json();
    assert!(
        st_translate_json.contains("  \"st_spill\": {\n    \"group\": 3,\n    \"binding\": 6,"),
        "translate-rdna2 JSON missing st_spill:\n{st_translate_json}"
    );
    assert!(
        !st_translate_json.contains("  \"ro_pack\":"),
        "translate-rdna2 JSON should omit absent ro_pack:\n{st_translate_json}"
    );

    // Pack both shaders through `pack_rdna2_blobs` and verify `pack.json` emits both tables
    // and round-trips cleanly through `StageReflectionSidecar`.
    let packed = pack_rdna2_blobs(
        &[
            Rdna2BlobInput::new("cs_000000000000aa01.rdna2", words_to_bytes(&ro_words))
                .with_stage(Rdna2StageOverride::Compute),
            Rdna2BlobInput::new("cs_000000000000aa02.rdna2", words_to_bytes(&st_words))
                .with_stage(Rdna2StageOverride::Compute),
        ],
        &Rdna2PackOptions::default(),
    )
    .expect("pack_rdna2_blobs must succeed");

    let pack_json = packed.summary.to_json();
    assert!(
        pack_json.contains("      \"ro_pack\": {\n        \"group\": 3,\n        \"binding\": 5,"),
        "pack-rdna2 JSON missing stage-level ro_pack:\n{pack_json}"
    );
    assert!(
        pack_json.contains("      \"st_spill\": {\n        \"group\": 3,\n        \"binding\": 6,"),
        "pack-rdna2 JSON missing stage-level st_spill:\n{pack_json}"
    );

    let sidecar = packed
        .summary
        .to_stage_reflection_sidecar(&SidecarBuildOptions::default());
    assert!(
        sidecar.validate().is_empty(),
        "sidecar validation errors: {:?}",
        sidecar.validate()
    );
    let reparsed = StageReflectionSidecar::parse_json(&sidecar.render_json())
        .expect("sidecar render_json must round-trip cleanly");
    assert_eq!(
        reparsed.stages[&0x0000_0000_0000_aa01].ro_pack.as_ref(),
        Some(rp)
    );
    assert_eq!(
        reparsed.stages[&0x0000_0000_0000_aa02].st_spill.as_ref(),
        Some(sp)
    );
}

#[test]
fn ro_hoist_and_ro_opt_can_be_disabled_by_name_and_still_validate() {
    // ROADMAP S4: `--ir-opt-disable ro_hoist,ro_opt` (and `--no-ir-opt`) skip the post-pack
    // `pg6_ro_pack` passes; every variant still passes the WGSL round-trip check.
    let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
    for i in 0..15i32 {
        words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 28, 12, 0x7D, 0, false, false));
        words.push(enc_vop2(0x03, 4, 28, 4));
    }
    for i in 0..15i32 {
        words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x200 + i * 32, false, false));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 8, 0x7D));
    }
    words.push(enc_sopp(0x01, 0));
    let translate = |disable: &str, all: bool, minify: bool| {
        let mut opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            tint_robust_indexing: minify,
            ..Rdna2TranslateOptions::default()
        };
        opts.bisect.ir_opt.disable_all = all;
        if !disable.is_empty() {
            opts.bisect.ir_opt.disabled_passes =
                crate::ir_opt::IrOptConfig::parse_disable_list(disable).unwrap();
        }
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
            .unwrap_or_else(|e| panic!("disable={disable} all={all} minify={minify}: {e}"));
        assert!(out.naga_validated && out.ro_pack.is_some());
        out.wgsl
    };
    let hoisted = translate("", false, false);
    assert!(hoisted.contains(crate::binding_pack_ro_hoist::RO_PACK_FN_U32_PRE), "{hoisted}");
    for (disable, all) in [("binding_pack_ro_hoist", false), ("ro_hoist,ro_opt", false), ("", true)] {
        let wgsl = translate(disable, all, false);
        assert!(!wgsl.contains(crate::binding_pack_ro_hoist::RO_PACK_FN_U32_PRE), "{disable}");
    }
    let _ = translate("ro_opt", false, false);
    for minify in [false, true] {
        let _ = translate("oneshot_loop_opt,ro_hoist", false, minify);
        let _ = translate("", true, minify);
    }
}
