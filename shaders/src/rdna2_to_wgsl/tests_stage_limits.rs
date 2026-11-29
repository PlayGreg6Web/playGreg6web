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
    // Post-ir_opt speculative bounded trimming caps total storage textures to 8 while preserving
    // both direct Table UAVs and the first 6 CbvIndexedResourceHeap slots, all 100% reflected.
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
    // Both direct Table UAVs must survive intact.
    assert!(out.bindings.iter().any(|b| b.kind == "storage-texture"
        && b.source == Some(WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x40 })));
    assert!(out.bindings.iter().any(|b| b.kind == "storage-texture"
        && b.source == Some(WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x60 })));
    assert!(out.binding_pack.dead_bindings_pruned >= 2);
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
