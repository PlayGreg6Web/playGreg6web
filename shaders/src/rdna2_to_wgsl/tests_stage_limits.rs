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
