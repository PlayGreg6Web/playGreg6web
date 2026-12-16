//! Wave 7G (R25 W6-1, Refs #2419): Synthetic RDNA2 + Naga validation tests for
//! `origin_dispatch_choice` — canonical origin normalization, `EXEC == 0` dead-edge guard pruning,
//! multi-arm `OriginChoice` `StorageDispatch` resolution, and negative soundness invariants.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
    WgslBindingSource, translate_rdna2_to_wgsl,
};

// ---------------------------------------------------------------------------
// Minimal RDNA2 instruction encoders (synthetic fixtures only, zero game code)
// ---------------------------------------------------------------------------

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> u16 {
    let delta_bytes = target_byte_off as isize - (branch_byte_off as isize + 4);
    assert_eq!(delta_bytes % 4, 0, "branch target must be dword-aligned");
    ((delta_bytes / 4) as i16) as u16
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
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

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    glc: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(glc) << 14)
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
        | (u32::from(op & 0x7) << 16)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn translate_compute_validated(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("compute translation must succeed");
    assert!(out.naga_validated, "expected naga_validated=true");
    let module = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed: {e}\n{}", out.wgsl));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed: {e}\n{}", out.wgsl));
    out
}

fn has_binding(out: &Rdna2WgslOutput, kind: &str, src: WgslBindingSource) -> bool {
    out.bindings
        .iter()
        .any(|b| b.kind == kind && b.source == Some(src))
}

// ---------------------------------------------------------------------------
// 1. Two-way TableDesc CFG diamond on `image_sample_lz` -> TwoWayChoice
// ---------------------------------------------------------------------------

#[test]
fn two_way_table_desc_image_sample_resolves_to_both_textures() {
    let mut w = Vec::new();
    // Static sampler from s[4:5]+0x100 into s[40:43]
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));
    // if (s6 == 0) T# = s[4:5]+0x20 else T# = s[4:5]+0x40 into s[16:23]
    w.push(enc_sopc(0x06, 6, 128)); // s_cmp_eq_u32 s6, 0
    let cbr = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    let br = w.len();
    w.push(0);
    let else_off = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x40, false, false));
    let merge_off = w.len() * 4;
    w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, else_off)); // s_cbranch_scc0
    w[br] = enc_sopp(0x02, branch_simm(br * 4, merge_off)); // s_branch
    // image_sample_lz v[4:7], v[0:1], s[16:23], s[40:43]
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings: {:?}",
        out.bindings
    );
    assert!(
        has_binding(
            &out,
            "texture_2d",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x20
            }
        ),
        "expected Table(4, 0x20), got: {:?}\nWGSL:\n{}",
        out.bindings,
        out.wgsl
    );
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x40
        }
    ));
    assert!(
        out.wgsl.contains("_pg6_desc_sel") && out.wgsl.contains("if ("),
        "expected 2-way runtime sample dispatch in WGSL:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 2. 3-arm `image_load` & 4-arm `image_store` CFG branches -> BoundedIndexed
// ---------------------------------------------------------------------------

#[test]
fn three_arm_image_load_and_four_arm_image_store_dispatch() {
    let mut w = Vec::new();
    // 3-arm if/else-if/else loading T# s[16:23] from s[4:5]+{0x20, 0x40, 0x60}
    w.push(enc_sopc(0x06, 6, 128)); // s6 == 0
    let cbr0 = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    let br0 = w.len();
    w.push(0);
    let arm1 = w.len() * 4;
    w.push(enc_sopc(0x06, 6, 128 + 1)); // s6 == 1
    let cbr1 = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x40, false, false));
    let br1 = w.len();
    w.push(0);
    let arm2 = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x60, false, false));
    let merge_load = w.len() * 4;
    w[cbr0] = enc_sopp(0x04, branch_simm(cbr0 * 4, arm1));
    w[br0] = enc_sopp(0x02, branch_simm(br0 * 4, merge_load));
    w[cbr1] = enc_sopp(0x04, branch_simm(cbr1 * 4, arm2));
    w[br1] = enc_sopp(0x02, branch_simm(br1 * 4, merge_load));
    // image_load (op=0x00) v[4:7], v[0:1], s[16:23]
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 16 / 4, 0));

    // 4-arm if/else-if/else-if/else loading UAV T# s[24:31] from s[4:5]+{0x80, 0xA0, 0xC0, 0xE0}
    let mut brs = Vec::new();
    for (idx, off) in [0x80i32, 0xA0, 0xC0, 0xE0].into_iter().enumerate() {
        if idx < 3 {
            w.push(enc_sopc(0x06, 7, 128 + idx as u8));
            let cbr = w.len();
            w.push(0);
            w.extend_from_slice(&enc_smem(0x03, 24, 4 / 2, 0x7D, off, false, false));
            let br = w.len();
            w.push(0);
            let next = w.len() * 4;
            w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, next));
            brs.push(br);
        } else {
            w.extend_from_slice(&enc_smem(0x03, 24, 4 / 2, 0x7D, off, false, false));
        }
    }
    let merge_store = w.len() * 4;
    for br in brs {
        w[br] = enc_sopp(0x02, branch_simm(br * 4, merge_store));
    }
    // image_store (op=0x08) v[4:7], v[0:1], s[24:31]
    w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 24 / 4, 0));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings for 3-arm load + 4-arm store: {:?}",
        out.bindings
    );
    for off in [0x20u32, 0x40, 0x60] {
        assert!(has_binding(
            &out,
            "texture_2d",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off
            }
        ));
    }
    for off in [0x80u32, 0xA0, 0xC0, 0xE0] {
        assert!(has_binding(
            &out,
            "storage-texture",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off
            }
        ));
    }
    assert!(
        out.wgsl.contains("switch"),
        "expected BoundedIndexed switch dispatch in WGSL:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 3. Multi-arm MUBUF store/atomic & MTBUF load -> BoundedIndexed / TwoWayChoice
// ---------------------------------------------------------------------------

#[test]
fn multi_arm_storage_buf_store_atomic_and_mtbuf_load_dispatch() {
    let mut w = Vec::new();
    // (a) 3-arm MUBUF buffer_store_dword into s[16:19] from s[4:5]+{0x20, 0x40, 0x60}
    let mut brs = Vec::new();
    for (idx, off) in [0x20i32, 0x40, 0x60].into_iter().enumerate() {
        if idx < 2 {
            w.push(enc_sopc(0x06, 6, 128 + idx as u8));
            let cbr = w.len();
            w.push(0);
            w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, off, false, false));
            let br = w.len();
            w.push(0);
            let next = w.len() * 4;
            w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, next));
            brs.push(br);
        } else {
            w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, off, false, false));
        }
    }
    let merge_a = w.len() * 4;
    for br in brs {
        w[br] = enc_sopp(0x02, branch_simm(br * 4, merge_a));
    }
    w.extend_from_slice(&enc_mubuf(0x1C, 0, false, false, false, 0, 1, 16 / 4, 128));

    // (b) 3-arm MTBUF read-only tbuffer_load_format_x (op=0) on s[20:23] from s[4:5]+{0x80, 0xA0, 0xC0}
    let mut brs_b = Vec::new();
    for (idx, off) in [0x80i32, 0xA0, 0xC0].into_iter().enumerate() {
        if idx < 2 {
            w.push(enc_sopc(0x06, 7, 128 + idx as u8));
            let cbr = w.len();
            w.push(0);
            w.extend_from_slice(&enc_smem(0x02, 20, 4 / 2, 0x7D, off, false, false));
            let br = w.len();
            w.push(0);
            let next = w.len() * 4;
            w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, next));
            brs_b.push(br);
        } else {
            w.extend_from_slice(&enc_smem(0x02, 20, 4 / 2, 0x7D, off, false, false));
        }
    }
    let merge_b = w.len() * 4;
    for br in brs_b {
        w[br] = enc_sopp(0x02, branch_simm(br * 4, merge_b));
    }
    w.extend_from_slice(&enc_mtbuf(0x00, 0x04, 0, false, false, 0, 2, 20 / 4, 128));

    // (c) 2-arm CBV-indexed heap MUBUF atomic (buffer_atomic_add op=0x32)
    // Load root CBV V# from s[4:5]+0 into s[28:31], then load two indices s12 (off 0x10) & s13 (off 0x20)
    w.extend_from_slice(&enc_smem(0x02, 28, 4 / 2, 0x7D, 0, false, false));
    w.extend_from_slice(&enc_smem(0x08, 12, 28 / 2, 0x7D, 0x10, false, false));
    w.extend_from_slice(&enc_smem(0x08, 13, 28 / 2, 0x7D, 0x20, false, false));
    w.push(enc_sop2(0x1E, 12, 12, 128 + 5)); // s12 <<= 5
    w.push(enc_sop2(0x1E, 13, 13, 128 + 5)); // s13 <<= 5
    w.push(enc_sopc(0x06, 8, 128));
    let cbr_c = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x02, 24, 10 / 2, 12, 0, false, false)); // heap base s[10:11] + s12
    let br_c = w.len();
    w.push(0);
    let else_c = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x02, 24, 10 / 2, 13, 0, false, false)); // heap base s[10:11] + s13
    let merge_c = w.len() * 4;
    w[cbr_c] = enc_sopp(0x04, branch_simm(cbr_c * 4, else_c));
    w[br_c] = enc_sopp(0x02, branch_simm(br_c * 4, merge_c));
    w.extend_from_slice(&enc_mubuf(0x32, 0, false, false, false, 0, 2, 24 / 4, 128));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings: {:?}",
        out.bindings
    );
    for off in [0x20u32, 0x40, 0x60] {
        assert!(has_binding(
            &out,
            "storage",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off
            }
        ));
    }
    for off in [0x80u32, 0xA0, 0xC0] {
        assert!(has_binding(
            &out,
            "read-only-storage",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off
            }
        ));
    }
    for cbv_off in [0x10u32, 0x20] {
        assert!(has_binding(
            &out,
            "storage",
            WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0
                },
                byte_offset: cbv_off,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: None,
            })
        ));
    }
}

// ---------------------------------------------------------------------------
// 4. `s_cselect_b64` selecting between two pre-loaded T# descriptors
// ---------------------------------------------------------------------------

#[test]
fn cselect_b64_two_way_descriptor_select_for_image_sample_and_store() {
    let mut w = Vec::new();
    // Sampler s[40:43] from s[4:5]+0x100
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));
    // Pre-load T#0 (0x20) into s[16:23] and T#1 (0x40) into s[24:31]
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    w.extend_from_slice(&enc_smem(0x03, 24, 4 / 2, 0x7D, 0x40, false, false));
    // Select into s[32:39] via four s_cselect_b64 (op=0x0B) under same SCC
    w.push(enc_sopc(0x06, 6, 128));
    for k in [0u8, 2, 4, 6] {
        w.push(enc_sop2(0x0B, 32 + k, 16 + k, 24 + k));
    }
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 32 / 4, 40 / 4));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings for s_cselect_b64 T#: {:?}",
        out.bindings
    );
    assert!(
        has_binding(
            &out,
            "texture_2d",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x20
            }
        ),
        "expected Table(4, 0x20), got: {:?}\nWGSL:\n{}",
        out.bindings,
        out.wgsl
    );
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x40
        }
    ));
    assert!(
        !out.bindings.iter().any(|b| b.kind == "uniform"),
        "must not leak bogus RootDescriptor uniform: {:?}",
        out.bindings
    );
}

// ---------------------------------------------------------------------------
// 5. Shared `s_load_dwordx8` over CFG-joined table pointers & scaled offsets
// ---------------------------------------------------------------------------

#[test]
fn shared_sload_over_cfg_joined_table_ptrs_and_heap_offsets() {
    let mut w = Vec::new();
    // Sampler s[40:43] from s[4:5]+0x100
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));

    // (a) if/else computes s12 = s4 + 0x20 vs s12 = s4 + 0x40 (s13 = s5), then shared s_load_dwordx8
    w.push(enc_sop1(0x03, 13, 5)); // s13 = s5
    w.push(enc_sopc(0x06, 6, 128));
    let cbr_a = w.len();
    w.push(0);
    w.push(enc_sop2(0x00, 12, 4, 128 + 32)); // s12 = s4 + 0x20
    let br_a = w.len();
    w.push(0);
    let else_a = w.len() * 4;
    w.push(enc_sop2(0x00, 12, 4, 128 + 64)); // s12 = s4 + 0x40
    let merge_a = w.len() * 4;
    w[cbr_a] = enc_sopp(0x04, branch_simm(cbr_a * 4, else_a));
    w[br_a] = enc_sopp(0x02, branch_simm(br_a * 4, merge_a));
    w.extend_from_slice(&enc_smem(0x03, 16, 12 / 2, 0x7D, 0, false, false));
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));

    // (b) if/else computes s14 = s7 << 5 vs s14 = s8 << 5, then s_add_u32 s24, s10, s14 + shared s_load_dwordx8
    w.push(enc_sop1(0x03, 25, 11)); // s25 = s11
    w.push(enc_sopc(0x06, 6, 128));
    let cbr_b = w.len();
    w.push(0);
    w.push(enc_sop2(0x1E, 14, 7, 128 + 5)); // s14 = s7 << 5
    let br_b = w.len();
    w.push(0);
    let else_b = w.len() * 4;
    w.push(enc_sop2(0x1E, 14, 8, 128 + 5)); // s14 = s8 << 5
    let merge_b = w.len() * 4;
    w[cbr_b] = enc_sopp(0x04, branch_simm(cbr_b * 4, else_b));
    w[br_b] = enc_sopp(0x02, branch_simm(br_b * 4, merge_b));
    w.push(enc_sop2(0x00, 24, 10, 14)); // s24 = heap_base(s10) + OffsetChoice(s14)
    w.extend_from_slice(&enc_smem(0x03, 32, 24 / 2, 0x7D, 0, false, false));
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 32 / 4, 0));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings for shared s_load choices: {:?}",
        out.bindings
    );
    assert!(
        has_binding(
            &out,
            "texture_2d",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x20
            }
        ),
        "expected Table(4, 0x20), got: {:?}\nWGSL:\n{}",
        out.bindings,
        out.wgsl
    );
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x40
        }
    ));
    for idx_sgpr in [7u32, 8] {
        assert!(has_binding(
            &out,
            "texture_2d",
            WgslBindingSource::ResourceHeap {
                base_user_sgpr: 10,
                stride: 32,
                index_user_sgpr: idx_sgpr,
                index_shift: 5,
            }
        ));
    }
}

// ---------------------------------------------------------------------------
// 6. Canonical equivalent origins across CFG branches & `s_cselect_b32`
// ---------------------------------------------------------------------------

#[test]
fn canonical_equivalent_origins_join_to_single_binding() {
    let mut w = Vec::new();
    // (a) Branch A: s_lshl_b32 s12, s6, 5; Branch B: s_mul_i32 s12, s6, 32 -> same ResourceHeap!
    w.push(enc_sopc(0x06, 7, 128));
    let cbr_a = w.len();
    w.push(0);
    w.push(enc_sop2(0x1E, 12, 6, 128 + 5)); // s_lshl_b32 s12, s6, 5
    let br_a = w.len();
    w.push(0);
    let else_a = w.len() * 4;
    w.push(enc_sop2(0x26, 12, 6, 128 + 32)); // s_mul_i32 s12, s6, 32
    let merge_a = w.len() * 4;
    w[cbr_a] = enc_sopp(0x04, branch_simm(cbr_a * 4, else_a));
    w[br_a] = enc_sopp(0x02, branch_simm(br_a * 4, merge_a));
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 12, 0, false, false));
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 16 / 4, 0));

    // (b) Branch A: s_lshr_b32 s14, s14, 16 (mask = u32::MAX); Branch B: s_bfe_u32 s14, s14, 0x0010_0010 (mask = 0xFFFF)
    // Load CBV V# from s[4:5]+0 into s[28:31], load dword at off 0x10 into s14
    w.extend_from_slice(&enc_smem(0x02, 28, 4 / 2, 0x7D, 0, false, false));
    w.extend_from_slice(&enc_smem(0x08, 14, 28 / 2, 0x7D, 0x10, false, false));
    w.push(enc_sopc(0x06, 7, 128));
    let cbr_b = w.len();
    w.push(0);
    w.push(enc_sop2(0x20, 14, 14, 128 + 16)); // s_lshr_b32 s14, s14, 16
    let br_b = w.len();
    w.push(0);
    let else_b = w.len() * 4;
    w.push(enc_sop2(0x27, 14, 14, 255)); // s_bfe_u32 s14, s14, lit(0x0010_0010)
    w.push(0x0010_0010);
    let merge_b = w.len() * 4;
    w[cbr_b] = enc_sopp(0x04, branch_simm(cbr_b * 4, else_b));
    w[br_b] = enc_sopp(0x02, branch_simm(br_b * 4, merge_b));
    w.push(enc_sop2(0x1E, 14, 14, 128 + 5)); // s14 <<= 5
    w.extend_from_slice(&enc_smem(0x03, 32, 8 / 2, 14, 0, false, false));
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 32 / 4, 0));

    // (c) `s_cselect_b32` over `s_lshl_b32 s9, 5` vs `s_mul_i32 s9, 32` -> single ResourceHeap
    w.push(enc_sop2(0x1E, 44, 9, 128 + 5));
    w.push(enc_sop2(0x26, 45, 9, 128 + 32));
    w.push(enc_sopc(0x06, 7, 128));
    w.push(enc_sop2(0x0A, 46, 44, 45)); // s_cselect_b32 s46, s44, s45
    w.extend_from_slice(&enc_smem(0x03, 48, 10 / 2, 46, 0, false, false));
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 12, 48 / 4, 0));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings for canonical equivalent origins: {:?}",
        out.bindings
    );
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::ResourceHeap {
            base_user_sgpr: 4,
            stride: 32,
            index_user_sgpr: 6,
            index_shift: 5,
        }
    ));
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::ResourceHeap {
            base_user_sgpr: 10,
            stride: 32,
            index_user_sgpr: 9,
            index_shift: 5,
        }
    ));
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0
            },
            byte_offset: 0x10,
            shift: 5,
            bit_offset: 16,
            mask: 0xFFFF,
            stride: 32,
            index_offset: None,
        })
    ));
}

// ---------------------------------------------------------------------------
// 7. `EXEC == 0` dead bypass guard pruning at merge blocks
// ---------------------------------------------------------------------------

#[test]
fn exec_zero_dead_bypass_guard_prunes_stale_origin_conflict() {
    let mut w = Vec::new();
    // Static sampler s[40:43] from s[4:5]+0x100
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));
    // Pre-seed s[16:23] with a STALE non-zero constant (0x1234) so naive join with Table(s4, 0x60) conflicts!
    for r in 16..24u8 {
        w.push(enc_sop1(0x03, r, 255));
        w.push(0x1234);
    }
    // Produce a dynamic non-constant vcc_lo via `v_cmp_eq_u32 vcc_lo, v0, 0` (VOPC op=0xC2)
    w.push((0b0111_1100u32 << 25) | (0xC2u32 << 17) | (0u32 << 9) | 128u32);
    // Narrow exec and skip load if exec == 0
    w.push(enc_sop1(0x3C, 12, 106)); // s_and_saveexec_b32 s12, vcc_lo
    let cbr_skip = w.len();
    w.push(0); // s_cbranch_execz MERGE
    // Active block (exec != 0): load T# from Table(s4, 0x60) into s[16:23]
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x60, false, false));
    let merge_off = w.len() * 4;
    w[cbr_skip] = enc_sopp(0x08, branch_simm(cbr_skip * 4, merge_off)); // s_cbranch_execz
    // MERGE: exec is NOT restored before `s_cbranch_execz EXIT` -> bypass edge ALWAYS jumps to EXIT!
    let cbr_exit = w.len();
    w.push(0); // s_cbranch_execz EXIT
    // Fallthrough (ONLY reachable when active block ran!): sample using s[16:23]
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
    let exit_off = w.len() * 4;
    w[cbr_exit] = enc_sopp(0x08, branch_simm(cbr_exit * 4, exit_off));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected EXEC==0 bypass edge to be pruned cleanly: {:?}",
        out.bindings
    );
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x60
        }
    ));
}

// ---------------------------------------------------------------------------
// 8. Null/Zero sentinel join & conditional override `if (cond) { load_alt(); }`
// ---------------------------------------------------------------------------

#[test]
fn null_zero_sentinel_and_conditional_override_resolve_cleanly() {
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));

    // (a) if (s6 == 0) zero-init s[16:23] else load Table(s4, 0x20) -> single Table(s4, 0x20)
    w.push(enc_sopc(0x06, 6, 128));
    let cbr_a = w.len();
    w.push(0);
    for r in 16..24u8 {
        w.push(enc_sop1(0x03, r, 128)); // s_mov_b32 s[r], 0
    }
    let br_a = w.len();
    w.push(0);
    let else_a = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    let merge_a = w.len() * 4;
    w[cbr_a] = enc_sopp(0x04, branch_simm(cbr_a * 4, else_a));
    w[br_a] = enc_sopp(0x02, branch_simm(br_a * 4, merge_a));
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));

    // (b) Default load Table(s4, 0x40) into s[24:31]; if (s7 != 0) overwrite with Table(s4, 0x60)
    w.extend_from_slice(&enc_smem(0x03, 24, 4 / 2, 0x7D, 0x40, false, false));
    w.push(enc_sopc(0x06, 7, 128));
    let cbr_b = w.len();
    w.push(0); // s_cbranch_scc1 MERGE_B
    w.extend_from_slice(&enc_smem(0x03, 24, 4 / 2, 0x7D, 0x60, false, false));
    let merge_b = w.len() * 4;
    w[cbr_b] = enc_sopp(0x05, branch_simm(cbr_b * 4, merge_b));
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 8, 24 / 4, 40 / 4));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_validated(&w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings: {:?}",
        out.bindings
    );
    for off in [0x20u32, 0x40, 0x60] {
        assert!(has_binding(
            &out,
            "texture_2d",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: off
            }
        ));
    }
}

// ---------------------------------------------------------------------------
// 9. Negative soundness guards: NEVER silently pick wrong arm or unsound def!
// ---------------------------------------------------------------------------

#[test]
fn negative_soundness_guards_preserve_unresolved_cfg_join_conflict() {
    // (a) Pre-loaded cross-register conditional move MUST NOT emit bogus ByDefInst
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));
        w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false)); // def_0 -> s[16:23]
        w.extend_from_slice(&enc_smem(0x03, 24, 4 / 2, 0x7D, 0x40, false, false)); // def_1 -> s[24:31] unconditionally!
        w.push(enc_sopc(0x06, 6, 128));
        let cbr = w.len();
        w.push(0);
        for k in [0u8, 2, 4, 6] {
            w.push(enc_sop1(0x04, 16 + k, 24 + k)); // s_mov_b64 s[16+k], s[24+k]
        }
        let merge = w.len() * 4;
        w[cbr] = enc_sopp(0x05, branch_simm(cbr * 4, merge));
        w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute_validated(&w);
        let unres = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d" && b.source.is_none())
            .expect("cross-register pre-load conditional copy must stay unresolved");
        assert_eq!(unres.unresolved_reason, Some("cfg_join_conflict"));
    }

    // (b) 3 distinct textures on `image_sample_lz` (only 2-way sample dispatch exists) -> unresolved
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));
        let mut brs = Vec::new();
        for (idx, off) in [0x20i32, 0x40, 0x60].into_iter().enumerate() {
            if idx < 2 {
                w.push(enc_sopc(0x06, 6, 128 + idx as u8));
                let cbr = w.len();
                w.push(0);
                w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, off, false, false));
                let br = w.len();
                w.push(0);
                let next = w.len() * 4;
                w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, next));
                brs.push(br);
            } else {
                w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, off, false, false));
            }
        }
        let merge = w.len() * 4;
        for br in brs {
            w[br] = enc_sopp(0x02, branch_simm(br * 4, merge));
        }
        w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute_validated(&w);
        let unres = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d" && b.source.is_none())
            .expect("3-arm image_sample_lz must stay unresolved");
        assert_eq!(unres.unresolved_reason, Some("cfg_join_conflict"));
    }

    // (c) 9 distinct storage textures (> MAX_ORIGIN_CHOICE_ARMS = 8) -> MUST NOT truncate
    {
        let mut w = Vec::new();
        let mut brs = Vec::new();
        for idx in 0..9i32 {
            let off = (idx + 1) * 0x20;
            if idx < 8 {
                w.push(enc_sopc(0x06, 6, 128 + idx as u8));
                let cbr = w.len();
                w.push(0);
                w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, off, false, false));
                let br = w.len();
                w.push(0);
                let next = w.len() * 4;
                w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, next));
                brs.push(br);
            } else {
                w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, off, false, false));
            }
        }
        let merge = w.len() * 4;
        for br in brs {
            w[br] = enc_sopp(0x02, branch_simm(br * 4, merge));
        }
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 16 / 4, 0));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute_validated(&w);
        let unres = out
            .bindings
            .iter()
            .find(|b| b.kind == "storage-texture" && b.source.is_none())
            .expect("9-arm image_store (>8 cap) must stay unresolved");
        assert_eq!(unres.unresolved_reason, Some("cfg_join_conflict"));
    }

    // (d) 1 valid arm + 1 clobbered/unknown arm -> MUST NOT silently drop unknown arm
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));
        w.push(enc_sopc(0x06, 6, 128));
        let cbr = w.len();
        w.push(0);
        w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
        let br = w.len();
        w.push(0);
        let else_off = w.len() * 4;
        // Load from untracked system s[0:1] -> RawTableDesc (unknown ptr!)
        w.extend_from_slice(&enc_smem(0x03, 16, 0, 0x7D, 0, false, false));
        let merge = w.len() * 4;
        w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, else_off));
        w[br] = enc_sopp(0x02, branch_simm(br * 4, merge));
        w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute_validated(&w);
        assert!(
            out.bindings.iter().any(|b| b.kind == "texture_2d" && b.source.is_none()),
            "valid arm + unknown-ptr arm must stay unresolved: {:?}",
            out.bindings
        );
    }

    // (e) 3-way distinct samplers across if/else-if/else -> MUST stay unresolved `cfg_join_conflict`
    // (2-way sampler choice is lowered cleanly via `inst_samp_dispatches`; 3+ distinct arms are not).
    {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
        w.push(enc_sopc(0x06, 6, 128));
        let cbr0 = w.len();
        w.push(0);
        w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100, false, false));
        let br0 = w.len();
        w.push(0);
        let arm1 = w.len() * 4;
        w.push(enc_sopc(0x06, 6, 128 + 1));
        let cbr1 = w.len();
        w.push(0);
        w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x120, false, false));
        let br1 = w.len();
        w.push(0);
        let arm2 = w.len() * 4;
        w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x140, false, false));
        let merge = w.len() * 4;
        w[cbr0] = enc_sopp(0x04, branch_simm(cbr0 * 4, arm1));
        w[br0] = enc_sopp(0x02, branch_simm(br0 * 4, merge));
        w[cbr1] = enc_sopp(0x04, branch_simm(cbr1 * 4, arm2));
        w[br1] = enc_sopp(0x02, branch_simm(br1 * 4, merge));
        w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute_validated(&w);
        let unres = out
            .bindings
            .iter()
            .find(|b| b.kind == "sampler" && b.source.is_none())
            .expect("3-way distinct samplers must stay unresolved");
        assert_eq!(unres.unresolved_reason, Some("cfg_join_conflict"));
    }
}
