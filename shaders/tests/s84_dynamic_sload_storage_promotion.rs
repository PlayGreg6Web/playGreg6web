//! S84 (Refs #663): Promote standalone dynamic-offset `s_buffer_load*` CBVs to bounds-checked
//! `read-only-storage` (`array<u32>`) so record-strided / >256 B dynamic scalar buffer loads
//! never wrap modulo 64 dwords (`& 63u`) and corrupt compute loop bounds.

use std::collections::BTreeSet;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::binding_pack::{
    StageBindingLimitAudit, StageBindingLimits, WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE,
};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource,
    translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1_0111_1101_u32 << 23)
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

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1_0111_1110_u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase_pair: u8,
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
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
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

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrcs: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = (u32::from(vsrcs[3]) << 24)
        | (u32::from(vsrcs[2]) << 16)
        | (u32::from(vsrcs[1]) << 8)
        | u32::from(vsrcs[0]);
    [w0, w1]
}

fn branch_simm(inst_byte_offset: usize, target_byte_offset: usize) -> u16 {
    let delta_bytes = target_byte_offset as isize - (inst_byte_offset as isize + 4);
    assert_eq!(delta_bytes % 4, 0, "branch delta must be dword-aligned");
    (delta_bytes / 4) as i16 as u16
}

fn assert_wgsl_roundtrip_valid(out: &Rdna2WgslOutput) {
    assert!(out.naga_validated, "expected naga_validated:\n{}", out.wgsl);
    let module = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|err| panic!("naga WGSL parse failed:\n{err}\n\nWGSL:\n{}", out.wgsl));
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    let info = validator
        .validate(&module)
        .unwrap_or_else(|err| panic!("naga WGSL validate failed:\n{err}\n\nWGSL:\n{}", out.wgsl));
    let rewritten = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("naga WGSL write_string round-trip should succeed");
    let reparsed = naga::front::wgsl::parse_str(&rewritten)
        .unwrap_or_else(|err| panic!("round-trip WGSL re-parse failed:\n{err}\n\n{rewritten}"));
    let mut revalidator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    revalidator
        .validate(&reparsed)
        .unwrap_or_else(|err| panic!("round-trip WGSL re-validate failed:\n{err}\n\n{rewritten}"));
}

fn assert_unique_binding_names_and_slots(out: &Rdna2WgslOutput) {
    let names: BTreeSet<&str> = out.bindings.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(
        names.len(),
        out.bindings.len(),
        "duplicate binding names emitted: {:?}",
        out.bindings
    );
    let slots: BTreeSet<(u32, u32)> = out.bindings.iter().map(|b| (b.group, b.binding)).collect();
    assert_eq!(
        slots.len(),
        out.bindings.len(),
        "duplicate (group, binding) slots emitted: {:?}",
        out.bindings
    );
}

fn translate_stage(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
    let opts = Rdna2TranslateOptions {
        stage,
        ..Rdna2TranslateOptions::default()
    };
    translate_rdna2_to_wgsl(&words_to_bytes(words), &opts)
        .expect("shader should translate cleanly")
}

#[test]
fn s84_standalone_dynamic_s_buffer_load_record_loop_promotes_to_storage_without_256b_wrap() {
    // Reproduces the #663 compute hang class without any game bytes:
    //   - Standalone descriptor table V# (`Table { user_sgpr: 4, table_byte_offset: 1920 }`)
    //     accessed ONLY by dynamic `s_buffer_load_dwordx4` (NOT shared with any MUBUF op).
    //   - Record stride 228 B (`s_mul_i32 s12, s9, 228`), reading dword 1 masked to 24 bits
    //     as the loop bound for a `!=` loop (`s_cmp_lg_u32` + `s_cbranch_scc1`).
    //   - Inside the loop, `buffer_atomic_add` advances an output UAV counter at `Table { 4, 5920 }`.
    let mut words = Vec::new();
    // s10 = s4, s11 = 0 (table base pointer from user_sgpr 4)
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    // V# standalone record buffer @ table +1920 -> s[16:19] (sbase_pair = 8)
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 1920, false, false));
    // V# output atomic UAV @ table +5920 -> s[20:23] (srsrc = 5)
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 5920, false, false));
    // s12 = s9 * 228 (TGID.x * 228 B record stride -> exceeds 256 B at wg_id.x >= 2)
    words.push(enc_sop2(0x2C, 12, 9, 0xFF)); // s_mul_i32 s12, s9, lit
    words.push(228);
    // s_buffer_load_dwordx4 s[24:27], s[16:19], s12 offset:80
    words.extend_from_slice(&enc_smem(0x0A, 24, 8, 12, 80, false, false));
    // bound = s25 & 0x00FF_FFFF
    words.push(enc_sop2(0x0E, 28, 25, 0xFF)); // s_and_b32 s28, s25, lit
    words.push(0x00FF_FFFF);
    // counter s29 = 0; if bound == 0 skip loop
    words.push(enc_sop1(0x03, 29, 128)); // s_mov_b32 s29, 0
    words.push(enc_sopc(0x06, 28, 128)); // s_cmp_eq_u32 s28, 0
    let skip_branch_idx = words.len();
    words.push(0); // s_cbranch_scc1 L_DONE

    // L_LOOP:
    let loop_byte_off = words.len() * 4;
    words.push(enc_vop1(0x01, 4, 128 + 1)); // v4 = 1
    words.push(enc_vop2(0x1A, 3, 128 + 2, 0)); // v3 = v0 << 2
    // buffer_atomic_add v4, v3, s[20:23], 0 offen glc
    words.extend_from_slice(&enc_mubuf(0x32, 0, true, false, true, 3, 4, 5, 128));
    // s29 += 1; while (s29 != s28) goto L_LOOP
    words.push(enc_sop2(0x00, 29, 29, 128 + 1)); // s_add_u32 s29, s29, 1
    words.push(enc_sopc(0x07, 29, 28)); // s_cmp_lg_u32 s29, s28
    let back_branch_idx = words.len();
    words.push(enc_sopp(0x05, branch_simm(back_branch_idx * 4, loop_byte_off))); // s_cbranch_scc1 L_LOOP

    // L_DONE:
    let done_byte_off = words.len() * 4;
    words[skip_branch_idx] = enc_sopp(0x05, branch_simm(skip_branch_idx * 4, done_byte_off));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_stage(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);

    let promoted = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 1920,
                })
        })
        .unwrap_or_else(|| panic!("expected Table(4, 1920) binding: {:?}", out.bindings));
    assert_eq!(
        promoted.kind, "read-only-storage",
        "standalone dynamic s_buffer_load must promote to read-only-storage: {:?}",
        out.bindings
    );
    assert_eq!(
        promoted.min_binding_size_bytes, None,
        "promoted storage buffer must be runtime-sized (no 256 B minBindingSize): {:?}",
        promoted
    );
    assert_eq!(out.binding_pack.uniform_promoted_to_storage, 1);
    assert!(
        out.wgsl.contains("arrayLength((&cb_buf0") || out.wgsl.contains("arrayLength(&cb_buf0"),
        "expected bounds-checked arrayLength on promoted cb_buf0:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select(0u,"),
        "expected RDNA2 OOB=0 select(0u, ...) on promoted dynamic s_buffer_load:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "promoted dynamic s_buffer_load must NOT wrap at 256 B (64 dwords):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("atomicAdd("),
        "expected buffer_atomic_add lowered to atomicAdd:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);
}

#[test]
fn s84_promoted_slot0_and_static_slot1_keep_unique_names_and_mixed_static_dynamic_works() {
    // Slot 0 (`Table { 4, 0 }`): BOTH static (`offset:0`) AND dynamic (`soffset=s8`, `offset:80`)
    // `s_buffer_load_dword` -> promoted to `cb_buf0` (`read-only-storage`).
    // Slot 1 (`Table { 4, 32 }`): static-only `s_buffer_load_dword` -> stays `cb0` (`uniform`, 16 B).
    // Verifies zero variable-name collision (`cb_buf0` vs `cb0`) and zero 256 B wrap.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    // V# slot 0 @ table +0 -> s[16:19]
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0, false, false));
    // V# slot 1 @ table +32 -> s[20:23]
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 32, false, false));
    // V# output UAV @ table +64 -> s[24:27] (srsrc = 6)
    words.extend_from_slice(&enc_smem(0x02, 24, 5, 0x7D, 64, false, false));

    // Static load from slot 0 (offset 0) -> s8 (dynamic offset for next load)
    words.extend_from_slice(&enc_smem(0x08, 8, 8, 0x7D, 0, false, false));
    // Dynamic load from slot 0 (soffset = s8, offset 80) -> s12
    words.extend_from_slice(&enc_smem(0x08, 12, 8, 8, 80, false, false));
    // Static-only load from slot 1 (offset 0) -> s13
    words.extend_from_slice(&enc_smem(0x08, 13, 10, 0x7D, 0, false, false));

    words.push(enc_sop2(0x00, 14, 12, 13)); // s14 = s12 + s13
    words.push(enc_vop1(0x01, 4, 14));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 6, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);

    let slot0 = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0,
                })
        })
        .expect("slot 0 binding must exist");
    let slot1 = out
        .bindings
        .iter()
        .find(|b| {
            b.source
                == Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 32,
                })
        })
        .expect("slot 1 binding must exist");
    assert_eq!(slot0.kind, "read-only-storage");
    assert_eq!(slot0.name, "cb_buf0");
    assert_eq!(slot0.min_binding_size_bytes, None);
    assert_eq!(slot1.kind, "uniform");
    assert_eq!(slot1.name, "cb0");
    assert_eq!(slot1.min_binding_size_bytes, Some(16));
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "mixed static+dynamic s_buffer_load on promoted cb_buf0 must not wrap at 256 B:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);
}

#[test]
fn s84_shared_compute_uav_with_mixed_static_and_dynamic_s_buffer_load_merges_without_aliasing() {
    // Compute shader where `Table { 4, 2752 }` has a writable `buffer_store_dword` (`uav_buf0`)
    // PLUS both static and dynamic `s_buffer_load_dword`. Merging into `uav_buf0` avoids both
    // the 256 B wrap AND a WebGPU `uniform` + `read_write storage` aliasing conflict.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 2752, false, false));
    words.extend_from_slice(&enc_smem(0x08, 10, 8, 0x7D, 0, false, false)); // static
    words.extend_from_slice(&enc_smem(0x08, 12, 8, 10, 264, false, false)); // dynamic
    words.push(enc_vop1(0x01, 4, 12));
    words.push(enc_vop2(0x1A, 3, 128 + 2, 0));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 3, 4, 4, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert_eq!(
        out.bindings.len(),
        1,
        "shared compute UAV + mixed static/dynamic s_buffer_load must merge into 1 binding: {:?}",
        out.bindings
    );
    assert_eq!(out.bindings[0].kind, "storage");
    assert_eq!(out.binding_pack.cbv_merged_into_storage, 1);
    assert_eq!(out.binding_pack.uniform_promoted_to_storage, 0);
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);
}

#[test]
fn s84_promotion_respects_d3d12_16_storage_buffer_ceiling_and_keeps_root_desc_s_load_uniform() {
    // Part A: 15 live storage buffers + 2 standalone dynamic `s_buffer_load_dword` CBVs.
    // Must promote ONLY 1 CBV (reaching 16 storage buffers) and keep the 2nd as `uniform` so
    // the stage never exceeds `WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE` (16).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    // 2 standalone dynamic `s_buffer_load_dword` CBVs at table +0 and table +32.
    for i in 0..2i32 {
        words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, i * 32, false, false));
        words.extend_from_slice(&enc_smem(0x08, 28 + i as u8, 8, 9, 64, false, false));
    }
    words.push(enc_sop2(0x00, 30, 28, 29));
    words.push(enc_vop1(0x01, 4, 30));
    // 15 live writable storage buffers at table +0x100..+0x2C0.
    for i in 0..15i32 {
        words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 0x100 + i * 32, false, false));
        words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 5, 128));
    }
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    let limits = StageBindingLimits::webgpu_d3d12();
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&out.bindings, out.rt_arena, false, limits);
    assert!(audit.within_limits(), "stage must stay within D3D12 limits: {audit:?}");
    assert_eq!(
        audit.counts.storage_buffers,
        WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE
    );
    assert_eq!(audit.counts.uniform_buffers, 1);
    assert_eq!(out.binding_pack.uniform_promoted_to_storage, 1);
    assert_wgsl_roundtrip_valid(&out);

    // Part B: Dynamic `s_load_dwordx4` (`has_buffer_load == false`) through a `RootDescriptor`
    // pointer (such as an implicit descriptor-heap pointer) must stay `uniform` so
    // `stage_reflection.cpp`'s sampler-heap tolerance (#2214) is preserved.
    let mut words_sload = Vec::new();
    words_sload.push(enc_sop1(0x03, 18, 7)); // s18 = s7 (root ptr / heap ptr)
    words_sload.push(enc_sop1(0x03, 19, 128));
    words_sload.extend_from_slice(&enc_smem(0x02, 24, 9, 9, 0, false, false)); // s_load_dwordx4 dyn
    words_sload.push(enc_vop1(0x01, 4, 24));
    words_sload.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0, false, false));
    words_sload.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, false, 0, 4, 5, 128));
    words_sload.push(enc_sopp(0x01, 0));

    let out_sload = translate_stage(&words_sload, Rdna2StageOverride::Compute);
    assert_eq!(out_sload.unsupported_op_count, 0, "WGSL:\n{}", out_sload.wgsl);
    assert_unique_binding_names_and_slots(&out_sload);
    let s7_binding = out_sload
        .bindings
        .iter()
        .find(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::RootDescriptor { user_sgpr: 7, .. })
            )
        })
        .unwrap_or_else(|| panic!("expected RootDescriptor(s7): {:?}", out_sload.bindings));
    assert_eq!(
        s7_binding.kind, "uniform",
        "s_load* RootDescriptor (non-buffer-load) must stay uniform: {:?}",
        s7_binding
    );
    assert_wgsl_roundtrip_valid(&out_sload);
}

#[test]
fn s84_reflected_fragment_dynamic_s_buffer_load_promotes_to_storage_without_256b_wrap() {
    // Fragment shader with reflected `Table { user_sgpr: 16, table_byte_offset: 64 }` accessed via
    // dynamic `s_buffer_load_dword` -> promotes cleanly to `read-only-storage` (valid in fragment
    // stage in WebGPU) with `arrayLength` bounds checking and zero 256 B wrap.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 16)); // s10 = s16 (graphics user_sgpr 16)
    words.push(enc_sop1(0x03, 11, 128)); // s11 = 0
    words.extend_from_slice(&enc_smem(0x02, 20, 5, 0x7D, 64, false, false)); // V# -> s[20:23]
    words.push(enc_sop1(0x03, 24, 128 + 32)); // s24 = 32
    words.extend_from_slice(&enc_smem(0x08, 12, 10, 24, 300, false, false)); // dynamic s_buffer_load
    words.push(enc_vop1(0x01, 0, 12));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 0, 0, 0]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_stage(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_unique_binding_names_and_slots(&out);
    assert_eq!(out.bindings.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(
        out.bindings[0].kind, "read-only-storage",
        "bindings: {:?}",
        out.bindings
    );
    assert_eq!(out.bindings[0].min_binding_size_bytes, None);
    assert_eq!(
        out.bindings[0].source,
        Some(WgslBindingSource::Table {
            user_sgpr: 16,
            table_byte_offset: 64,
        })
    );
    assert!(
        !out.wgsl.contains("% 64u") && !out.wgsl.contains("& 63u"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out);
}
