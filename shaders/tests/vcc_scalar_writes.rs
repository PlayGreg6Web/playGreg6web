//! Unit & integration tests for Wave32 `vcc_lo` (106) and `vcc_hi` (107) 32-bit scalar writes,
//! `exec_lo <-> vcc_lo/vcc_hi` save/restore control flow, `v_cmp_*` boolean interaction,
//! and Wave64 subgroup-ballot preservation (Refs #663, #2419).

use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl,
};
use playgta6_shaders::wave_emul::WGSL_SUBGROUPS_ENABLE;

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn validate_wgsl_roundtrip(wgsl: &str, caps: Capabilities) {
    let parse_src = if caps.contains(Capabilities::SUBGROUP) {
        wgsl.replacen(WGSL_SUBGROUPS_ENABLE, "", 1)
    } else {
        wgsl.to_string()
    };
    let module = naga::front::wgsl::parse_str(&parse_src).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&parse_src)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    if caps.contains(Capabilities::SUBGROUP) {
        validator
            .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "Naga validation failed (caps={caps:?}):\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&parse_src)
        )
    });
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_mimg(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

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

#[test]
fn wave32_exec_lo_save_restore_via_vcc_lo_preserves_body_and_image_store() {
    // Regression test for P0 3D-world compute shader collapse:
    //   s_mov_b32 vcc_lo, exec_lo
    //   s_mov_b32 exec_lo, vcc_lo
    //   s_cbranch_execz +exit
    //   <compute body + image_store>
    // Previously `store_sgpr_u32(106, ...)` dropped the write, leaving `vcc_lo = 0` ->
    // `exec_mask = 0u` -> unconditional early return -> `ir_opt` deleted the entire body
    // and `image_store` output!
    let mut words = Vec::new();
    // 0: s_mov_b32 vcc_lo, exec_lo (SOP1 op=0x03, sdst=106, ssrc0=126)
    words.push(enc_sop1(0x03, 106, 126));
    // 1: s_mov_b32 exec_lo, vcc_lo (SOP1 op=0x03, sdst=126, ssrc0=106)
    words.push(enc_sop1(0x03, 126, 106));
    // 2: s_cbranch_execz +5 dwords -> jumps over body (5 dwords) to s_endpgm
    words.push(enc_sopp(0x08, 5));
    // Body (5 dwords):
    // 3: v_mov_b32 v4, 1.0 (inline const 242)
    words.push(enc_vop1(0x01, 4, 242));
    // 4: v_mov_b32 v5, 0.5 (inline const 240)
    words.push(enc_vop1(0x01, 5, 240));
    // 5: v_add_f32 v6, v4, v5
    words.push(enc_vop2(0x03, 6, 256 + 4, 5));
    // 6-7: image_store (MIMG op=0x08, dmask=0xF, dim=1 [2D], vaddr=v0, vdata=v4, srsrc=s[8:15])
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 2, 0));
    // 8: s_endpgm
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    for wave_mode in [WaveEmulMode::WorkgroupLds, WaveEmulMode::Subgroups] {
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                wave_emul_mode: wave_mode,
                ..Default::default()
            },
        )
        .expect("translation must succeed");
        assert!(out.naga_validated, "mode={wave_mode:?}:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "mode={wave_mode:?}:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("textureStore("),
            "body and image_store must NOT collapse to early-return no-op (mode={wave_mode:?}):\n{}",
            out.wgsl
        );
        assert!(
            out.bindings.iter().any(|b| b.kind == "storage-texture"),
            "writable storage-texture binding must survive (mode={wave_mode:?}): {:?}",
            out.bindings
        );
        let caps = if out.uses_subgroups {
            BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP
        } else {
            BASELINE_WEBGPU_CAPABILITIES
        };
        validate_wgsl_roundtrip(&out.wgsl, caps);
    }
}

#[test]
fn wave32_vcc_lo_32bit_scalar_alu_and_vcmp_bool_interaction() {
    // Exercises full 32-bit scalar ALU writes to `vcc_lo` (106):
    //   - `s_mul_i32 vcc_lo, s0, 7`
    //   - `s_cselect_b32 vcc_lo, vcc_lo, 99`
    //   - `s_movk_i32 vcc_lo, 0x1234` + `s_cbranch_vccz` (nonzero even value, bit 0 == 0!)
    //   - `v_cmp_gt_u32 vcc_lo, v0, 3` + `v_cndmask_b32` boolean interaction
    //   - `v_readfirstlane_b32 vcc_lo, v1`
    let mut words = Vec::new();
    // 0: s_mov_b32 vcc_lo, 10 (inline const 128 + 10)
    words.push(enc_sop1(0x03, 106, 128 + 10));
    // 1: s_mul_i32 vcc_lo, vcc_lo, 7 -> 70 (0x46, bit 0 == 0!)
    words.push(enc_sop2(0x26, 106, 106, 128 + 7));
    // 2: s_cmp_eq_u32 s0, 0 -> sets SCC dynamically from workgroup_id.x
    words.push(enc_sopc(0x00, 0, 128));
    // 3: s_cselect_b32 vcc_lo, vcc_lo, 99 -> selects 70u or 99u into vcc_lo
    words.push(enc_sop2(0x0A, 106, 106, 0xFF));
    words.push(99);
    // 5: v_add_nc_u32 v2, vcc_lo, v0 -> observes full 32-bit vcc_lo (70u or 99u)
    words.push(enc_vop2(0x25, 2, 106, 0));
    // 6: s_movk_i32 vcc_lo, 0x0010 (16: bit 0 is 0, full u32 is nonzero!)
    words.push(enc_sopk(0x00, 106, 0x0010));
    // 7: s_cbranch_vccz +2 -> MUST NOT be taken because vcc_lo == 16u != 0u!
    words.push(enc_sopp(0x06, 2));
    // 8-9: v_add_nc_u32 v2, 0x5555, v2 (literal -> 2 dwords)
    words.push(enc_vop2(0x25, 2, 0xFF, 2));
    words.push(0x5555);
    // 10: v_cmp_gt_u32 vcc_lo, v0, 3 (VOPC 0xC4: src0 = v0 = 256, vsrc1 = ... wait: VOPC src0 is 9-bit, vsrc1 is VGPR!)
    // Use v_cmp_lt_u32 vcc_lo, 3, v0 (VOPC op 0xC1: 3 < v0, i.e. v0 > 3)
    words.push(enc_vopc(0xC1, 128 + 3, 0));
    // 11: v_cndmask_b32 v3, v2, v0, vcc (reads lane bit of vcc)
    words.push(enc_vop2(0x01, 3, 256 + 2, 0));
    // 12: v_readfirstlane_b32 vcc_lo, v3
    words.push(enc_vop1(0x02, 106, 256 + 3));
    // 13: v_add_nc_u32 v4, vcc_lo, v3
    words.push(enc_vop2(0x25, 4, 106, 3));
    // 14-15: buffer_store_dword v4, v0, s[4:7], 0 offen
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 4, 1, 128));
    // 16: s_endpgm
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("vcc_lo 32-bit scalar ALU + v_cmp interaction must succeed");

    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    // Full 32-bit constants 70u (10 * 7) and 99u must survive (not truncated to 0u/1u)!
    assert!(
        out.wgsl.contains("70u") && out.wgsl.contains("99u"),
        "expected full 32-bit vcc_lo values 70u and 99u in WGSL:\n{}",
        out.wgsl
    );
    // `s_movk_i32 vcc_lo, 0x0010` followed by `s_cbranch_vccz` must NOT take the branch,
    // so `0x5555` (`21845u`) must survive!
    assert!(
        out.wgsl.contains("21845u"),
        "expected s_cbranch_vccz on vcc_lo=16u not to skip 0x5555 add:\n{}",
        out.wgsl
    );
    // Must not declare out-of-range `var s_106`
    assert!(!out.wgsl.contains("var s_106"), "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);
}

#[test]
fn wave32_vcc_hi_as_general_purpose_32bit_sgpr_and_saveexec() {
    // Exercises `vcc_hi` (107) in Wave32 as a full 32-bit GP SGPR:
    //   - `s_mov_b32 vcc_hi, 0xABCD1234`
    //   - `s_xor_b32 vcc_hi, vcc_hi, 0x00FF00FF`
    //   - `s_bfe_u32 vcc_hi, vcc_hi, (8 << 16) | 8` (extract bits [15:8])
    //   - `s_max_u32 vcc_hi, vcc_hi, s0`
    //   - `s_and_saveexec_b32 vcc_hi, vcc_lo` -> body -> `s_or_b32 exec_lo, exec_lo, vcc_hi`
    //   - `s_cbranch_execz +exit` -> `image_store`
    let mut words = Vec::new();
    // 0-1: s_mov_b32 vcc_hi, 0xABCD1234
    words.push(enc_sop1(0x03, 107, 0xFF));
    words.push(0xABCD_1234);
    // 2-3: s_xor_b32 vcc_hi, vcc_hi, 0x00FF00FF -> 0xAB32_12CB
    words.push(enc_sop2(0x12, 107, 107, 0xFF));
    words.push(0x00FF_00FF);
    // 4-5: s_bfe_u32 vcc_hi, vcc_hi, 0x0008_0008 -> bits [15:8] of 0xAB32_12CB = 0x12 (18u)
    words.push(enc_sop2(0x27, 107, 107, 0xFF));
    words.push(0x0008_0008);
    // 6: s_max_u32 vcc_hi, vcc_hi, s0 -> max(18u, wg_id.x)
    words.push(enc_sop2(0x09, 107, 107, 0));
    // 7: v_add_nc_u32 v4, vcc_hi, v0 -> captures GP SGPR result from vcc_hi
    words.push(enc_vop2(0x25, 4, 107, 0));
    // 8: v_cmp_gt_u32 vcc_lo, 5, v0 -> VOPC lt_u32 5 < v0 (op 0xC1)
    words.push(enc_vopc(0xC1, 128 + 5, 0));
    // 9: s_and_saveexec_b32 vcc_hi, vcc_lo (SOP1 op=0x3C, sdst=107, ssrc0=106)
    words.push(enc_sop1(0x3C, 107, 106));
    // 10: s_or_b32 exec_lo, exec_lo, vcc_hi (restores exec_lo from vcc_hi!)
    words.push(enc_sop2(0x10, 126, 126, 107));
    // 11: s_cbranch_execz +2 -> MUST NOT unconditionally skip image_store!
    words.push(enc_sopp(0x08, 2));
    // 12-13: image_store (MIMG op=0x08, dmask=0xF, dim=1, vaddr=v0, vdata=v4, srsrc=s[8:15])
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 2, 0));
    // 14: s_endpgm
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    for wave_mode in [WaveEmulMode::WorkgroupLds, WaveEmulMode::Subgroups] {
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                wave_emul_mode: wave_mode,
                ..Default::default()
            },
        )
        .expect("vcc_hi GP SGPR + saveexec translation must succeed");
        assert!(out.naga_validated, "mode={wave_mode:?}:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "mode={wave_mode:?}:\n{}", out.wgsl);
        // `0xABCD1234 ^ 0x00FF00FF = 0xAB3212CB`, BFE[15:8] = 0x12 = 18u.
        assert!(
            out.wgsl.contains("18u"),
            "expected folded vcc_hi BFE result 18u (mode={wave_mode:?}):\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureStore("),
            "exec_lo restored from vcc_hi must keep image_store live (mode={wave_mode:?}):\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("var s_107"),
            "vcc_hi must use dedicated local, not out-of-range s_107:\n{}",
            out.wgsl
        );
        let caps = if out.uses_subgroups {
            BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP
        } else {
            BASELINE_WEBGPU_CAPABILITIES
        };
        validate_wgsl_roundtrip(&out.wgsl, caps);
    }
}

#[test]
fn wave64_subgroups_ballot_mode_preserves_vcc_lo_and_vcc_hi_ballot_halves() {
    // Pure Wave64 compute shader (signaled by `s_and_b64 vcc, vcc, exec` + `s_bcnt1_i32_b64`):
    // In `WaveEmulMode::Subgroups`, reading `vcc_lo` (106) and `vcc_hi` (107) MUST continue
    // to emit `subgroupBallot(vcc).x` and `subgroupBallot(vcc).y`!
    let mut words = Vec::new();
    // 0: v_cmp_lt_u32 vcc, 3, v0 (VOPC op 0xC1)
    words.push(enc_vopc(0xC1, 128 + 3, 0));
    // 1: s_and_b64 vcc, vcc, exec (SOP2 0x0F -> marks program as Wave64)
    words.push(enc_sop2(0x0F, 106, 106, 126));
    // 2: s_mov_b32 s8, vcc_lo -> reads subgroupBallot(vcc).x
    words.push(enc_sop1(0x03, 8, 106));
    // 3: s_mov_b32 s9, vcc_hi -> reads subgroupBallot(vcc).y
    words.push(enc_sop1(0x03, 9, 107));
    // 4: s_bcnt1_i32_b64 s10, vcc -> reads pair (ballot.x, ballot.y)
    words.push(enc_sop1(0x10, 10, 106));
    // 5-7: combine s8 + s9 + s10 into v2 and store to buffer
    words.push(enc_sop2(0x00, 11, 8, 9));
    words.push(enc_sop2(0x00, 11, 11, 10));
    words.push(enc_vop2(0x25, 2, 11, 0));
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 2, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let sg_out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::Subgroups,
            ..Default::default()
        },
    )
    .expect("Wave64 subgroups ballot translation must succeed");

    assert!(sg_out.naga_validated, "WGSL:\n{}", sg_out.wgsl);
    assert!(sg_out.uses_subgroups, "WGSL:\n{}", sg_out.wgsl);
    assert!(
        sg_out.wgsl.contains("subgroupBallot("),
        "Wave64 subgroups mode must preserve subgroupBallot for vcc_lo/vcc_hi:\n{}",
        sg_out.wgsl
    );
    assert!(
        sg_out.wgsl.contains(".x") && sg_out.wgsl.contains(".y"),
        "Wave64 subgroups mode must read both .x (vcc_lo) and .y (vcc_hi) ballot halves:\n{}",
        sg_out.wgsl
    );
    validate_wgsl_roundtrip(
        &sg_out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
    );

    // Also verify default WorkgroupLds mode stays baseline-valid with zero subgroup ops.
    let lds_out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            ..Default::default()
        },
    )
    .expect("Wave64 WorkgroupLds translation must succeed");
    assert!(lds_out.naga_validated, "WGSL:\n{}", lds_out.wgsl);
    assert!(!lds_out.uses_subgroups, "WGSL:\n{}", lds_out.wgsl);
    validate_wgsl_roundtrip(&lds_out.wgsl, BASELINE_WEBGPU_CAPABILITIES);
}

#[test]
fn wave32_subgroups_mode_keeps_vcc_lo_ballot_and_vcc_hi_scalar_sgpr_independent() {
    // Wave32 compute shader under `WaveEmulMode::Subgroups` where `vcc_lo` is ONLY written
    // by `v_cmp_*` (so it stays a lazy subgroupBallot predicate!) while `vcc_hi` (107) is
    // independently used as a 32-bit GP SGPR:
    //   - `vcc_lo` read -> `subgroupBallot(vcc).x`
    //   - `vcc_hi` write + read -> full 32-bit GP SGPR (`0xCAFEBABE`, NOT `ballot.y`!)
    let mut words = Vec::new();
    // 0: v_cmp_lt_u32 vcc_lo, 3, v0 (VOPC op 0xC1)
    words.push(enc_vopc(0xC1, 128 + 3, 0));
    // 1: s_and_b32 s8, vcc_lo, exec_lo (Wave32 signal; reads vcc_lo ballot)
    words.push(enc_sop2(0x0E, 8, 106, 126));
    // 2-3: s_mov_b32 vcc_hi, 0xCAFEBABE (GP SGPR write to 107)
    words.push(enc_sop1(0x03, 107, 0xFF));
    words.push(0xCAFE_BABEu32);
    // 4: s_xor_b32 s9, vcc_hi, s8 (reads vcc_hi GP SGPR!)
    words.push(enc_sop2(0x12, 9, 107, 8));
    // 5: v_add_nc_u32 v2, s9, v0
    words.push(enc_vop2(0x25, 2, 9, 0));
    // 6-7: buffer_store_dword v2, v0, s[4:7], 0 offen
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 2, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let sg_out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::Subgroups,
            ..Default::default()
        },
    )
    .expect("Wave32 subgroups + vcc_hi GP SGPR translation must succeed");

    assert!(sg_out.naga_validated, "WGSL:\n{}", sg_out.wgsl);
    assert!(sg_out.uses_subgroups, "WGSL:\n{}", sg_out.wgsl);
    assert!(
        sg_out.wgsl.contains("subgroupBallot("),
        "Wave32 vcc_lo read must still emit subgroupBallot(.x):\n{}",
        sg_out.wgsl
    );
    assert!(
        sg_out.wgsl.contains("3405691582u"), // 0xCAFEBABE
        "Wave32 vcc_hi must retain GP SGPR value 0xCAFEBABE instead of ballot.y:\n{}",
        sg_out.wgsl
    );
    validate_wgsl_roundtrip(
        &sg_out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
    );
}

#[test]
fn wave32_vop3_cmp_and_readlane_targeting_vcc_hi() {
    // Wave32 shader writing `vcc_hi` (107) via `v_cmp_*_e64 vcc_hi, ...` and `v_readlane_b32 vcc_hi, ...`
    // and reading it via `v_cndmask_b32_e64 ..., vcc_hi` and scalar ALU.
    let mut words = Vec::new();
    // 0: s_mov_b32 s2, exec_lo (Wave32 signal)
    words.push(enc_sop1(0x03, 2, 126));
    // 1-2: v_cmp_gt_u32_e64 vcc_hi, v0, 7 (VOP3 0xC4, vdst=107)
    words.extend_from_slice(&enc_vop3(0xC4, 107, 256 + 0, 128 + 7, 0));
    // 3-4: v_cndmask_b32_e64 v2, 11, 22, vcc_hi (VOP3 0x100, src2=107)
    words.extend_from_slice(&enc_vop3(0x100, 2, 128 + 11, 128 + 22, 107));
    // 5-6: v_readlane_b32 vcc_hi, v2, 0 (VOP3 0x360, vdst=107, src0=v2, src1=0)
    words.extend_from_slice(&enc_vop3(0x360, 107, 256 + 2, 128 + 0, 0));
    // 7: v_add_nc_u32 v3, vcc_hi, v2
    words.push(enc_vop2(0x25, 3, 107, 2));
    // 8-9: buffer_store_dword v3, v0, s[4:7], 0 offen
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 3, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("Wave32 VOP3 vcc_hi test must succeed");

    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("11u") && out.wgsl.contains("22u"),
        "v_cndmask_b32_e64 reading vcc_hi must select between 11u and 22u:\n{}",
        out.wgsl
    );
    validate_wgsl_roundtrip(&out.wgsl, BASELINE_WEBGPU_CAPABILITIES);
}

#[test]
fn wave32_vcmp_does_not_clobber_adjacent_sgpr() {
    // Regression: in Wave32 mode, `v_cmp_*` writes a single 32-bit lane-mask SGPR (`s[N]`)
    // and MUST NOT zero `s[N + 1]`. Previously `store_lane_mask` unconditionally stored `0u`
    // into `sd7 + 1`, turning `s_and_b32 s16, s17, s18` into `... & 0u` whenever `v_cmp_* s17`
    // followed `v_cmp_* s18`.
    let mut words = Vec::new();
    // 0: s_mov_b32 s2, exec_lo (Wave32 signal)
    words.push(enc_sop1(0x03, 2, 126));
    // 1-2: v_cmp_le_i32_e64 s18, 0, v0 (VOP3 0x083, vdst=18, src0=0, src1=v0)
    words.extend_from_slice(&enc_vop3(0x83, 18, 128, 256 + 0, 0));
    // 3-4: v_cmp_lt_u32_e64 s17, v0, 16 (VOP3 0x0C1, vdst=17, src0=v0, src1=16)
    //      Must NOT clobber s18!
    words.extend_from_slice(&enc_vop3(0xC1, 17, 256 + 0, 128 + 16, 0));
    // 5: s_and_b32 s16, s17, s18
    words.push(enc_sop2(0x0E, 16, 17, 18));
    // 6-7: v_cndmask_b32_e64 v2, 10, 20, s16
    words.extend_from_slice(&enc_vop3(0x100, 2, 128 + 10, 128 + 20, 16));
    // 8-9: buffer_store_dword v2, v0, s[4:7], 0 offen
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 2, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    for wave_mode in [WaveEmulMode::WorkgroupLds, WaveEmulMode::Subgroups] {
        let out = translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                wave_emul_mode: wave_mode,
                ..Default::default()
            },
        )
        .expect("Wave32 adjacent v_cmp test must translate");
        assert!(out.naga_validated, "mode={wave_mode:?}:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "mode={wave_mode:?}:\n{}", out.wgsl);
        assert!(
            !out.wgsl.contains("& 0u") && !out.wgsl.contains("0u &"),
            "Wave32 v_cmp to s17 must not clobber adjacent s18 to 0u (mode={wave_mode:?}):\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("10u") && out.wgsl.contains("20u"),
            "s17 & s18 predicate must remain live (mode={wave_mode:?}):\n{}",
            out.wgsl
        );
        let caps = if out.uses_subgroups {
            BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP
        } else {
            BASELINE_WEBGPU_CAPABILITIES
        };
        validate_wgsl_roundtrip(&out.wgsl, caps);
    }
}
