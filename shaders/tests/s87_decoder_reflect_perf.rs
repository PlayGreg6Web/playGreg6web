//! S87 — Bit-exactness, determinism, edge-case, and scaling regression tests for the
//! optimized RDNA2 decoder/CFG, DXBC/DXIL reflection/sidecar, SPIR-V->WGSL, and WGPK modules.

use naga::valid::{Capabilities, ValidationFlags, Validator};

use playgta6_shaders::compat::{SanitizeOptions, SpirvStreamError, sanitize_spirv_bytes};
use playgta6_shaders::convert::{
    ConvertOptions, ShaderStage, convert_spirv_bytes, fnv1a_64, format_shader_hash,
    format_wgsl_filename,
};
use playgta6_shaders::dxbc::{DxbcError, parse_dxbc, parse_dxbc_chunks};
use playgta6_shaders::dxil_reflect::{
    D3dShaderVisibility, DescriptorRange, DescriptorRangeType, RootParameter, RootParameterKind,
    RootSignature, RootSignatureVersion, StaticSamplerDesc, build_dxil_reflection_manifest,
    extract_dxil_fallback_reflection, match_dxil_to_root_signature, reflect_dxil_bytes,
    reflect_dxil_bytes_with_options,
};
use playgta6_shaders::pack::{
    PACK_VERSION_V1, PACK_VERSION_V2, PackEntry, PackVersion, ShaderIndexEntry,
    read_pack_canonical, read_pack_toc_canonical, render_shader_index_json, write_json_string,
    write_pack_canonical, write_pack_canonical_versioned,
};
use playgta6_shaders::rdna2::{
    Rdna2Detail, Rdna2Encoding, Rdna2ExportTarget, Rdna2InferredStage, SENDMSG_ID_GS_ALLOC_REQ,
    XBOX_SHADER_PREAMBLE_LEN, XBOX_SHADER_SHORT_PREAMBLE_LEN, analyze_instructions,
    analyze_program, decode_instruction, decode_program, decode_program_limited,
    format_disasm_with_summary, format_sendmsg, mimg_addr_vgpr, to_json, to_json_with_disasm,
};
use playgta6_shaders::rdna2_cfg::{
    ComputeMeshCfgAnalysis, ControlFlowGraph, ExecMaskOp, analyze_compute_mesh_cfg,
    classify_exec_mask_op, emit_wgsl_control_flow, structure_cfg, summarize,
};
use playgta6_shaders::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, WgslBindingInfo, WgslBindingSource,
    WgslVertexInputInfo,
};
use playgta6_shaders::reflect::{
    BindingLayout, BufferBindingType, D3dRegister, EntryPointReflection, LayoutManifest,
    ReflectedBinding, RegisterClass, RegisterConvention, ResourceKind, ShaderReflection,
    SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar, build_layout_manifest,
    reflect_module, reflect_spirv_bytes,
};

// ---------------------------------------------------------------------------
// RDNA2 instruction encoders (little-endian words)
// ---------------------------------------------------------------------------

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: i16) -> u32 {
    (0b1_0111_1111u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16 as u16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1_0111_1110u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1_0111_1101u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16 as u16)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, offset: i32, glc: bool, dlc: bool) -> [u32; 2] {
    let w0 = (0x3Du32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (0x7Du32 << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | (u32::from(src0) & 0x1FF)
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b011_1110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | (u32::from(src0) & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | (u32::from(src0) & 0x1FF)
}

#[allow(clippy::too_many_arguments)]
fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    abs: u8,
    neg: u8,
    clamp: bool,
    omod: u8,
) -> [u32; 2] {
    let w0 = (0x35u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_vop3p(op: u8, vdst: u8, src0: u16, src1: u16, src2: u16, op_sel: u8) -> [u32; 2] {
    let w0 = (0x33u32 << 26)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(op_sel & 0x7) << 11)
        | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_vintrp(op: u8, vdst: u8, attr: u8, chan: u8, vsrc: u8) -> u32 {
    (0x32u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(chan & 0x3) << 8)
        | u32::from(vsrc)
}

#[allow(clippy::too_many_arguments)]
fn enc_exp(
    target: u8,
    en: u8,
    compr: bool,
    done: bool,
    vm: bool,
    v0: u8,
    v1: u8,
    v2: u8,
    v3: u8,
) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(v0)
        | (u32::from(v1) << 8)
        | (u32::from(v2) << 16)
        | (u32::from(v3) << 24);
    [w0, w1]
}

fn enc_mubuf(op: u8, vdata: u8, vaddr: u8, srsrc_quad: u8, offset: u16) -> [u32; 2] {
    let w0 = (0x38u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (1u32 << 13)
        | (1u32 << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (0x80u32 << 24)
        | (u32::from(srsrc_quad & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_mtbuf(op: u8, vdata: u8, vaddr: u8, srsrc_quad: u8, format: u8) -> [u32; 2] {
    let w0 = (0x3Au32 << 26)
        | (u32::from(format & 0x7F) << 19)
        | (u32::from(op & 0x07) << 16)
        | (1u32 << 12);
    let w1 = (0x80u32 << 24)
        | (u32::from(srsrc_quad & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg(
    op: u8,
    vdata: u8,
    vaddr: u8,
    srsrc_quad: u8,
    ssamp_quad: u8,
    dmask: u8,
    dim: u8,
    dwords: u8,
) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | (u32::from(dwords & 0x3) << 1)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(ssamp_quad & 0x1F) << 21)
        | (u32::from(srsrc_quad & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_flat(seg: u8, op: u8, vdst: u8, vaddr: u8, vdata: u8, saddr: u8, offset: i16) -> [u32; 2] {
    let w0 = (0x37u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(seg & 0x3) << 14)
        | (u32::from(offset as u16) & 0x0FFF);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(saddr & 0x7F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_ds(op: u8, vdst: u8, addr: u8, data0: u8, data1: u8, offset0: u8, offset1: u8) -> [u32; 2] {
    let w0 = (0x36u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(offset1) << 8)
        | u32::from(offset0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

// ---------------------------------------------------------------------------
// Synthetic DXBC / RTS0 / RDEF / ISG1 builders
// ---------------------------------------------------------------------------

fn build_dxbc_container(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let header_and_table = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_and_table;
    for (_, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let total_size = cursor as u32;
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[
        0xAB, 0xCD, 0x01, 0x23, 0x45, 0x67, 0x89, 0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32,
        0x10,
    ]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&total_size.to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, payload) in chunks {
        out.extend_from_slice(fourcc);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }
    out
}

fn build_dxil_program_chunk(kind: u16, sm_major: u8, sm_minor: u8) -> Vec<u8> {
    let program_version =
        (u32::from(kind) << 16) | (u32::from(sm_major & 0xF) << 4) | u32::from(sm_minor & 0xF);
    let bitcode = [0x42u8, 0x43, 0xC0, 0xDE, 0x21, 0x0C, 0x00, 0x00];
    let total_bytes = 24 + bitcode.len();
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&program_version.to_le_bytes());
    out.extend_from_slice(&((total_bytes / 4) as u32).to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&0x0001_0006u32.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(&bitcode);
    out
}

fn build_rts0_v1_1_with_overflow() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&2u32.to_le_bytes()); // v1.1
    out.extend_from_slice(&3u32.to_le_bytes()); // num_params
    out.extend_from_slice(&24u32.to_le_bytes()); // params_offset
    out.extend_from_slice(&1u32.to_le_bytes()); // num_static_samplers
    let static_sampler_off_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags

    let p0_data_off = 60u32;
    let p1_data_off = p0_data_off + 12;
    let p2_data_off = p1_data_off + 12;
    out.extend_from_slice(&1u32.to_le_bytes()); // Constants32Bit
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&p0_data_off.to_le_bytes());

    out.extend_from_slice(&3u32.to_le_bytes()); // Root SRV
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&p1_data_off.to_le_bytes());

    out.extend_from_slice(&0u32.to_le_bytes()); // DescriptorTable
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&p2_data_off.to_le_bytes());

    // Param 0 data: b0, space0, 8 dwords
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    // Param 1 data: t0, space0, flags = 0
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    // Param 2 data: 2 ranges
    let ranges_off = (out.len() + 8) as u32;
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&ranges_off.to_le_bytes());

    // Range 0: UAV u0..u1 in space 1
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&u32::MAX.to_le_bytes());

    // Range 1: SRV t2 in overflow space 7
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&7u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&u32::MAX.to_le_bytes());

    // Static sampler: comparison filter, s0, space 0, vis All
    let static_sampler_off = out.len() as u32;
    out[static_sampler_off_pos..static_sampler_off_pos + 4]
        .copy_from_slice(&static_sampler_off.to_le_bytes());
    out.extend_from_slice(&0x95u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0.0f32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0.0f32.to_le_bytes());
    out.extend_from_slice(&16.0f32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

#[allow(clippy::type_complexity)]
fn build_rdef_rd11_chunk(
    program_type: u16,
    cbuffers: &[(&str, u32)],
    resources: &[(&str, u32, u32, u32, u32, u32, u32, u32)],
) -> Vec<u8> {
    let header_len = 60usize;
    let cb_offset = header_len;
    let res_offset = cb_offset + cbuffers.len() * 24;
    let strings_start = res_offset + resources.len() * 40;

    let mut string_pool: Vec<u8> = Vec::new();
    let mut intern = |s: &str| -> u32 {
        let off = (strings_start + string_pool.len()) as u32;
        string_pool.extend_from_slice(s.as_bytes());
        string_pool.push(0);
        off
    };

    let creator_off = intern("dxc-test-s87");
    let cb_name_offs: Vec<u32> = cbuffers.iter().map(|(n, _)| intern(n)).collect();
    let res_name_offs: Vec<u32> = resources.iter().map(|r| intern(r.0)).collect();

    let mut out = Vec::with_capacity(strings_start + string_pool.len());
    out.extend_from_slice(&(cbuffers.len() as u32).to_le_bytes());
    out.extend_from_slice(&(cb_offset as u32).to_le_bytes());
    out.extend_from_slice(&(resources.len() as u32).to_le_bytes());
    out.extend_from_slice(&(res_offset as u32).to_le_bytes());
    out.push(6);
    out.push(6);
    out.extend_from_slice(&program_type.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&creator_off.to_le_bytes());
    out.extend_from_slice(b"RD11");
    out.extend_from_slice(&60u32.to_le_bytes());
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&36u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(out.len(), header_len);

    for (i, (_, size_bytes)) in cbuffers.iter().enumerate() {
        out.extend_from_slice(&cb_name_offs[i].to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&size_bytes.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    for (i, r) in resources.iter().enumerate() {
        out.extend_from_slice(&res_name_offs[i].to_le_bytes());
        out.extend_from_slice(&r.1.to_le_bytes());
        out.extend_from_slice(&r.2.to_le_bytes());
        out.extend_from_slice(&r.3.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&r.4.to_le_bytes());
        out.extend_from_slice(&r.5.to_le_bytes());
        out.extend_from_slice(&r.6.to_le_bytes());
        out.extend_from_slice(&r.7.to_le_bytes());
        out.extend_from_slice(&(i as u32).to_le_bytes());
    }
    out.extend_from_slice(&string_pool);
    out
}

fn build_signature_chunk(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let header_and_elems = 8 + elements.len() * 32;
    let mut strings = Vec::new();
    let mut name_offs = Vec::with_capacity(elements.len());
    for (name, ..) in elements {
        name_offs.push((header_and_elems + strings.len()) as u32);
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
    }
    let mut out = Vec::with_capacity(header_and_elems + strings.len());
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, &(_, sem_idx, sys_val, comp_ty, reg, mask)) in elements.iter().enumerate() {
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&name_offs[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(mask);
        out.push(mask);
        out.extend_from_slice(&[0u8, 0u8]);
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

// ---------------------------------------------------------------------------
// Minimal self-contained SPIR-V binary builder (with NaN, -0.0, INT_MIN, divergent flow)
// ---------------------------------------------------------------------------

struct SpvAsm {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvAsm {
    fn new() -> Self {
        Self {
            words: vec![0x0723_0203, 0x0001_0300, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn op_str(&mut self, opcode: u16, prefix: &[u32], text: &str, suffix: &[u32]) {
        let str_words = encode_spv_string(text);
        let wc = (1 + prefix.len() + str_words.len() + suffix.len()) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(prefix);
        self.words.extend_from_slice(&str_words);
        self.words.extend_from_slice(suffix);
    }

    fn finish(mut self) -> Vec<u8> {
        self.words[3] = self.next_id;
        words_to_bytes(&self.words)
    }
}

fn encode_spv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn build_edge_case_compute_spirv(with_non_semantic: bool) -> Vec<u8> {
    const OP_CAPABILITY: u16 = 17;
    const OP_EXTENSION: u16 = 10;
    const OP_EXT_INST_IMPORT: u16 = 11;
    const OP_EXT_INST: u16 = 12;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_ENTRY_POINT: u16 = 15;
    const OP_EXECUTION_MODE: u16 = 16;
    const OP_TYPE_VOID: u16 = 19;
    const OP_TYPE_BOOL: u16 = 20;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_FLOAT: u16 = 22;
    const OP_TYPE_STRUCT: u16 = 30;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_TYPE_FUNCTION: u16 = 33;
    const OP_CONSTANT: u16 = 43;
    const OP_FUNCTION: u16 = 54;
    const OP_FUNCTION_END: u16 = 56;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_DECORATE: u16 = 71;
    const OP_MEMBER_DECORATE: u16 = 72;
    const OP_BITCAST: u16 = 124;
    const OP_IADD: u16 = 128;
    const OP_FADD: u16 = 129;
    const OP_SLESS_THAN: u16 = 177;
    const OP_SELECTION_MERGE: u16 = 247;
    const OP_LABEL: u16 = 248;
    const OP_BRANCH: u16 = 249;
    const OP_BRANCH_CONDITIONAL: u16 = 250;
    const OP_RETURN: u16 = 253;

    let mut spv = SpvAsm::new();
    let main_id = spv.id();
    let void_ty = spv.id();
    let fn_ty = spv.id();
    let bool_ty = spv.id();
    let u32_ty = spv.id();
    let i32_ty = spv.id();
    let f32_ty = spv.id();
    let ubo_struct_ty = spv.id();
    let ssbo_struct_ty = spv.id();
    let ptr_ubo_struct = spv.id();
    let ptr_ubo_i32 = spv.id();
    let ptr_ssbo_struct = spv.id();
    let ptr_ssbo_f32 = spv.id();
    let ptr_ssbo_i32 = spv.id();
    let ubo_var = spv.id();
    let ssbo_var = spv.id();
    let c_u32_0 = spv.id();
    let c_u32_1 = spv.id();
    let c_u32_nan_bits = spv.id();
    let c_f32_neg_zero = spv.id();
    let c_i32_int_min = spv.id();
    let c_i32_zero = spv.id();
    let non_sem_ext = with_non_semantic.then(|| spv.id());

    spv.op(OP_CAPABILITY, &[1]); // Shader
    if with_non_semantic {
        spv.op_str(OP_EXTENSION, &[], "SPV_KHR_non_semantic_info", &[]);
    }
    if let Some(ext_id) = non_sem_ext {
        spv.op_str(OP_EXT_INST_IMPORT, &[ext_id], "NonSemantic.DebugPrintf", &[]);
    }
    spv.op(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
    spv.op_str(OP_ENTRY_POINT, &[5, main_id], "main", &[]); // GLCompute
    spv.op(OP_EXECUTION_MODE, &[main_id, 17, 8, 4, 1]); // LocalSize 8,4,1

    spv.op(OP_DECORATE, &[ubo_struct_ty, 2]); // Block
    spv.op(OP_MEMBER_DECORATE, &[ubo_struct_ty, 0, 35, 0]);
    spv.op(OP_DECORATE, &[ubo_var, 34, 0]); // DescriptorSet 0
    spv.op(OP_DECORATE, &[ubo_var, 33, 0]); // Binding 0

    spv.op(OP_DECORATE, &[ssbo_struct_ty, 2]); // Block
    spv.op(OP_MEMBER_DECORATE, &[ssbo_struct_ty, 0, 35, 0]);
    spv.op(OP_MEMBER_DECORATE, &[ssbo_struct_ty, 1, 35, 4]);
    spv.op(OP_DECORATE, &[ssbo_var, 34, 0]); // DescriptorSet 0
    spv.op(OP_DECORATE, &[ssbo_var, 33, 1]); // Binding 1

    spv.op(OP_TYPE_VOID, &[void_ty]);
    spv.op(OP_TYPE_FUNCTION, &[fn_ty, void_ty]);
    spv.op(OP_TYPE_BOOL, &[bool_ty]);
    spv.op(OP_TYPE_INT, &[u32_ty, 32, 0]);
    spv.op(OP_TYPE_INT, &[i32_ty, 32, 1]);
    spv.op(OP_TYPE_FLOAT, &[f32_ty, 32]);
    spv.op(OP_TYPE_STRUCT, &[ubo_struct_ty, i32_ty]);
    spv.op(OP_TYPE_STRUCT, &[ssbo_struct_ty, f32_ty, i32_ty]);
    spv.op(OP_TYPE_POINTER, &[ptr_ubo_struct, 2, ubo_struct_ty]);
    spv.op(OP_TYPE_POINTER, &[ptr_ubo_i32, 2, i32_ty]);
    spv.op(OP_TYPE_POINTER, &[ptr_ssbo_struct, 12, ssbo_struct_ty]);
    spv.op(OP_TYPE_POINTER, &[ptr_ssbo_f32, 12, f32_ty]);
    spv.op(OP_TYPE_POINTER, &[ptr_ssbo_i32, 12, i32_ty]);

    spv.op(OP_CONSTANT, &[u32_ty, c_u32_0, 0]);
    spv.op(OP_CONSTANT, &[u32_ty, c_u32_1, 1]);
    spv.op(OP_CONSTANT, &[u32_ty, c_u32_nan_bits, 0x7FC0_0001]); // quiet NaN payload
    spv.op(OP_CONSTANT, &[f32_ty, c_f32_neg_zero, (-0.0f32).to_bits()]); // -0.0
    spv.op(OP_CONSTANT, &[i32_ty, c_i32_int_min, i32::MIN as u32]); // INT_MIN
    spv.op(OP_CONSTANT, &[i32_ty, c_i32_zero, 0]);

    spv.op(OP_VARIABLE, &[ptr_ubo_struct, ubo_var, 2]);
    spv.op(OP_VARIABLE, &[ptr_ssbo_struct, ssbo_var, 12]);

    let entry_lbl = spv.id();
    let then_lbl = spv.id();
    let else_lbl = spv.id();
    let merge_lbl = spv.id();
    let ac_ubo = spv.id();
    let ubo_val = spv.id();
    let cond = spv.id();
    let ac_out_f = spv.id();
    let ac_out_i = spv.id();
    let nan_f32 = spv.id();
    let fsum = spv.id();
    let isum = spv.id();

    spv.op(OP_FUNCTION, &[void_ty, main_id, 0, fn_ty]);
    spv.op(OP_LABEL, &[entry_lbl]);
    if let Some(ext_id) = non_sem_ext {
        let dbg_res = spv.id();
        spv.op(OP_EXT_INST, &[void_ty, dbg_res, ext_id, 1, c_u32_0]);
    }
    spv.op(OP_ACCESS_CHAIN, &[ptr_ubo_i32, ac_ubo, ubo_var, c_u32_0]);
    spv.op(OP_LOAD, &[i32_ty, ubo_val, ac_ubo]);
    spv.op(OP_SLESS_THAN, &[bool_ty, cond, ubo_val, c_i32_zero]);
    spv.op(OP_ACCESS_CHAIN, &[ptr_ssbo_f32, ac_out_f, ssbo_var, c_u32_0]);
    spv.op(OP_ACCESS_CHAIN, &[ptr_ssbo_i32, ac_out_i, ssbo_var, c_u32_1]);
    spv.op(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    spv.op(OP_BRANCH_CONDITIONAL, &[cond, then_lbl, else_lbl]);

    spv.op(OP_LABEL, &[then_lbl]);
    spv.op(OP_BITCAST, &[f32_ty, nan_f32, c_u32_nan_bits]);
    spv.op(OP_FADD, &[f32_ty, fsum, nan_f32, c_f32_neg_zero]);
    spv.op(OP_STORE, &[ac_out_f, fsum]);
    spv.op(OP_BRANCH, &[merge_lbl]);

    spv.op(OP_LABEL, &[else_lbl]);
    spv.op(OP_IADD, &[i32_ty, isum, ubo_val, c_i32_int_min]);
    spv.op(OP_STORE, &[ac_out_i, isum]);
    spv.op(OP_BRANCH, &[merge_lbl]);

    spv.op(OP_LABEL, &[merge_lbl]);
    spv.op(OP_RETURN, &[]);
    spv.op(OP_FUNCTION_END, &[]);
    spv.finish()
}

fn validate_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip parse failed:\n{}\n---\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    Validator::new(ValidationFlags::all(), Capabilities::default())
        .validate(&module)
        .unwrap_or_else(|e| {
            panic!(
                "WGSL round-trip validation failed:\n{}\n---\n{wgsl}",
                e.emit_to_string(wgsl)
            )
        });
}

// ===========================================================================
// 1. RDNA2 Decoder, Operands, Analyzer & Formatter Tests
// ===========================================================================

#[test]
fn rdna2_all_encoding_families_and_edge_literals_bit_exact() {
    let mut words: Vec<u32> = Vec::with_capacity(64);
    // 0: SOP1 with quiet NaN literal 0x7fc00001
    words.push(enc_sop1(0x03, 2, 0xFF));
    words.push(0x7FC0_0001);
    // 1: SOP1 64-bit pair (s_mov_b64 s[4:5], s[0:1])
    words.push(enc_sop1(0x04, 4, 0));
    // 2: SOP2 with -0.0 / INT_MIN literal 0x80000000
    words.push(enc_sop2(0x00, 6, 2, 0xFF));
    words.push(0x8000_0000);
    // 3: SOP2 64-bit (s_and_b64 s[8:9], s[4:5], exec)
    words.push(enc_sop2(0x0F, 8, 4, 126));
    // 4: SOPK with i16::MIN (-32768)
    words.push(enc_sopk(0x00, 10, i16::MIN));
    // 5: SOPC with INT_MIN literal
    words.push(enc_sopc(0x00, 2, 0xFF));
    words.push(0x8000_0000);
    // 6: SMEM with negative 21-bit signed offset (-16) + glc + dlc
    words.extend_from_slice(&enc_smem(0x02, 12, 2, -16, true, true));
    // 7: VOP1 with -0.0 literal
    words.push(enc_vop1(0x01, 1, 0xFF));
    words.push((-0.0f32).to_bits());
    // 8: VOPC
    words.push(enc_vopc(0x01, 256, 1));
    // 9: VOP2
    words.push(enc_vop2(0x03, 2, 256, 1));
    // 10: VOP3 with abs/neg/clamp/mul:2
    words.extend_from_slice(&enc_vop3(0x14B, 3, 256, 257, 258, 0b001, 0b010, true, 1));
    // 11: VOP3P
    words.extend_from_slice(&enc_vop3p(0x04, 4, 256, 257, 258, 0b101));
    // 12: VINTRP
    words.push(enc_vintrp(0x00, 5, 1, 2, 0));
    // 13: MUBUF
    words.extend_from_slice(&enc_mubuf(0x14, 6, 0, 1, 64));
    // 14: MTBUF
    words.extend_from_slice(&enc_mtbuf(0x00, 7, 0, 2, 12));
    // 15: MIMG regular
    words.extend_from_slice(&enc_mimg(0x20, 8, 2, 3, 1, 0xF, 1, 0));
    // 16: MIMG NSA (dwords = 1 -> 96-bit)
    words.extend_from_slice(&enc_mimg(0x20, 12, 2, 3, 1, 0xF, 1, 1));
    words.push(0x0005_0403);
    // 17: GLOBAL (FLAT seg=2) with negative offset -32
    words.extend_from_slice(&enc_flat(2, 0x0C, 14, 0, 0, 0x7F, -32));
    // 18: DS
    words.extend_from_slice(&enc_ds(0x36, 15, 0, 0, 0, 4, 8));
    // 19..22: SOPP waitcnt + sendmsg + barrier + branch
    words.push(enc_sopp(0x0C, 0));
    words.push(enc_sopp(0x10, i16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_sopp(0x0A, 0));
    words.push(enc_sopp(0x02, 0));
    // 23..24: EXP pos0 + EXP mrt0 done
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, 0, 1, 2, 3));
    words.extend_from_slice(&enc_exp(0, 0xF, true, true, true, 4, 5, 6, 7));
    // 25: s_endpgm
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 26);

    assert_eq!(insts[0].encoding, Rdna2Encoding::Sop1);
    assert_eq!(insts[0].operands, "s2, 0x7fc00001");
    assert_eq!(insts[0].format_text(), "s_mov_b32 s2, 0x7fc00001");

    assert_eq!(insts[1].operands, "s[4:5], s0");
    assert_eq!(insts[2].operands, "s6, s2, 0x80000000");
    assert_eq!(insts[3].operands, "s[8:9], s[4:5], exec");
    assert_eq!(insts[4].operands, "s10, -32768");
    assert_eq!(insts[5].operands, "s2, 0x80000000");

    assert_eq!(insts[6].encoding, Rdna2Encoding::Smem);
    assert!(insts[6].operands.contains("s[12:15], s[4:5], 0xfffffff0"));
    assert!(insts[6].operands.contains("glc"));
    assert!(insts[6].operands.contains("dlc"));

    assert_eq!(insts[7].operands, "v1, 0x80000000");
    assert_eq!(insts[10].encoding, Rdna2Encoding::Vop3);
    assert!(insts[10].operands.contains("|v0|"));
    assert!(insts[10].operands.contains("-v1"));
    assert!(insts[10].operands.contains("clamp"));
    assert!(insts[10].operands.contains("mul:2"));

    assert_eq!(insts[16].encoding, Rdna2Encoding::Mimg);
    assert_eq!(insts[16].size, 12);
    match insts[16].detail {
        Rdna2Detail::Mimg {
            vaddr,
            nsize,
            nsa_vaddrs,
            ..
        } => {
            assert_eq!(nsize, 1);
            assert_eq!(mimg_addr_vgpr(vaddr, nsize, &nsa_vaddrs, 0), Some(2));
            assert_eq!(mimg_addr_vgpr(vaddr, nsize, &nsa_vaddrs, 1), Some(3));
            assert_eq!(mimg_addr_vgpr(vaddr, nsize, &nsa_vaddrs, 2), Some(4));
            assert_eq!(mimg_addr_vgpr(vaddr, nsize, &nsa_vaddrs, 3), Some(5));
        }
        ref other => panic!("expected Mimg detail, got {other:?}"),
    }

    assert_eq!(insts[17].encoding, Rdna2Encoding::Flat);
    assert!(insts[17].operands.contains("offset:-32"));

    assert_eq!(
        format_sendmsg(u16::from(SENDMSG_ID_GS_ALLOC_REQ)),
        "sendmsg(MSG_GS_ALLOC_REQ)"
    );
    assert_eq!(insts[20].operands, "sendmsg(MSG_GS_ALLOC_REQ)");

    assert_eq!(Rdna2ExportTarget::Pos(0).to_string(), "pos0");
    assert_eq!(Rdna2ExportTarget::Mrt(0).to_string(), "mrt0");

    let summary = analyze_instructions(&bytes, &insts);
    assert_eq!(summary.instruction_count, insts.len());
    assert_eq!(summary.smem_base_sgprs, vec![4]);
    assert_eq!(summary.exports.len(), 2);
    assert_eq!(summary.branches.len(), 1);
    assert_eq!(summary.fnv1a_hash, fnv1a_64(&bytes));

    // Unsorted pre-decoded instruction slice must yield identical sorted summary
    let mut reversed = insts.clone();
    reversed.reverse();
    let rev_summary = analyze_instructions(&bytes, &reversed);
    assert_eq!(summary, rev_summary);

    // Disassembly and JSON determinism
    let disasm_a = format_disasm_with_summary(&summary, &insts, None);
    let disasm_b = format_disasm_with_summary(&summary, &insts, None);
    assert_eq!(disasm_a, disasm_b);
    let json_a = to_json_with_disasm(&summary, &insts, None);
    let json_b = to_json_with_disasm(&summary, &insts, None);
    assert_eq!(json_a, json_b);
    assert!(json_a.contains(&format_shader_hash(summary.fnv1a_hash)));
}

#[test]
fn rdna2_xbox_preambles_and_empty_truncated_malformed_inputs() {
    assert!(decode_program(&[]).is_empty());
    assert!(decode_instruction(&[], 0).is_none());
    for len in 1..4 {
        let short = vec![0xFFu8; len];
        assert!(decode_program(&short).is_empty());
        let summary = analyze_program(&short);
        assert_eq!(summary.instruction_count, 0);
        assert_eq!(summary.inferred_stage, Rdna2InferredStage::Unknown);
    }

    let trunc_smem = enc_smem(0x02, 4, 2, 0, false, false)[0].to_le_bytes();
    let dec_trunc_smem = decode_program(&trunc_smem);
    assert_eq!(dec_trunc_smem.len(), 1);
    assert_eq!(dec_trunc_smem[0].size, 4);

    let trunc_lit = enc_sop1(0x03, 0, 0xFF).to_le_bytes();
    let dec_trunc_lit = decode_program(&trunc_lit);
    assert_eq!(dec_trunc_lit.len(), 1);
    assert!(dec_trunc_lit[0].truncated);
    assert!(dec_trunc_lit[0].operands.contains("<lit>"));

    let body_words = [0xBFA0_0003u32, enc_sopp(0x01, 0)];
    let body_bytes = words_to_bytes(&body_words);

    let short_preamble = words_to_bytes(&[
        0xD580_0000,
        0x03FE_0100,
        0x0000_0001,
        0xD580_0000,
        0x03FE_0100,
        0x0000_0002,
    ]);
    assert_eq!(short_preamble.len(), XBOX_SHADER_SHORT_PREAMBLE_LEN);
    let mut short_blob = short_preamble;
    short_blob.extend_from_slice(&body_bytes);
    let short_insts = decode_program(&short_blob);
    assert_eq!(short_insts.len(), 2);
    assert_eq!(short_insts[0].offset, XBOX_SHADER_SHORT_PREAMBLE_LEN);

    let full_preamble = words_to_bytes(&[
        0xD580_0000,
        0x03FE_0100,
        0x0000_0001,
        0xD580_0000,
        0x03FE_0100,
        0x0000_0002,
        0xD580_0000,
        0x03FE_0100,
        0x0000_0AC0,
    ]);
    assert_eq!(full_preamble.len(), XBOX_SHADER_PREAMBLE_LEN);
    let mut full_blob = full_preamble;
    full_blob.extend_from_slice(&body_bytes);
    let full_insts = decode_program(&full_blob);
    assert_eq!(full_insts.len(), 2);
    assert_eq!(full_insts[0].offset, XBOX_SHADER_PREAMBLE_LEN);

    let capped = decode_program_limited(&body_bytes, Some(1));
    assert_eq!(capped.len(), 1);
}

#[test]
fn rdna2_large_shader_decode_analyze_format_determinism() {
    let mut words = Vec::with_capacity(6000);
    for i in 0..1024u32 {
        let reg = (i % 64) as u8;
        words.push(enc_sop1(0x03, reg, 0xFF));
        words.push(0x3F80_0000u32.wrapping_add(i));
        words.push(enc_vop2(0x03, reg, 256 + u16::from(reg), reg.wrapping_add(1)));
        words.extend_from_slice(&enc_smem(
            0x02,
            reg & 0x7C,
            (i % 8) as u8,
            (i as i32) * 4,
            false,
            false,
        ));
        words.push(enc_sopp(0x00, 0));
    }
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, 0, 1, 2, 3));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 1024 * 4 + 2);

    let summary_a = analyze_instructions(&bytes, &insts);
    let summary_b = analyze_program(&bytes);
    assert_eq!(summary_a, summary_b);
    assert_eq!(summary_a.inferred_stage, Rdna2InferredStage::Vertex);
    assert_eq!(summary_a.encoding_counts.get(&Rdna2Encoding::Sop1), Some(&1024));
    assert_eq!(summary_a.encoding_counts.get(&Rdna2Encoding::Vop2), Some(&1024));
    assert_eq!(summary_a.encoding_counts.get(&Rdna2Encoding::Smem), Some(&1024));
    assert_eq!(summary_a.encoding_counts.get(&Rdna2Encoding::Exp), Some(&1));

    let json_a = to_json(&summary_a);
    let json_b = to_json(&summary_b);
    assert_eq!(json_a, json_b);
}

// ===========================================================================
// 2. RDNA2 CFG Tests
// ===========================================================================

#[test]
fn rdna2_cfg_control_flow_patterns_and_divergent_barriers() {
    let empty_cfg = ControlFlowGraph::from_instructions(&[]);
    assert!(empty_cfg.blocks.is_empty());
    assert!(empty_cfg.block_at_offset(0).is_none());

    // Offsets (4 bytes each):
    // 0:  s_and_saveexec_b32 s4, s2          (PushAndSaveExec)
    // 4:  s_cbranch_execz +2                 -> offset 16 (merge)
    // 8:  s_barrier                          (DIVERGENT!)
    // 12: s_nop 0
    // 16: s_mov_b32 exec_lo, s4              (RestoreExec)
    // 20: s_barrier                          (UNIFORM!)
    // 24: s_sendmsg MSG_GS_ALLOC_REQ
    // 28: s_endpgm
    let words = [
        enc_sop1(0x3C, 4, 2),
        enc_sopp(0x08, 2),
        enc_sopp(0x0A, 0),
        enc_sopp(0x00, 0),
        enc_sop1(0x03, 126, 4),
        enc_sopp(0x0A, 0),
        enc_sopp(0x10, i16::from(SENDMSG_ID_GS_ALLOC_REQ)),
        enc_sopp(0x01, 0),
    ];
    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    let exec_w = classify_exec_mask_op(&insts[0]).expect("s_and_saveexec_b32 classified");
    assert_eq!(exec_w.op, ExecMaskOp::AndSaveExec);

    let cfg = ControlFlowGraph::from_instructions(&insts);
    assert!(cfg.blocks.len() >= 3);
    assert_eq!(cfg.block_at_offset(0), Some(0));
    assert!(cfg.block_at_offset(16).is_some());
    assert_eq!(cfg.block_at_offset(2), None);

    let doms = cfg.dominators();
    assert_eq!(doms.len(), cfg.blocks.len());
    assert_eq!(doms[0], Some(0));

    let structured = structure_cfg(&cfg);
    assert_eq!(structured.dispatch_count(), 0);
    let summary_text = summarize(&cfg, &structured);
    assert!(summary_text.contains("blocks="));
    let emitted_a = emit_wgsl_control_flow(&structured, &cfg, |b| format!("// bb{}\n", b.id));
    let emitted_b = emit_wgsl_control_flow(&structured, &cfg, |b| format!("// bb{}\n", b.id));
    assert_eq!(emitted_a, emitted_b);
    assert!(emitted_a.contains("if "));

    let cm: ComputeMeshCfgAnalysis = analyze_compute_mesh_cfg(&cfg, &insts);
    assert_eq!(cm.barrier_regions.len(), 2);
    assert!(
        !cm.barrier_regions[0].in_uniform_control_flow,
        "barrier inside s_and_saveexec branch must be flagged non-uniform"
    );
    assert!(cm.has_non_uniform_barrier);
    assert_eq!(cm.mesh_alloc_points.len(), 1);

    // Irreducible 2-entry loop triggers dispatch fallback
    let irred_words = [
        enc_sopp(0x04, 2),
        enc_sopp(0x00, 0),
        enc_sopp(0x02, 1),
        enc_sopp(0x00, 0),
        enc_sopp(0x05, -4),
        enc_sopp(0x04, -3),
        enc_sopp(0x01, 0),
    ];
    let irred_insts = decode_program(&words_to_bytes(&irred_words));
    let irred_cfg = ControlFlowGraph::from_instructions(&irred_insts);
    let irred_st = structure_cfg(&irred_cfg);
    assert!(
        irred_st.dispatch_count() > 0,
        "irreducible 2-entry loop should emit a dispatch switch"
    );
    let irred_text = emit_wgsl_control_flow(&irred_st, &irred_cfg, |b| format!("// bb{}\n", b.id));
    assert!(irred_text.contains("switch"));
}

#[test]
fn rdna2_cfg_large_multi_block_scaling_and_determinism() {
    let mut words = Vec::with_capacity(1024);
    for _ in 0..128 {
        words.push(enc_sopp(0x04, 2)); // cbranch_vccz -> else
        words.push(enc_sopp(0x00, 0));
        words.push(enc_sopp(0x02, 1)); // jump over else
        words.push(enc_sopp(0x00, 1));
        words.push(enc_sopp(0x0A, 0)); // uniform barrier at merge
    }
    words.push(enc_sopp(0x01, 0));

    let insts = decode_program(&words_to_bytes(&words));
    let cfg = ControlFlowGraph::from_instructions(&insts);
    assert!(cfg.blocks.len() > 256);

    let st = structure_cfg(&cfg);
    assert_eq!(st.dispatch_count(), 0);
    let out_a = emit_wgsl_control_flow(&st, &cfg, |b| format!("// bb{}\n", b.id));
    let out_b = emit_wgsl_control_flow(&st, &cfg, |b| format!("// bb{}\n", b.id));
    assert_eq!(out_a, out_b);

    let cm = analyze_compute_mesh_cfg(&cfg, &insts);
    assert_eq!(cm.barrier_regions.len(), 128);
    assert!(cm.barrier_regions.iter().all(|b| b.in_uniform_control_flow));
    assert!(!cm.has_non_uniform_barrier);
}

// ===========================================================================
// 3. DXBC + DXIL Reflection + Sidecar + LayoutManifest Tests
// ===========================================================================

#[test]
fn dxbc_single_pass_parse_and_edge_cases() {
    assert!(matches!(parse_dxbc(&[]), Err(DxbcError::TooShort { .. })));
    assert!(matches!(
        parse_dxbc(&[0u8; 32]),
        Err(DxbcError::InvalidMagic(_))
    ));

    // >32 chunks exercises the HashMap duplicate-check path (36 unique chunks)
    let mut payloads: Vec<([u8; 4], Vec<u8>)> = Vec::with_capacity(36);
    for i in 0..36u8 {
        let tag = [b'C', b'H', b'0' + (i / 10), b'0' + (i % 10)];
        payloads.push((tag, vec![i; 4]));
    }
    let chunk_slices: Vec<([u8; 4], &[u8])> = payloads
        .iter()
        .map(|(t, p)| (*t, p.as_slice()))
        .collect();
    let container = build_dxbc_container(&chunk_slices);

    let info = parse_dxbc(&container).expect("36 unique chunks should parse");
    let refs = parse_dxbc_chunks(&container).expect("chunk slices should parse");
    assert_eq!(info.chunks.len(), 36);
    assert_eq!(refs.len(), 36);
    assert_eq!(info.digest_hex(), "abcd0123456789effedcba9876543210");
    for (ci, cr) in info.chunks.iter().zip(refs.iter()) {
        assert_eq!(ci.fourcc, cr.fourcc);
        assert_eq!(ci.size as usize, cr.payload.len());
    }

    // Duplicate FourCC rejected in both small (<=32) and large (>32) containers
    let dup_small = build_dxbc_container(&[(*b"CH00", &[1, 2, 3, 4]), (*b"CH00", &[5, 6, 7, 8])]);
    assert!(matches!(
        parse_dxbc(&dup_small),
        Err(DxbcError::DuplicateChunkTag { .. })
    ));

    let mut dup_large_slices = chunk_slices.clone();
    dup_large_slices.push((*b"CH15", &[9, 9, 9, 9]));
    let dup_large = build_dxbc_container(&dup_large_slices);
    assert!(matches!(
        parse_dxbc(&dup_large),
        Err(DxbcError::DuplicateChunkTag { .. })
    ));
}

#[test]
fn dxil_reflect_rts0_rdef_overflow_and_manifest_determinism() {
    let dxil_cs = build_dxil_program_chunk(5, 6, 6);
    let rts0 = build_rts0_v1_1_with_overflow();
    let rdef = build_rdef_rd11_chunk(
        5,
        &[("PerFrame", 128)],
        &[
            ("PerFrame", 0, 0, 0, 0, 1, 0, 0),
            ("SceneBuf", 5, 0, 1, 0, 1, 0, 0),
            ("OutUav", 6, 0, 1, 0, 1, 0, 1),
            ("TexOverflow", 2, 5, 4, 2, 1, 0, 7),
        ],
    );
    let container_cs = build_dxbc_container(&[
        (*b"DXIL", &dxil_cs),
        (*b"RTS0", &rts0),
        (*b"RDEF", &rdef),
    ]);

    let dxil_vs = build_dxil_program_chunk(1, 6, 6);
    let isg1 = build_signature_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x7),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
        ("SV_VertexID", 0, 6, 1, 2, 0x1),
    ]);
    let container_vs = build_dxbc_container(&[
        (*b"DXIL", &dxil_vs),
        (*b"ISG1", &isg1),
        (*b"RDEF", &rdef),
    ]);

    let refl_cs = reflect_dxil_bytes_with_options(
        &container_cs,
        Some("shaders/test_cs.dxil"),
        &RegisterConvention::default(),
    )
    .expect("CS DXIL reflect should succeed");
    assert_eq!(refl_cs.entry.stage, ShaderStage::Compute);
    assert_eq!(refl_cs.bind_group_remaps.len(), 1);
    assert_eq!(refl_cs.bind_group_remaps[0].original_space, 7);
    assert!(refl_cs.bind_group_remaps[0].webgpu_group < 4);

    let refl_vs = reflect_dxil_bytes(&container_vs).expect("VS DXIL reflect should succeed");
    assert_eq!(refl_vs.entry.stage, ShaderStage::Vertex);
    assert_eq!(refl_vs.entry.vertex_inputs.len(), 2);

    let conv = RegisterConvention::default();
    let m_fwd = build_dxil_reflection_manifest(&[refl_cs.clone(), refl_vs.clone()], &[], &conv)
        .expect("forward manifest");
    let m_rev = build_dxil_reflection_manifest(&[refl_vs.clone(), refl_cs.clone()], &[], &conv)
        .expect("reverse manifest");
    let json_fwd = m_fwd.render_json();
    let json_rev = m_rev.render_json();
    assert_eq!(json_fwd, json_rev);
    assert!(json_fwd.contains("\"source\":\"dxil-rts0\""));
    assert!(json_fwd.contains("\"original_space\":7"));

    let lm_fwd = m_fwd.to_layout_manifest();
    let lm_rev = m_rev.to_layout_manifest();
    assert_eq!(lm_fwd.render_json(), lm_rev.render_json());

    // Fallback reflection + external root signature matching
    let fb = extract_dxil_fallback_reflection(&container_vs).expect("fallback reflection");
    assert_eq!(fb.stage, ShaderStage::Vertex);
    assert_eq!(fb.resources.len(), 4);
    let external_rs = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 32,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Srv {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::DescriptorTable(vec![
                    DescriptorRange {
                        range_type: DescriptorRangeType::Uav,
                        num_descriptors: 2,
                        base_shader_register: 0,
                        register_space: 1,
                        flags: 0,
                        offset_in_descriptors_from_table_start: u32::MAX,
                    },
                    DescriptorRange {
                        range_type: DescriptorRangeType::Srv,
                        num_descriptors: 1,
                        base_shader_register: 2,
                        register_space: 7,
                        flags: 0,
                        offset_in_descriptors_from_table_start: u32::MAX,
                    },
                ]),
            },
        ],
        static_samplers: vec![StaticSamplerDesc {
            filter: 0x95,
            address_u: 1,
            address_v: 1,
            address_w: 1,
            mip_lod_bias_bits: 0,
            max_anisotropy: 1,
            comparison_func: 4,
            border_color: 0,
            min_lod_bits: 0,
            max_lod_bits: 0x4180_0000,
            shader_register: 0,
            register_space: 0,
            shader_visibility: D3dShaderVisibility::All,
        }],
    };
    let report = match_dxil_to_root_signature(&fb, &external_rs, &conv).expect("root match");
    assert!(report.is_joinable_v3());
    assert_eq!(report.matched.len(), 4);
    assert_eq!(report.sidecar_entry.vertex_inputs.len(), 2);
}

#[test]
fn stage_reflection_sidecar_large_scale_and_determinism() {
    // 2,000 stages exercises the O(N*B) build path (previously O(N^2*B)!) and JSON writer
    const N: usize = 2_000;
    let mut owned: Vec<(u64, ShaderStage, Vec<WgslBindingInfo>, Vec<WgslVertexInputInfo>)> =
        Vec::with_capacity(N);
    for i in 0..N {
        let stage = match i % 3 {
            0 => ShaderStage::Vertex,
            1 => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        let hash = fnv1a_64(&(i as u64).to_le_bytes());
        let bindings = vec![
            WgslBindingInfo {
                group: 0,
                binding: 0,
                kind: "uniform",
                name: "cb0".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(256),
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::RootConstants { user_sgpr: 8 }),
                unresolved_reason: None,
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "read_only_storage",
                name: "buf1".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(if i % 2 == 0 {
                    WgslBindingSource::RootDescriptor {
                        user_sgpr: 10,
                        table_byte_offset: Some(32),
                    }
                } else {
                    WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 8 },
                        byte_offset: 16,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: None,
                    })
                }),
                unresolved_reason: None,
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 2,
                kind: "texture_2d",
                name: "tex2".to_string(),
                view_dimension: Some("2d"),
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::LaneIndexedResourceHeap(
                    LaneIndexedHeapSource {
                        max_count: 16,
                        shift: 5,
                        stride: 32,
                        window_base: None,
                    },
                )),
                unresolved_reason: None,
                sample_type: None,
            },
        ];
        let vertex_inputs = if stage == ShaderStage::Vertex {
            vec![WgslVertexInputInfo {
                location: 0,
                vb_slot: 0,
                byte_offset: 0,
                components: 3,
                component_type: "f32",
                fetch_format: Some("float32x3"),
                positional: false,
            }]
        } else {
            Vec::new()
        };
        owned.push((hash, stage, bindings, vertex_inputs));
    }

    let mut inputs: Vec<SidecarStageInput<'_>> = owned
        .iter()
        .map(|(hash, stage, bindings, vertex_inputs)| SidecarStageInput {
            hash: *hash,
            stage: *stage,
            bindings,
            vertex_inputs,
            vertex_input_mode: "fetch_shader",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        })
        .collect();

    let opts = SidecarBuildOptions::default();
    let sidecar_fwd = StageReflectionSidecar::build(&inputs, &opts);
    inputs.reverse();
    let sidecar_rev = StageReflectionSidecar::build(&inputs, &opts);

    assert_eq!(sidecar_fwd, sidecar_rev);
    assert_eq!(sidecar_fwd.stages.len(), N);
    assert_eq!(sidecar_fwd.census.total_input_stages, N);
    assert_eq!(sidecar_fwd.census.emitted_stages, N);
    assert_eq!(
        sidecar_fwd.census.vertex_stages
            + sidecar_fwd.census.fragment_stages
            + sidecar_fwd.census.compute_stages,
        N
    );
    assert_eq!(sidecar_fwd.census.unresolved_bindings, 0);
    assert!(sidecar_fwd.stride_violations.is_empty());

    assert!(sidecar_fwd.validate().is_empty());

    let json_fwd = sidecar_fwd.render_json();
    let json_rev = sidecar_rev.render_json();
    assert_eq!(json_fwd, json_rev);
    assert!(json_fwd.contains("\"schema\": \"playgta6-stage-reflection\""));
    assert!(json_fwd.contains("\"stages\": {"));
}

// ===========================================================================
// 4. SPIR-V -> WGSL + Sanitizer + Single-Pass Reflection + WGPK Tests
// ===========================================================================

#[test]
fn spirv_convert_reflect_roundtrip_edge_constants_and_divergent_flow() {
    let spv_clean = build_edge_case_compute_spirv(false);
    let spv_non_sem = build_edge_case_compute_spirv(true);
    let san_opts = SanitizeOptions::default();

    let (san_clean_bytes, san_clean_audit) =
        sanitize_spirv_bytes(&spv_clean, &san_opts).expect("clean sanitize");
    assert_eq!(san_clean_audit.rewritten_instructions, 0);
    assert_eq!(san_clean_bytes, spv_clean);

    let (_san_non_sem_bytes, san_non_sem_audit) =
        sanitize_spirv_bytes(&spv_non_sem, &san_opts).expect("non-semantic sanitize");
    assert!(san_non_sem_audit.rewritten_instructions >= 2);

    let opts = ConvertOptions::default();
    let conv_clean = convert_spirv_bytes(&spv_clean).expect("convert clean SPIR-V");
    let conv_non_sem = convert_spirv_bytes(&spv_non_sem).expect("convert non-sem SPIR-V");

    validate_wgsl_roundtrip(&conv_clean.wgsl);
    validate_wgsl_roundtrip(&conv_non_sem.wgsl);
    assert_eq!(conv_clean.stage, ShaderStage::Compute);
    assert_eq!(conv_non_sem.stage, ShaderStage::Compute);

    // Single-pass reflect_spirv_bytes must match convert_spirv_bytes + reflect_module identically!
    let conv = RegisterConvention::default();
    let refl_shader =
        reflect_spirv_bytes(&spv_clean, &opts, &conv).expect("single-pass reflect_spirv_bytes");
    assert_eq!(refl_shader.hash, conv_clean.hash);
    assert_eq!(refl_shader.entry.stage, conv_clean.stage);
    assert_eq!(refl_shader.entry.workgroup_size, Some([8, 4, 1]));
    assert_eq!(refl_shader.entry.bindings.len(), 2);

    let parsed_mod = naga::front::wgsl::parse_str(&conv_clean.wgsl).expect("reparse WGSL");
    let parsed_info = Validator::new(ValidationFlags::all(), Capabilities::default())
        .validate(&parsed_mod)
        .expect("revalidate WGSL");
    let eps = reflect_module(&parsed_mod, &parsed_info, None, &conv).expect("reflect_module");
    assert_eq!(eps.len(), 1);
    assert_eq!(eps[0].workgroup_size, refl_shader.entry.workgroup_size);
    assert_eq!(eps[0].bindings.len(), refl_shader.entry.bindings.len());

    let manifest: LayoutManifest =
        build_layout_manifest(&[refl_shader], &[], &conv).expect("build_layout_manifest");
    let m_json_a = manifest.render_json();
    let m_json_b = manifest.render_json();
    assert_eq!(m_json_a, m_json_b);
    assert!(m_json_a.contains("\"workgroup_size\": [8, 4, 1]"));

    assert_eq!(format_shader_hash(0), "0x0000000000000000");
    assert_eq!(format_shader_hash(u64::MAX), "0xffffffffffffffff");
    assert_eq!(
        format_wgsl_filename(0x0123_4567_89AB_CDEF),
        "0123456789abcdef.wgsl"
    );
}

#[test]
fn spirv_malformed_and_empty_inputs_rejected_cleanly() {
    let san_opts = SanitizeOptions::default();
    let opts = ConvertOptions::default();
    let conv = RegisterConvention::default();

    let be_spv = [
        0x07, 0x23, 0x02, 0x03, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    ];
    let trunc_op = words_to_bytes(&[0x0723_0203, 0x0001_0300, 0, 1, 0, (4 << 16) | 17]);
    let cases: &[&[u8]] = &[&[], &[0x03, 0x02, 0x23], &[0u8; 20], &be_spv, &trunc_op];
    for &bad in cases {
        assert!(sanitize_spirv_bytes(bad, &san_opts).is_err());
        assert!(convert_spirv_bytes(bad).is_err());
        assert!(reflect_spirv_bytes(bad, &opts, &conv).is_err());
    }
    assert!(matches!(
        sanitize_spirv_bytes(&be_spv, &san_opts),
        Err(SpirvStreamError::InvalidMagic {
            is_big_endian: true,
            ..
        })
    ));
}

#[test]
fn wgpk_v1_v2_roundtrip_and_json_escaping_edge_cases() {
    let mut entries: Vec<PackEntry> = (0..64u64)
        .map(|i| {
            let hash = fnv1a_64(&i.to_le_bytes());
            let wgsl = format!("// shader {i}\n@compute @workgroup_size(1) fn main() {{}}\n");
            PackEntry {
                hash,
                stage: ShaderStage::Compute,
                wgsl,
            }
        })
        .collect();

    let pack_v1_unsorted = write_pack_canonical(&entries, 0).expect("write v1 unsorted");
    let pack_v2_unsorted =
        write_pack_canonical_versioned(&entries, 0, PackVersion::V2).expect("write v2 unsorted");

    entries.sort_by_key(|e| e.hash);
    let pack_v1_sorted = write_pack_canonical(&entries, 0).expect("write v1 sorted");
    let pack_v2_sorted =
        write_pack_canonical_versioned(&entries, 0, PackVersion::V2).expect("write v2 sorted");

    assert_eq!(pack_v1_unsorted, pack_v1_sorted);
    assert_eq!(pack_v2_unsorted, pack_v2_sorted);

    let toc1 = read_pack_toc_canonical(&pack_v1_sorted, pack_v1_sorted.len() as u64)
        .expect("read v1 toc");
    assert_eq!(toc1.version, PACK_VERSION_V1);
    assert_eq!(toc1.entries.len(), 64);
    let toc2 = read_pack_toc_canonical(&pack_v2_sorted, pack_v2_sorted.len() as u64)
        .expect("read v2 toc");
    assert_eq!(toc2.version, PACK_VERSION_V2);
    assert_eq!(toc2.entries.len(), 64);

    let decoded1 = read_pack_canonical(&pack_v1_sorted).expect("read v1 full");
    let decoded2 = read_pack_canonical(&pack_v2_sorted).expect("read v2 full");
    assert_eq!(decoded1.entries.len(), entries.len());
    assert_eq!(decoded2.entries.len(), entries.len());
    for ((d1, d2), orig) in decoded1
        .entries
        .iter()
        .zip(decoded2.entries.iter())
        .zip(entries.iter())
    {
        assert_eq!(d1.hash, orig.hash);
        assert_eq!(d1.wgsl, orig.wgsl);
        assert_eq!(d2.hash, orig.hash);
        assert_eq!(d2.wgsl, orig.wgsl);
    }

    let dup = vec![entries[0].clone(), entries[0].clone()];
    assert!(write_pack_canonical(&dup, 0).is_err());

    let empty_v1 = write_pack_canonical(&[], 0).expect("empty v1");
    assert!(
        read_pack_canonical(&empty_v1)
            .expect("read empty")
            .entries
            .is_empty()
    );

    let mut s = String::new();
    write_json_string(&mut s, "plain_ascii-123/path.wgsl");
    assert_eq!(s, "\"plain_ascii-123/path.wgsl\"");

    s.clear();
    write_json_string(
        &mut s,
        "a\"b\\c\nd\re\tf\x08\x0c\x00\x1f\u{00E9}\u{1F680}",
    );
    assert_eq!(
        s,
        "\"a\\\"b\\\\c\\nd\\re\\tf\\b\\f\\u0000\\u001f\u{00E9}\u{1F680}\""
    );

    let idx_entries = vec![
        ShaderIndexEntry {
            hash: 0x2,
            stage: ShaderStage::Fragment,
            wgsl_path: format_wgsl_filename(0x2),
            entry_point: "fs_main".to_string(),
            pack_offset: Some(64),
            pack_length: Some(128),
        },
        ShaderIndexEntry {
            hash: 0x1,
            stage: ShaderStage::Vertex,
            wgsl_path: "a\"b.wgsl".to_string(),
            entry_point: "vs_main".to_string(),
            pack_offset: Some(0),
            pack_length: Some(64),
        },
    ];
    let idx_a = render_shader_index_json(Some("shaders.wgpk"), &idx_entries);
    let idx_b = render_shader_index_json(
        Some("shaders.wgpk"),
        &[idx_entries[1].clone(), idx_entries[0].clone()],
    );
    assert_eq!(idx_a, idx_b);
    assert!(idx_a.contains("\"0x0000000000000001\""));
    assert!(idx_a.contains("\"wgsl\": \"a\\\"b.wgsl\""));

    let ep = EntryPointReflection {
        name: "main".to_string(),
        stage: ShaderStage::Compute,
        bindings: vec![ReflectedBinding {
            group: 0,
            binding: 0,
            name: Some("buf".to_string()),
            resource: ResourceKind::Buffer,
            layout: Some(BindingLayout::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: 16,
            }),
            binding_array: None,
            register: Some(D3dRegister {
                class: RegisterClass::B,
                index: 0,
                space: 0,
            }),
            spirv: None,
            root_constants: false,
        }],
        vertex_inputs: Vec::new(),
        fragment_outputs: Vec::new(),
        workgroup_size: Some([64, 1, 1]),
        requires_lowering: Vec::new(),
    };
    let manifest = build_layout_manifest(
        &[ShaderReflection {
            hash: 0x42,
            entry: ep,
        }],
        &[vec![0x42]],
        &RegisterConvention::default(),
    )
    .expect("manifest build");
    let rendered = manifest.render_json();
    assert!(rendered.contains("\"0x0000000000000042\""));
    assert!(rendered.contains("\"minBindingSize\":16"));
}
