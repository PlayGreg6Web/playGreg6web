//! Synthetic DXBC/RTS0/ISG1/OSG1/PSV0 binary builders for unit tests.

use super::types::{
    RTS0_PARAM_HEADER_BYTES, SIG_HEADER_BYTES, SIG_V0_ELEMENT_BYTES, SIG_V1_ELEMENT_BYTES,
};
use super::*;

/// Build a synthetic valid DXBC container from `(fourcc, payload)` pairs.
pub(crate) fn build_container(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
    crate::dxbc::test_dxbc::build_dxbc_container(chunks)
}

/// Build a synthetic `DXIL` chunk payload.
pub(crate) fn build_dxil_chunk(kind: u16, sm_major: u8, sm_minor: u8) -> Vec<u8> {
    crate::dxbc::test_dxbc::build_dxil_chunk_payload(kind, sm_major, sm_minor, 1, 6, true)
}

/// Serialize a [`RootSignature`] into a valid binary `RTS0` chunk payload (v1.0 or v1.1).
pub(crate) fn encode_rts0(rs: &RootSignature) -> Vec<u8> {
    let version: u32 = match rs.version {
        RootSignatureVersion::V1_0 => 1,
        RootSignatureVersion::V1_1 => 2,
    };
    let params_offset = RTS0_HEADER_BYTES;
    let param_table_bytes = rs.parameters.len() * RTS0_PARAM_HEADER_BYTES;
    let mut body = Vec::new();
    let body_base = params_offset + param_table_bytes;

    let mut param_headers: Vec<(u32, u32, u32)> = Vec::with_capacity(rs.parameters.len());

    for p in &rs.parameters {
        let vis = p.visibility as u32;
        let data_off = (body_base + body.len()) as u32;
        match &p.kind {
            RootParameterKind::DescriptorTable(ranges) => {
                let ranges_off = (body_base + body.len() + 8) as u32;
                body.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
                body.extend_from_slice(&ranges_off.to_le_bytes());
                for r in ranges {
                    body.extend_from_slice(&(r.range_type as u32).to_le_bytes());
                    body.extend_from_slice(&r.num_descriptors.to_le_bytes());
                    body.extend_from_slice(&r.base_shader_register.to_le_bytes());
                    body.extend_from_slice(&r.register_space.to_le_bytes());
                    if rs.version == RootSignatureVersion::V1_1 {
                        body.extend_from_slice(&r.flags.to_le_bytes());
                    }
                    body.extend_from_slice(
                        &r.offset_in_descriptors_from_table_start.to_le_bytes(),
                    );
                }
                param_headers.push((0, vis, data_off));
            }
            RootParameterKind::Constants32Bit {
                shader_register,
                register_space,
                num_32bit_values,
            } => {
                body.extend_from_slice(&shader_register.to_le_bytes());
                body.extend_from_slice(&register_space.to_le_bytes());
                body.extend_from_slice(&num_32bit_values.to_le_bytes());
                param_headers.push((1, vis, data_off));
            }
            RootParameterKind::Cbv {
                shader_register,
                register_space,
                flags,
            } => {
                body.extend_from_slice(&shader_register.to_le_bytes());
                body.extend_from_slice(&register_space.to_le_bytes());
                if rs.version == RootSignatureVersion::V1_1 {
                    body.extend_from_slice(&flags.to_le_bytes());
                }
                param_headers.push((2, vis, data_off));
            }
            RootParameterKind::Srv {
                shader_register,
                register_space,
                flags,
            } => {
                body.extend_from_slice(&shader_register.to_le_bytes());
                body.extend_from_slice(&register_space.to_le_bytes());
                if rs.version == RootSignatureVersion::V1_1 {
                    body.extend_from_slice(&flags.to_le_bytes());
                }
                param_headers.push((3, vis, data_off));
            }
            RootParameterKind::Uav {
                shader_register,
                register_space,
                flags,
            } => {
                body.extend_from_slice(&shader_register.to_le_bytes());
                body.extend_from_slice(&register_space.to_le_bytes());
                if rs.version == RootSignatureVersion::V1_1 {
                    body.extend_from_slice(&flags.to_le_bytes());
                }
                param_headers.push((4, vis, data_off));
            }
        }
    }

    let samplers_offset = body_base + body.len();
    for s in &rs.static_samplers {
        body.extend_from_slice(&s.filter.to_le_bytes());
        body.extend_from_slice(&s.address_u.to_le_bytes());
        body.extend_from_slice(&s.address_v.to_le_bytes());
        body.extend_from_slice(&s.address_w.to_le_bytes());
        body.extend_from_slice(&s.mip_lod_bias_bits.to_le_bytes());
        body.extend_from_slice(&s.max_anisotropy.to_le_bytes());
        body.extend_from_slice(&s.comparison_func.to_le_bytes());
        body.extend_from_slice(&s.border_color.to_le_bytes());
        body.extend_from_slice(&s.min_lod_bits.to_le_bytes());
        body.extend_from_slice(&s.max_lod_bits.to_le_bytes());
        body.extend_from_slice(&s.shader_register.to_le_bytes());
        body.extend_from_slice(&s.register_space.to_le_bytes());
        body.extend_from_slice(&(s.shader_visibility as u32).to_le_bytes());
    }

    let mut out = Vec::with_capacity(body_base + body.len());
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(rs.parameters.len() as u32).to_le_bytes());
    out.extend_from_slice(&(params_offset as u32).to_le_bytes());
    out.extend_from_slice(&(rs.static_samplers.len() as u32).to_le_bytes());
    out.extend_from_slice(&(samplers_offset as u32).to_le_bytes());
    out.extend_from_slice(&rs.flags.to_le_bytes());

    for (ty, vis, off) in param_headers {
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&vis.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

/// Serialize signature elements into an `ISG1`/`OSG1` (v1, 32B stride) or `ISGN`/`OSGN` (24B stride) chunk.
pub(crate) fn encode_signature(is_v1: bool, elements: &[SignatureElement]) -> Vec<u8> {
    let stride = if is_v1 {
        SIG_V1_ELEMENT_BYTES
    } else {
        SIG_V0_ELEMENT_BYTES
    };
    let strings_base = SIG_HEADER_BYTES + elements.len() * stride;
    let mut string_pool = Vec::new();
    let mut name_offsets = Vec::with_capacity(elements.len());
    for e in elements {
        name_offsets.push((strings_base + string_pool.len()) as u32);
        string_pool.extend_from_slice(e.semantic_name.as_bytes());
        string_pool.push(0);
    }

    let mut out = Vec::with_capacity(strings_base + string_pool.len());
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&(SIG_HEADER_BYTES as u32).to_le_bytes());

    for (e, name_off) in elements.iter().zip(name_offsets) {
        let comp_raw: u32 = match e.component_type {
            SignatureComponentType::Unknown => 0,
            SignatureComponentType::Uint32 => 1,
            SignatureComponentType::Sint32 => 2,
            SignatureComponentType::Float32 => 3,
            SignatureComponentType::Uint16 => 4,
            SignatureComponentType::Sint16 => 5,
            SignatureComponentType::Float16 => 6,
            SignatureComponentType::Uint64 => 7,
            SignatureComponentType::Sint64 => 8,
            SignatureComponentType::Float64 => 9,
            SignatureComponentType::Other(v) => v,
        };
        if is_v1 {
            out.extend_from_slice(&e.stream.to_le_bytes());
        }
        out.extend_from_slice(&name_off.to_le_bytes());
        out.extend_from_slice(&e.semantic_index.to_le_bytes());
        out.extend_from_slice(&e.system_value_type.to_le_bytes());
        out.extend_from_slice(&comp_raw.to_le_bytes());
        out.extend_from_slice(&e.register.to_le_bytes());
        out.push(e.mask);
        out.push(e.rw_mask);
        out.extend_from_slice(&[0u8, 0u8]);
        if is_v1 {
            out.extend_from_slice(&e.min_precision.to_le_bytes());
        }
    }
    out.extend_from_slice(&string_pool);
    out
}

/// Build a synthetic `PSV0` v2 chunk with shader stage, compute threadgroup dimensions, and resources.
pub(crate) fn encode_psv0(
    stage: u8,
    threads: [u32; 3],
    resources: &[PsvResourceBinding],
) -> Vec<u8> {
    let rt_size = 48u32;
    let mut rt = vec![0u8; rt_size as usize];
    rt[24] = stage;
    rt[36..40].copy_from_slice(&threads[0].to_le_bytes());
    rt[40..44].copy_from_slice(&threads[1].to_le_bytes());
    rt[44..48].copy_from_slice(&threads[2].to_le_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(&rt_size.to_le_bytes());
    out.extend_from_slice(&rt);
    out.extend_from_slice(&(resources.len() as u32).to_le_bytes());
    if !resources.is_empty() {
        out.extend_from_slice(&24u32.to_le_bytes());
        for r in resources {
            out.extend_from_slice(&r.res_type.to_le_bytes());
            out.extend_from_slice(&r.space.to_le_bytes());
            out.extend_from_slice(&r.lower_bound.to_le_bytes());
            out.extend_from_slice(&r.upper_bound.to_le_bytes());
            out.extend_from_slice(&r.res_kind.unwrap_or(0).to_le_bytes());
            out.extend_from_slice(&r.res_flags.unwrap_or(0).to_le_bytes());
        }
    }
    out
}

pub(crate) fn sample_static_sampler(
    shader_register: u32,
    register_space: u32,
    visibility: D3dShaderVisibility,
    comparison: bool,
) -> StaticSamplerDesc {
    StaticSamplerDesc {
        filter: if comparison { 0x95 } else { 0x15 }, // MIN_MAG_MIP_LINEAR vs COMPARISON_MIN_MAG_MIP_LINEAR
        address_u: 1,
        address_v: 1,
        address_w: 1,
        mip_lod_bias_bits: 0,
        max_anisotropy: 1,
        comparison_func: if comparison { 2 } else { 1 },
        border_color: 0,
        min_lod_bits: 0,
        max_lod_bits: f32::MAX.to_bits(),
        shader_register,
        register_space,
        shader_visibility: visibility,
    }
}
