//! Bounds-checked binary readers, chunk validators, and RTS0/ISG1/OSG1/PSV0 parsers.

use crate::dxbc::DxilShaderKind;

use super::types::{
    DXIL_PROGRAM_HEADER_BYTES, D3dShaderVisibility, DescriptorRange, DescriptorRangeType,
    DxilReflectError, LEGACY_SHADER_HEADER_BYTES, MAX_SEMANTIC_NAME_LEN,
    MAX_TOTAL_DESCRIPTOR_RANGES, PSV_MIN_RUNTIME_INFO_BYTES, PsvInfo, PsvResourceBinding,
    RTS0_HEADER_BYTES, RTS0_PARAM_HEADER_BYTES, RTS0_RANGE_V1_0_BYTES, RTS0_RANGE_V1_1_BYTES,
    RTS0_STATIC_SAMPLER_BYTES, RootParameter, RootParameterKind, RootSignature,
    RootSignatureVersion, SIG_HEADER_BYTES, SIG_V0_ELEMENT_BYTES, SIG_V1_ELEMENT_BYTES,
    SignatureComponentType, SignatureElement, StageSignature, StaticSamplerDesc,
};

// ---------------------------------------------------------------------------
// Low-level Safe Readers
// ---------------------------------------------------------------------------

#[inline(always)]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
pub(super) fn checked_add_offset(
    fourcc: &'static str,
    base: usize,
    delta: usize,
    detail: &str,
) -> Result<usize, DxilReflectError> {
    base.checked_add(delta)
        .ok_or_else(|| DxilReflectError::Overflow {
            fourcc,
            detail: detail.to_string(),
        })
}

#[inline]
pub(super) fn checked_mul_size(
    fourcc: &'static str,
    count: usize,
    stride: usize,
    detail: &str,
) -> Result<usize, DxilReflectError> {
    count
        .checked_mul(stride)
        .ok_or_else(|| DxilReflectError::Overflow {
            fourcc,
            detail: detail.to_string(),
        })
}

#[inline]
pub(super) fn read_u32_checked(
    fourcc: &'static str,
    bytes: &[u8],
    offset: usize,
) -> Result<u32, DxilReflectError> {
    let end = checked_add_offset(fourcc, offset, 4, "u32 read offset overflow")?;
    let slice = bytes.get(offset..end).ok_or(DxilReflectError::OutOfBounds {
        fourcc,
        offset,
        length: 4,
        chunk_len: bytes.len(),
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
pub(super) fn read_u8_checked(
    fourcc: &'static str,
    bytes: &[u8],
    offset: usize,
) -> Result<u8, DxilReflectError> {
    bytes
        .get(offset)
        .copied()
        .ok_or(DxilReflectError::OutOfBounds {
            fourcc,
            offset,
            length: 1,
            chunk_len: bytes.len(),
        })
}

#[inline]
pub(super) fn ensure_slice(
    fourcc: &'static str,
    bytes: &[u8],
    offset: usize,
    length: usize,
) -> Result<(), DxilReflectError> {
    ensure_subslice(fourcc, bytes, offset, length).map(|_| ())
}

#[inline]
fn ensure_subslice<'a>(
    fourcc: &'static str,
    bytes: &'a [u8],
    offset: usize,
    length: usize,
) -> Result<&'a [u8], DxilReflectError> {
    let end = offset.checked_add(length).ok_or_else(|| DxilReflectError::Overflow {
        fourcc,
        detail: format!("offset {offset} + length {length} overflow"),
    })?;
    bytes.get(offset..end).ok_or(DxilReflectError::OutOfBounds {
        fourcc,
        offset,
        length,
        chunk_len: bytes.len(),
    })
}

pub(super) fn read_bounded_c_string(
    fourcc: &'static str,
    bytes: &[u8],
    offset: u32,
    min_offset: usize,
    element_index: usize,
    max_len: usize,
) -> Result<String, DxilReflectError> {
    let err = || DxilReflectError::InvalidSignatureString {
        fourcc,
        element_index,
        offset,
    };
    let off = offset as usize;
    if off < min_offset || off >= bytes.len() {
        return Err(err());
    }
    let tail = &bytes[off..];
    let limit = tail.len().min(max_len);
    let bounded = &tail[..limit];

    // Single-pass scan for the NUL terminator, simultaneously classifying ASCII control bytes
    // (`0x01..=0x1f`, `0x7f`) and non-ASCII bytes (`>= 0x80`).
    let mut nul_pos = None;
    let mut has_non_ascii = false;
    for (idx, &b) in bounded.iter().enumerate() {
        if b == 0 {
            nul_pos = Some(idx);
            break;
        }
        if b < 0x20 || b == 0x7f {
            return Err(err());
        }
        if b >= 0x80 {
            has_non_ascii = true;
        }
    }
    let Some(nul_pos) = nul_pos else {
        return Err(err());
    };
    if nul_pos == 0 {
        return Err(err());
    }

    let raw = &bounded[..nul_pos];
    let text = std::str::from_utf8(raw).map_err(|_| err())?;
    if has_non_ascii && text.chars().any(char::is_control) {
        return Err(err());
    }
    Ok(text.to_owned())
}

// ---------------------------------------------------------------------------
// Chunk Validators & Parsers: DXIL, SHDR/SHEX, RTS0, ISG1/OSG1, PSV0
// ---------------------------------------------------------------------------

pub(super) fn validate_dxil_chunk(payload: &[u8]) -> Result<(), DxilReflectError> {
    const TAG: &str = "DXIL";
    if payload.len() < DXIL_PROGRAM_HEADER_BYTES {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: payload.len(),
            expected_min: DXIL_PROGRAM_HEADER_BYTES,
        });
    }
    let size_in_uint32 = read_u32_le(payload, 4) as usize;
    if size_in_uint32 > 0 {
        let program_bytes =
            checked_mul_size(TAG, size_in_uint32, 4, "DXIL program dword size overflow")?;
        ensure_slice(TAG, payload, 0, program_bytes)?;
    }
    let bitcode_offset = read_u32_le(payload, 16) as usize;
    let bitcode_size = read_u32_le(payload, 20) as usize;
    let bitcode_start =
        checked_add_offset(TAG, 8, bitcode_offset, "DXIL bitcode offset overflow")?;
    ensure_slice(TAG, payload, bitcode_start, bitcode_size)?;
    Ok(())
}

pub(super) fn validate_legacy_shader_chunk(
    fourcc: &'static str,
    payload: &[u8],
) -> Result<(), DxilReflectError> {
    if payload.len() < LEGACY_SHADER_HEADER_BYTES {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc,
            actual: payload.len(),
            expected_min: LEGACY_SHADER_HEADER_BYTES,
        });
    }
    Ok(())
}

/// Parse an `RTS0` serialized D3D12 root signature chunk (v1.0 or v1.1).
///
/// Strictly bounds-checked and overflow-checked: guaranteed panic-free on arbitrary bytes.
pub fn parse_rts0_chunk(payload: &[u8]) -> Result<RootSignature, DxilReflectError> {
    const TAG: &str = "RTS0";
    if payload.len() < RTS0_HEADER_BYTES {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: payload.len(),
            expected_min: RTS0_HEADER_BYTES,
        });
    }

    let raw_version = read_u32_le(payload, 0);
    let version = match raw_version {
        1 => RootSignatureVersion::V1_0,
        2 => RootSignatureVersion::V1_1,
        other => return Err(DxilReflectError::UnsupportedRootSignatureVersion(other)),
    };
    let num_parameters = read_u32_le(payload, 4) as usize;
    let parameters_offset = read_u32_le(payload, 8) as usize;
    let num_static_samplers = read_u32_le(payload, 12) as usize;
    let static_samplers_offset = read_u32_le(payload, 16) as usize;
    let flags = read_u32_le(payload, 20);

    let mut parameters = Vec::new();
    if num_parameters > 0 {
        if parameters_offset < RTS0_HEADER_BYTES {
            return Err(DxilReflectError::OutOfBounds {
                fourcc: TAG,
                offset: parameters_offset,
                length: RTS0_PARAM_HEADER_BYTES,
                chunk_len: payload.len(),
            });
        }
        let table_bytes = checked_mul_size(
            TAG,
            num_parameters,
            RTS0_PARAM_HEADER_BYTES,
            "parameter header table size overflow",
        )?;
        let param_table = ensure_subslice(TAG, payload, parameters_offset, table_bytes)?;

        parameters.reserve(num_parameters);
        let mut total_ranges = 0usize;
        let range_stride = match version {
            RootSignatureVersion::V1_0 => RTS0_RANGE_V1_0_BYTES,
            RootSignatureVersion::V1_1 => RTS0_RANGE_V1_1_BYTES,
        };
        let root_desc_bytes = match version {
            RootSignatureVersion::V1_0 => 8usize,
            RootSignatureVersion::V1_1 => 12usize,
        };

        for (idx, param_bytes) in param_table
            .chunks_exact(RTS0_PARAM_HEADER_BYTES)
            .enumerate()
        {
            let param_type = read_u32_le(param_bytes, 0);
            let raw_vis = read_u32_le(param_bytes, 4);
            let data_off = read_u32_le(param_bytes, 8) as usize;

            let visibility = D3dShaderVisibility::from_u32(raw_vis).ok_or(
                DxilReflectError::InvalidShaderVisibility {
                    context: "parameter",
                    index: idx,
                    raw: raw_vis,
                },
            )?;

            let kind = match param_type {
                0 => {
                    // D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
                    if data_off < RTS0_HEADER_BYTES {
                        return Err(DxilReflectError::OutOfBounds {
                            fourcc: TAG,
                            offset: data_off,
                            length: 8,
                            chunk_len: payload.len(),
                        });
                    }
                    let tbl_hdr = ensure_subslice(TAG, payload, data_off, 8)?;
                    let num_ranges = read_u32_le(tbl_hdr, 0) as usize;
                    let ranges_off = read_u32_le(tbl_hdr, 4) as usize;

                    total_ranges =
                        total_ranges
                            .checked_add(num_ranges)
                            .ok_or_else(|| DxilReflectError::Overflow {
                                fourcc: TAG,
                                detail: "total descriptor ranges overflow".to_string(),
                            })?;
                    if total_ranges > MAX_TOTAL_DESCRIPTOR_RANGES {
                        return Err(DxilReflectError::TooManyDescriptorRanges {
                            count: total_ranges,
                            max: MAX_TOTAL_DESCRIPTOR_RANGES,
                        });
                    }

                    let mut ranges = Vec::new();
                    if num_ranges > 0 {
                        if ranges_off < RTS0_HEADER_BYTES {
                            return Err(DxilReflectError::OutOfBounds {
                                fourcc: TAG,
                                offset: ranges_off,
                                length: range_stride,
                                chunk_len: payload.len(),
                            });
                        }
                        let ranges_bytes = num_ranges.checked_mul(range_stride).ok_or_else(|| {
                            DxilReflectError::Overflow {
                                fourcc: TAG,
                                detail: format!(
                                    "parameter {idx} descriptor ranges size overflow"
                                ),
                            }
                        })?;
                        let range_table = ensure_subslice(TAG, payload, ranges_off, ranges_bytes)?;

                        ranges.reserve(num_ranges);
                        let is_v1_1 = version == RootSignatureVersion::V1_1;
                        for (r_idx, r_bytes) in range_table.chunks_exact(range_stride).enumerate() {
                            let raw_range_type = read_u32_le(r_bytes, 0);
                            let range_type = DescriptorRangeType::from_u32(raw_range_type).ok_or(
                                DxilReflectError::InvalidDescriptorRangeType {
                                    param_index: idx,
                                    range_index: r_idx,
                                    raw: raw_range_type,
                                },
                            )?;
                            let num_descriptors = read_u32_le(r_bytes, 4);
                            let base_shader_register = read_u32_le(r_bytes, 8);
                            let register_space = read_u32_le(r_bytes, 12);
                            if num_descriptors > 0
                                && num_descriptors != u32::MAX
                                && base_shader_register
                                    .checked_add(num_descriptors - 1)
                                    .is_none()
                            {
                                return Err(DxilReflectError::Overflow {
                                    fourcc: TAG,
                                    detail: format!(
                                        "parameter {idx} descriptor range {r_idx} register index overflow (base={base_shader_register}, count={num_descriptors})"
                                    ),
                                });
                            }
                            let (range_flags, offset_from_start) = if is_v1_1 {
                                (read_u32_le(r_bytes, 16), read_u32_le(r_bytes, 20))
                            } else {
                                (0u32, read_u32_le(r_bytes, 16))
                            };
                            ranges.push(DescriptorRange {
                                range_type,
                                num_descriptors,
                                base_shader_register,
                                register_space,
                                flags: range_flags,
                                offset_in_descriptors_from_table_start: offset_from_start,
                            });
                        }
                    }
                    RootParameterKind::DescriptorTable(ranges)
                }
                1 => {
                    // D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
                    if data_off < RTS0_HEADER_BYTES {
                        return Err(DxilReflectError::OutOfBounds {
                            fourcc: TAG,
                            offset: data_off,
                            length: 12,
                            chunk_len: payload.len(),
                        });
                    }
                    let rc = ensure_subslice(TAG, payload, data_off, 12)?;
                    RootParameterKind::Constants32Bit {
                        shader_register: read_u32_le(rc, 0),
                        register_space: read_u32_le(rc, 4),
                        num_32bit_values: read_u32_le(rc, 8),
                    }
                }
                2..=4 => {
                    // Root CBV / SRV / UAV
                    if data_off < RTS0_HEADER_BYTES {
                        return Err(DxilReflectError::OutOfBounds {
                            fourcc: TAG,
                            offset: data_off,
                            length: root_desc_bytes,
                            chunk_len: payload.len(),
                        });
                    }
                    let rd = ensure_subslice(TAG, payload, data_off, root_desc_bytes)?;
                    let shader_register = read_u32_le(rd, 0);
                    let register_space = read_u32_le(rd, 4);
                    let desc_flags = match version {
                        RootSignatureVersion::V1_0 => 0u32,
                        RootSignatureVersion::V1_1 => read_u32_le(rd, 8),
                    };
                    match param_type {
                        2 => RootParameterKind::Cbv {
                            shader_register,
                            register_space,
                            flags: desc_flags,
                        },
                        3 => RootParameterKind::Srv {
                            shader_register,
                            register_space,
                            flags: desc_flags,
                        },
                        _ => RootParameterKind::Uav {
                            shader_register,
                            register_space,
                            flags: desc_flags,
                        },
                    }
                }
                raw => {
                    return Err(DxilReflectError::InvalidRootParameterType { index: idx, raw });
                }
            };

            parameters.push(RootParameter { visibility, kind });
        }
    }

    let mut static_samplers = Vec::new();
    if num_static_samplers > 0 {
        if static_samplers_offset < RTS0_HEADER_BYTES {
            return Err(DxilReflectError::OutOfBounds {
                fourcc: TAG,
                offset: static_samplers_offset,
                length: RTS0_STATIC_SAMPLER_BYTES,
                chunk_len: payload.len(),
            });
        }
        let samplers_bytes = checked_mul_size(
            TAG,
            num_static_samplers,
            RTS0_STATIC_SAMPLER_BYTES,
            "static samplers table size overflow",
        )?;
        let sampler_table = ensure_subslice(TAG, payload, static_samplers_offset, samplers_bytes)?;

        static_samplers.reserve(num_static_samplers);
        for (idx, s_bytes) in sampler_table
            .chunks_exact(RTS0_STATIC_SAMPLER_BYTES)
            .enumerate()
        {
            let raw_vis = read_u32_le(s_bytes, 48);
            let shader_visibility = D3dShaderVisibility::from_u32(raw_vis).ok_or(
                DxilReflectError::InvalidShaderVisibility {
                    context: "static_sampler",
                    index: idx,
                    raw: raw_vis,
                },
            )?;
            static_samplers.push(StaticSamplerDesc {
                filter: read_u32_le(s_bytes, 0),
                address_u: read_u32_le(s_bytes, 4),
                address_v: read_u32_le(s_bytes, 8),
                address_w: read_u32_le(s_bytes, 12),
                mip_lod_bias_bits: read_u32_le(s_bytes, 16),
                max_anisotropy: read_u32_le(s_bytes, 20),
                comparison_func: read_u32_le(s_bytes, 24),
                border_color: read_u32_le(s_bytes, 28),
                min_lod_bits: read_u32_le(s_bytes, 32),
                max_lod_bits: read_u32_le(s_bytes, 36),
                shader_register: read_u32_le(s_bytes, 40),
                register_space: read_u32_le(s_bytes, 44),
                shader_visibility,
            });
        }
    }

    Ok(RootSignature {
        version,
        flags,
        parameters,
        static_samplers,
    })
}

/// Parse an `ISG1`, `OSG1`, `ISGN`, or `OSGN` stage signature chunk.
///
/// Strictly bounds-checked with bounded NUL-terminated ASCII/UTF-8 semantic name reads.
pub fn parse_signature_elements(
    fourcc: [u8; 4],
    payload: &[u8],
) -> Result<StageSignature, DxilReflectError> {
    let (tag, is_v1) = match &fourcc {
        b"ISG1" => ("ISG1", true),
        b"OSG1" => ("OSG1", true),
        b"PSG1" => ("PSG1", true),
        b"ISGN" => ("ISGN", false),
        b"OSGN" => ("OSGN", false),
        b"PCSG" => ("PCSG", false),
        _ => ("SIG", true),
    };

    if payload.len() < SIG_HEADER_BYTES {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: tag,
            actual: payload.len(),
            expected_min: SIG_HEADER_BYTES,
        });
    }

    let element_count = read_u32_le(payload, 0) as usize;
    let param_offset = read_u32_le(payload, 4) as usize;
    let stride = if is_v1 {
        SIG_V1_ELEMENT_BYTES
    } else {
        SIG_V0_ELEMENT_BYTES
    };

    let mut elements = Vec::new();
    if element_count > 0 {
        if param_offset < SIG_HEADER_BYTES {
            return Err(DxilReflectError::OutOfBounds {
                fourcc: tag,
                offset: param_offset,
                length: stride,
                chunk_len: payload.len(),
            });
        }
        let table_bytes = checked_mul_size(
            tag,
            element_count,
            stride,
            "signature element table size overflow",
        )?;
        let elem_table = ensure_subslice(tag, payload, param_offset, table_bytes)?;

        elements.reserve(element_count);
        for (idx, eb) in elem_table.chunks_exact(stride).enumerate() {
            let (
                stream,
                name_offset,
                semantic_index,
                system_value_type,
                raw_comp,
                register,
                mask,
                rw_mask,
                min_precision,
            ) = if is_v1 {
                (
                    read_u32_le(eb, 0),
                    read_u32_le(eb, 4),
                    read_u32_le(eb, 8),
                    read_u32_le(eb, 12),
                    read_u32_le(eb, 16),
                    read_u32_le(eb, 20),
                    eb[24],
                    eb[25],
                    read_u32_le(eb, 28),
                )
            } else {
                (
                    0u32,
                    read_u32_le(eb, 0),
                    read_u32_le(eb, 4),
                    read_u32_le(eb, 8),
                    read_u32_le(eb, 12),
                    read_u32_le(eb, 16),
                    eb[20],
                    eb[21],
                    0u32,
                )
            };

            let semantic_name = read_bounded_c_string(
                tag,
                payload,
                name_offset,
                SIG_HEADER_BYTES,
                idx,
                MAX_SEMANTIC_NAME_LEN,
            )?;
            elements.push(SignatureElement {
                stream,
                semantic_name,
                semantic_index,
                system_value_type,
                component_type: SignatureComponentType::from_u32(raw_comp),
                register,
                mask,
                rw_mask,
                min_precision,
            });
        }
    }

    Ok(StageSignature { fourcc, elements })
}

/// Parse a `PSV0` (Pipeline State Validation) chunk safely for stage, compute workgroup size,
/// and resource binding refinement.
pub fn parse_psv0_chunk(payload: &[u8]) -> Result<PsvInfo, DxilReflectError> {
    const TAG: &str = "PSV0";
    if payload.len() < 4 {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: payload.len(),
            expected_min: 4,
        });
    }

    let runtime_info_size = read_u32_le(payload, 0);
    let rt_size = runtime_info_size as usize;
    if rt_size < PSV_MIN_RUNTIME_INFO_BYTES {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: rt_size,
            expected_min: PSV_MIN_RUNTIME_INFO_BYTES,
        });
    }
    let rt = ensure_subslice(TAG, payload, 4, rt_size)?;
    let after_rt = 4 + rt_size;

    let shader_stage = if rt.len() >= 25 {
        Some(DxilShaderKind::from_u16(u16::from(rt[24])))
    } else {
        None
    };
    let sig_input_elements = rt.get(25).copied();
    let sig_output_elements = rt.get(26).copied();

    // PSVRuntimeInfo2 (48 bytes) stores NumThreadsX/Y/Z at offsets 36..48 for compute/mesh/amp.
    let workgroup_size = if rt.len() >= 48
        && matches!(
            shader_stage,
            Some(
                DxilShaderKind::Compute
                    | DxilShaderKind::Mesh
                    | DxilShaderKind::Amplification
            )
        ) {
        let x = read_u32_le(rt, 36);
        let y = read_u32_le(rt, 40);
        let z = read_u32_le(rt, 44);
        if x >= 1 && y >= 1 && z >= 1 {
            Some([x, y, z])
        } else {
            None
        }
    } else {
        None
    };

    let mut resources = Vec::new();
    let remaining_after_rt = payload.len() - after_rt;
    if remaining_after_rt > 0 && remaining_after_rt < 4 {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: remaining_after_rt,
            expected_min: 4,
        });
    }
    if remaining_after_rt >= 4 {
        let resource_count = read_u32_le(payload, after_rt) as usize;
        if resource_count > MAX_TOTAL_DESCRIPTOR_RANGES {
            return Err(DxilReflectError::TooManyDescriptorRanges {
                count: resource_count,
                max: MAX_TOTAL_DESCRIPTOR_RANGES,
            });
        }
        if resource_count > 0 {
            let bind_size_slice = ensure_subslice(TAG, payload, after_rt + 4, 4)?;
            let bind_info_size = read_u32_le(bind_size_slice, 0) as usize;
            if bind_info_size < 16 {
                return Err(DxilReflectError::TruncatedChunk {
                    fourcc: TAG,
                    actual: bind_info_size,
                    expected_min: 16,
                });
            }
            let table_start = after_rt + 8;
            let table_bytes = checked_mul_size(
                TAG,
                resource_count,
                bind_info_size,
                "PSV0 resource binding table size overflow",
            )?;
            let res_table = ensure_subslice(TAG, payload, table_start, table_bytes)?;

            resources.reserve(resource_count);
            let has_kind_and_flags = bind_info_size >= 24;
            for (i, rb) in res_table.chunks_exact(bind_info_size).enumerate() {
                let res_type = read_u32_le(rb, 0);
                let space = read_u32_le(rb, 4);
                let lower_bound = read_u32_le(rb, 8);
                let upper_bound = read_u32_le(rb, 12);
                if lower_bound > upper_bound {
                    return Err(DxilReflectError::InvalidResourceBounds {
                        fourcc: TAG,
                        index: i,
                        lower_bound,
                        upper_bound,
                    });
                }
                let (res_kind, res_flags) = if has_kind_and_flags {
                    (Some(read_u32_le(rb, 16)), Some(read_u32_le(rb, 20)))
                } else {
                    (None, None)
                };
                resources.push(PsvResourceBinding {
                    res_type,
                    space,
                    lower_bound,
                    upper_bound,
                    res_kind,
                    res_flags,
                });
            }
        }
    }

    Ok(PsvInfo {
        runtime_info_size,
        shader_stage,
        sig_input_elements,
        sig_output_elements,
        workgroup_size,
        resources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_bounded_c_string_handles_ascii_utf8_and_control_edge_cases() {
        let mut buf = vec![0u8; 8];
        buf.extend_from_slice(b"SV_Position\0");
        let utf8_off = buf.len() as u32;
        buf.extend_from_slice("TEX_αβ\0".as_bytes());
        let c0_off = buf.len() as u32;
        buf.extend_from_slice(b"BAD\x07NAME\0");
        let del_off = buf.len() as u32;
        buf.extend_from_slice(b"DEL\x7fCHAR\0");
        let c1_off = buf.len() as u32;
        buf.extend_from_slice("C1\u{0085}CTL\0".as_bytes());
        let empty_off = buf.len() as u32;
        buf.push(0);
        let unterminated_off = buf.len() as u32;
        buf.extend_from_slice(b"NO_NUL");

        assert_eq!(
            read_bounded_c_string("ISG1", &buf, 8, 8, 0, MAX_SEMANTIC_NAME_LEN).unwrap(),
            "SV_Position"
        );
        assert_eq!(
            read_bounded_c_string("ISG1", &buf, utf8_off, 8, 1, MAX_SEMANTIC_NAME_LEN).unwrap(),
            "TEX_αβ"
        );
        assert!(read_bounded_c_string("ISG1", &buf, 4, 8, 2, MAX_SEMANTIC_NAME_LEN).is_err());
        assert!(read_bounded_c_string("ISG1", &buf, c0_off, 8, 3, MAX_SEMANTIC_NAME_LEN).is_err());
        assert!(read_bounded_c_string("ISG1", &buf, del_off, 8, 4, MAX_SEMANTIC_NAME_LEN).is_err());
        assert!(read_bounded_c_string("ISG1", &buf, c1_off, 8, 5, MAX_SEMANTIC_NAME_LEN).is_err());
        assert!(read_bounded_c_string("ISG1", &buf, empty_off, 8, 6, MAX_SEMANTIC_NAME_LEN).is_err());
        assert!(
            read_bounded_c_string("ISG1", &buf, unterminated_off, 8, 7, MAX_SEMANTIC_NAME_LEN)
                .is_err()
        );
    }

    #[test]
    fn parse_psv0_handles_24_byte_records_and_rejects_inverted_bounds() {
        let mut payload = Vec::new();
        // PSVRuntimeInfo2 (48 bytes) for Compute with workgroup (8, 8, 1).
        payload.extend_from_slice(&48u32.to_le_bytes());
        let mut rt = [0u8; 48];
        rt[24] = 5; // Compute
        rt[25] = 0;
        rt[26] = 0;
        rt[36..40].copy_from_slice(&8u32.to_le_bytes());
        rt[40..44].copy_from_slice(&8u32.to_le_bytes());
        rt[44..48].copy_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&rt);
        // 1 resource record of 24 bytes.
        payload.extend_from_slice(&1u32.to_le_bytes());
        payload.extend_from_slice(&24u32.to_le_bytes());
        payload.extend_from_slice(&1u32.to_le_bytes()); // res_type
        payload.extend_from_slice(&0u32.to_le_bytes()); // space
        payload.extend_from_slice(&2u32.to_le_bytes()); // lower
        payload.extend_from_slice(&5u32.to_le_bytes()); // upper
        payload.extend_from_slice(&6u32.to_le_bytes()); // kind
        payload.extend_from_slice(&0x10u32.to_le_bytes()); // flags

        let info = parse_psv0_chunk(&payload).expect("valid PSV0");
        assert_eq!(info.shader_stage, Some(DxilShaderKind::Compute));
        assert_eq!(info.workgroup_size, Some([8, 8, 1]));
        assert_eq!(info.resources.len(), 1);
        assert_eq!(info.resources[0].res_kind, Some(6));
        assert_eq!(info.resources[0].res_flags, Some(0x10));

        // Corrupt lower_bound > upper_bound.
        let lower_pos = 4 + 48 + 8 + 8;
        payload[lower_pos..lower_pos + 4].copy_from_slice(&9u32.to_le_bytes());
        assert!(matches!(
            parse_psv0_chunk(&payload),
            Err(DxilReflectError::InvalidResourceBounds { .. })
        ));
    }
}
