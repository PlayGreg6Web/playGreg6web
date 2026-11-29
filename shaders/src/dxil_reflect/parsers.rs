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

pub(super) fn ensure_slice(
    fourcc: &'static str,
    bytes: &[u8],
    offset: usize,
    length: usize,
) -> Result<(), DxilReflectError> {
    let end = offset.checked_add(length).ok_or_else(|| DxilReflectError::Overflow {
        fourcc,
        detail: format!("offset {offset} + length {length} overflow"),
    })?;
    if end > bytes.len() {
        return Err(DxilReflectError::OutOfBounds {
            fourcc,
            offset,
            length,
            chunk_len: bytes.len(),
        });
    }
    Ok(())
}

pub(super) fn read_bounded_c_string(
    fourcc: &'static str,
    bytes: &[u8],
    offset: u32,
    min_offset: usize,
    element_index: usize,
    max_len: usize,
) -> Result<String, DxilReflectError> {
    let off = offset as usize;
    if off < min_offset || off >= bytes.len() {
        return Err(DxilReflectError::InvalidSignatureString {
            fourcc,
            element_index,
            offset,
        });
    }
    let tail = &bytes[off..];
    let limit = tail.len().min(max_len);
    let nul_pos = tail[..limit].iter().position(|&b| b == 0).ok_or(
        DxilReflectError::InvalidSignatureString {
            fourcc,
            element_index,
            offset,
        },
    )?;
    if nul_pos == 0 {
        return Err(DxilReflectError::InvalidSignatureString {
            fourcc,
            element_index,
            offset,
        });
    }
    let text = std::str::from_utf8(&tail[..nul_pos]).map_err(|_| {
        DxilReflectError::InvalidSignatureString {
            fourcc,
            element_index,
            offset,
        }
    })?;
    if !text.chars().all(|c| !c.is_control()) {
        return Err(DxilReflectError::InvalidSignatureString {
            fourcc,
            element_index,
            offset,
        });
    }
    Ok(text.to_string())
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
    let size_in_uint32 = read_u32_checked(TAG, payload, 4)? as usize;
    if size_in_uint32 > 0 {
        let program_bytes =
            checked_mul_size(TAG, size_in_uint32, 4, "DXIL program dword size overflow")?;
        ensure_slice(TAG, payload, 0, program_bytes)?;
    }
    let bitcode_offset = read_u32_checked(TAG, payload, 16)? as usize;
    let bitcode_size = read_u32_checked(TAG, payload, 20)? as usize;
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

    let raw_version = read_u32_checked(TAG, payload, 0)?;
    let version = match raw_version {
        1 => RootSignatureVersion::V1_0,
        2 => RootSignatureVersion::V1_1,
        other => return Err(DxilReflectError::UnsupportedRootSignatureVersion(other)),
    };
    let num_parameters = read_u32_checked(TAG, payload, 4)? as usize;
    let parameters_offset = read_u32_checked(TAG, payload, 8)? as usize;
    let num_static_samplers = read_u32_checked(TAG, payload, 12)? as usize;
    let static_samplers_offset = read_u32_checked(TAG, payload, 16)? as usize;
    let flags = read_u32_checked(TAG, payload, 20)?;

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
        ensure_slice(TAG, payload, parameters_offset, table_bytes)?;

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

        for idx in 0..num_parameters {
            let entry_delta = checked_mul_size(
                TAG,
                idx,
                RTS0_PARAM_HEADER_BYTES,
                "parameter entry offset overflow",
            )?;
            let entry_off = checked_add_offset(
                TAG,
                parameters_offset,
                entry_delta,
                "parameter entry offset overflow",
            )?;
            let param_type = read_u32_checked(TAG, payload, entry_off)?;
            let raw_vis = read_u32_checked(
                TAG,
                payload,
                checked_add_offset(TAG, entry_off, 4, "parameter visibility offset overflow")?,
            )?;
            let data_off = read_u32_checked(
                TAG,
                payload,
                checked_add_offset(TAG, entry_off, 8, "parameter data offset overflow")?,
            )? as usize;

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
                    ensure_slice(TAG, payload, data_off, 8)?;
                    let num_ranges = read_u32_checked(TAG, payload, data_off)? as usize;
                    let ranges_off = read_u32_checked(
                        TAG,
                        payload,
                        checked_add_offset(TAG, data_off, 4, "descriptor table ranges_off overflow")?,
                    )? as usize;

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
                        let ranges_bytes = checked_mul_size(
                            TAG,
                            num_ranges,
                            range_stride,
                            &format!("parameter {idx} descriptor ranges size overflow"),
                        )?;
                        ensure_slice(TAG, payload, ranges_off, ranges_bytes)?;

                        ranges.reserve(num_ranges);
                        for r_idx in 0..num_ranges {
                            let r_delta = checked_mul_size(
                                TAG,
                                r_idx,
                                range_stride,
                                "descriptor range offset overflow",
                            )?;
                            let r_off = checked_add_offset(
                                TAG,
                                ranges_off,
                                r_delta,
                                "descriptor range offset overflow",
                            )?;
                            let raw_range_type = read_u32_checked(TAG, payload, r_off)?;
                            let range_type = DescriptorRangeType::from_u32(raw_range_type).ok_or(
                                DxilReflectError::InvalidDescriptorRangeType {
                                    param_index: idx,
                                    range_index: r_idx,
                                    raw: raw_range_type,
                                },
                            )?;
                            let num_descriptors = read_u32_checked(
                                TAG,
                                payload,
                                checked_add_offset(TAG, r_off, 4, "range count offset overflow")?,
                            )?;
                            let base_shader_register = read_u32_checked(
                                TAG,
                                payload,
                                checked_add_offset(TAG, r_off, 8, "range base register offset overflow")?,
                            )?;
                            let register_space = read_u32_checked(
                                TAG,
                                payload,
                                checked_add_offset(TAG, r_off, 12, "range space offset overflow")?,
                            )?;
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
                            let (range_flags, offset_from_start) = match version {
                                RootSignatureVersion::V1_0 => (
                                    0u32,
                                    read_u32_checked(
                                        TAG,
                                        payload,
                                        checked_add_offset(
                                            TAG,
                                            r_off,
                                            16,
                                            "range table offset overflow",
                                        )?,
                                    )?,
                                ),
                                RootSignatureVersion::V1_1 => (
                                    read_u32_checked(
                                        TAG,
                                        payload,
                                        checked_add_offset(TAG, r_off, 16, "range flags offset overflow")?,
                                    )?,
                                    read_u32_checked(
                                        TAG,
                                        payload,
                                        checked_add_offset(
                                            TAG,
                                            r_off,
                                            20,
                                            "range table offset overflow",
                                        )?,
                                    )?,
                                ),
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
                    ensure_slice(TAG, payload, data_off, 12)?;
                    RootParameterKind::Constants32Bit {
                        shader_register: read_u32_checked(TAG, payload, data_off)?,
                        register_space: read_u32_checked(
                            TAG,
                            payload,
                            checked_add_offset(TAG, data_off, 4, "root constants space offset overflow")?,
                        )?,
                        num_32bit_values: read_u32_checked(
                            TAG,
                            payload,
                            checked_add_offset(TAG, data_off, 8, "root constants count offset overflow")?,
                        )?,
                    }
                }
                2 | 3 | 4 => {
                    // Root CBV / SRV / UAV
                    if data_off < RTS0_HEADER_BYTES {
                        return Err(DxilReflectError::OutOfBounds {
                            fourcc: TAG,
                            offset: data_off,
                            length: root_desc_bytes,
                            chunk_len: payload.len(),
                        });
                    }
                    ensure_slice(TAG, payload, data_off, root_desc_bytes)?;
                    let shader_register = read_u32_checked(TAG, payload, data_off)?;
                    let register_space = read_u32_checked(
                        TAG,
                        payload,
                        checked_add_offset(TAG, data_off, 4, "root descriptor space offset overflow")?,
                    )?;
                    let desc_flags = match version {
                        RootSignatureVersion::V1_0 => 0u32,
                        RootSignatureVersion::V1_1 => read_u32_checked(
                            TAG,
                            payload,
                            checked_add_offset(TAG, data_off, 8, "root descriptor flags offset overflow")?,
                        )?,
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
        ensure_slice(TAG, payload, static_samplers_offset, samplers_bytes)?;

        static_samplers.reserve(num_static_samplers);
        for idx in 0..num_static_samplers {
            let s_delta = checked_mul_size(
                TAG,
                idx,
                RTS0_STATIC_SAMPLER_BYTES,
                "static sampler entry offset overflow",
            )?;
            let s_off = checked_add_offset(
                TAG,
                static_samplers_offset,
                s_delta,
                "static sampler entry offset overflow",
            )?;
            let raw_vis = read_u32_checked(
                TAG,
                payload,
                checked_add_offset(TAG, s_off, 48, "static sampler visibility offset overflow")?,
            )?;
            let shader_visibility = D3dShaderVisibility::from_u32(raw_vis).ok_or(
                DxilReflectError::InvalidShaderVisibility {
                    context: "static_sampler",
                    index: idx,
                    raw: raw_vis,
                },
            )?;
            static_samplers.push(StaticSamplerDesc {
                filter: read_u32_checked(TAG, payload, s_off)?,
                address_u: read_u32_checked(TAG, payload, s_off + 4)?,
                address_v: read_u32_checked(TAG, payload, s_off + 8)?,
                address_w: read_u32_checked(TAG, payload, s_off + 12)?,
                mip_lod_bias_bits: read_u32_checked(TAG, payload, s_off + 16)?,
                max_anisotropy: read_u32_checked(TAG, payload, s_off + 20)?,
                comparison_func: read_u32_checked(TAG, payload, s_off + 24)?,
                border_color: read_u32_checked(TAG, payload, s_off + 28)?,
                min_lod_bits: read_u32_checked(TAG, payload, s_off + 32)?,
                max_lod_bits: read_u32_checked(TAG, payload, s_off + 36)?,
                shader_register: read_u32_checked(TAG, payload, s_off + 40)?,
                register_space: read_u32_checked(TAG, payload, s_off + 44)?,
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

    let element_count = read_u32_checked(tag, payload, 0)? as usize;
    let param_offset = read_u32_checked(tag, payload, 4)? as usize;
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
        ensure_slice(tag, payload, param_offset, table_bytes)?;

        elements.reserve(element_count);
        for idx in 0..element_count {
            let elem_delta = checked_mul_size(tag, idx, stride, "signature element offset overflow")?;
            let off = checked_add_offset(
                tag,
                param_offset,
                elem_delta,
                "signature element offset overflow",
            )?;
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
                    read_u32_checked(tag, payload, off)?,
                    read_u32_checked(tag, payload, off + 4)?,
                    read_u32_checked(tag, payload, off + 8)?,
                    read_u32_checked(tag, payload, off + 12)?,
                    read_u32_checked(tag, payload, off + 16)?,
                    read_u32_checked(tag, payload, off + 20)?,
                    read_u8_checked(tag, payload, off + 24)?,
                    read_u8_checked(tag, payload, off + 25)?,
                    read_u32_checked(tag, payload, off + 28)?,
                )
            } else {
                (
                    0u32,
                    read_u32_checked(tag, payload, off)?,
                    read_u32_checked(tag, payload, off + 4)?,
                    read_u32_checked(tag, payload, off + 8)?,
                    read_u32_checked(tag, payload, off + 12)?,
                    read_u32_checked(tag, payload, off + 16)?,
                    read_u8_checked(tag, payload, off + 20)?,
                    read_u8_checked(tag, payload, off + 21)?,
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

    let runtime_info_size = read_u32_checked(TAG, payload, 0)?;
    let rt_size = runtime_info_size as usize;
    if rt_size < PSV_MIN_RUNTIME_INFO_BYTES {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: rt_size,
            expected_min: PSV_MIN_RUNTIME_INFO_BYTES,
        });
    }
    ensure_slice(TAG, payload, 4, rt_size)?;

    let after_rt = checked_add_offset(TAG, 4, rt_size, "PSV0 runtime info end offset overflow")?;
    let rt = &payload[4..after_rt];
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
        let x = read_u32_checked(TAG, rt, 36)?;
        let y = read_u32_checked(TAG, rt, 40)?;
        let z = read_u32_checked(TAG, rt, 44)?;
        if x >= 1 && y >= 1 && z >= 1 {
            Some([x, y, z])
        } else {
            None
        }
    } else {
        None
    };

    let mut resources = Vec::new();
    let remaining_after_rt = payload.len().saturating_sub(after_rt);
    if remaining_after_rt > 0 && remaining_after_rt < 4 {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: remaining_after_rt,
            expected_min: 4,
        });
    }
    if remaining_after_rt >= 4 {
        let resource_count = read_u32_checked(TAG, payload, after_rt)? as usize;
        if resource_count > MAX_TOTAL_DESCRIPTOR_RANGES {
            return Err(DxilReflectError::TooManyDescriptorRanges {
                count: resource_count,
                max: MAX_TOTAL_DESCRIPTOR_RANGES,
            });
        }
        if resource_count > 0 {
            let bind_size_off =
                checked_add_offset(TAG, after_rt, 4, "PSV0 bind_info_size offset overflow")?;
            ensure_slice(TAG, payload, bind_size_off, 4)?;
            let bind_info_size = read_u32_checked(TAG, payload, bind_size_off)? as usize;
            if bind_info_size < 16 {
                return Err(DxilReflectError::TruncatedChunk {
                    fourcc: TAG,
                    actual: bind_info_size,
                    expected_min: 16,
                });
            }
            let table_start =
                checked_add_offset(TAG, after_rt, 8, "PSV0 resource table start overflow")?;
            let table_bytes = checked_mul_size(
                TAG,
                resource_count,
                bind_info_size,
                "PSV0 resource binding table size overflow",
            )?;
            ensure_slice(TAG, payload, table_start, table_bytes)?;

            resources.reserve(resource_count);
            for i in 0..resource_count {
                let entry_delta = checked_mul_size(
                    TAG,
                    i,
                    bind_info_size,
                    "PSV0 resource entry offset overflow",
                )?;
                let off = checked_add_offset(
                    TAG,
                    table_start,
                    entry_delta,
                    "PSV0 resource entry offset overflow",
                )?;
                let res_type = read_u32_checked(TAG, payload, off)?;
                let space = read_u32_checked(TAG, payload, off + 4)?;
                let lower_bound = read_u32_checked(TAG, payload, off + 8)?;
                let upper_bound = read_u32_checked(TAG, payload, off + 12)?;
                if lower_bound > upper_bound {
                    return Err(DxilReflectError::InvalidResourceBounds {
                        fourcc: TAG,
                        index: i,
                        lower_bound,
                        upper_bound,
                    });
                }
                let (res_kind, res_flags) = if bind_info_size >= 24 {
                    (
                        Some(read_u32_checked(TAG, payload, off + 16)?),
                        Some(read_u32_checked(TAG, payload, off + 20)?),
                    )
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
