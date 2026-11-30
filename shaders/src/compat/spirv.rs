use std::collections::BTreeSet;

use crate::convert::{SPIRV_HEADER_BYTES, SPIRV_MAGIC};

use super::naga_audit::check_workgroup_size_with_limits;
use super::types::{
    CompatAudit, CompatIssue, CompatIssueKind, CompatSeverity, SanitizeOptions, SanitizedSpirv,
    SpirvStreamError, WEBGPU_MAX_BIND_GROUPS, WebGpuLimits,
};

// ---------------------------------------------------------------------------
// SPIR-V Binary Format Constants (Khronos SPIR-V Unified Registry)
// ---------------------------------------------------------------------------

pub(super) const SPIRV_HEADER_WORDS: usize = 5;

// Opcodes
pub(super) const OP_EXTENSION: u16 = 10;
pub(super) const OP_EXT_INST_IMPORT: u16 = 11;
pub(super) const OP_EXT_INST: u16 = 12;
pub(super) const OP_ENTRY_POINT: u16 = 15;
pub(super) const OP_EXECUTION_MODE: u16 = 16;
pub(super) const OP_CAPABILITY: u16 = 17;
pub(super) const OP_TYPE_INT: u16 = 21;
pub(super) const OP_TYPE_FLOAT: u16 = 22;
pub(super) const OP_TYPE_POINTER: u16 = 32;
pub(super) const OP_VARIABLE: u16 = 59;
pub(super) const OP_DECORATE: u16 = 71;
pub(super) const OP_EXECUTION_MODE_ID: u16 = 331;

// Decorations
pub(super) const DECORATION_DESCRIPTOR_SET: u32 = 34;
pub(super) const DECORATION_NON_UNIFORM: u32 = 5300;

// Capabilities
pub(super) const CAP_GEOMETRY: u32 = 2;
pub(super) const CAP_TESSELLATION: u32 = 3;
pub(super) const CAP_FLOAT16: u32 = 9;
pub(super) const CAP_FLOAT64: u32 = 10;
pub(super) const CAP_INT64: u32 = 11;
pub(super) const CAP_CLIP_DISTANCE: u32 = 32;
pub(super) const CAP_SUBGROUP_DISPATCH: u32 = 58;
pub(super) const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub(super) const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub(super) const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub(super) const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub(super) const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub(super) const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
pub(super) const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
pub(super) const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
pub(super) const CAP_SUBGROUP_BALLOT_KHR: u32 = 4423;
pub(super) const CAP_SUBGROUP_VOTE_KHR: u32 = 4431;
pub(super) const CAP_DENORM_PRESERVE: u32 = 4464;
pub(super) const CAP_DENORM_FLUSH_TO_ZERO: u32 = 4465;
pub(super) const CAP_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
pub(super) const CAP_ROUNDING_MODE_RTE: u32 = 4467;
pub(super) const CAP_ROUNDING_MODE_RTZ: u32 = 4468;
pub(super) const CAP_RAY_QUERY_PROVISIONAL_KHR: u32 = 4471;
pub(super) const CAP_RAY_QUERY_KHR: u32 = 4472;
pub(super) const CAP_RAY_TRACING_KHR: u32 = 4479;
pub(super) const CAP_DESCRIPTOR_HEAP_EXT: u32 = 5128;
pub(super) const CAP_MESH_SHADING_NV: u32 = 5266;
pub(super) const CAP_MESH_SHADING_EXT: u32 = 5283;
pub(super) const CAP_GROUP_NON_UNIFORM_PARTITIONED_EXT: u32 = 5297;
pub(super) const CAP_SHADER_NON_UNIFORM: u32 = 5301;
pub(super) const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
pub(super) const CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
pub(super) const CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
pub(super) const CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
pub(super) const CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
pub(super) const CAP_INPUT_ATTACHMENT_ARRAY_NON_UNIFORM_INDEXING: u32 = 5310;
pub(super) const CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5311;
pub(super) const CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5312;
pub(super) const CAP_RAY_TRACING_POSITION_FETCH_KHR: u32 = 5336;
pub(super) const CAP_RAY_TRACING_NV: u32 = 5340;
pub(super) const CAP_RAY_TRACING_MOTION_BLUR_NV: u32 = 5341;
pub(super) const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
pub(super) const CAP_RAY_TRACING_PROVISIONAL_KHR: u32 = 5353;
pub(super) const CAP_RAY_TRACING_OPACITY_MICROMAP_EXT: u32 = 5381;
pub(super) const CAP_BINDLESS_TEXTURE_NV: u32 = 5390;
pub(super) const CAP_RAY_QUERY_POSITION_FETCH_KHR: u32 = 5391;
pub(super) const CAP_GROUP_NON_UNIFORM_ROTATE_KHR: u32 = 6026;
pub(super) const CAP_BINDLESS_IMAGES_INTEL: u32 = 6528;

// Execution Models
pub(super) const EXEC_MODEL_TESSELLATION_CONTROL: u32 = 1;
pub(super) const EXEC_MODEL_TESSELLATION_EVALUATION: u32 = 2;
pub(super) const EXEC_MODEL_GEOMETRY: u32 = 3;
pub(super) const EXEC_MODEL_TASK_NV: u32 = 5267;
pub(super) const EXEC_MODEL_MESH_NV: u32 = 5268;
pub(super) const EXEC_MODEL_RAY_GENERATION_KHR: u32 = 5313;
pub(super) const EXEC_MODEL_INTERSECTION_KHR: u32 = 5314;
pub(super) const EXEC_MODEL_ANY_HIT_KHR: u32 = 5315;
pub(super) const EXEC_MODEL_CLOSEST_HIT_KHR: u32 = 5316;
pub(super) const EXEC_MODEL_MISS_KHR: u32 = 5317;
pub(super) const EXEC_MODEL_CALLABLE_KHR: u32 = 5318;
pub(super) const EXEC_MODEL_TASK_EXT: u32 = 5364;
pub(super) const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution Modes
pub(super) const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub(super) const EXEC_MODE_SUBGROUP_SIZE: u32 = 35;
pub(super) const EXEC_MODE_SUBGROUPS_PER_WORKGROUP: u32 = 36;
pub(super) const EXEC_MODE_SUBGROUPS_PER_WORKGROUP_ID: u32 = 37;
pub(super) const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
pub(super) const EXEC_MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR: u32 = 4421;
pub(super) const EXEC_MODE_DENORM_PRESERVE: u32 = 4459;
pub(super) const EXEC_MODE_DENORM_FLUSH_TO_ZERO: u32 = 4460;
pub(super) const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
pub(super) const EXEC_MODE_ROUNDING_MODE_RTE: u32 = 4462;
pub(super) const EXEC_MODE_ROUNDING_MODE_RTZ: u32 = 4463;

// Storage Classes
pub(super) const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
pub(super) const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;


// ---------------------------------------------------------------------------
// SPIR-V Byte <-> Word Helpers
// ---------------------------------------------------------------------------

/// Safely convert a little-endian SPIR-V byte slice into 32-bit words without panicking.
pub fn spirv_bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>, SpirvStreamError> {
    if bytes.len() < SPIRV_HEADER_BYTES {
        return Err(SpirvStreamError::TooShort {
            actual_words: bytes.len() / 4,
            min_words: SPIRV_HEADER_WORDS,
        });
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(SpirvStreamError::UnalignedByteLength {
            byte_len: bytes.len(),
        });
    }

    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(words)
}

/// Convert a SPIR-V 32-bit word stream back into little-endian bytes.
pub fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Convenience wrapper around [`sanitize_spirv_words`] operating directly on raw SPIR-V bytes.
pub fn sanitize_spirv_bytes(
    bytes: &[u8],
    options: &SanitizeOptions,
) -> Result<(Vec<u8>, CompatAudit), SpirvStreamError> {
    let sanitized = sanitize_spirv_bytes_to_words(bytes, options)?;
    if sanitized.audit.rewritten_instructions == 0 {
        return Ok((bytes.to_vec(), sanitized.audit));
    }
    Ok((spirv_words_to_bytes(&sanitized.words), sanitized.audit))
}

/// Convert raw SPIR-V bytes to 32-bit words and sanitize in-place (single word-buffer allocation),
/// avoiding an extra `Vec<u32>` clone and byte re-serialization when feeding directly into Naga.
pub(crate) fn sanitize_spirv_bytes_to_words(
    bytes: &[u8],
    options: &SanitizeOptions,
) -> Result<SanitizedSpirv, SpirvStreamError> {
    let words = spirv_bytes_to_words(bytes)?;
    sanitize_spirv_words_owned(words, options)
}

// ---------------------------------------------------------------------------
// SPIR-V Word-Stream Rewriter & Pre-Pass Auditor
// ---------------------------------------------------------------------------

/// Parse, audit, and safely sanitize a SPIR-V 32-bit word stream for WebGPU lowering.
///
/// Guarantees bounds-checked parsing and never panics on malformed or truncated inputs.
pub fn sanitize_spirv_words(
    words: &[u32],
    options: &SanitizeOptions,
) -> Result<SanitizedSpirv, SpirvStreamError> {
    if words.len() < SPIRV_HEADER_WORDS {
        return Err(SpirvStreamError::TooShort {
            actual_words: words.len(),
            min_words: SPIRV_HEADER_WORDS,
        });
    }

    let magic = words[0];
    if magic != SPIRV_MAGIC {
        return Err(SpirvStreamError::InvalidMagic {
            magic,
            is_big_endian: magic == SPIRV_MAGIC.swap_bytes(),
        });
    }

    sanitize_spirv_words_owned(words.to_vec(), options)
}

fn sanitize_spirv_words_owned(
    mut words: Vec<u32>,
    options: &SanitizeOptions,
) -> Result<SanitizedSpirv, SpirvStreamError> {
    if words.len() < SPIRV_HEADER_WORDS {
        return Err(SpirvStreamError::TooShort {
            actual_words: words.len(),
            min_words: SPIRV_HEADER_WORDS,
        });
    }

    let magic = words[0];
    if magic != SPIRV_MAGIC {
        return Err(SpirvStreamError::InvalidMagic {
            magic,
            is_big_endian: magic == SPIRV_MAGIC.swap_bytes(),
        });
    }

    let original_word_count = words.len();
    let mut audit = CompatAudit {
        issues: Vec::new(),
        rewritten_instructions: 0,
        original_word_count,
        sanitized_word_count: 0,
    };

    let mut stripped_non_semantic_sets: BTreeSet<u32> = BTreeSet::new();
    let mut stripped_non_semantic_calls: usize = 0;

    let mut offset = SPIRV_HEADER_WORDS;
    let mut write_pos = SPIRV_HEADER_WORDS;
    while offset < original_word_count {
        let header = words[offset];
        let word_count = (header >> 16) as usize;
        let opcode = (header & 0xffff) as u16;

        if word_count == 0 {
            return Err(SpirvStreamError::InvalidWordCount {
                word_offset: offset,
                opcode,
            });
        }

        let Some(end) = offset.checked_add(word_count) else {
            return Err(SpirvStreamError::TruncatedInstruction {
                word_offset: offset,
                opcode,
                declared_words: word_count,
                available_words: original_word_count - offset,
            });
        };

        if end > original_word_count {
            return Err(SpirvStreamError::TruncatedInstruction {
                word_offset: offset,
                opcode,
                declared_words: word_count,
                available_words: original_word_count - offset,
            });
        }

        let inst = &words[offset..end];
        let mut keep = true;

        match opcode {
            OP_EXTENSION => {
                if let Some(ext_name) = decode_spirv_string(&inst[1..]) {
                    keep = handle_extension(&ext_name, options, &mut audit);
                }
            }
            OP_CAPABILITY => {
                if let Some(&cap) = inst.get(1) {
                    keep = handle_capability(cap, options, &mut audit);
                }
            }
            OP_EXT_INST_IMPORT => {
                if inst.len() >= 3
                    && let Some(set_name) = decode_spirv_string(&inst[2..])
                {
                    let set_id = inst[1];
                    if set_name.starts_with("NonSemantic.") {
                        if options.strip_non_semantic {
                            stripped_non_semantic_sets.insert(set_id);
                            audit.rewritten_instructions =
                                audit.rewritten_instructions.saturating_add(1);
                            audit.push_unique(CompatIssue {
                                severity: CompatSeverity::Rewritten,
                                kind: CompatIssueKind::NonSemanticStripped,
                                message: format!(
                                    "stripped OpExtInstImport \"{set_name}\" (%{set_id})"
                                ),
                                hint: None,
                            });
                            keep = false;
                        } else {
                            audit.push_unique(CompatIssue {
                                severity: CompatSeverity::Warning,
                                kind: CompatIssueKind::NonSemanticExtensionPresent,
                                message: format!(
                                    "unstripped non-semantic instruction set \"{set_name}\" (%{set_id})"
                                ),
                                hint: Some(
                                    "enable sanitization (strip_non_semantic) to strip NonSemantic.* debug instructions"
                                        .to_string(),
                                ),
                            });
                        }
                    }
                }
            }
            OP_EXT_INST => {
                // OpExtInst: [header, result_type, result_id, set_id, instruction, operands...]
                if inst.len() >= 5
                    && !stripped_non_semantic_sets.is_empty()
                    && stripped_non_semantic_sets.contains(&inst[3])
                {
                    stripped_non_semantic_calls = stripped_non_semantic_calls.saturating_add(1);
                    audit.rewritten_instructions = audit.rewritten_instructions.saturating_add(1);
                    keep = false;
                }
            }
            OP_ENTRY_POINT => {
                if let Some(&exec_model) = inst.get(1) {
                    audit_execution_model(exec_model, &mut audit);
                }
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                if let Some(&mode) = inst.get(2) {
                    keep = handle_execution_mode(opcode, mode, inst, options, &mut audit);
                }
            }
            OP_TYPE_FLOAT => {
                if let Some(&width) = inst.get(2)
                    && width == 64
                {
                    audit.push_once_per_kind(CompatIssue {
                        severity: CompatSeverity::Blocker,
                        kind: CompatIssueKind::Float64,
                        message: "SPIR-V declares 64-bit float type (OpTypeFloat 64)".to_string(),
                        hint: Some(
                            "WebGPU baseline does not support f64; lower double precision to f32 or emulated double-float"
                                .to_string(),
                        ),
                    });
                }
            }
            OP_TYPE_INT => {
                if let Some(&width) = inst.get(2)
                    && width == 64
                {
                    audit.push_once_per_kind(CompatIssue {
                        severity: CompatSeverity::Blocker,
                        kind: CompatIssueKind::Int64,
                        message: "SPIR-V declares 64-bit integer type (OpTypeInt 64)".to_string(),
                        hint: Some(
                            "WebGPU baseline WGSL lacks i64/u64; split 64-bit integers into vec2<u32> pairs"
                                .to_string(),
                        ),
                    });
                }
            }
            OP_TYPE_POINTER | OP_VARIABLE => {
                // OpTypePointer: [header, result_id, storage_class, type_id]
                // OpVariable:    [header, result_type, result_id, storage_class, ...]
                let storage_class = if opcode == OP_TYPE_POINTER {
                    inst.get(2).copied()
                } else {
                    inst.get(3).copied()
                };
                if let Some(sc) = storage_class {
                    audit_storage_class(sc, &mut audit);
                }
            }
            OP_DECORATE => {
                // OpDecorate: [header, target_id, decoration, operands...]
                if let Some(&decoration) = inst.get(2) {
                    match decoration {
                        DECORATION_NON_UNIFORM => {
                            audit.push_once_per_kind(CompatIssue {
                                severity: CompatSeverity::Blocker,
                                kind: CompatIssueKind::BindlessDescriptorIndexing,
                                message: "SPIR-V uses NonUniform decoration (non-uniform descriptor indexing)".to_string(),
                                hint: Some(
                                    "WebGPU baseline lacks non-uniform descriptor indexing; lower to bounded bind groups"
                                        .to_string(),
                                ),
                            });
                        }
                        DECORATION_DESCRIPTOR_SET => {
                            if let Some(&set) = inst.get(3)
                                && set >= WEBGPU_MAX_BIND_GROUPS
                            {
                                audit.push_once_per_kind(CompatIssue {
                                    severity: CompatSeverity::Blocker,
                                    kind: CompatIssueKind::BindGroupLimitExceeded,
                                    message: format!(
                                        "SPIR-V uses DescriptorSet {set}, exceeding WebGPU baseline maxBindGroups ({WEBGPU_MAX_BIND_GROUPS}; valid groups 0..{WEBGPU_MAX_BIND_GROUPS})"
                                    ),
                                    hint: Some(
                                        "pack descriptor sets into <= 4 bind groups for WebGPU baseline compatibility"
                                            .to_string(),
                                    ),
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        if keep {
            if write_pos != offset {
                words.copy_within(offset..end, write_pos);
            }
            write_pos += word_count;
        }

        offset = end;
    }

    words.truncate(write_pos);

    if stripped_non_semantic_calls > 0 {
        audit.push_unique(CompatIssue {
            severity: CompatSeverity::Rewritten,
            kind: CompatIssueKind::NonSemanticStripped,
            message: format!(
                "stripped {stripped_non_semantic_calls} NonSemantic OpExtInst debug call(s)"
            ),
            hint: None,
        });
    }

    audit.sanitized_word_count = words.len();
    audit.sort_deterministic();

    Ok(SanitizedSpirv { words, audit })
}

pub(super) fn decode_spirv_string(operand_words: &[u32]) -> Option<String> {
    if operand_words.is_empty() {
        return None;
    }
    let mut raw = Vec::with_capacity(operand_words.len().saturating_mul(4));
    let mut found_nul = false;
    'outer: for &word in operand_words {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                found_nul = true;
                break 'outer;
            }
            raw.push(byte);
        }
    }
    if !found_nul {
        return None;
    }
    String::from_utf8(raw).ok()
}

fn handle_extension(ext_name: &str, options: &SanitizeOptions, audit: &mut CompatAudit) -> bool {
    match ext_name {
        "SPV_KHR_float_controls" | "SPV_KHR_float_controls2" => {
            if options.strip_float_controls {
                audit.rewritten_instructions = audit.rewritten_instructions.saturating_add(1);
                audit.push_unique(CompatIssue {
                    severity: CompatSeverity::Rewritten,
                    kind: CompatIssueKind::FloatControlsStripped,
                    message: format!("stripped OpExtension \"{ext_name}\""),
                    hint: None,
                });
                return false;
            }
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::FloatControlsUnsupported,
                message: format!("SPIR-V uses unsupported extension \"{ext_name}\""),
                hint: Some(
                    "enable strip_float_controls (or pass --no-float-controls upstream) for WebGPU lowering"
                        .to_string(),
                ),
            });
            true
        }
        "SPV_KHR_non_semantic_info" => {
            if options.strip_non_semantic {
                audit.rewritten_instructions = audit.rewritten_instructions.saturating_add(1);
                audit.push_unique(CompatIssue {
                    severity: CompatSeverity::Rewritten,
                    kind: CompatIssueKind::NonSemanticStripped,
                    message: format!("stripped OpExtension \"{ext_name}\""),
                    hint: None,
                });
                return false;
            }
            audit.push_unique(CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::NonSemanticExtensionPresent,
                message: format!("unstripped OpExtension \"{ext_name}\""),
                hint: Some(
                    "enable strip_non_semantic to remove non-semantic debug extensions".to_string(),
                ),
            });
            true
        }
        "SPV_EXT_mesh_shader" | "SPV_NV_mesh_shader" => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::MeshShader,
                message: format!("SPIR-V uses mesh shader extension \"{ext_name}\""),
                hint: Some(
                    "WebGPU baseline lacks mesh/task stages; lower upstream with --mesh-compute"
                        .to_string(),
                ),
            });
            true
        }
        "SPV_KHR_ray_tracing"
        | "SPV_KHR_ray_query"
        | "SPV_NV_ray_tracing"
        | "SPV_KHR_ray_tracing_position_fetch"
        | "SPV_KHR_ray_tracing_maintenance1" => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::RayTracing,
                message: format!("SPIR-V uses ray tracing extension \"{ext_name}\""),
                hint: Some(
                    "WebGPU baseline does not support hardware ray tracing / ray queries"
                        .to_string(),
                ),
            });
            true
        }
        "SPV_EXT_descriptor_indexing" | "SPV_EXT_descriptor_heap" => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::BindlessDescriptorIndexing,
                message: format!("SPIR-V uses bindless descriptor extension \"{ext_name}\""),
                hint: Some(
                    "WebGPU baseline lacks unbounded bindless arrays; lower to texture arrays or bounded bind groups"
                        .to_string(),
                ),
            });
            true
        }
        "SPV_KHR_shader_ballot"
        | "SPV_KHR_shader_vote"
        | "SPV_KHR_subgroup_uniform_control_flow"
        | "SPV_KHR_subgroup_rotate"
        | "SPV_KHR_shader_subgroup_extended_types" => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::SubgroupWave64,
                message: format!("SPIR-V uses subgroup extension \"{ext_name}\""),
                hint: Some(
                    "WebGPU baseline lacks guaranteed Wave64 subgroups; compile upstream with --wave64-emulate"
                        .to_string(),
                ),
            });
            true
        }
        "SPV_KHR_physical_storage_buffer" => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::PhysicalStorageBuffer,
                message: format!("SPIR-V uses physical storage buffer extension \"{ext_name}\""),
                hint: Some(
                    "WebGPU lacks raw GPU pointers; lower buffer device addresses to storage buffer offsets"
                        .to_string(),
                ),
            });
            true
        }
        _ => true,
    }
}

fn handle_capability(cap: u32, options: &SanitizeOptions, audit: &mut CompatAudit) -> bool {
    match cap {
        CAP_DENORM_PRESERVE
        | CAP_DENORM_FLUSH_TO_ZERO
        | CAP_SIGNED_ZERO_INF_NAN_PRESERVE
        | CAP_ROUNDING_MODE_RTE
        | CAP_ROUNDING_MODE_RTZ => {
            let name = float_control_capability_name(cap);
            if options.strip_float_controls {
                audit.rewritten_instructions = audit.rewritten_instructions.saturating_add(1);
                audit.push_unique(CompatIssue {
                    severity: CompatSeverity::Rewritten,
                    kind: CompatIssueKind::FloatControlsStripped,
                    message: format!("stripped OpCapability {name}"),
                    hint: None,
                });
                return false;
            }
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::FloatControlsUnsupported,
                message: format!("SPIR-V declares float-control capability {name}"),
                hint: Some(
                    "enable strip_float_controls (or pass --no-float-controls upstream) for WebGPU lowering"
                        .to_string(),
                ),
            });
            true
        }
        CAP_MESH_SHADING_EXT | CAP_MESH_SHADING_NV => {
            let name = if cap == CAP_MESH_SHADING_EXT {
                "MeshShadingEXT"
            } else {
                "MeshShadingNV"
            };
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::MeshShader,
                message: format!("SPIR-V declares unsupported capability {name}"),
                hint: Some(
                    "WebGPU baseline lacks mesh/task stages; lower upstream with --mesh-compute"
                        .to_string(),
                ),
            });
            true
        }
        CAP_RAY_QUERY_PROVISIONAL_KHR
        | CAP_RAY_QUERY_KHR
        | CAP_RAY_TRACING_KHR
        | CAP_RAY_TRACING_POSITION_FETCH_KHR
        | CAP_RAY_TRACING_NV
        | CAP_RAY_TRACING_MOTION_BLUR_NV
        | CAP_RAY_TRACING_PROVISIONAL_KHR
        | CAP_RAY_TRACING_OPACITY_MICROMAP_EXT
        | CAP_RAY_QUERY_POSITION_FETCH_KHR => {
            let name = ray_tracing_capability_name(cap);
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::RayTracing,
                message: format!("SPIR-V declares unsupported ray tracing capability {name}"),
                hint: Some(
                    "WebGPU baseline does not support hardware ray tracing / ray queries"
                        .to_string(),
                ),
            });
            true
        }
        CAP_FLOAT64 => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::Float64,
                message: "SPIR-V declares unsupported capability Float64".to_string(),
                hint: Some(
                    "WebGPU baseline does not support f64; lower double precision to f32 or emulated double-float"
                        .to_string(),
                ),
            });
            true
        }
        CAP_INT64 => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::Int64,
                message: "SPIR-V declares unsupported capability Int64".to_string(),
                hint: Some(
                    "WebGPU baseline WGSL lacks i64/u64; split 64-bit integers into vec2<u32> pairs"
                        .to_string(),
                ),
            });
            true
        }
        CAP_SUBGROUP_DISPATCH
        | CAP_GROUP_NON_UNIFORM
        | CAP_GROUP_NON_UNIFORM_VOTE
        | CAP_GROUP_NON_UNIFORM_ARITHMETIC
        | CAP_GROUP_NON_UNIFORM_BALLOT
        | CAP_GROUP_NON_UNIFORM_SHUFFLE
        | CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE
        | CAP_GROUP_NON_UNIFORM_CLUSTERED
        | CAP_GROUP_NON_UNIFORM_QUAD
        | CAP_SUBGROUP_BALLOT_KHR
        | CAP_SUBGROUP_VOTE_KHR
        | CAP_GROUP_NON_UNIFORM_PARTITIONED_EXT
        | CAP_GROUP_NON_UNIFORM_ROTATE_KHR => {
            let name = subgroup_capability_name(cap);
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::SubgroupWave64,
                message: format!("SPIR-V declares subgroup capability {name}"),
                hint: Some(
                    "WebGPU baseline lacks guaranteed Wave64 subgroups; compile upstream with --wave64-emulate"
                        .to_string(),
                ),
            });
            true
        }
        CAP_DESCRIPTOR_HEAP_EXT
        | CAP_SHADER_NON_UNIFORM
        | CAP_RUNTIME_DESCRIPTOR_ARRAY
        | CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING
        | CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING
        | CAP_INPUT_ATTACHMENT_ARRAY_NON_UNIFORM_INDEXING
        | CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING
        | CAP_BINDLESS_TEXTURE_NV
        | CAP_BINDLESS_IMAGES_INTEL => {
            let name = bindless_capability_name(cap);
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::BindlessDescriptorIndexing,
                message: format!("SPIR-V declares bindless/non-uniform capability {name}"),
                hint: Some(
                    "WebGPU baseline lacks bindless descriptor indexing; lower to texture arrays or bounded bind groups"
                        .to_string(),
                ),
            });
            true
        }
        CAP_GEOMETRY => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::GeometryShader,
                message: "SPIR-V declares unsupported capability Geometry".to_string(),
                hint: Some(
                    "WebGPU does not support geometry shaders; lower geometry amplification to compute"
                        .to_string(),
                ),
            });
            true
        }
        CAP_TESSELLATION => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::Tessellation,
                message: "SPIR-V declares unsupported capability Tessellation".to_string(),
                hint: Some(
                    "WebGPU does not support hull/domain tessellation stages; lower to compute pre-pass"
                        .to_string(),
                ),
            });
            true
        }
        CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::PhysicalStorageBuffer,
                message: "SPIR-V declares unsupported capability PhysicalStorageBufferAddresses"
                    .to_string(),
                hint: Some(
                    "WebGPU lacks raw GPU pointers; lower buffer device addresses to storage buffer offsets"
                        .to_string(),
                ),
            });
            true
        }
        _ => true,
    }
}

fn handle_execution_mode(
    opcode: u16,
    mode: u32,
    inst: &[u32],
    options: &SanitizeOptions,
    audit: &mut CompatAudit,
) -> bool {
    match mode {
        EXEC_MODE_DENORM_PRESERVE
        | EXEC_MODE_DENORM_FLUSH_TO_ZERO
        | EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE
        | EXEC_MODE_ROUNDING_MODE_RTE
        | EXEC_MODE_ROUNDING_MODE_RTZ => {
            let name = float_control_exec_mode_name(mode);
            if options.strip_float_controls {
                audit.rewritten_instructions = audit.rewritten_instructions.saturating_add(1);
                audit.push_unique(CompatIssue {
                    severity: CompatSeverity::Rewritten,
                    kind: CompatIssueKind::FloatControlsStripped,
                    message: format!("stripped OpExecutionMode {name}"),
                    hint: None,
                });
                return false;
            }
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::FloatControlsUnsupported,
                message: format!("SPIR-V uses unsupported float-control execution mode {name}"),
                hint: Some(
                    "enable strip_float_controls (or pass --no-float-controls upstream) for WebGPU lowering"
                        .to_string(),
                ),
            });
            true
        }
        EXEC_MODE_LOCAL_SIZE if opcode == OP_EXECUTION_MODE => {
            if inst.len() >= 6 {
                let x = inst[3];
                let y = inst[4];
                let z = inst[5];
                check_workgroup_size([x, y, z], None, audit);
            }
            true
        }
        EXEC_MODE_LOCAL_SIZE_ID if opcode == OP_EXECUTION_MODE_ID => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::OverrideWorkgroupSize,
                message: "SPIR-V uses OpExecutionModeId LocalSizeId (specialization-constant workgroup size); verify runtime values stay within WebGPU default limits".to_string(),
                hint: Some(
                    "ensure specialized workgroup dimensions stay within 256x256x64 and <= 256 invocations"
                        .to_string(),
                ),
            });
            true
        }
        EXEC_MODE_SUBGROUP_SIZE
        | EXEC_MODE_SUBGROUPS_PER_WORKGROUP
        | EXEC_MODE_SUBGROUPS_PER_WORKGROUP_ID
        | EXEC_MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR => {
            let detail = if mode == EXEC_MODE_SUBGROUP_SIZE {
                if let Some(&size) = inst.get(3) {
                    format!("SPIR-V requests OpExecutionMode SubgroupSize({size})")
                } else {
                    "SPIR-V requests OpExecutionMode SubgroupSize".to_string()
                }
            } else {
                format!("SPIR-V uses subgroup execution mode ({mode})")
            };
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::SubgroupWave64,
                message: detail,
                hint: Some(
                    "WebGPU baseline lacks fixed Wave64 subgroup sizing; compile upstream with --wave64-emulate"
                        .to_string(),
                ),
            });
            true
        }
        _ => true,
    }
}

fn audit_execution_model(exec_model: u32, audit: &mut CompatAudit) {
    match exec_model {
        EXEC_MODEL_TESSELLATION_CONTROL | EXEC_MODEL_TESSELLATION_EVALUATION => {
            let name = if exec_model == EXEC_MODEL_TESSELLATION_CONTROL {
                "TessellationControl"
            } else {
                "TessellationEvaluation"
            };
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::Tessellation,
                message: format!("SPIR-V entry point uses unsupported execution model {name}"),
                hint: Some(
                    "WebGPU does not support tessellation stages; lower to compute pre-pass"
                        .to_string(),
                ),
            });
        }
        EXEC_MODEL_GEOMETRY => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::GeometryShader,
                message: "SPIR-V entry point uses unsupported execution model Geometry".to_string(),
                hint: Some(
                    "WebGPU does not support geometry shaders; lower geometry amplification to compute"
                        .to_string(),
                ),
            });
        }
        EXEC_MODEL_TASK_NV | EXEC_MODEL_MESH_NV | EXEC_MODEL_TASK_EXT | EXEC_MODEL_MESH_EXT => {
            let name = match exec_model {
                EXEC_MODEL_TASK_NV => "TaskNV",
                EXEC_MODEL_MESH_NV => "MeshNV",
                EXEC_MODEL_TASK_EXT => "TaskEXT",
                _ => "MeshEXT",
            };
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::MeshShader,
                message: format!("SPIR-V entry point uses unsupported execution model {name}"),
                hint: Some(
                    "WebGPU baseline lacks mesh/task stages; lower upstream with --mesh-compute"
                        .to_string(),
                ),
            });
        }
        EXEC_MODEL_RAY_GENERATION_KHR
        | EXEC_MODEL_INTERSECTION_KHR
        | EXEC_MODEL_ANY_HIT_KHR
        | EXEC_MODEL_CLOSEST_HIT_KHR
        | EXEC_MODEL_MISS_KHR
        | EXEC_MODEL_CALLABLE_KHR => {
            let name = match exec_model {
                EXEC_MODEL_RAY_GENERATION_KHR => "RayGenerationKHR",
                EXEC_MODEL_INTERSECTION_KHR => "IntersectionKHR",
                EXEC_MODEL_ANY_HIT_KHR => "AnyHitKHR",
                EXEC_MODEL_CLOSEST_HIT_KHR => "ClosestHitKHR",
                EXEC_MODEL_MISS_KHR => "MissKHR",
                _ => "CallableKHR",
            };
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::RayTracing,
                message: format!("SPIR-V entry point uses unsupported execution model {name}"),
                hint: Some(
                    "WebGPU baseline does not support hardware ray tracing stages".to_string(),
                ),
            });
        }
        _ => {}
    }
}

fn audit_storage_class(storage_class: u32, audit: &mut CompatAudit) {
    match storage_class {
        STORAGE_CLASS_PUSH_CONSTANT => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::PushConstants,
                message: "SPIR-V uses PushConstant storage class".to_string(),
                hint: Some(
                    "WebGPU baseline lacks push constants; lower root constants to a uniform buffer binding"
                        .to_string(),
                ),
            });
        }
        STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER => {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::PhysicalStorageBuffer,
                message: "SPIR-V uses PhysicalStorageBuffer storage class".to_string(),
                hint: Some(
                    "WebGPU lacks raw GPU pointers; lower buffer device addresses to storage buffer offsets"
                        .to_string(),
                ),
            });
        }
        _ => {}
    }
}

fn check_workgroup_size(size: [u32; 3], entry_point: Option<&str>, audit: &mut CompatAudit) {
    check_workgroup_size_with_limits(size, entry_point, &WebGpuLimits::webgpu_baseline(), audit);
}

fn float_control_capability_name(cap: u32) -> &'static str {
    match cap {
        CAP_DENORM_PRESERVE => "DenormPreserve",
        CAP_DENORM_FLUSH_TO_ZERO => "DenormFlushToZero",
        CAP_SIGNED_ZERO_INF_NAN_PRESERVE => "SignedZeroInfNanPreserve",
        CAP_ROUNDING_MODE_RTE => "RoundingModeRTE",
        CAP_ROUNDING_MODE_RTZ => "RoundingModeRTZ",
        _ => "FloatControls",
    }
}

fn float_control_exec_mode_name(mode: u32) -> &'static str {
    match mode {
        EXEC_MODE_DENORM_PRESERVE => "DenormPreserve",
        EXEC_MODE_DENORM_FLUSH_TO_ZERO => "DenormFlushToZero",
        EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE => "SignedZeroInfNanPreserve",
        EXEC_MODE_ROUNDING_MODE_RTE => "RoundingModeRTE",
        EXEC_MODE_ROUNDING_MODE_RTZ => "RoundingModeRTZ",
        _ => "FloatControls",
    }
}

fn ray_tracing_capability_name(cap: u32) -> &'static str {
    match cap {
        CAP_RAY_QUERY_PROVISIONAL_KHR => "RayQueryProvisionalKHR",
        CAP_RAY_QUERY_KHR => "RayQueryKHR",
        CAP_RAY_TRACING_KHR => "RayTracingKHR",
        CAP_RAY_TRACING_POSITION_FETCH_KHR => "RayTracingPositionFetchKHR",
        CAP_RAY_TRACING_NV => "RayTracingNV",
        CAP_RAY_TRACING_MOTION_BLUR_NV => "RayTracingMotionBlurNV",
        CAP_RAY_TRACING_PROVISIONAL_KHR => "RayTracingProvisionalKHR",
        CAP_RAY_TRACING_OPACITY_MICROMAP_EXT => "RayTracingOpacityMicromapEXT",
        CAP_RAY_QUERY_POSITION_FETCH_KHR => "RayQueryPositionFetchKHR",
        _ => "RayTracing",
    }
}

fn subgroup_capability_name(cap: u32) -> &'static str {
    match cap {
        CAP_SUBGROUP_DISPATCH => "SubgroupDispatch",
        CAP_GROUP_NON_UNIFORM => "GroupNonUniform",
        CAP_GROUP_NON_UNIFORM_VOTE => "GroupNonUniformVote",
        CAP_GROUP_NON_UNIFORM_ARITHMETIC => "GroupNonUniformArithmetic",
        CAP_GROUP_NON_UNIFORM_BALLOT => "GroupNonUniformBallot",
        CAP_GROUP_NON_UNIFORM_SHUFFLE => "GroupNonUniformShuffle",
        CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE => "GroupNonUniformShuffleRelative",
        CAP_GROUP_NON_UNIFORM_CLUSTERED => "GroupNonUniformClustered",
        CAP_GROUP_NON_UNIFORM_QUAD => "GroupNonUniformQuad",
        CAP_SUBGROUP_BALLOT_KHR => "SubgroupBallotKHR",
        CAP_SUBGROUP_VOTE_KHR => "SubgroupVoteKHR",
        CAP_GROUP_NON_UNIFORM_PARTITIONED_EXT => "GroupNonUniformPartitionedEXT",
        CAP_GROUP_NON_UNIFORM_ROTATE_KHR => "GroupNonUniformRotateKHR",
        _ => "Subgroup",
    }
}

fn bindless_capability_name(cap: u32) -> &'static str {
    match cap {
        CAP_DESCRIPTOR_HEAP_EXT => "DescriptorHeapEXT",
        CAP_SHADER_NON_UNIFORM => "ShaderNonUniform",
        CAP_RUNTIME_DESCRIPTOR_ARRAY => "RuntimeDescriptorArray",
        CAP_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING => "UniformBufferArrayNonUniformIndexing",
        CAP_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING => "SampledImageArrayNonUniformIndexing",
        CAP_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING => "StorageBufferArrayNonUniformIndexing",
        CAP_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING => "StorageImageArrayNonUniformIndexing",
        CAP_INPUT_ATTACHMENT_ARRAY_NON_UNIFORM_INDEXING => "InputAttachmentArrayNonUniformIndexing",
        CAP_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING => {
            "UniformTexelBufferArrayNonUniformIndexing"
        }
        CAP_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING => {
            "StorageTexelBufferArrayNonUniformIndexing"
        }
        CAP_BINDLESS_TEXTURE_NV => "BindlessTextureNV",
        CAP_BINDLESS_IMAGES_INTEL => "BindlessImagesINTEL",
        _ => "DescriptorIndexing",
    }
}
