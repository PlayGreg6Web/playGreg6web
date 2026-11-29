use std::fs;
use std::path::Path;

use crate::convert::{fnv1a_64, format_shader_hash};
use crate::dxil_reflect::sanitize_source_path;
use crate::rdna2_to_wgsl::{
    Rdna2TranslateOptions, parse_fssm_stage_metadata, translate_rdna2_to_wgsl,
};

use super::batch::{TranslatedStageData, TranslatedStageOutcome};
use super::json::{JsonParser, JsonValue};
use super::scan::{
    parse_manifest_hex_u64, parse_manifest_stage, stage_to_override,
    validate_manifest_relative_path,
};
use super::types::{
    MIN_RDNA2_BLOB_BYTES, PIPELINE_DUMP_SCHEMA, PIPELINE_DUMP_SCHEMA_VERSION,
    PipelineDumpManifest, PipelineDumpNativeStage, Rdna2PackError, Rdna2PackOptions,
};

/// Parse a `playgta6-pipeline-dump` `manifest.json` document (schema version 1) with zero
/// external dependencies.
///
/// Validates `"schema": "playgta6-pipeline-dump"`, `"schema_version": 1` (if present), and
/// extracts every entry in `"native_stages"` (`code_identity`, `stage`, `code_file`, and optional
/// `identity` / `code_bytes`).
pub fn parse_pipeline_dump_manifest(
    json_text: &str,
) -> Result<PipelineDumpManifest, Rdna2PackError> {
    let root = JsonParser::new(json_text)
        .parse_root()
        .map_err(Rdna2PackError::InvalidManifest)?;

    if root.as_object().is_none() {
        return Err(Rdna2PackError::InvalidManifest(
            "manifest root must be a JSON object".to_string(),
        ));
    }

    let schema = root
        .get("schema")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            Rdna2PackError::InvalidManifest(
                "missing string field \"schema\" (expected \"playgta6-pipeline-dump\")".to_string(),
            )
        })?;
    if schema != PIPELINE_DUMP_SCHEMA {
        return Err(Rdna2PackError::InvalidManifest(format!(
            "unsupported manifest schema '{schema}' (expected '{PIPELINE_DUMP_SCHEMA}')"
        )));
    }

    let schema_version = match root.get("schema_version") {
        Some(v) => {
            let ver = v.as_u64().ok_or_else(|| {
                Rdna2PackError::InvalidManifest(
                    "\"schema_version\" must be an unsigned integer".to_string(),
                )
            })?;
            if ver != PIPELINE_DUMP_SCHEMA_VERSION {
                return Err(Rdna2PackError::InvalidManifest(format!(
                    "unsupported manifest schema_version {ver} (expected {PIPELINE_DUMP_SCHEMA_VERSION})"
                )));
            }
            ver
        }
        None => PIPELINE_DUMP_SCHEMA_VERSION,
    };

    let native_stages_arr = root
        .get("native_stages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            Rdna2PackError::InvalidManifest("missing array field \"native_stages\"".to_string())
        })?;

    let mut native_stages = Vec::with_capacity(native_stages_arr.len());
    for (idx, item) in native_stages_arr.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(Rdna2PackError::InvalidManifest(format!(
                "native_stages[{idx}] must be a JSON object"
            )));
        }

        let code_id_raw = item
            .get("code_identity")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                Rdna2PackError::InvalidManifest(format!(
                    "native_stages[{idx}] missing string field \"code_identity\""
                ))
            })?;
        let code_identity = parse_manifest_hex_u64(code_id_raw).ok_or_else(|| {
            Rdna2PackError::InvalidManifest(format!(
                "native_stages[{idx}] has invalid hex code_identity '{code_id_raw}'"
            ))
        })?;

        let identity = match item.get("identity").and_then(JsonValue::as_str) {
            Some(s) if !s.is_empty() => Some(parse_manifest_hex_u64(s).ok_or_else(|| {
                Rdna2PackError::InvalidManifest(format!(
                    "native_stages[{idx}] has invalid hex identity '{s}'"
                ))
            })?),
            _ => None,
        };

        let stage_raw = item
            .get("stage")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                Rdna2PackError::InvalidManifest(format!(
                    "native_stages[{idx}] missing string field \"stage\""
                ))
            })?;
        let (stage, is_mesh) = parse_manifest_stage(stage_raw).ok_or_else(|| {
            Rdna2PackError::InvalidManifest(format!(
                "native_stages[{idx}] has unsupported stage '{stage_raw}' (expected 'vertex', 'pixel', 'compute', or 'mesh')"
            ))
        })?;

        let code_file = item
            .get("code_file")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                Rdna2PackError::InvalidManifest(format!(
                    "native_stages[{idx}] missing string field \"code_file\""
                ))
            })?;
        let _ = validate_manifest_relative_path(code_file)?;

        let code_bytes = match item.get("code_bytes") {
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                Rdna2PackError::InvalidManifest(format!(
                    "native_stages[{idx}] field \"code_bytes\" must be an unsigned integer"
                ))
            })?),
            None => None,
        };

        let metadata_file = match item.get("metadata_file").and_then(JsonValue::as_str) {
            Some(s) if !s.is_empty() => {
                let _ = validate_manifest_relative_path(s)?;
                Some(s.to_string())
            }
            _ => None,
        };

        native_stages.push(PipelineDumpNativeStage {
            code_identity,
            identity,
            stage,
            is_mesh,
            code_file: code_file.to_string(),
            code_bytes,
            metadata_file,
        });
    }

    Ok(PipelineDumpManifest {
        schema: schema.to_string(),
        schema_version,
        native_stages,
    })
}

pub(super) fn translate_manifest_stage(
    entry: &PipelineDumpNativeStage,
    canonical_parent: &Path,
    options: &Rdna2PackOptions,
) -> TranslatedStageOutcome {
    let make_shader_failure = |reason: String| -> TranslatedStageOutcome {
        TranslatedStageOutcome::Failed {
            error: Some(Rdna2PackError::ShaderFailed {
                code_identity: Some(entry.code_identity),
                stage: Some(entry.stage),
                reason: reason.clone(),
            }),
            reason,
        }
    };

    let rel_path = match validate_manifest_relative_path(&entry.code_file) {
        Ok(p) => p,
        Err(err) => {
            let reason = err.to_string();
            return TranslatedStageOutcome::Failed {
                error: Some(err),
                reason,
            };
        }
    };

    let joined = canonical_parent.join(&rel_path);
    let canonical_file = match fs::canonicalize(&joined) {
        Ok(target) => target,
        Err(err) => {
            return make_shader_failure(format!(
                "failed to locate code_file '{}': {}",
                sanitize_source_path(&rel_path, None),
                err.kind()
            ));
        }
    };

    if !canonical_file.starts_with(canonical_parent) {
        return make_shader_failure(
            "code_file resolves outside the manifest directory".to_string(),
        );
    }

    match fs::metadata(&canonical_file) {
        Ok(m) if m.is_file() => {}
        _ => {
            return make_shader_failure("code_file is not a regular file".to_string());
        }
    }

    let bytes = match fs::read(&canonical_file) {
        Ok(b) => b,
        Err(err) => {
            return make_shader_failure(format!("failed to read code_file: {}", err.kind()));
        }
    };

    let actual_hash = fnv1a_64(&bytes);
    if actual_hash != entry.code_identity {
        return TranslatedStageOutcome::Failed {
            error: Some(Rdna2PackError::HashMismatch {
                expected: entry.code_identity,
                actual: actual_hash,
                stage: entry.stage,
            }),
            reason: format!(
                "FNV-1a 64 hash mismatch: expected {}, actual {}",
                format_shader_hash(entry.code_identity),
                format_shader_hash(actual_hash)
            ),
        };
    }

    if bytes.len() < MIN_RDNA2_BLOB_BYTES {
        return make_shader_failure(format!(
            "RDNA2 blob too short ({} bytes, minimum {MIN_RDNA2_BLOB_BYTES})",
            bytes.len()
        ));
    }

    let fssm_meta = entry
        .metadata_file
        .as_deref()
        .and_then(|meta_rel| validate_manifest_relative_path(meta_rel).ok())
        .map(|rel| canonical_parent.join(rel))
        .or_else(|| Some(canonical_file.with_extension("meta")))
        .and_then(|candidate| fs::canonicalize(candidate).ok())
        .filter(|canon| {
            canon.starts_with(canonical_parent) && fs::metadata(canon).is_ok_and(|m| m.is_file())
        })
        .and_then(|canon| fs::read(canon).ok())
        .and_then(|meta_bytes| parse_fssm_stage_metadata(&meta_bytes))
        .or_else(|| options.translate.fssm_meta.clone());

    let translate_opts = Rdna2TranslateOptions {
        stage: stage_to_override(entry.stage, entry.is_mesh),
        entry_point: options.translate.entry_point.clone(),
        min_cbv_vec4_count: options.translate.min_cbv_vec4_count,
        workgroup_size: options.translate.workgroup_size,
        workgroup_id_sgpr_base: options.translate.workgroup_id_sgpr_base,
        preserve_fragment_interpolation: options.translate.preserve_fragment_interpolation,
        fssm_meta,
        wave_emul_mode: options.translate.wave_emul_mode,
    };

    match translate_rdna2_to_wgsl(&bytes, &translate_opts) {
        Ok(out) if out.naga_validated => {
            if let Some(max_wgsl) = options.max_wgsl_bytes
                && out.wgsl.len() > max_wgsl
            {
                TranslatedStageOutcome::Oversize {
                    is_mesh: out.mesh_output.is_some(),
                }
            } else {
                TranslatedStageOutcome::Translated(TranslatedStageData::from_output(out))
            }
        }
        Ok(_) => make_shader_failure("translated WGSL did not pass Naga validation".to_string()),
        Err(err) => make_shader_failure(format!("RDNA2->WGSL translation failed: {err}")),
    }
}
