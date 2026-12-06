use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use crate::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use crate::dxbc::parse_dxbc_chunks;
use crate::dxil_reflect::{
    SignatureComponentType, parse_signature_elements, sanitize_source_path,
};
use crate::rdna2::{Rdna2InferredStage, analyze_program};
use crate::rdna2_to_wgsl::{
    MrtOutputType, Rdna2TranslateOptions, WgslStageParamInfo, dxgi_format_mrt_output_type,
    mesh_compute_pack_key, parse_fssm_stage_metadata,
};

use super::batch::{TranslatedStageData, TranslatedStageOutcome};
use super::json::{JsonParser, JsonValue};
use super::storage_format_hints::translate_with_hints;
use super::scan::{
    parse_filename_hint, parse_manifest_hex_u64, parse_manifest_stage, stage_to_override,
    validate_manifest_relative_path,
};
use super::types::{
    MIN_RDNA2_BLOB_BYTES, PIPELINE_DUMP_SCHEMA, PIPELINE_DUMP_SCHEMA_VERSION,
    PipelineDumpComputePipeline, PipelineDumpDxilEntry, PipelineDumpGraphicsPipeline,
    PipelineDumpManifest, PipelineDumpNativeStage, PipelineDumpStageRef, Rdna2PackError,
    Rdna2PackOptions,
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
                "native_stages[{idx}] has unsupported stage '{stage_raw}' (expected 'vertex', 'pixel', 'compute', 'mesh', or 'as')"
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
            register_metadata_file: None,
        });
    }
    link_compute_register_metadata(&root, &mut native_stages);

    let mut dxil = Vec::new();
    if let Some(dxil_arr) = root.get("dxil").and_then(JsonValue::as_array) {
        for item in dxil_arr {
            if item.as_object().is_none() {
                continue;
            }
            let Some(id) = item
                .get("identity")
                .and_then(JsonValue::as_str)
                .and_then(parse_manifest_hex_u64)
            else {
                continue;
            };
            let Some(file) = item
                .get("file")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            if validate_manifest_relative_path(file).is_ok() {
                dxil.push(PipelineDumpDxilEntry {
                    identity: id,
                    file: file.to_string(),
                });
            }
        }
    }

    let parse_stage_ref = |val: Option<&JsonValue>| -> Option<PipelineDumpStageRef> {
        let obj = val?;
        obj.as_object()?;
        let parse_opt = |field: &str| {
            obj.get(field)
                .and_then(JsonValue::as_str)
                .filter(|s| !s.is_empty())
                .and_then(parse_manifest_hex_u64)
        };
        let dxil_identity = parse_opt("dxil_identity");
        let native_code_identity = parse_opt("native_code_identity");
        let native_identity = parse_opt("native_identity");
        let embedded_code_identity = parse_opt("embedded_code_identity");
        if dxil_identity.is_none()
            && native_code_identity.is_none()
            && native_identity.is_none()
            && embedded_code_identity.is_none()
        {
            return None;
        }
        Some(PipelineDumpStageRef {
            dxil_identity,
            native_code_identity,
            native_identity,
            embedded_code_identity,
        })
    };

    let mut pipelines = Vec::new();
    if let Some(pipe_arr) = root.get("pipelines").and_then(JsonValue::as_array) {
        for item in pipe_arr {
            if item.as_object().is_none() {
                continue;
            }
            let vs = parse_stage_ref(item.get("vs"));
            let ms = parse_stage_ref(item.get("ms")).or_else(|| parse_stage_ref(item.get("mesh")));
            let as_stage = parse_stage_ref(item.get("as"))
                .or_else(|| parse_stage_ref(item.get("amplification")));
            let ps = parse_stage_ref(item.get("ps"));
            let mut rtv_formats = Vec::new();
            if let Some(arr) = item.get("rtv_formats").and_then(JsonValue::as_array) {
                for fmt_val in arr.iter().take(8) {
                    if let Some(code) = fmt_val.as_u64().and_then(|v| u32::try_from(v).ok()) {
                        rtv_formats.push(code);
                    } else {
                        rtv_formats.push(0);
                    }
                }
            }
            let rect_list = matches!(item.get("rect_list"), Some(JsonValue::Bool(true)));
            let has_per_vertex_input_layout = item
                .get("input_layout")
                .and_then(JsonValue::as_array)
                .is_some_and(|elements| {
                    elements.iter().any(|el| {
                        !matches!(el.get("per_instance"), Some(JsonValue::Bool(true)))
                    })
                });
            if vs.is_some()
                || ms.is_some()
                || as_stage.is_some()
                || ps.is_some()
                || !rtv_formats.is_empty()
            {
                pipelines.push(PipelineDumpGraphicsPipeline {
                    vs,
                    ms,
                    as_stage,
                    ps,
                    rtv_formats,
                    rect_list,
                    has_per_vertex_input_layout,
                });
            }
        }
    }

    let mut compute_pipelines = Vec::new();
    if let Some(comp_arr) = root.get("compute_pipelines").and_then(JsonValue::as_array) {
        for item in comp_arr {
            if item.as_object().is_none() {
                continue;
            }
            let cs = parse_stage_ref(item.get("cs"));
            if cs.is_some() {
                compute_pipelines.push(PipelineDumpComputePipeline { cs });
            }
        }
    }

    Ok(PipelineDumpManifest {
        schema: schema.to_string(),
        schema_version,
        native_stages,
        dxil,
        pipelines,
        compute_pipelines,
    })
}

/// Points each compute native stage at the `.meta` of its DXIL container's own native stage
/// (`compute_pipelines[].cs`: `native_code_identity` -> `embedded_code_identity`), the one whose
/// `FSSM` compute record holds the stage's `COMPUTE_PGM_RSRC2` / `COMPUTE_NUM_THREAD_*`.
fn link_compute_register_metadata(root: &JsonValue, native_stages: &mut [PipelineDumpNativeStage]) {
    let hex = |v: Option<&JsonValue>| {
        v.and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .and_then(parse_manifest_hex_u64)
    };
    let mut twins = BTreeMap::new();
    for item in root
        .get("compute_pipelines")
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
    {
        let Some(cs) = item.get("cs") else { continue };
        if let (Some(native), Some(embedded)) = (
            hex(cs.get("native_code_identity")),
            hex(cs.get("embedded_code_identity")),
        ) && native != embedded
        {
            twins.entry(native).or_insert(embedded);
        }
    }
    if twins.is_empty() {
        return;
    }
    let meta_by_code: BTreeMap<u64, String> = native_stages
        .iter()
        .filter(|s| s.stage == ShaderStage::Compute && !s.is_mesh)
        .filter_map(|s| Some((s.code_identity, s.metadata_file.clone()?)))
        .collect();
    for stage in native_stages
        .iter_mut()
        .filter(|s| s.stage == ShaderStage::Compute && !s.is_mesh)
    {
        stage.register_metadata_file = twins
            .get(&stage.code_identity)
            .and_then(|twin| meta_by_code.get(twin))
            .cloned();
    }
}

/// Extract per-MRT `SV_TargetN` output types (`Float`/`Uint`/`Sint`) from a DXBC/DXIL
/// container's `OSG1` (or `OSGN`) output signature chunk.
fn parse_dxil_osg1_mrt_types(bytes: &[u8]) -> BTreeMap<u8, MrtOutputType> {
    let mut out = BTreeMap::new();
    let Ok(chunks) = parse_dxbc_chunks(bytes) else {
        return out;
    };
    let osig_chunk = chunks
        .iter()
        .find(|c| &c.fourcc == b"OSG1")
        .or_else(|| chunks.iter().find(|c| &c.fourcc == b"OSGN"));
    let Some(chunk) = osig_chunk else {
        return out;
    };
    let Ok(sig) = parse_signature_elements(chunk.fourcc, chunk.payload) else {
        return out;
    };
    for elem in &sig.elements {
        if !elem.is_render_target() || elem.component_count() == 0 {
            continue;
        }
        let Ok(mrt_idx) = u8::try_from(elem.semantic_index) else {
            continue;
        };
        if mrt_idx >= 8 {
            continue;
        }
        let ty = match elem.component_type {
            SignatureComponentType::Uint32
            | SignatureComponentType::Uint16
            | SignatureComponentType::Uint64 => MrtOutputType::Uint,
            SignatureComponentType::Sint32
            | SignatureComponentType::Sint16
            | SignatureComponentType::Sint64 => MrtOutputType::Sint,
            SignatureComponentType::Float32
            | SignatureComponentType::Float16
            | SignatureComponentType::Float64
            | SignatureComponentType::Unknown
            | SignatureComponentType::Other(_) => MrtOutputType::Float,
        };
        out.entry(mrt_idx).or_insert(ty);
    }
    out
}

/// Reverse index connecting `manifest.native_stages` entries (`code_identity`, `identity`,
/// `code_file` stem hash) with `PipelineDumpStageRef` identities (`dxil_identity`,
/// `native_code_identity`, `native_identity`, `embedded_code_identity`).
struct NativeStageIdentityIndex {
    code_ids_by_identity: HashMap<u64, Vec<u64>>,
    code_ids_by_file_hash: HashMap<u64, Vec<u64>>,
    extra_ids_by_code_id: HashMap<u64, Vec<u64>>,
}

impl NativeStageIdentityIndex {
    fn build(manifest: &PipelineDumpManifest) -> Self {
        let mut code_ids_by_identity: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut code_ids_by_file_hash: HashMap<u64, Vec<u64>> = HashMap::new();
        let mut extra_ids_by_code_id: HashMap<u64, Vec<u64>> = HashMap::new();

        for stage in &manifest.native_stages {
            let code_id = stage.code_identity;
            if let Some(nid) = stage.identity.filter(|&id| id != 0) {
                code_ids_by_identity.entry(nid).or_default().push(code_id);
                extra_ids_by_code_id.entry(code_id).or_default().push(nid);
            }
            if let Some(file_h) = parse_filename_hint(&stage.code_file)
                .hash
                .filter(|&h| h != 0)
            {
                code_ids_by_file_hash
                    .entry(file_h)
                    .or_default()
                    .push(code_id);
                extra_ids_by_code_id
                    .entry(code_id)
                    .or_default()
                    .push(file_h);
            }
        }

        Self {
            code_ids_by_identity,
            code_ids_by_file_hash,
            extra_ids_by_code_id,
        }
    }

    fn primary_code_id(&self, stage_ref: PipelineDumpStageRef) -> Option<u64> {
        stage_ref
            .native_code_identity
            .filter(|&id| id != 0)
            .or_else(|| {
                stage_ref.native_identity.filter(|&id| id != 0).and_then(|nid| {
                    self.code_ids_by_identity
                        .get(&nid)
                        .or_else(|| self.code_ids_by_file_hash.get(&nid))
                        .and_then(|v| v.first().copied())
                })
            })
            .or_else(|| stage_ref.embedded_code_identity.filter(|&id| id != 0))
    }

    fn resolve_stage_ref_code_ids(&self, stage_ref: PipelineDumpStageRef) -> Vec<u64> {
        let mut out = Vec::new();
        let mut push_unique = |id: u64| {
            if id != 0 && !out.contains(&id) {
                out.push(id);
            }
        };
        if let Some(c) = stage_ref.native_code_identity {
            push_unique(c);
        }
        if let Some(e) = stage_ref.embedded_code_identity {
            push_unique(e);
        }
        if let Some(nid) = stage_ref.native_identity.filter(|&id| id != 0) {
            let mut matched_stage = false;
            if let Some(ids) = self.code_ids_by_identity.get(&nid) {
                matched_stage = true;
                for &id in ids {
                    push_unique(id);
                }
            }
            if let Some(ids) = self.code_ids_by_file_hash.get(&nid) {
                matched_stage = true;
                for &id in ids {
                    push_unique(id);
                }
            }
            if !matched_stage {
                push_unique(nid);
            }
        }
        if let Some(did) = stage_ref.dxil_identity.filter(|&id| id != 0) {
            if let Some(ids) = self.code_ids_by_identity.get(&did) {
                for &id in ids {
                    push_unique(id);
                }
            }
            if let Some(ids) = self.code_ids_by_file_hash.get(&did) {
                for &id in ids {
                    push_unique(id);
                }
            }
        }
        out
    }

    fn stage_ref_matches(&self, stage_ref: PipelineDumpStageRef, seed: &BTreeSet<u64>) -> bool {
        let hit = |id: u64| id != 0 && (seed.contains(&id) || seed.contains(&mesh_compute_pack_key(id)));
        if stage_ref.dxil_identity.is_some_and(hit)
            || stage_ref.native_code_identity.is_some_and(hit)
            || stage_ref.native_identity.is_some_and(hit)
            || stage_ref.embedded_code_identity.is_some_and(hit)
        {
            return true;
        }
        for code_id in self.resolve_stage_ref_code_ids(stage_ref) {
            if hit(code_id) {
                return true;
            }
            if let Some(extras) = self.extra_ids_by_code_id.get(&code_id)
                && extras.iter().copied().any(hit)
            {
                return true;
            }
        }
        false
    }
}

/// Infer per-MRT fragment output component types (`Float`/`Uint`/`Sint`) for every pixel shader
/// in a `playgta6-pipeline-dump` manifest from `pipelines[].rtv_formats`, falling back to the
/// paired DXIL container's `OSG1` `SV_TargetN` signature when `rtv_formats` is absent, `UNKNOWN`,
/// or mixed across pipelines (`#2340`, Refs `#663`), optionally restricting DXIL fallback disk
/// reads and output entries to pixel shaders whose `code_identity` is in `only_ps_ids`.
pub(super) fn infer_manifest_ps_mrt_types_filtered(
    manifest: &PipelineDumpManifest,
    canonical_parent: &Path,
    only_ps_ids: Option<&BTreeSet<u64>>,
) -> BTreeMap<u64, BTreeMap<u8, MrtOutputType>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Agg {
        Same(MrtOutputType),
        Mixed,
    }

    if only_ps_ids.is_some_and(BTreeSet::is_empty) {
        return BTreeMap::new();
    }

    let index = NativeStageIdentityIndex::build(manifest);
    let mut rtv_agg: BTreeMap<u64, BTreeMap<u8, Agg>> = BTreeMap::new();
    let mut ps_dxil_ids: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();

    for pipe in &manifest.pipelines {
        let Some(ps) = pipe.ps else {
            continue;
        };
        let Some(ps_code_id) = index.primary_code_id(ps) else {
            continue;
        };
        if let Some(allowed) = only_ps_ids
            && !allowed.contains(&ps_code_id)
        {
            continue;
        }
        if let Some(dxil_id) = ps.dxil_identity {
            ps_dxil_ids.entry(ps_code_id).or_default().insert(dxil_id);
        }
        let slots = rtv_agg.entry(ps_code_id).or_default();
        for (mrt_idx, &dxgi_fmt) in pipe.rtv_formats.iter().take(8).enumerate() {
            let Some(ty) = dxgi_format_mrt_output_type(dxgi_fmt) else {
                continue;
            };
            let mrt = mrt_idx as u8;
            slots
                .entry(mrt)
                .and_modify(|cur| match *cur {
                    Agg::Same(prev) if prev == ty => {}
                    _ => *cur = Agg::Mixed,
                })
                .or_insert(Agg::Same(ty));
        }
    }

    let mut dxil_file_by_id: Option<HashMap<u64, &str>> = None;
    let mut dxil_osg_cache: HashMap<u64, BTreeMap<u8, MrtOutputType>> = HashMap::new();

    let mut result: BTreeMap<u64, BTreeMap<u8, MrtOutputType>> = BTreeMap::new();
    let all_ps_ids: BTreeSet<u64> = rtv_agg
        .keys()
        .chain(ps_dxil_ids.keys())
        .copied()
        .collect();

    for ps_code_id in all_ps_ids {
        let mut mrt_map: BTreeMap<u8, MrtOutputType> = BTreeMap::new();
        let mut need_dxil_fallback = false;

        if let Some(slots) = rtv_agg.get(&ps_code_id) {
            for (&mrt, &agg) in slots {
                match agg {
                    Agg::Same(ty) => {
                        if ty != MrtOutputType::Float {
                            mrt_map.insert(mrt, ty);
                        }
                    }
                    Agg::Mixed => {
                        need_dxil_fallback = true;
                    }
                }
            }
        } else {
            need_dxil_fallback = true;
        }

        // Also inspect paired DXIL OSG1 whenever rtv_formats was absent, had gaps, or was mixed.
        if (need_dxil_fallback || rtv_agg.get(&ps_code_id).is_none_or(|m| m.is_empty()))
            && let Some(dxil_ids) = ps_dxil_ids.get(&ps_code_id)
        {
            let dxil_files = dxil_file_by_id.get_or_insert_with(|| {
                manifest
                    .dxil
                    .iter()
                    .map(|d| (d.identity, d.file.as_str()))
                    .collect()
            });
            for &dxil_id in dxil_ids {
                let osg_types = dxil_osg_cache.entry(dxil_id).or_insert_with(|| {
                    let Some(&rel_str) = dxil_files.get(&dxil_id) else {
                        return BTreeMap::new();
                    };
                    let Ok(rel_path) = validate_manifest_relative_path(rel_str) else {
                        return BTreeMap::new();
                    };
                    let Ok(canon) = fs::canonicalize(canonical_parent.join(rel_path)) else {
                        return BTreeMap::new();
                    };
                    if !canon.starts_with(canonical_parent)
                        || !fs::metadata(&canon).is_ok_and(|m| m.is_file())
                    {
                        return BTreeMap::new();
                    }
                    let Ok(bytes) = fs::read(&canon) else {
                        return BTreeMap::new();
                    };
                    parse_dxil_osg1_mrt_types(&bytes)
                });
                for (&mrt, &ty) in osg_types.iter() {
                    if ty != MrtOutputType::Float {
                        let rtv_was_decided_float = rtv_agg
                            .get(&ps_code_id)
                            .and_then(|s| s.get(&mrt))
                            .is_some_and(|&a| a == Agg::Same(MrtOutputType::Float));
                        if !rtv_was_decided_float {
                            mrt_map.entry(mrt).or_insert(ty);
                        }
                    }
                }
            }
        }

        if !mrt_map.is_empty() {
            result.insert(ps_code_id, mrt_map);
        }
    }

    result
}

/// Infer vertex shaders that are exclusively bound in procedural `D3D_PRIMITIVE_TOPOLOGY_RECTLIST`
/// pipelines (`rect_list == true` and no per-vertex `input_layout` elements), and never bound in
/// non-rectlist or per-vertex-attribute pipelines (`#663`).
pub(super) fn infer_manifest_rect_list_vs_ids(manifest: &PipelineDumpManifest) -> BTreeSet<u64> {
    let index = NativeStageIdentityIndex::build(manifest);
    let mut proc_rect_list_vs: BTreeSet<u64> = BTreeSet::new();
    let mut excluded_vs: BTreeSet<u64> = BTreeSet::new();
    for pipe in &manifest.pipelines {
        let Some(vs_id) = pipe.vs.and_then(|s| index.primary_code_id(s)) else {
            continue;
        };
        if pipe.rect_list && !pipe.has_per_vertex_input_layout {
            proc_rect_list_vs.insert(vs_id);
        } else {
            excluded_vs.insert(vs_id);
        }
    }
    proc_rect_list_vs
        .difference(&excluded_vs)
        .copied()
        .collect()
}

/// Lightweight inter-stage I/O snapshot retained per VS/PS to detect missing VS outputs without
/// holding full WGSL strings in memory during streaming packing.
pub(super) struct StageInterstageMeta {
    pub(super) locations: Vec<u32>,
    pub(super) params: Vec<WgslStageParamInfo>,
}

/// Inspect `(vs, ps)` pipeline pairs from `manifest.json` and collect, per `(vs, ps)` pair, any
/// inter-stage `@location(N)` outputs that the PS reads but its paired VS did not export
/// (accounting for FSSM `vs_outputs` <-> `ps_inputs` semantic remapping, `#2340`, Refs `#663`).
pub(super) fn collect_missing_vs_output_pairs_from_meta(
    manifest: &PipelineDumpManifest,
    vs_by_id: &HashMap<u64, StageInterstageMeta>,
    ps_by_id: &HashMap<u64, StageInterstageMeta>,
) -> BTreeMap<(u64, u64), BTreeSet<u8>> {
    const MAX_INTER_STAGE_LOCATIONS: u32 = 15;
    if manifest.pipelines.is_empty() {
        return BTreeMap::new();
    }

    let index = NativeStageIdentityIndex::build(manifest);
    let mut missing: BTreeMap<(u64, u64), BTreeSet<u8>> = BTreeMap::new();
    for pipe in &manifest.pipelines {
        let Some(vs_id) = pipe.vs.and_then(|s| index.primary_code_id(s)) else {
            continue;
        };
        let Some(ps_id) = pipe.ps.and_then(|s| index.primary_code_id(s)) else {
            continue;
        };
        let (Some(vs_meta), Some(ps_meta)) = (vs_by_id.get(&vs_id), ps_by_id.get(&ps_id)) else {
            continue;
        };

        for &ps_loc in &ps_meta.locations {
            // Mirror runtime SPI_PS_INPUT_CNTL remap (`stage_reflection.cpp`):
            // if FSSM maps this PS input's semantic_reg onto a VS output location, require that
            // VS output location; otherwise require `ps_loc` directly.
            let mapped_vs_loc = ps_meta
                .params
                .iter()
                .find(|p| p.location == ps_loc && p.mask != Some(0))
                .and_then(|p| {
                    vs_meta
                        .params
                        .iter()
                        .find(|v| v.semantic_reg == p.semantic_reg)
                        .map(|v| v.location)
                });
            let required_vs_loc = mapped_vs_loc.unwrap_or(ps_loc);
            if required_vs_loc < MAX_INTER_STAGE_LOCATIONS
                && !vs_meta.locations.contains(&required_vs_loc)
            {
                missing
                    .entry((vs_id, ps_id))
                    .or_default()
                    .insert(required_vs_loc as u8);
            }
        }
    }

    missing
}

/// Per-VS view of [`collect_missing_vs_output_pairs_from_meta`].
pub(super) fn collect_missing_vs_output_params_from_meta(
    manifest: &PipelineDumpManifest,
    vs_by_id: &HashMap<u64, StageInterstageMeta>,
    ps_by_id: &HashMap<u64, StageInterstageMeta>,
) -> BTreeMap<u64, BTreeSet<u8>> {
    let mut missing: BTreeMap<u64, BTreeSet<u8>> = BTreeMap::new();
    for ((vs_id, _ps_id), locations) in
        collect_missing_vs_output_pairs_from_meta(manifest, vs_by_id, ps_by_id)
    {
        missing.entry(vs_id).or_default().extend(locations);
    }
    missing
}

/// Describe every `(vs, ps)` pair whose PS reads a live input the VS does not write, grouped by
/// VS. Hashes and location numbers only.
pub(super) fn describe_missing_vs_output_pairs(
    pairs: &BTreeMap<(u64, u64), BTreeSet<u8>>,
) -> BTreeMap<u64, String> {
    let mut by_vs: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for (&(vs_id, ps_id), locations) in pairs {
        by_vs.entry(vs_id).or_default().push(format!(
            "ps {} reads locations {locations:?}",
            format_shader_hash(ps_id)
        ));
    }
    by_vs
        .into_iter()
        .map(|(vs_id, pairs)| {
            (
                vs_id,
                format!(
                    "vertex shader does not write inter-stage outputs read by {} paired fragment shader(s) ({}); exact values are unknown, so no zero-filled outputs are synthesized",
                    pairs.len(),
                    pairs.join("; ")
                ),
            )
        })
        .collect()
}

/// Strict mode: reject the whole manifest, listing every offending `(vs, ps)` pair.
pub(super) fn reject_missing_vs_output_pairs(
    pairs: &BTreeMap<(u64, u64), BTreeSet<u8>>,
) -> Result<(), Rdna2PackError> {
    let Some(&(first_vs, _)) = pairs.keys().next() else {
        return Ok(());
    };
    let vs_count = pairs
        .keys()
        .map(|&(vs, _)| vs)
        .collect::<BTreeSet<_>>()
        .len();
    let listing = pairs
        .iter()
        .map(|(&(vs_id, ps_id), locations)| {
            format!(
                "vs {} + ps {} missing locations {locations:?}",
                format_shader_hash(vs_id),
                format_shader_hash(ps_id)
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    Err(Rdna2PackError::ShaderFailed {
        code_identity: Some(first_vs),
        stage: Some(ShaderStage::Vertex),
        reason: format!(
            "{} vertex/fragment pair(s) across {vs_count} vertex shader(s) have fragment inputs with no matching vertex output; exact values are unknown ({listing}); re-run with --best-effort to record these vertex shaders as failures and keep packing",
            pairs.len()
        ),
    })
}

/// Prepared unique stage extracted from `manifest.native_stages` and `manifest.pipelines`.
#[derive(Debug, Clone)]
pub(super) struct PreparedManifestStage {
    pub(super) source_order: usize,
    pub(super) entry: PipelineDumpNativeStage,
    /// Allow promoting non-pixel stages whose decoded RDNA2 bytecode infers
    /// [`Rdna2InferredStage::Mesh`] (e.g. slot-57 mesh stages dumped under `"vertex"`).
    /// Disabled when `manifest.pipelines[].vs` explicitly binds `code_identity` as a graphics VS
    /// so NGG vertex shaders stay `vs_main` under their unsalted `code_identity`.
    pub(super) allow_mesh_auto_promote: bool,
}

#[inline]
pub(super) fn manifest_stage_pack_key(
    entry: &PipelineDumpNativeStage,
    translated_is_mesh: bool,
) -> u64 {
    if entry.is_mesh || translated_is_mesh {
        mesh_compute_pack_key(entry.code_identity)
    } else {
        entry.code_identity
    }
}

#[inline]
pub(super) fn failure_stage_from_error(
    error: Option<&Rdna2PackError>,
    fallback: ShaderStage,
) -> ShaderStage {
    match error {
        Some(Rdna2PackError::ShaderFailed {
            stage: Some(stage), ..
        }) => *stage,
        Some(Rdna2PackError::HashMismatch { stage, .. }) => *stage,
        _ => fallback,
    }
}

/// Deduplicate and classify `manifest.native_stages` into deterministic translation tasks,
/// promoting stages referenced by `manifest.pipelines[].ms` / `"mesh"` and preserving both
/// unsalted VS and salted mesh-compute entries when a stage is bound in both roles.
pub(super) fn prepare_manifest_stages(
    manifest: &PipelineDumpManifest,
    next_source_order: &mut usize,
) -> (Vec<PreparedManifestStage>, usize) {
    let index = NativeStageIdentityIndex::build(manifest);
    let mut explicit_vs_ids: BTreeSet<u64> = BTreeSet::new();
    let mut explicit_mesh_ids: BTreeSet<u64> = BTreeSet::new();
    for pipe in &manifest.pipelines {
        if let Some(vs) = pipe.vs {
            explicit_vs_ids.extend(index.resolve_stage_ref_code_ids(vs));
        }
        if let Some(ms) = pipe.ms {
            explicit_mesh_ids.extend(index.resolve_stage_ref_code_ids(ms));
        }
    }
    for entry in &manifest.native_stages {
        if entry.is_mesh {
            explicit_mesh_ids.insert(entry.code_identity);
        }
    }

    let mut seen_pack_keys: BTreeSet<u64> = BTreeSet::new();
    let mut unique_stages: Vec<PreparedManifestStage> =
        Vec::with_capacity(manifest.native_stages.len());
    let mut duplicates_skipped = 0usize;

    for entry in &manifest.native_stages {
        let code_id = entry.code_identity;
        let in_vs = explicit_vs_ids.contains(&code_id);
        let in_mesh = explicit_mesh_ids.contains(&code_id);

        if entry.is_mesh || (entry.stage != ShaderStage::Fragment && in_mesh && !in_vs) {
            let mut promoted = entry.clone();
            promoted.stage = ShaderStage::Compute;
            promoted.is_mesh = true;
            let pack_key = mesh_compute_pack_key(code_id);
            if !seen_pack_keys.insert(pack_key) {
                duplicates_skipped += 1;
                continue;
            }
            let source_order = *next_source_order;
            *next_source_order = next_source_order.saturating_add(1);
            unique_stages.push(PreparedManifestStage {
                source_order,
                entry: promoted,
                allow_mesh_auto_promote: false,
            });
        } else {
            let pack_key = code_id;
            if !seen_pack_keys.insert(pack_key) {
                duplicates_skipped += 1;
            } else {
                let source_order = *next_source_order;
                *next_source_order = next_source_order.saturating_add(1);
                unique_stages.push(PreparedManifestStage {
                    source_order,
                    entry: entry.clone(),
                    allow_mesh_auto_promote: entry.stage != ShaderStage::Fragment && !in_vs,
                });
            }

            if entry.stage != ShaderStage::Fragment && in_vs && in_mesh {
                let mesh_key = mesh_compute_pack_key(code_id);
                if seen_pack_keys.insert(mesh_key) {
                    let mut mesh_entry = entry.clone();
                    mesh_entry.stage = ShaderStage::Compute;
                    mesh_entry.is_mesh = true;
                    let source_order = *next_source_order;
                    *next_source_order = next_source_order.saturating_add(1);
                    unique_stages.push(PreparedManifestStage {
                        source_order,
                        entry: mesh_entry,
                        allow_mesh_auto_promote: false,
                    });
                }
            }
        }
    }

    unique_stages.sort_by_key(|prepared| manifest_stage_pack_key(&prepared.entry, false));

    (unique_stages, duplicates_skipped)
}

/// Expand a requested `--only-hashes-file` allowlist across `manifest.native_stages`,
/// `manifest.pipelines` (`vs`/`ms`/`as`/`ps`), and `manifest.compute_pipelines` (`cs`) so:
/// 1. Any stage matches if ANY of its identities (`dxil_identity`, `native_identity`,
///    `native_code_identity`, `embedded_code_identity`), `native_stages[].identity`, or
///    `code_file` filename-stem hash (or salted `mesh_compute_pack_key`) is in `requested`.
/// 2. Paired graphics (`vs` <-> `ps`) and mesh (`as`/`ms` <-> `ps`) stages stay together by 1 hop
///    for manifest inter-stage output checking, compatibility patching, and MRT typing (`#2419`).
pub(super) fn expand_manifest_only_hashes(
    manifest: &PipelineDumpManifest,
    requested: &BTreeSet<u64>,
) -> BTreeSet<u64> {
    if requested.is_empty() {
        return BTreeSet::new();
    }

    let index = NativeStageIdentityIndex::build(manifest);
    let matches_requested = |id: u64| -> bool {
        id != 0 && (requested.contains(&id) || requested.contains(&mesh_compute_pack_key(id)))
    };

    // Resolve direct `native_stages` hits (`code_identity`, `identity`, `code_file` stem hash)
    // into `seed` so pipeline 1-hop pairing also fires when a stage was requested by `identity`
    // or filename-stem hash.
    let mut seed = requested.clone();
    for stage in &manifest.native_stages {
        let file_hash = parse_filename_hint(&stage.code_file).hash;
        if matches_requested(stage.code_identity)
            || stage.identity.is_some_and(matches_requested)
            || file_hash.is_some_and(matches_requested)
        {
            seed.insert(stage.code_identity);
            if stage.is_mesh {
                seed.insert(mesh_compute_pack_key(stage.code_identity));
            }
        }
    }

    let mut expanded = seed.clone();
    let insert_stage_ref = |expanded: &mut BTreeSet<u64>,
                            stage_ref: PipelineDumpStageRef,
                            include_mesh_salt: bool| {
        for code_id in index.resolve_stage_ref_code_ids(stage_ref) {
            if code_id != 0 {
                expanded.insert(code_id);
                if include_mesh_salt {
                    expanded.insert(mesh_compute_pack_key(code_id));
                }
            }
        }
    };

    for pipe in &manifest.pipelines {
        let vs_hit = pipe.vs.is_some_and(|r| index.stage_ref_matches(r, &seed));
        let ms_hit = pipe.ms.is_some_and(|r| index.stage_ref_matches(r, &seed));
        let as_hit = pipe
            .as_stage
            .is_some_and(|r| index.stage_ref_matches(r, &seed));
        let ps_hit = pipe.ps.is_some_and(|r| index.stage_ref_matches(r, &seed));

        if vs_hit {
            if let Some(vs) = pipe.vs {
                insert_stage_ref(&mut expanded, vs, false);
            }
            if let Some(ps) = pipe.ps {
                insert_stage_ref(&mut expanded, ps, false);
            }
        }
        if ps_hit {
            if let Some(ps) = pipe.ps {
                insert_stage_ref(&mut expanded, ps, false);
            }
            if let Some(vs) = pipe.vs {
                insert_stage_ref(&mut expanded, vs, false);
            }
            if let Some(ms) = pipe.ms {
                insert_stage_ref(&mut expanded, ms, true);
            }
            if let Some(as_ref) = pipe.as_stage {
                insert_stage_ref(&mut expanded, as_ref, false);
            }
        }
        if ms_hit {
            if let Some(ms) = pipe.ms {
                insert_stage_ref(&mut expanded, ms, true);
            }
            if let Some(as_ref) = pipe.as_stage {
                insert_stage_ref(&mut expanded, as_ref, false);
            }
            if let Some(ps) = pipe.ps {
                insert_stage_ref(&mut expanded, ps, false);
            }
        }
        if as_hit {
            if let Some(as_ref) = pipe.as_stage {
                insert_stage_ref(&mut expanded, as_ref, false);
            }
            if let Some(ms) = pipe.ms {
                insert_stage_ref(&mut expanded, ms, true);
            }
            if let Some(ps) = pipe.ps {
                insert_stage_ref(&mut expanded, ps, false);
            }
        }
    }

    for cpipe in &manifest.compute_pipelines {
        if let Some(cs) = cpipe.cs
            && index.stage_ref_matches(cs, &seed)
        {
            insert_stage_ref(&mut expanded, cs, false);
        }
    }

    expanded
}

/// Filter prepared manifest stages BEFORE disk read / RDNA2 translation to only stages matching
/// `allowed` (checking `code_identity`, `identity`, `code_file` filename-stem hash, and, for mesh
/// or mesh-auto-promotable stages, their salted `mesh_compute_pack_key`).
pub(super) fn filter_manifest_stages_by_hashes(
    unique_stages: Vec<PreparedManifestStage>,
    allowed: &BTreeSet<u64>,
) -> Vec<PreparedManifestStage> {
    if allowed.is_empty() {
        return Vec::new();
    }
    unique_stages
        .into_iter()
        .filter(|prepared| {
            let code_id = prepared.entry.code_identity;
            let file_hash = parse_filename_hint(&prepared.entry.code_file).hash;
            if allowed.contains(&code_id)
                || prepared
                    .entry
                    .identity
                    .is_some_and(|id| id != 0 && allowed.contains(&id))
                || file_hash.is_some_and(|h| h != 0 && allowed.contains(&h))
            {
                return true;
            }
            if (prepared.entry.is_mesh || prepared.allow_mesh_auto_promote)
                && (allowed.contains(&mesh_compute_pack_key(code_id))
                    || prepared
                        .entry
                        .identity
                        .is_some_and(|id| id != 0 && allowed.contains(&mesh_compute_pack_key(id)))
                    || file_hash
                        .is_some_and(|h| h != 0 && allowed.contains(&mesh_compute_pack_key(h))))
            {
                return true;
            }
            false
        })
        .collect()
}

pub(super) fn collect_missing_vs_output_pairs(
    manifest: &PipelineDumpManifest,
    unique_stages: &[PreparedManifestStage],
    outcomes: &[Option<TranslatedStageOutcome>],
    active_inputs_only: bool,
) -> BTreeMap<(u64, u64), BTreeSet<u8>> {
    if manifest.pipelines.is_empty() {
        return BTreeMap::new();
    }

    let mut vs_by_id: HashMap<u64, StageInterstageMeta> = HashMap::new();
    let mut ps_by_id: HashMap<u64, StageInterstageMeta> = HashMap::new();
    for (prepared, outcome_opt) in unique_stages.iter().zip(outcomes.iter()) {
        if let Some(TranslatedStageOutcome::Translated(data)) = outcome_opt.as_ref() {
            match data.stage {
                ShaderStage::Vertex if data.mesh_output.is_none() => {
                    vs_by_id.insert(
                        prepared.entry.code_identity,
                        StageInterstageMeta {
                            locations: data.output_locations.clone(),
                            params: data.vs_outputs.clone(),
                        },
                    );
                }
                ShaderStage::Fragment => {
                    ps_by_id.insert(
                        prepared.entry.code_identity,
                        StageInterstageMeta {
                            locations: if active_inputs_only {
                                data.active_input_locations.clone()
                            } else {
                                data.input_locations.clone()
                            },
                            params: data.ps_inputs.clone(),
                        },
                    );
                }
                _ => {}
            }
        }
    }
    collect_missing_vs_output_pairs_from_meta(manifest, &vs_by_id, &ps_by_id)
}

/// Per-VS view of [`collect_missing_vs_output_pairs`].
pub(super) fn collect_missing_vs_output_params(
    manifest: &PipelineDumpManifest,
    unique_stages: &[PreparedManifestStage],
    outcomes: &[Option<TranslatedStageOutcome>],
    active_inputs_only: bool,
) -> BTreeMap<u64, BTreeSet<u8>> {
    let mut missing: BTreeMap<u64, BTreeSet<u8>> = BTreeMap::new();
    for ((vs_id, _ps_id), locations) in
        collect_missing_vs_output_pairs(manifest, unique_stages, outcomes, active_inputs_only)
    {
        missing.entry(vs_id).or_default().extend(locations);
    }
    missing
}

pub(super) fn translate_manifest_stage(
    entry: &PipelineDumpNativeStage,
    canonical_parent: &Path,
    options: &Rdna2PackOptions,
    inferred_ps_mrt_types: Option<&BTreeMap<u8, MrtOutputType>>,
    extra_vs_output_params: Option<&BTreeSet<u8>>,
    allow_mesh_auto_promote: bool,
    expand_rect_list: bool,
) -> TranslatedStageOutcome {
    let make_shader_failure = |stage: ShaderStage, reason: String| -> TranslatedStageOutcome {
        TranslatedStageOutcome::Failed {
            error: Some(Rdna2PackError::ShaderFailed {
                code_identity: Some(entry.code_identity),
                stage: Some(stage),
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
            return make_shader_failure(
                entry.stage,
                format!(
                    "failed to locate code_file '{}': {}",
                    sanitize_source_path(&rel_path, None),
                    err.kind()
                ),
            );
        }
    };

    if !canonical_file.starts_with(canonical_parent) {
        return make_shader_failure(
            entry.stage,
            "code_file resolves outside the manifest directory".to_string(),
        );
    }

    match fs::metadata(&canonical_file) {
        Ok(m) if m.is_file() => {}
        _ => {
            return make_shader_failure(
                entry.stage,
                "code_file is not a regular file".to_string(),
            );
        }
    }

    let bytes = match fs::read(&canonical_file) {
        Ok(b) => b,
        Err(err) => {
            return make_shader_failure(
                entry.stage,
                format!("failed to read code_file: {}", err.kind()),
            );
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
        return make_shader_failure(
            entry.stage,
            format!(
                "RDNA2 blob too short ({} bytes, minimum {MIN_RDNA2_BLOB_BYTES})",
                bytes.len()
            ),
        );
    }

    let effective_is_mesh = entry.is_mesh
        || (allow_mesh_auto_promote
            && analyze_program(&bytes).inferred_stage == Rdna2InferredStage::Mesh);
    let effective_stage = if effective_is_mesh {
        ShaderStage::Compute
    } else {
        entry.stage
    };

    let read_fssm = |candidate: Option<PathBuf>| {
        candidate
            .and_then(|candidate| fs::canonicalize(candidate).ok())
            .filter(|canon| {
                canon.starts_with(canonical_parent)
                    && fs::metadata(canon).is_ok_and(|m| m.is_file())
            })
            .and_then(|canon| fs::read(canon).ok())
            .and_then(|meta_bytes| parse_fssm_stage_metadata(&meta_bytes))
    };
    let relative = |rel: Option<&str>| {
        rel.and_then(|meta_rel| validate_manifest_relative_path(meta_rel).ok())
            .map(|rel| canonical_parent.join(rel))
    };
    let mut fssm_meta = read_fssm(
        relative(entry.metadata_file.as_deref())
            .or_else(|| Some(canonical_file.with_extension("meta"))),
    )
    .or_else(|| options.translate.fssm_meta.clone());
    if effective_stage == ShaderStage::Compute
        && !effective_is_mesh
        && fssm_meta.as_ref().is_none_or(|m| m.cs_pgm_rsrc2.is_none())
        && let Some(twin) = read_fssm(relative(entry.register_metadata_file.as_deref()))
        && twin.cs_pgm_rsrc2.is_some()
    {
        let meta = fssm_meta.get_or_insert_with(Default::default);
        meta.cs_pgm_rsrc2 = twin.cs_pgm_rsrc2;
        meta.cs_num_threads = twin.cs_num_threads;
    }

    let mut ps_mrt_types = options.translate.ps_mrt_types.clone();
    if let Some(inferred) = inferred_ps_mrt_types {
        for (&mrt, &ty) in inferred {
            ps_mrt_types.entry(mrt).or_insert(ty);
        }
    }
    let mut vs_extra_params = options.translate.extra_vs_output_params.clone();
    if let Some(extra) = extra_vs_output_params {
        vs_extra_params.extend(extra.iter().copied());
    }

    let translate_opts = Rdna2TranslateOptions {
        stage: stage_to_override(entry.stage, effective_is_mesh),
        entry_point: options.translate.entry_point.clone(),
        min_cbv_vec4_count: options.translate.min_cbv_vec4_count,
        workgroup_size: options.translate.workgroup_size,
        workgroup_id_sgpr_base: options.translate.workgroup_id_sgpr_base,
        preserve_fragment_interpolation: options.translate.preserve_fragment_interpolation,
        fssm_meta,
        wave_emul_mode: options.translate.wave_emul_mode,
        strict_barrier_uniformity: options.translate.strict_barrier_uniformity,
        expand_rect_list: options.translate.expand_rect_list || expand_rect_list,
        ps_mrt_types,
        tex_component_types: options.translate.tex_component_types.clone(),
        tex_component_types_by_source: options.translate.tex_component_types_by_source.clone(),
        storage_tex_formats: options.translate.storage_tex_formats.clone(),
        storage_tex_formats_by_source: options.translate.storage_tex_formats_by_source.clone(),
        extra_vs_output_params: vs_extra_params,
    };
    let sample_hints = &options.sample_type_hints;
    let sample_hinted = sample_hints.for_hash(entry.code_identity).or_else(|| {
        effective_is_mesh
            .then(|| sample_hints.for_hash(mesh_compute_pack_key(entry.code_identity)))
            .flatten()
    });
    let storage_hints = &options.storage_format_hints;
    let storage_hinted = storage_hints.for_hash(entry.code_identity).or_else(|| {
        effective_is_mesh
            .then(|| storage_hints.for_hash(mesh_compute_pack_key(entry.code_identity)))
            .flatten()
    });

    match translate_with_hints(&bytes, &translate_opts, sample_hinted, storage_hinted) {
        Ok(out) if out.naga_validated => {
            if let Some(max_wgsl) = options.max_wgsl_bytes
                && out.wgsl.len() > max_wgsl
            {
                TranslatedStageOutcome::Oversize {
                    is_mesh: effective_is_mesh || out.mesh_output.is_some(),
                }
            } else {
                TranslatedStageOutcome::Translated(Box::new(TranslatedStageData::from_output(out)))
            }
        }
        Ok(_) => make_shader_failure(
            effective_stage,
            if effective_is_mesh {
                "translated mesh-compute WGSL did not pass Naga validation".to_string()
            } else {
                "translated WGSL did not pass Naga validation".to_string()
            },
        ),
        Err(err) => make_shader_failure(
            effective_stage,
            if effective_is_mesh {
                format!("RDNA2->WGSL mesh-compute translation failed: {err}")
            } else {
                format!("RDNA2->WGSL translation failed: {err}")
            },
        ),
    }
}
