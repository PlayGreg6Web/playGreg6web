//! Reflection manifest assembly, path sanitization, and deterministic S6 JSON rendering.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::convert::write_shader_hash;
use crate::pack::write_json_string;
use crate::reflect::{
    LAYOUT_MANIFEST_SCHEMA_VERSION, LayoutManifest, RegisterConvention, ShaderLayoutRecord,
    pipeline_layout_hash, write_compact_array_with, write_hash_object, write_id_list,
    write_io_json,
};

use super::types::{
    DxilBindGroupRemap, DxilReflectError, DxilReflectionErrorRecord, DxilReflectionManifest,
    DxilShaderReflection, SignatureElement,
};

// ---------------------------------------------------------------------------
// Manifest Assembly & Sanitized S6 JSON Rendering
// ---------------------------------------------------------------------------

/// Sanitize a file path into a relative forward-slash path or basename only (zero host paths).
///
/// Normalizes both `\` and `/` separators before prefix stripping so Windows and POSIX paths
/// sanitize identically regardless of host OS.
pub fn sanitize_source_path(path: &Path, base_dir: Option<&Path>) -> String {
    let norm_path = path.to_string_lossy().replace('\\', "/");

    let relative_opt = base_dir.and_then(|base| {
        let norm_base = base.to_string_lossy().replace('\\', "/");
        let trimmed_base = norm_base.trim_end_matches('/');
        if trimmed_base.is_empty() {
            return None;
        }
        let rest = norm_path.strip_prefix(trimmed_base)?;
        if let Some(after_sep) = rest.strip_prefix('/')
            && !after_sep.is_empty()
        {
            Some(after_sep.to_string())
        } else {
            None
        }
    });

    let candidate = relative_opt.unwrap_or_else(|| {
        norm_path
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("unknown.dxil")
            .to_string()
    });

    let trimmed = candidate.trim_start_matches('/');
    // Guard against Windows drive prefixes (e.g. "C:/..." or "C:") ever leaking through.
    let without_drive = if trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':' {
        match trimmed.rsplit_once('/') {
            Some((_, tail)) if !tail.is_empty() => tail,
            _ => "unknown.dxil",
        }
    } else {
        trimmed
    };
    if without_drive.is_empty() {
        "unknown.dxil".to_string()
    } else {
        without_drive.to_string()
    }
}

/// Assemble a deduplicated S6-compatible [`DxilReflectionManifest`] from reflected containers.
///
/// Output is strictly deterministic (sorted by hash / canonical keys) regardless of input order.
pub fn build_dxil_reflection_manifest(
    reflections: &[DxilShaderReflection],
    errors: &[DxilReflectionErrorRecord],
    convention: &RegisterConvention,
) -> Result<DxilReflectionManifest, DxilReflectError> {
    let mut manifest = DxilReflectionManifest {
        register_convention: *convention,
        ..DxilReflectionManifest::default()
    };

    for refl in reflections {
        let mut bgl_ids = Vec::with_capacity(refl.pipeline_layout.bind_group_layouts.len());
        for bgl in &refl.pipeline_layout.bind_group_layouts {
            let canonical_bgl = bgl.canonicalized();
            let id = canonical_bgl.content_hash();
            match manifest.bind_group_layouts.get(&id) {
                Some(existing) if *existing != canonical_bgl => {
                    return Err(DxilReflectError::HashCollision {
                        table: "bind_group_layouts",
                        hash: id,
                    });
                }
                Some(_) => {}
                None => {
                    manifest.bind_group_layouts.insert(id, canonical_bgl);
                }
            }
            bgl_ids.push(id);
        }
        let pl_id = pipeline_layout_hash(&bgl_ids);
        match manifest.pipeline_layouts.get(&pl_id) {
            Some(existing) if *existing != bgl_ids => {
                return Err(DxilReflectError::HashCollision {
                    table: "pipeline_layouts",
                    hash: pl_id,
                });
            }
            Some(_) => {}
            None => {
                manifest.pipeline_layouts.insert(pl_id, bgl_ids);
            }
        }
        let canonical_refl = refl.canonicalized();
        match manifest.shaders.get_mut(&canonical_refl.hash) {
            Some(existing) => {
                if existing.pipeline_layout != canonical_refl.pipeline_layout
                    || existing.entry != canonical_refl.entry
                {
                    return Err(DxilReflectError::HashCollision {
                        table: "shaders",
                        hash: canonical_refl.hash,
                    });
                }
                // Deterministic canonical source tie-breaker when identical containers appear
                // under multiple sanitized filenames.
                match (&existing.source, &canonical_refl.source) {
                    (None, Some(src)) => existing.source = Some(src.clone()),
                    (Some(cur), Some(cand)) if cand < cur => existing.source = Some(cand.clone()),
                    _ => {}
                }
            }
            None => {
                manifest.shaders.insert(canonical_refl.hash, canonical_refl);
            }
        }
    }

    let mut sorted_errors = errors.to_vec();
    sorted_errors.sort_by(|a, b| (&a.source, &a.error).cmp(&(&b.source, &b.error)));
    sorted_errors.dedup();
    manifest.errors = sorted_errors;

    Ok(manifest)
}

impl DxilReflectionManifest {
    /// Project this DXIL manifest into a pure [`crate::reflect::LayoutManifest`] with identical
    /// bind group layout and pipeline layout content hashes.
    pub fn to_layout_manifest(&self) -> LayoutManifest {
        let mut shaders = BTreeMap::new();
        for (&hash, refl) in &self.shaders {
            let bind_group_layouts = refl.pipeline_layout.bind_group_layout_ids();
            let pipeline_layout = pipeline_layout_hash(&bind_group_layouts);
            shaders.insert(
                hash,
                ShaderLayoutRecord {
                    entry: refl.entry.clone(),
                    pipeline_layout,
                    bind_group_layouts,
                    limit_violations: refl.limit_violations.clone(),
                },
            );
        }
        LayoutManifest {
            register_convention: self.register_convention,
            bind_group_layouts: self.bind_group_layouts.clone(),
            pipeline_layouts: self.pipeline_layouts.clone(),
            shaders,
            pipelines: BTreeMap::new(),
        }
    }

    /// Render deterministic, strictly sanitized S6 reflection JSON.
    ///
    /// Directly compatible with `web/workers/reflection_loader.js` (`parseReflectionManifest`)
    /// and [`crate::reflect::LayoutManifest`], plus sanitized DXIL `RTS0`/`ISG1`/`OSG1` metadata.
    pub fn render_json(&self) -> String {
        let estimated = 256
            + self.bind_group_layouts.len().saturating_mul(160)
            + self.pipeline_layouts.len().saturating_mul(96)
            + self.shaders.len().saturating_mul(768)
            + self.errors.len().saturating_mul(96);
        let mut out = String::with_capacity(estimated);
        out.push_str("{\n");
        let _ = writeln!(
            out,
            "  \"schema_version\": {LAYOUT_MANIFEST_SCHEMA_VERSION},"
        );
        let _ = writeln!(
            out,
            "  \"register_convention\": {{\"source\":\"dxil-rts0\",\"shifts\":{{\"b\":{},\"t\":{},\"u\":{},\"s\":{}}}}},",
            self.register_convention.shift_b,
            self.register_convention.shift_t,
            self.register_convention.shift_u,
            self.register_convention.shift_s
        );

        out.push_str("  \"bind_group_layouts\": ");
        write_hash_object(&mut out, "  ", &self.bind_group_layouts, |out, bgl| {
            out.push_str("{\n      \"entries\": ");
            write_compact_array_with(out, "      ", &bgl.entries, |out, entry| {
                entry.write_json(out);
            });
            out.push_str("\n    }");
        });
        out.push_str(",\n");

        out.push_str("  \"pipeline_layouts\": ");
        write_hash_object(&mut out, "  ", &self.pipeline_layouts, |out, ids| {
            out.push_str("{\"bindGroupLayouts\": ");
            write_id_list(out, ids);
            out.push('}');
        });
        out.push_str(",\n");

        out.push_str("  \"shaders\": ");
        write_hash_object(&mut out, "  ", &self.shaders, |out, refl| {
            let ep = &refl.entry;
            let bgl_ids = refl.pipeline_layout.bind_group_layout_ids();
            let pl_id = pipeline_layout_hash(&bgl_ids);

            out.push_str("{\n");
            if let Some(src) = &refl.source {
                out.push_str("      \"name\": ");
                write_json_string(out, src);
                out.push_str(",\n");
            }
            let _ = writeln!(out, "      \"stage\": \"{}\",", ep.stage.as_str());
            out.push_str("      \"entry_point\": ");
            write_json_string(out, &ep.name);
            out.push_str(",\n      \"pipeline_layout\": \"");
            write_shader_hash(out, pl_id);
            out.push_str("\",\n      \"bind_group_layouts\": ");
            write_id_list(out, &bgl_ids);
            out.push_str(",\n");
            let _ = writeln!(out, "      \"layout_complete\": {},", ep.layout_complete());
            out.push_str("      \"workgroup_size\": ");
            match ep.workgroup_size {
                Some([x, y, z]) => {
                    let _ = write!(out, "[{x}, {y}, {z}]");
                }
                None => out.push_str("null"),
            }
            out.push_str(",\n      \"bindings\": ");
            write_compact_array_with(out, "      ", &ep.bindings, |out, b| b.write_json(out));
            out.push_str(",\n      \"vertex_inputs\": ");
            write_compact_array_with(out, "      ", &ep.vertex_inputs, |out, io| {
                write_io_json(out, io, true);
            });
            out.push_str(",\n      \"fragment_outputs\": ");
            write_compact_array_with(out, "      ", &ep.fragment_outputs, |out, io| {
                write_io_json(out, io, false);
            });
            out.push_str(",\n      \"requires_lowering\": ");
            write_compact_array_with(out, "      ", &ep.requires_lowering, |out, need| {
                need.write_json(out);
            });
            out.push_str(",\n      \"limit_violations\": ");
            write_compact_array_with(out, "      ", &refl.limit_violations, |out, v| {
                v.write_json(out);
            });
            out.push_str(",\n      \"dxil\": ");
            write_dxil_metadata_json(out, refl);
            out.push_str("\n    }");
        });
        out.push_str(",\n");

        out.push_str("  \"pipelines\": {},\n  \"errors\": ");
        write_compact_array_with(&mut out, "  ", &self.errors, |out, e| {
            out.push_str("{\"source\":");
            write_json_string(out, &e.source);
            out.push_str(",\"error\":");
            write_json_string(out, &e.error);
            out.push('}');
        });
        out.push_str("\n}\n");
        out
    }
}

fn write_sig_element_json(out: &mut String, e: &SignatureElement) {
    out.push_str("{\"semantic_name\":");
    write_json_string(out, &e.semantic_name);
    let _ = write!(
        out,
        ",\"semantic_index\":{},\"system_value_type\":{},\"component_type\":\"{}\",\"register\":{},\"mask\":{},\"rw_mask\":{},\"stream\":{}}}",
        e.semantic_index,
        e.system_value_type,
        e.component_type.as_str(),
        e.register,
        e.mask,
        e.rw_mask,
        e.stream
    );
}

fn write_remap_json(out: &mut String, r: &DxilBindGroupRemap) {
    let _ = write!(
        out,
        "{{\"register\":{{\"class\":\"{}\",\"index\":{},\"space\":{}}},\"original_space\":{},\"webgpu_group\":{},\"webgpu_binding\":{}}}",
        r.register.class.as_str(),
        r.register.index,
        r.register.space,
        r.original_space,
        r.webgpu_group,
        r.webgpu_binding
    );
}

fn write_dxil_metadata_json(out: &mut String, refl: &DxilShaderReflection) {
    out.push_str("{\n        \"source\": ");
    match &refl.source {
        Some(s) => write_json_string(out, s),
        None => out.push_str("null"),
    }
    out.push_str(",\n        \"fnv1a_hash\": \"");
    write_shader_hash(out, refl.hash);
    out.push_str("\",\n        \"container_digest\": ");
    write_json_string(out, &refl.container_digest);
    out.push_str(",\n        \"shader_hash_digest\": ");
    match &refl.shader_hash_digest {
        Some(h) => write_json_string(out, h),
        None => out.push_str("null"),
    }
    out.push_str(",\n        \"shader_kind\": ");
    match refl.shader_kind {
        Some(kind) => {
            let _ = write!(out, "\"{kind}\"");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\n        \"shader_model\": ");
    match refl.shader_model {
        Some((maj, min)) => {
            let _ = write!(out, "\"{maj}.{min}\"");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\n        \"rts0_version\": ");
    match &refl.root_signature {
        Some(rs) => write_json_string(out, rs.version.as_str()),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    let _ = writeln!(
        out,
        "        \"rts0_flags\": {},",
        refl.root_signature.as_ref().map_or(0, |rs| rs.flags)
    );

    out.push_str("        \"bind_group_remaps\": ");
    write_compact_array_with(out, "        ", &refl.bind_group_remaps, write_remap_json);
    out.push_str(",\n        \"stage_inputs\": ");
    let stage_inputs = refl
        .input_signature
        .as_ref()
        .map(|s| s.elements.as_slice())
        .unwrap_or(&[]);
    write_compact_array_with(out, "        ", stage_inputs, write_sig_element_json);
    out.push_str(",\n        \"stage_outputs\": ");
    let stage_outputs = refl
        .output_signature
        .as_ref()
        .map(|s| s.elements.as_slice())
        .unwrap_or(&[]);
    write_compact_array_with(out, "        ", stage_outputs, write_sig_element_json);
    out.push_str("\n      }");
}
