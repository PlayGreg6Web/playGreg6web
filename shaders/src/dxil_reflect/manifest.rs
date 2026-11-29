//! Reflection manifest assembly, path sanitization, and deterministic S6 JSON rendering.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::convert::{fnv1a_64, format_shader_hash};
use crate::pack::write_json_string;
use crate::reflect::{
    BindingArraySize, LAYOUT_MANIFEST_SCHEMA_VERSION, LayoutEntry, LayoutManifest, LimitViolation,
    LoweringNeed, ReflectedBinding, RegisterConvention, ShaderIo, ShaderLayoutRecord,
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
            let pipeline_layout = refl.pipeline_layout.content_hash();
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
        let mut out = String::new();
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
            let items: Vec<String> = bgl.entries.iter().map(LayoutEntry::to_json).collect();
            write_compact_array(out, "      ", &items);
            out.push_str("\n    }");
        });
        out.push_str(",\n");

        out.push_str("  \"pipeline_layouts\": ");
        write_hash_object(&mut out, "  ", &self.pipeline_layouts, |out, ids| {
            let _ = write!(out, "{{\"bindGroupLayouts\": {}}}", format_id_list(ids));
        });
        out.push_str(",\n");

        out.push_str("  \"shaders\": ");
        write_hash_object(&mut out, "  ", &self.shaders, |out, refl| {
            let ep = &refl.entry;
            let bgl_ids = refl.pipeline_layout.bind_group_layout_ids();
            let pl_id = refl.pipeline_layout.content_hash();

            out.push_str("{\n");
            if let Some(src) = &refl.source {
                out.push_str("      \"name\": ");
                write_json_string(out, src);
                out.push_str(",\n");
            }
            let _ = writeln!(out, "      \"stage\": \"{}\",", ep.stage.as_str());
            out.push_str("      \"entry_point\": ");
            write_json_string(out, &ep.name);
            out.push_str(",\n");
            let _ = writeln!(
                out,
                "      \"pipeline_layout\": \"{}\",",
                format_shader_hash(pl_id)
            );
            let _ = writeln!(
                out,
                "      \"bind_group_layouts\": {},",
                format_id_list(&bgl_ids)
            );
            let _ = writeln!(out, "      \"layout_complete\": {},", ep.layout_complete());
            let _ = writeln!(
                out,
                "      \"workgroup_size\": {},",
                match ep.workgroup_size {
                    Some([x, y, z]) => format!("[{x}, {y}, {z}]"),
                    None => "null".to_string(),
                }
            );

            let binding_items: Vec<String> =
                ep.bindings.iter().map(format_reflected_binding_json).collect();
            out.push_str("      \"bindings\": ");
            write_compact_array(out, "      ", &binding_items);
            out.push_str(",\n");

            let vi_items: Vec<String> = ep
                .vertex_inputs
                .iter()
                .map(|io| format_shader_io_json(io, true))
                .collect();
            out.push_str("      \"vertex_inputs\": ");
            write_compact_array(out, "      ", &vi_items);
            out.push_str(",\n");

            let fo_items: Vec<String> = ep
                .fragment_outputs
                .iter()
                .map(|io| format_shader_io_json(io, false))
                .collect();
            out.push_str("      \"fragment_outputs\": ");
            write_compact_array(out, "      ", &fo_items);
            out.push_str(",\n");

            let lower_items: Vec<String> = ep
                .requires_lowering
                .iter()
                .map(format_lowering_need_json)
                .collect();
            out.push_str("      \"requires_lowering\": ");
            write_compact_array(out, "      ", &lower_items);
            out.push_str(",\n");

            let limit_items: Vec<String> = refl
                .limit_violations
                .iter()
                .map(format_limit_violation_json)
                .collect();
            out.push_str("      \"limit_violations\": ");
            write_compact_array(out, "      ", &limit_items);
            out.push_str(",\n");

            out.push_str("      \"dxil\": ");
            write_dxil_metadata_json(out, refl);
            out.push_str("\n    }");
        });
        out.push_str(",\n");

        out.push_str("  \"pipelines\": {},\n");

        let error_items: Vec<String> = self
            .errors
            .iter()
            .map(|e| {
                let mut item = String::from("{\"source\":");
                write_json_string(&mut item, &e.source);
                item.push_str(",\"error\":");
                write_json_string(&mut item, &e.error);
                item.push('}');
                item
            })
            .collect();
        out.push_str("  \"errors\": ");
        write_compact_array(&mut out, "  ", &error_items);
        out.push_str("\n}\n");
        out
    }
}

fn pipeline_layout_hash(bgl_ids: &[u64]) -> u64 {
    let ids: Vec<String> = bgl_ids.iter().map(|&id| format_shader_hash(id)).collect();
    fnv1a_64(format!("pl:[{}]", ids.join(",")).as_bytes())
}

fn format_id_list(ids: &[u64]) -> String {
    let items: Vec<String> = ids
        .iter()
        .map(|&id| format!("\"{}\"", format_shader_hash(id)))
        .collect();
    format!("[{}]", items.join(", "))
}

fn format_reflected_binding_json(b: &ReflectedBinding) -> String {
    let mut out = format!("{{\"group\":{},\"binding\":{},\"name\":", b.group, b.binding);
    match &b.name {
        Some(name) => write_json_string(&mut out, name),
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"resource\":\"{}\",\"in_layout\":{},\"register\":",
        b.resource.as_str(),
        b.layout.is_some()
    );
    match b.register {
        Some(reg) => {
            let _ = write!(
                out,
                "{{\"class\":\"{}\",\"index\":{},\"space\":{}}}",
                reg.class.as_str(),
                reg.index,
                reg.space
            );
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"spirv\":");
    match b.spirv {
        Some(s) => {
            let _ = write!(out, "{{\"set\":{},\"binding\":{}}}", s.set, s.binding);
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"root_constants\":{},\"binding_array\":",
        b.root_constants
    );
    match b.binding_array {
        Some(BindingArraySize::Fixed(n)) => {
            let _ = write!(out, "{{\"count\":{n}}}");
        }
        Some(BindingArraySize::Unbounded) => out.push_str("{\"count\":null}"),
        None => out.push_str("null"),
    }
    out.push('}');
    out
}

fn format_shader_io_json(io: &ShaderIo, with_format: bool) -> String {
    let mut out = format!("{{\"location\":{},\"type\":", io.location);
    write_json_string(&mut out, &io.wgsl_type);
    if with_format {
        out.push_str(",\"format\":");
        match io.vertex_format {
            Some(fmt) => {
                let _ = write!(out, "\"{fmt}\"");
            }
            None => out.push_str("null"),
        }
    }
    out.push('}');
    out
}

fn format_lowering_need_json(need: &LoweringNeed) -> String {
    let mut out = format!(
        "{{\"kind\":\"{}\",\"group\":{},\"binding\":{},\"detail\":",
        need.kind.as_str(),
        need.group.map_or_else(|| "null".to_string(), |v| v.to_string()),
        need.binding
            .map_or_else(|| "null".to_string(), |v| v.to_string())
    );
    write_json_string(&mut out, &need.detail);
    out.push('}');
    out
}

fn format_limit_violation_json(v: &LimitViolation) -> String {
    format!(
        "{{\"limit\":\"{}\",\"stage\":{},\"count\":{},\"max\":{}}}",
        v.limit,
        match v.stage {
            Some(s) => format!("\"{}\"", s.as_str()),
            None => "null".to_string(),
        },
        v.count,
        v.max
    )
}

fn format_sig_element_json(e: &SignatureElement) -> String {
    let mut out = String::from("{\"semantic_name\":");
    write_json_string(&mut out, &e.semantic_name);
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
    out
}

fn format_remap_json(r: &DxilBindGroupRemap) -> String {
    format!(
        "{{\"register\":{{\"class\":\"{}\",\"index\":{},\"space\":{}}},\"original_space\":{},\"webgpu_group\":{},\"webgpu_binding\":{}}}",
        r.register.class.as_str(),
        r.register.index,
        r.register.space,
        r.original_space,
        r.webgpu_group,
        r.webgpu_binding
    )
}

fn write_dxil_metadata_json(out: &mut String, refl: &DxilShaderReflection) {
    out.push_str("{\n");
    out.push_str("        \"source\": ");
    match &refl.source {
        Some(s) => write_json_string(out, s),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    let _ = writeln!(
        out,
        "        \"fnv1a_hash\": \"{}\",",
        format_shader_hash(refl.hash)
    );
    out.push_str("        \"container_digest\": ");
    write_json_string(out, &refl.container_digest);
    out.push_str(",\n");
    out.push_str("        \"shader_hash_digest\": ");
    match &refl.shader_hash_digest {
        Some(h) => write_json_string(out, h),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    out.push_str("        \"shader_kind\": ");
    match refl.shader_kind {
        Some(kind) => write_json_string(out, &kind.to_string()),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    out.push_str("        \"shader_model\": ");
    match refl.shader_model {
        Some((maj, min)) => write_json_string(out, &format!("{maj}.{min}")),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    out.push_str("        \"rts0_version\": ");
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

    let remap_items: Vec<String> = refl.bind_group_remaps.iter().map(format_remap_json).collect();
    out.push_str("        \"bind_group_remaps\": ");
    write_compact_array(out, "        ", &remap_items);
    out.push_str(",\n");

    let in_items: Vec<String> = refl
        .input_signature
        .as_ref()
        .map(|s| s.elements.iter().map(format_sig_element_json).collect())
        .unwrap_or_default();
    out.push_str("        \"stage_inputs\": ");
    write_compact_array(out, "        ", &in_items);
    out.push_str(",\n");

    let out_items: Vec<String> = refl
        .output_signature
        .as_ref()
        .map(|s| s.elements.iter().map(format_sig_element_json).collect())
        .unwrap_or_default();
    out.push_str("        \"stage_outputs\": ");
    write_compact_array(out, "        ", &out_items);
    out.push_str("\n      }");
}

fn write_compact_array(out: &mut String, indent: &str, items: &[String]) {
    if items.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    for (i, item) in items.iter().enumerate() {
        let _ = write!(out, "{indent}  {item}");
        out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
    }
    out.push_str(indent);
    out.push(']');
}

fn write_hash_object<V>(
    out: &mut String,
    indent: &str,
    map: &BTreeMap<u64, V>,
    mut write_value: impl FnMut(&mut String, &V),
) {
    if map.is_empty() {
        out.push_str("{}");
        return;
    }
    out.push_str("{\n");
    for (i, (&key, value)) in map.iter().enumerate() {
        let _ = write!(out, "{indent}  ");
        write_json_string(out, &format_shader_hash(key));
        out.push_str(": ");
        write_value(out, value);
        out.push_str(if i + 1 < map.len() { ",\n" } else { "\n" });
    }
    out.push_str(indent);
    out.push('}');
}
