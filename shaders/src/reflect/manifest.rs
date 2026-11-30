//! Deduplicated layout cache manifest (`layout-manifest.json`) builder and deterministic JSON renderer.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::convert::{ShaderStage, write_shader_hash};
use crate::pack::write_json_string;

use super::pipeline::{LimitViolation, check_pipeline_limits, merge_pipeline, stage_layout};
use super::types::{
    BindGroupLayoutDesc, EntryPointReflection, LAYOUT_MANIFEST_SCHEMA_VERSION, LayoutEntry,
    LoweringNeed, PipelineLayoutDesc, ReflectError, ReflectedBinding, RegisterConvention,
    ShaderIo, ShaderReflection, pipeline_layout_hash,
};

/// Manifest record for one shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderLayoutRecord {
    pub entry: EntryPointReflection,
    pub pipeline_layout: u64,
    pub bind_group_layouts: Vec<u64>,
    pub limit_violations: Vec<LimitViolation>,
}

/// Manifest record for one explicitly listed pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineLayoutRecord {
    /// `(stage, shader hash)` in stage order.
    pub stages: Vec<(ShaderStage, u64)>,
    pub pipeline_layout: u64,
    pub bind_group_layouts: Vec<u64>,
    pub layout_complete: bool,
    pub limit_violations: Vec<LimitViolation>,
}

/// The deduplicated layout cache manifest.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LayoutManifest {
    pub register_convention: RegisterConvention,
    pub bind_group_layouts: BTreeMap<u64, BindGroupLayoutDesc>,
    /// Pipeline layout id -> bind group layout ids in group order.
    pub pipeline_layouts: BTreeMap<u64, Vec<u64>>,
    pub shaders: BTreeMap<u64, ShaderLayoutRecord>,
    /// Keyed by stage-ordered shader hashes joined with `+`.
    pub pipelines: BTreeMap<String, PipelineLayoutRecord>,
}

impl LayoutManifest {
    fn intern(&mut self, layout: &PipelineLayoutDesc) -> Result<(u64, Vec<u64>), ReflectError> {
        let mut ids = Vec::with_capacity(layout.bind_group_layouts.len());
        for bgl in &layout.bind_group_layouts {
            let canonical_bgl = bgl.canonicalized();
            let id = canonical_bgl.content_hash();
            match self.bind_group_layouts.get(&id) {
                Some(existing) if *existing != canonical_bgl => {
                    return Err(ReflectError::HashCollision {
                        table: "bind_group_layouts",
                        hash: id,
                    });
                }
                Some(_) => {}
                None => {
                    self.bind_group_layouts.insert(id, canonical_bgl);
                }
            }
            ids.push(id);
        }
        let id = pipeline_layout_hash(&ids);
        match self.pipeline_layouts.get(&id) {
            Some(existing) if *existing != ids => {
                return Err(ReflectError::HashCollision {
                    table: "pipeline_layouts",
                    hash: id,
                });
            }
            Some(_) => {}
            None => {
                self.pipeline_layouts.insert(id, ids.clone());
            }
        }
        Ok((id, ids))
    }

    /// Render the deterministic, pretty-printed manifest JSON (see module docs for the schema).
    pub fn render_json(&self) -> String {
        let est = 256
            + self.bind_group_layouts.len().saturating_mul(256)
            + self.pipeline_layouts.len().saturating_mul(96)
            + self.shaders.len().saturating_mul(512)
            + self.pipelines.len().saturating_mul(256);
        let mut out = String::with_capacity(est);
        out.push_str("{\n");
        let _ = writeln!(
            out,
            "  \"schema_version\": {LAYOUT_MANIFEST_SCHEMA_VERSION},"
        );
        let _ = writeln!(
            out,
            "  \"register_convention\": {},",
            self.register_convention.to_json()
        );

        out.push_str("  \"bind_group_layouts\": ");
        write_hash_object(&mut out, "  ", &self.bind_group_layouts, |out, bgl| {
            out.push_str("{\n      \"entries\": ");
            if bgl.entries.is_sorted() {
                write_compact_array_with(out, "      ", &bgl.entries, |out, e| e.write_json(out));
            } else {
                let mut sorted_entries: Vec<&LayoutEntry> = bgl.entries.iter().collect();
                sorted_entries.sort();
                write_compact_array_with(out, "      ", &sorted_entries, |out, e| {
                    e.write_json(out)
                });
            }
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
        write_hash_object(&mut out, "  ", &self.shaders, |out, record| {
            let ep = &record.entry;

            out.push_str("{\n");
            let _ = writeln!(out, "      \"stage\": \"{}\",", ep.stage.as_str());
            out.push_str("      \"entry_point\": ");
            write_json_string(out, &ep.name);
            out.push_str(",\n      \"pipeline_layout\": \"");
            write_shader_hash(out, record.pipeline_layout);
            out.push_str("\",\n      \"bind_group_layouts\": ");
            write_id_list(out, &record.bind_group_layouts);
            out.push_str(",\n");
            let _ = writeln!(out, "      \"layout_complete\": {},", ep.layout_complete());
            out.push_str("      \"workgroup_size\": ");
            match ep.workgroup_size {
                Some([x, y, z]) => {
                    let _ = writeln!(out, "[{x}, {y}, {z}],");
                }
                None => out.push_str("null,\n"),
            }

            out.push_str("      \"bindings\": ");
            if ep.bindings.is_sorted() {
                write_compact_array_with(out, "      ", &ep.bindings, |out, b| b.write_json(out));
            } else {
                let mut sorted_bindings: Vec<&ReflectedBinding> = ep.bindings.iter().collect();
                sorted_bindings.sort();
                write_compact_array_with(out, "      ", &sorted_bindings, |out, b| {
                    b.write_json(out)
                });
            }
            out.push_str(",\n");

            out.push_str("      \"vertex_inputs\": ");
            if ep.vertex_inputs.is_sorted() {
                write_compact_array_with(out, "      ", &ep.vertex_inputs, |out, io| {
                    write_io_json(out, io, true)
                });
            } else {
                let mut sorted_vertex_inputs: Vec<&ShaderIo> = ep.vertex_inputs.iter().collect();
                sorted_vertex_inputs.sort();
                write_compact_array_with(out, "      ", &sorted_vertex_inputs, |out, io| {
                    write_io_json(out, io, true)
                });
            }
            out.push_str(",\n");

            out.push_str("      \"fragment_outputs\": ");
            if ep.fragment_outputs.is_sorted() {
                write_compact_array_with(out, "      ", &ep.fragment_outputs, |out, io| {
                    write_io_json(out, io, false)
                });
            } else {
                let mut sorted_fragment_outputs: Vec<&ShaderIo> =
                    ep.fragment_outputs.iter().collect();
                sorted_fragment_outputs.sort();
                write_compact_array_with(out, "      ", &sorted_fragment_outputs, |out, io| {
                    write_io_json(out, io, false)
                });
            }
            out.push_str(",\n");

            out.push_str("      \"requires_lowering\": ");
            let mut sorted_lowering: Vec<&LoweringNeed> = ep.requires_lowering.iter().collect();
            if !sorted_lowering.is_sorted() {
                sorted_lowering.sort();
            }
            sorted_lowering.dedup();
            write_compact_array_with(out, "      ", &sorted_lowering, |out, need| {
                need.write_json(out)
            });
            out.push_str(",\n");

            out.push_str("      \"limit_violations\": ");
            if record.limit_violations.is_sorted() {
                write_compact_array_with(out, "      ", &record.limit_violations, |out, v| {
                    v.write_json(out)
                });
            } else {
                let mut sorted_violations: Vec<&LimitViolation> =
                    record.limit_violations.iter().collect();
                sorted_violations.sort();
                write_compact_array_with(out, "      ", &sorted_violations, |out, v| {
                    v.write_json(out)
                });
            }
            out.push_str("\n    }");
        });
        out.push_str(",\n");

        out.push_str("  \"pipelines\": ");
        write_str_object(&mut out, "  ", &self.pipelines, |out, record| {
            out.push_str("{\n      \"stages\": {");
            let write_stages = |out: &mut String, stages: &[(ShaderStage, u64)]| {
                for (i, &(stage, hash)) in stages.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(stage.as_str());
                    out.push_str("\":\"");
                    write_shader_hash(out, hash);
                    out.push('"');
                }
            };
            if record.stages.is_sorted() {
                write_stages(out, &record.stages);
            } else {
                let mut sorted_stages = record.stages.clone();
                sorted_stages.sort();
                write_stages(out, &sorted_stages);
            }
            out.push_str("},\n      \"pipeline_layout\": \"");
            write_shader_hash(out, record.pipeline_layout);
            out.push_str("\",\n      \"bind_group_layouts\": ");
            write_id_list(out, &record.bind_group_layouts);
            out.push_str(",\n");
            let _ = writeln!(
                out,
                "      \"layout_complete\": {},",
                record.layout_complete
            );
            out.push_str("      \"limit_violations\": ");
            if record.limit_violations.is_sorted() {
                write_compact_array_with(out, "      ", &record.limit_violations, |out, v| {
                    v.write_json(out)
                });
            } else {
                let mut sorted_violations: Vec<&LimitViolation> =
                    record.limit_violations.iter().collect();
                sorted_violations.sort();
                write_compact_array_with(out, "      ", &sorted_violations, |out, v| {
                    v.write_json(out)
                });
            }
            out.push_str("\n    }");
        });
        out.push_str("\n}\n");
        out
    }
}

/// Build the deduplicated layout cache manifest from reflected shaders and an optional list of
/// pipelines (each a set of shader hashes forming one pipeline: compute, vertex, or
/// vertex+fragment). Input order does not affect the result.
pub fn build_layout_manifest(
    shaders: &[ShaderReflection],
    pipelines: &[Vec<u64>],
    convention: &RegisterConvention,
) -> Result<LayoutManifest, ReflectError> {
    let mut by_hash: BTreeMap<u64, EntryPointReflection> = BTreeMap::new();
    for shader in shaders {
        let canonical = shader.entry.canonicalized();
        match by_hash.get(&shader.hash) {
            Some(existing) if *existing != canonical => {
                return Err(ReflectError::DuplicateShader(shader.hash));
            }
            Some(_) => {}
            None => {
                by_hash.insert(shader.hash, canonical);
            }
        }
    }

    let mut manifest = LayoutManifest {
        register_convention: *convention,
        ..LayoutManifest::default()
    };

    for (&hash, entry) in &by_hash {
        let layout = stage_layout(entry)?;
        let limit_violations = check_pipeline_limits(&layout, &[entry]);
        let (pipeline_layout, bind_group_layouts) = manifest.intern(&layout)?;
        manifest.shaders.insert(
            hash,
            ShaderLayoutRecord {
                entry: entry.clone(),
                pipeline_layout,
                bind_group_layouts,
                limit_violations,
            },
        );
    }

    for spec in pipelines {
        let mut members: Vec<(ShaderStage, u64, &EntryPointReflection)> = Vec::new();
        for &hash in spec {
            let entry = by_hash
                .get(&hash)
                .ok_or(ReflectError::UnknownShader(hash))?;
            members.push((entry.stage, hash, entry));
        }
        members.sort_by_key(|&(stage, hash, _)| (stage, hash));
        let entries: Vec<&EntryPointReflection> = members.iter().map(|m| m.2).collect();
        let layout = merge_pipeline(&entries)?;
        let limit_violations = check_pipeline_limits(&layout, &entries);
        let (pipeline_layout, bind_group_layouts) = manifest.intern(&layout)?;
        let mut key = String::with_capacity(members.len().saturating_mul(19));
        for (i, m) in members.iter().enumerate() {
            if i > 0 {
                key.push('+');
            }
            write_shader_hash(&mut key, m.1);
        }
        manifest.pipelines.insert(
            key,
            PipelineLayoutRecord {
                stages: members.iter().map(|m| (m.0, m.1)).collect(),
                pipeline_layout,
                bind_group_layouts,
                layout_complete: entries.iter().all(|e| e.layout_complete()),
                limit_violations,
            },
        );
    }

    Ok(manifest)
}

/// Parse a `--pipelines` list: one pipeline per line as whitespace-separated shader hashes
/// (`0x`-prefixed or bare hex); blank lines and `#` comments are ignored.
pub fn parse_pipeline_list(text: &str) -> Result<Vec<Vec<u64>>, String> {
    let mut pipelines = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        let content = line.split('#').next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        let mut hashes = Vec::new();
        for token in content.split_whitespace() {
            let digits = token
                .strip_prefix("0x")
                .or_else(|| token.strip_prefix("0X"))
                .unwrap_or(token);
            let hash = if digits.is_empty() || digits.len() > 16 {
                None
            } else {
                u64::from_str_radix(digits, 16).ok()
            };
            hashes.push(
                hash.ok_or_else(|| format!("line {}: invalid shader hash '{token}'", line_no + 1))?,
            );
        }
        pipelines.push(hashes);
    }
    Ok(pipelines)
}

pub(crate) fn write_io_json(out: &mut String, io: &ShaderIo, with_format: bool) {
    let _ = write!(out, "{{\"location\":{},\"type\":", io.location);
    write_json_string(out, &io.wgsl_type);
    if with_format {
        out.push_str(",\"format\":");
        match io.vertex_format {
            Some(format) => {
                out.push('"');
                out.push_str(format);
                out.push('"');
            }
            None => out.push_str("null"),
        }
    }
    out.push('}');
}

pub(crate) fn write_id_list(out: &mut String, ids: &[u64]) {
    out.push('[');
    for (i, &id) in ids.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        write_shader_hash(out, id);
        out.push('"');
    }
    out.push(']');
}

pub(crate) fn write_compact_array_with<T>(
    out: &mut String,
    indent: &str,
    items: &[T],
    mut write_item: impl FnMut(&mut String, &T),
) {
    if items.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    for (i, item) in items.iter().enumerate() {
        out.push_str(indent);
        out.push_str("  ");
        write_item(out, item);
        out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
    }
    out.push_str(indent);
    out.push(']');
}

/// Write `{ "0x...": value, ... }` directly from a `BTreeMap<u64, V>` without intermediate key `Vec`/`String`s.
pub(crate) fn write_hash_object<V>(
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
        out.push_str(indent);
        out.push_str("  \"");
        write_shader_hash(out, key);
        out.push_str("\": ");
        write_value(out, value);
        out.push_str(if i + 1 < map.len() { ",\n" } else { "\n" });
    }
    out.push_str(indent);
    out.push('}');
}

fn write_str_object<V>(
    out: &mut String,
    indent: &str,
    map: &BTreeMap<String, V>,
    mut write_value: impl FnMut(&mut String, &V),
) {
    if map.is_empty() {
        out.push_str("{}");
        return;
    }
    out.push_str("{\n");
    for (i, (key, value)) in map.iter().enumerate() {
        out.push_str(indent);
        out.push_str("  ");
        write_json_string(out, key);
        out.push_str(": ");
        write_value(out, value);
        out.push_str(if i + 1 < map.len() { ",\n" } else { "\n" });
    }
    out.push_str(indent);
    out.push('}');
}
