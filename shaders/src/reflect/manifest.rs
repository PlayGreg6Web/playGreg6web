//! Deduplicated layout cache manifest (`layout-manifest.json`) builder and deterministic JSON renderer.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::convert::{ShaderStage, format_shader_hash};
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
        let mut out = String::new();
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
        write_object(
            &mut out,
            "  ",
            &hash_keyed(&self.bind_group_layouts),
            |out, bgl| {
                out.push_str("{\n      \"entries\": ");
                let mut sorted_entries: Vec<&LayoutEntry> = bgl.entries.iter().collect();
                sorted_entries.sort();
                let items: Vec<String> = sorted_entries.into_iter().map(LayoutEntry::to_json).collect();
                write_compact_array(out, "      ", &items);
                out.push_str("\n    }");
            },
        );
        out.push_str(",\n");

        out.push_str("  \"pipeline_layouts\": ");
        write_object(
            &mut out,
            "  ",
            &hash_keyed(&self.pipeline_layouts),
            |out, ids| {
                let _ = write!(out, "{{\"bindGroupLayouts\": {}}}", id_list(ids));
            },
        );
        out.push_str(",\n");

        out.push_str("  \"shaders\": ");
        write_object(&mut out, "  ", &hash_keyed(&self.shaders), |out, record| {
            let ep = &record.entry;
            let mut sorted_bindings: Vec<&ReflectedBinding> = ep.bindings.iter().collect();
            sorted_bindings.sort();
            let mut sorted_vertex_inputs: Vec<&ShaderIo> = ep.vertex_inputs.iter().collect();
            sorted_vertex_inputs.sort();
            let mut sorted_fragment_outputs: Vec<&ShaderIo> = ep.fragment_outputs.iter().collect();
            sorted_fragment_outputs.sort();
            let mut sorted_lowering: Vec<&LoweringNeed> = ep.requires_lowering.iter().collect();
            sorted_lowering.sort();
            sorted_lowering.dedup();
            let mut sorted_violations: Vec<&LimitViolation> =
                record.limit_violations.iter().collect();
            sorted_violations.sort();

            out.push_str("{\n");
            let _ = writeln!(out, "      \"stage\": \"{}\",", ep.stage.as_str());
            out.push_str("      \"entry_point\": ");
            write_json_string(out, &ep.name);
            out.push_str(",\n");
            let _ = writeln!(
                out,
                "      \"pipeline_layout\": \"{}\",",
                format_shader_hash(record.pipeline_layout)
            );
            let _ = writeln!(
                out,
                "      \"bind_group_layouts\": {},",
                id_list(&record.bind_group_layouts)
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
            let sections: [(&str, Vec<String>); 5] = [
                (
                    "bindings",
                    sorted_bindings
                        .into_iter()
                        .map(ReflectedBinding::to_json)
                        .collect(),
                ),
                (
                    "vertex_inputs",
                    sorted_vertex_inputs
                        .into_iter()
                        .map(|io| io_json(io, true))
                        .collect(),
                ),
                (
                    "fragment_outputs",
                    sorted_fragment_outputs
                        .into_iter()
                        .map(|io| io_json(io, false))
                        .collect(),
                ),
                (
                    "requires_lowering",
                    sorted_lowering
                        .into_iter()
                        .map(LoweringNeed::to_json)
                        .collect(),
                ),
                (
                    "limit_violations",
                    sorted_violations
                        .into_iter()
                        .map(LimitViolation::to_json)
                        .collect(),
                ),
            ];
            write_sections(out, &sections);
            out.push_str("    }");
        });
        out.push_str(",\n");

        out.push_str("  \"pipelines\": ");
        let pipelines: Vec<(String, &PipelineLayoutRecord)> = self
            .pipelines
            .iter()
            .map(|(key, record)| (key.clone(), record))
            .collect();
        write_object(&mut out, "  ", &pipelines, |out, record| {
            out.push_str("{\n");
            let mut sorted_stages = record.stages.clone();
            sorted_stages.sort();
            let stages: Vec<String> = sorted_stages
                .iter()
                .map(|(stage, hash)| {
                    format!("\"{}\":\"{}\"", stage.as_str(), format_shader_hash(*hash))
                })
                .collect();
            let _ = writeln!(out, "      \"stages\": {{{}}},", stages.join(","));
            let _ = writeln!(
                out,
                "      \"pipeline_layout\": \"{}\",",
                format_shader_hash(record.pipeline_layout)
            );
            let _ = writeln!(
                out,
                "      \"bind_group_layouts\": {},",
                id_list(&record.bind_group_layouts)
            );
            let _ = writeln!(
                out,
                "      \"layout_complete\": {},",
                record.layout_complete
            );
            let mut sorted_violations: Vec<&LimitViolation> =
                record.limit_violations.iter().collect();
            sorted_violations.sort();
            let sections: [(&str, Vec<String>); 1] = [(
                "limit_violations",
                sorted_violations
                    .into_iter()
                    .map(LimitViolation::to_json)
                    .collect(),
            )];
            write_sections(out, &sections);
            out.push_str("    }");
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
        let key = members
            .iter()
            .map(|m| format_shader_hash(m.1))
            .collect::<Vec<_>>()
            .join("+");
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

fn io_json(io: &ShaderIo, with_format: bool) -> String {
    let mut out = format!("{{\"location\":{},\"type\":", io.location);
    write_json_string(&mut out, &io.wgsl_type);
    if with_format {
        out.push_str(",\"format\":");
        match io.vertex_format {
            Some(format) => {
                let _ = write!(out, "\"{format}\"");
            }
            None => out.push_str("null"),
        }
    }
    out.push('}');
    out
}

fn id_list(ids: &[u64]) -> String {
    let items: Vec<String> = ids
        .iter()
        .map(|&id| format!("\"{}\"", format_shader_hash(id)))
        .collect();
    format!("[{}]", items.join(", "))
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

fn write_sections(out: &mut String, sections: &[(&str, Vec<String>)]) {
    for (i, (key, items)) in sections.iter().enumerate() {
        let _ = write!(out, "      \"{key}\": ");
        write_compact_array(out, "      ", items);
        out.push_str(if i + 1 < sections.len() { ",\n" } else { "\n" });
    }
}

/// Write `{ "key": value, ... }` for entries already in canonical key order.
pub(super) fn write_object<V>(
    out: &mut String,
    indent: &str,
    entries: &[(String, &V)],
    mut write_value: impl FnMut(&mut String, &V),
) {
    if entries.is_empty() {
        out.push_str("{}");
        return;
    }
    out.push_str("{\n");
    for (i, (key, value)) in entries.iter().enumerate() {
        let _ = write!(out, "{indent}  ");
        write_json_string(out, key);
        out.push_str(": ");
        write_value(out, value);
        out.push_str(if i + 1 < entries.len() { ",\n" } else { "\n" });
    }
    out.push_str(indent);
    out.push('}');
}

/// Hash-keyed map entries; fixed-width hex keys sort exactly like the numeric `BTreeMap` order.
pub(super) fn hash_keyed<V>(map: &BTreeMap<u64, V>) -> Vec<(String, &V)> {
    map.iter()
        .map(|(&key, value)| (format_shader_hash(key), value))
        .collect()
}
