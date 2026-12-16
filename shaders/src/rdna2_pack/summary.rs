use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write as _};
use std::path::Path;

use crate::convert::ShaderStage;
use crate::dxil_reflect::sanitize_source_path;
use crate::pack::{PACK_VERSION_V1, PACK_VERSION_V2, write_json_string};
use crate::rdna2_to_wgsl::{
    write_mesh_output_json, write_wgsl_bindings_json, write_wgsl_stage_params_json,
    write_wgsl_vertex_inputs_json,
};
use crate::reflect::{SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar};

use super::types::{
    Rdna2PackEntrySummary, Rdna2PackError, Rdna2PackFailureSummary, Rdna2PackSummary,
};
use super::wgpk_stream::STREAMING_COPY_BUF_BYTES;

/// `(stages with split barriers, stages with skipped unproven barriers, skipped barriers)`.
pub(super) fn barrier_totals(entries: &[Rdna2PackEntrySummary]) -> (usize, usize, usize) {
    entries
        .iter()
        .fold((0, 0, 0), |(split, unproven, dropped), e| {
            (
                split + usize::from(e.barriers_split > 0),
                unproven + usize::from(e.barriers_dropped > 0),
                dropped + e.barriers_dropped,
            )
        })
}

fn write_summary_header_json(out: &mut String, summary: &Rdna2PackSummary) {
    let format_tag = if summary.resolved_pack_version() == PACK_VERSION_V2 {
        "wgpk_v2"
    } else {
        "wgpk_v1"
    };
    out.push_str("{\n");
    let _ = writeln!(out, "  \"format\": \"{format_tag}\",");
    out.push_str("  \"isa\": \"rdna2_gfx10_3\",\n");
    let _ = writeln!(out, "  \"total_blobs\": {},", summary.total_blobs);
    let _ = writeln!(out, "  \"translated_ok\": {},", summary.translated_ok);
    let _ = writeln!(
        out,
        "  \"skipped_or_failed\": {},",
        summary.skipped_or_failed
    );
    let _ = writeln!(out, "  \"failed\": {},", summary.failed);
    let _ = writeln!(
        out,
        "  \"manifest_duplicates_skipped\": {},",
        summary.manifest_duplicates_skipped
    );
    out.push_str("  \"budget_order\": ");
    write_json_string(out, summary.budget_order.as_str());
    out.push_str(",\n");
    let _ = writeln!(out, "  \"skipped_oversize\": {},", summary.skipped_oversize);
    let _ = writeln!(out, "  \"skipped_budget\": {},", summary.skipped_budget);
    let _ = writeln!(
        out,
        "  \"omitted_by_budget\": {},",
        summary.omitted_by_budget
    );
    let _ = writeln!(
        out,
        "  \"priority_hashes_requested\": {},",
        summary.priority_hashes_requested
    );
    let _ = writeln!(
        out,
        "  \"priority_hashes_packed\": {},",
        summary.priority_hashes_packed
    );
    let _ = writeln!(
        out,
        "  \"largest_wgsl_bytes\": {},",
        summary.largest_wgsl_bytes
    );
    let _ = writeln!(out, "  \"total_wgsl_bytes\": {},", summary.total_wgsl_bytes);
    let _ = writeln!(out, "  \"vertex_count\": {},", summary.vertex_count);
    let _ = writeln!(out, "  \"pixel_count\": {},", summary.pixel_count);
    let _ = writeln!(out, "  \"compute_count\": {},", summary.compute_count);
    let _ = writeln!(out, "  \"vertex_packed\": {},", summary.vertex_packed);
    let _ = writeln!(out, "  \"fragment_packed\": {},", summary.fragment_packed);
    let _ = writeln!(out, "  \"compute_packed\": {},", summary.compute_packed);
    let _ = writeln!(
        out,
        "  \"mesh_compute_packed\": {},",
        summary.mesh_compute_packed
    );
    let _ = writeln!(
        out,
        "  \"barrier_split_stages\": {},",
        summary.barrier_split_stages
    );
    let _ = writeln!(
        out,
        "  \"barrier_unproven_stages\": {},",
        summary.barrier_unproven_stages
    );
    let _ = writeln!(out, "  \"barriers_dropped\": {},", summary.barriers_dropped);
    let _ = writeln!(out, "  \"pack_bytes\": {},", summary.pack_bytes);
    out.push_str("  \"binding_limits\": ");
    summary.binding_limits.write_json(out, "  ");
    out.push_str(",\n");
}

fn write_entry_json(out: &mut String, entry: &Rdna2PackEntrySummary, trailing_comma: bool) {
    out.push_str("    {\n");
    let _ = writeln!(out, "      \"hash_fnv1a64\": \"0x{:016x}\",", entry.hash_fnv1a64);
    out.push_str("      \"stage\": ");
    write_json_string(out, entry.stage.as_str());
    out.push_str(",\n");
    out.push_str("      \"entry_point\": ");
    write_json_string(out, &entry.entry_point);
    out.push_str(",\n");
    let _ = writeln!(out, "      \"naga_validated\": {},", entry.naga_validated);
    let _ = writeln!(
        out,
        "      \"translated_op_count\": {},",
        entry.translated_op_count
    );
    let _ = writeln!(
        out,
        "      \"unsupported_op_count\": {},",
        entry.unsupported_op_count
    );
    let _ = writeln!(out, "      \"wgsl_byte_len\": {},", entry.wgsl_byte_len);
    out.push_str("      \"bindings\": ");
    write_wgsl_bindings_json(out, &entry.bindings, "      ");
    out.push_str(",\n");
    out.push_str("      \"binding_summary\": {\"vertex_input_mode\": ");
    write_json_string(out, &entry.vertex_input_mode);
    out.push('}');
    if !entry.vertex_inputs.is_empty() {
        out.push_str(",\n      \"vertex_inputs\": ");
        write_wgsl_vertex_inputs_json(out, &entry.vertex_inputs, "      ");
    }
    if !entry.vs_outputs.is_empty() {
        out.push_str(",\n      \"vs_outputs\": ");
        write_wgsl_stage_params_json(out, &entry.vs_outputs, "      ");
    }
    if !entry.ps_inputs.is_empty() {
        out.push_str(",\n      \"ps_inputs\": ");
        write_wgsl_stage_params_json(out, &entry.ps_inputs, "      ");
    }
    if let Some(mesh_output) = entry.mesh_output {
        out.push_str(",\n      \"mesh_output\": ");
        write_mesh_output_json(out, mesh_output);
    }
    if entry.barriers_split > 0 || entry.barriers_dropped > 0 {
        let _ = write!(
            out,
            ",\n      \"barriers\": {{\"split\": {}, \"dropped_unproven\": {}}}",
            entry.barriers_split, entry.barriers_dropped
        );
    }
    if entry.rt_arena {
        out.push_str(",\n      \"rt_arena\": true");
    }
    if !entry.address_sources.is_empty() {
        out.push_str(",\n      \"address_sources\": ");
        crate::reflect::write_address_sources_json(out, &entry.address_sources, "      ");
    }
    if let Some(ver) = entry.rt_prelude_version {
        let _ = write!(out, ",\n      \"rt_prelude_version\": {ver}");
    }
    if entry.bvh_ops > 0 {
        let _ = write!(out, ",\n      \"bvh_ops\": {}", entry.bvh_ops);
    }
    if entry.raw_address {
        out.push_str(",\n      \"raw_address\": true");
    }
    if entry.atomic64 {
        out.push_str(",\n      \"atomic64\": true");
    }
    if entry.rect_list_expanded {
        out.push_str(",\n      \"rect_list_expanded\": true");
    }
    if let Some(ref rp) = entry.ro_pack
        && !rp.entries.is_empty()
    {
        out.push_str(",\n      \"ro_pack\": ");
        rp.write_json(out, "      ");
    }
    if let Some(ref sp) = entry.st_spill
        && !sp.entries.is_empty()
    {
        out.push_str(",\n      \"st_spill\": ");
        sp.write_json(out, "      ");
    }
    if let Some(ref ss) = entry.sbuf_strides
        && !ss.entries.is_empty()
    {
        out.push_str(",\n      \"sbuf_strides\": ");
        ss.write_json(out, "      ");
    }
    if let Some(ref dh) = entry.dyn_heap {
        out.push_str(",\n      \"dyn_heap\": ");
        dh.write_json(out);
    }
    out.push('\n');
    if trailing_comma {
        out.push_str("    },\n");
    } else {
        out.push_str("    }\n");
    }
}

fn write_failure_json(out: &mut String, failure: &Rdna2PackFailureSummary, trailing_comma: bool) {
    out.push_str("    {");
    if let Some(id) = failure.code_identity {
        let _ = write!(out, "\"code_identity\": \"0x{id:016x}\", ");
    }
    if let Some(stage) = failure.stage {
        out.push_str("\"stage\": ");
        write_json_string(out, stage.as_str());
        out.push_str(", ");
    }
    out.push_str("\"reason\": ");
    write_json_string(out, &failure.reason);
    if trailing_comma {
        out.push_str("},\n");
    } else {
        out.push_str("}\n");
    }
}

impl Rdna2PackSummary {
    fn resolved_pack_version(&self) -> u32 {
        if self.pack_version == PACK_VERSION_V2 {
            PACK_VERSION_V2
        } else {
            PACK_VERSION_V1
        }
    }

    /// Render a strictly sanitized deterministic JSON summary.
    pub fn to_json(&self) -> String {
        let estimated_cap = 512usize
            .saturating_add(self.entries.len().saturating_mul(384))
            .saturating_add(self.failures.len().saturating_mul(128));
        let mut out = String::with_capacity(estimated_cap);
        write_summary_header_json(&mut out, self);
        if self.entries.is_empty() {
            out.push_str("  \"entries\": [],\n");
        } else {
            out.push_str("  \"entries\": [\n");
            for (i, entry) in self.entries.iter().enumerate() {
                write_entry_json(&mut out, entry, i + 1 < self.entries.len());
            }
            out.push_str("  ],\n");
        }
        if self.failures.is_empty() {
            out.push_str("  \"failures\": []\n");
        } else {
            out.push_str("  \"failures\": [\n");
            for (i, failure) in self.failures.iter().enumerate() {
                write_failure_json(&mut out, failure, i + 1 < self.failures.len());
            }
            out.push_str("  ]\n");
        }
        out.push_str("}\n");
        out
    }

    /// Stream the strictly sanitized deterministic JSON summary directly to any [`io::Write`]
    /// sink using a single reusable scratch buffer (O(1) peak memory and zero per-entry heap
    /// churn even for 30,000+ shader summaries). Byte-for-byte identical to [`Self::to_json`].
    pub fn write_json_to<W: io::Write>(&self, writer: &mut W) -> io::Result<()> {
        let mut scratch = String::with_capacity(1024);
        write_summary_header_json(&mut scratch, self);
        writer.write_all(scratch.as_bytes())?;

        if self.entries.is_empty() {
            writer.write_all(b"  \"entries\": [],\n")?;
        } else {
            writer.write_all(b"  \"entries\": [\n")?;
            for (i, entry) in self.entries.iter().enumerate() {
                scratch.clear();
                write_entry_json(&mut scratch, entry, i + 1 < self.entries.len());
                writer.write_all(scratch.as_bytes())?;
            }
            writer.write_all(b"  ],\n")?;
        }

        if self.failures.is_empty() {
            writer.write_all(b"  \"failures\": []\n}\n")?;
        } else {
            writer.write_all(b"  \"failures\": [\n")?;
            for (i, failure) in self.failures.iter().enumerate() {
                scratch.clear();
                write_failure_json(&mut scratch, failure, i + 1 < self.failures.len());
                writer.write_all(scratch.as_bytes())?;
            }
            writer.write_all(b"  ]\n}\n")?;
        }

        Ok(())
    }

    /// Stream the strictly sanitized deterministic JSON summary to `out_path` via a buffered
    /// writer, creating parent directories if needed and never leaking host paths in errors.
    pub fn write_json_to_file(&self, out_path: &Path) -> Result<(), Rdna2PackError> {
        let out_label = sanitize_source_path(out_path, None);
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                Rdna2PackError::Io(format!(
                    "failed to create output directory for '{out_label}': {}",
                    err.kind()
                ))
            })?;
        }
        let file = File::create(out_path).map_err(|err| {
            Rdna2PackError::Io(format!(
                "failed to create pack summary '{out_label}': {}",
                err.kind()
            ))
        })?;
        let mut writer = BufWriter::with_capacity(STREAMING_COPY_BUF_BYTES, file);
        self.write_json_to(&mut writer).map_err(|err| {
            Rdna2PackError::Io(format!(
                "failed to write pack summary '{out_label}': {}",
                err.kind()
            ))
        })?;
        writer.flush().map_err(|err| {
            Rdna2PackError::Io(format!(
                "failed to flush pack summary '{out_label}': {}",
                err.kind()
            ))
        })
    }

    /// Render a strictly sanitized deterministic plain-text summary.
    pub fn to_text(&self) -> String {
        let version = self.resolved_pack_version();
        let mut out = String::with_capacity(256);
        let _ = writeln!(out, "WGPK v{version} RDNA2 shader pack summary");
        let _ = writeln!(out, "  total_blobs:       {}", self.total_blobs);
        let _ = writeln!(out, "  translated_ok:     {}", self.translated_ok);
        let _ = writeln!(out, "  skipped_or_failed: {}", self.skipped_or_failed);
        let _ = writeln!(out, "  failed:            {}", self.failed);
        if self.manifest_duplicates_skipped > 0 {
            let _ = writeln!(
                out,
                "  manifest_dups:     {}",
                self.manifest_duplicates_skipped
            );
        }
        let _ = writeln!(out, "  budget_order:      {}", self.budget_order.as_str());
        let _ = writeln!(out, "  skipped_oversize:  {}", self.skipped_oversize);
        let _ = writeln!(out, "  skipped_budget:    {}", self.skipped_budget);
        let _ = writeln!(out, "  omitted_by_budget: {}", self.omitted_by_budget);
        if self.priority_hashes_requested > 0 {
            let _ = writeln!(
                out,
                "  priority_hashes_requested: {}",
                self.priority_hashes_requested
            );
            let _ = writeln!(
                out,
                "  priority_hashes_packed:    {}",
                self.priority_hashes_packed
            );
        }
        let _ = writeln!(out, "  vertex_count:      {}", self.vertex_count);
        let _ = writeln!(out, "  pixel_count:       {}", self.pixel_count);
        let _ = writeln!(out, "  compute_count:     {}", self.compute_count);
        let _ = writeln!(out, "  vertex_packed:     {}", self.vertex_packed);
        let _ = writeln!(out, "  fragment_packed:   {}", self.fragment_packed);
        let _ = writeln!(out, "  compute_packed:    {}", self.compute_packed);
        let _ = writeln!(
            out,
            "  mesh_compute_packed: {}",
            self.mesh_compute_packed
        );
        if self.barrier_split_stages > 0 || self.barrier_unproven_stages > 0 {
            let _ = writeln!(
                out,
                "  barriers: {} stage(s) split, {} stage(s) skipped {} unproven s_barrier(s)",
                self.barrier_split_stages, self.barrier_unproven_stages, self.barriers_dropped
            );
        }
        let _ = writeln!(out, "  largest_wgsl_bytes: {}", self.largest_wgsl_bytes);
        let _ = writeln!(out, "  total_wgsl_bytes:  {}", self.total_wgsl_bytes);
        let _ = writeln!(out, "  pack_bytes:        {}", self.pack_bytes);
        self.binding_limits.write_text(&mut out);
        if !self.failures.is_empty() {
            let _ = writeln!(out, "  failures ({}):", self.failures.len());
            for failure in &self.failures {
                let stage_str = failure
                    .stage
                    .map(ShaderStage::as_str)
                    .unwrap_or("unknown");
                match failure.code_identity {
                    Some(id) => {
                        let _ = writeln!(out, "    - 0x{id:016x} ({stage_str}): {}", failure.reason);
                    }
                    None => {
                        let _ = writeln!(out, "    - <unknown> ({stage_str}): {}", failure.reason);
                    }
                }
            }
        }
        out
    }

    /// Build a `playgta6-stage-reflection` v1/v2/v3 sidecar directly from this pack summary,
    /// explicitly accounting for all vertex, fragment, AND compute (including mesh-compute)
    /// stages so compute stages are never silently dropped.
    pub fn to_stage_reflection_sidecar(
        &self,
        options: &SidecarBuildOptions,
    ) -> StageReflectionSidecar {
        let inputs: Vec<SidecarStageInput<'_>> = self
            .entries
            .iter()
            .map(|e| SidecarStageInput {
                hash: e.hash_fnv1a64,
                stage: e.stage,
                bindings: &e.bindings,
                vertex_inputs: &e.vertex_inputs,
                vertex_input_mode: &e.vertex_input_mode,
                vs_outputs: &e.vs_outputs,
                ps_inputs: &e.ps_inputs,
                mesh_output: e.mesh_output,
                rt_arena: e.rt_arena,
                rect_list_expanded: e.rect_list_expanded,
                ro_pack: e.ro_pack.as_ref(),
                st_spill: e.st_spill.as_ref(),
            })
            .collect();
        let address_sources: std::collections::BTreeMap<u64, Vec<crate::reflect::RtAddressSource>> =
            self.entries
                .iter()
                .filter(|e| !e.address_sources.is_empty())
                .map(|e| (e.hash_fnv1a64, e.address_sources.clone()))
                .collect();
        let mut sidecar =
            StageReflectionSidecar::build_with_address_sources(&inputs, &address_sources, options);
        for e in &self.entries {
            if e.sbuf_strides.is_some() {
                sidecar.set_stage_sbuf_strides(e.hash_fnv1a64, e.sbuf_strides.clone());
            }
        }
        sidecar
    }

    /// Render the `playgta6-stage-reflection` v1/v2/v3 sidecar JSON for this pack summary.
    pub fn to_stage_reflection_sidecar_json(&self, options: &SidecarBuildOptions) -> String {
        self.to_stage_reflection_sidecar(options).render_json()
    }
}
