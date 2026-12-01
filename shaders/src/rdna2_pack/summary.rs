use std::fmt::Write as _;

use crate::convert::{ShaderStage, format_shader_hash};
use crate::pack::{PACK_VERSION_V1, PACK_VERSION_V2, write_json_string};
use crate::rdna2_to_wgsl::{
    write_mesh_output_json, write_wgsl_bindings_json, write_wgsl_stage_params_json,
    write_wgsl_vertex_inputs_json,
};
use crate::reflect::{SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar};

use super::types::{Rdna2PackEntrySummary, Rdna2PackSummary};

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
        let format_tag = if self.resolved_pack_version() == PACK_VERSION_V2 {
            "wgpk_v2"
        } else {
            "wgpk_v1"
        };
        let estimated_cap = 512usize
            .saturating_add(self.entries.len().saturating_mul(384))
            .saturating_add(self.failures.len().saturating_mul(128));
        let mut out = String::with_capacity(estimated_cap);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"format\": \"{format_tag}\",");
        out.push_str("  \"isa\": \"rdna2_gfx10_3\",\n");
        let _ = writeln!(out, "  \"total_blobs\": {},", self.total_blobs);
        let _ = writeln!(out, "  \"translated_ok\": {},", self.translated_ok);
        let _ = writeln!(out, "  \"skipped_or_failed\": {},", self.skipped_or_failed);
        let _ = writeln!(out, "  \"failed\": {},", self.failed);
        let _ = writeln!(
            out,
            "  \"manifest_duplicates_skipped\": {},",
            self.manifest_duplicates_skipped
        );
        out.push_str("  \"budget_order\": ");
        write_json_string(&mut out, self.budget_order.as_str());
        out.push_str(",\n");
        let _ = writeln!(out, "  \"skipped_oversize\": {},", self.skipped_oversize);
        let _ = writeln!(out, "  \"skipped_budget\": {},", self.skipped_budget);
        let _ = writeln!(out, "  \"omitted_by_budget\": {},", self.omitted_by_budget);
        let _ = writeln!(
            out,
            "  \"priority_hashes_requested\": {},",
            self.priority_hashes_requested
        );
        let _ = writeln!(
            out,
            "  \"priority_hashes_packed\": {},",
            self.priority_hashes_packed
        );
        let _ = writeln!(
            out,
            "  \"largest_wgsl_bytes\": {},",
            self.largest_wgsl_bytes
        );
        let _ = writeln!(out, "  \"total_wgsl_bytes\": {},", self.total_wgsl_bytes);
        let _ = writeln!(out, "  \"vertex_count\": {},", self.vertex_count);
        let _ = writeln!(out, "  \"pixel_count\": {},", self.pixel_count);
        let _ = writeln!(out, "  \"compute_count\": {},", self.compute_count);
        let _ = writeln!(out, "  \"vertex_packed\": {},", self.vertex_packed);
        let _ = writeln!(out, "  \"fragment_packed\": {},", self.fragment_packed);
        let _ = writeln!(out, "  \"compute_packed\": {},", self.compute_packed);
        let _ = writeln!(
            out,
            "  \"mesh_compute_packed\": {},",
            self.mesh_compute_packed
        );
        let _ = writeln!(
            out,
            "  \"barrier_split_stages\": {},",
            self.barrier_split_stages
        );
        let _ = writeln!(
            out,
            "  \"barrier_unproven_stages\": {},",
            self.barrier_unproven_stages
        );
        let _ = writeln!(out, "  \"barriers_dropped\": {},", self.barriers_dropped);
        let _ = writeln!(out, "  \"pack_bytes\": {},", self.pack_bytes);
        out.push_str("  \"binding_limits\": ");
        self.binding_limits.write_json(&mut out, "  ");
        out.push_str(",\n");
        if self.entries.is_empty() {
            out.push_str("  \"entries\": [],\n");
        } else {
            out.push_str("  \"entries\": [\n");
            for (i, entry) in self.entries.iter().enumerate() {
                out.push_str("    {\n");
                let _ = writeln!(out, "      \"hash_fnv1a64\": \"0x{:016x}\",", entry.hash_fnv1a64);
                out.push_str("      \"stage\": ");
                write_json_string(&mut out, entry.stage.as_str());
                out.push_str(",\n");
                out.push_str("      \"entry_point\": ");
                write_json_string(&mut out, &entry.entry_point);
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
                write_wgsl_bindings_json(&mut out, &entry.bindings, "      ");
                out.push_str(",\n");
                out.push_str("      \"binding_summary\": {\"vertex_input_mode\": ");
                write_json_string(&mut out, &entry.vertex_input_mode);
                out.push('}');
                if !entry.vertex_inputs.is_empty() {
                    out.push_str(",\n      \"vertex_inputs\": ");
                    write_wgsl_vertex_inputs_json(&mut out, &entry.vertex_inputs, "      ");
                }
                if !entry.vs_outputs.is_empty() {
                    out.push_str(",\n      \"vs_outputs\": ");
                    write_wgsl_stage_params_json(&mut out, &entry.vs_outputs, "      ");
                }
                if !entry.ps_inputs.is_empty() {
                    out.push_str(",\n      \"ps_inputs\": ");
                    write_wgsl_stage_params_json(&mut out, &entry.ps_inputs, "      ");
                }
                if let Some(mesh_output) = entry.mesh_output {
                    out.push_str(",\n      \"mesh_output\": ");
                    write_mesh_output_json(&mut out, mesh_output);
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
                    rp.write_json(&mut out, "      ");
                }
                if let Some(ref sp) = entry.st_spill
                    && !sp.entries.is_empty()
                {
                    out.push_str(",\n      \"st_spill\": ");
                    sp.write_json(&mut out, "      ");
                }
                out.push('\n');
                if i + 1 < self.entries.len() {
                    out.push_str("    },\n");
                } else {
                    out.push_str("    }\n");
                }
            }
            out.push_str("  ],\n");
        }
        if self.failures.is_empty() {
            out.push_str("  \"failures\": []\n");
        } else {
            out.push_str("  \"failures\": [\n");
            for (i, failure) in self.failures.iter().enumerate() {
                out.push_str("    {");
                if let Some(id) = failure.code_identity {
                    let _ = write!(out, "\"code_identity\": \"0x{id:016x}\", ");
                }
                if let Some(stage) = failure.stage {
                    out.push_str("\"stage\": ");
                    write_json_string(&mut out, stage.as_str());
                    out.push_str(", ");
                }
                out.push_str("\"reason\": ");
                write_json_string(&mut out, &failure.reason);
                if i + 1 < self.failures.len() {
                    out.push_str("},\n");
                } else {
                    out.push_str("}\n");
                }
            }
            out.push_str("  ]\n");
        }
        out.push_str("}\n");
        out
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
                let id_str = failure
                    .code_identity
                    .map(format_shader_hash)
                    .unwrap_or_else(|| "<unknown>".to_string());
                let stage_str = failure
                    .stage
                    .map(ShaderStage::as_str)
                    .unwrap_or("unknown");
                let _ = writeln!(out, "    - {id_str} ({stage_str}): {}", failure.reason);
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
        StageReflectionSidecar::build(&inputs, options)
    }

    /// Render the `playgta6-stage-reflection` v1/v2/v3 sidecar JSON for this pack summary.
    pub fn to_stage_reflection_sidecar_json(&self, options: &SidecarBuildOptions) -> String {
        self.to_stage_reflection_sidecar(options).render_json()
    }
}
