use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::types::{CompatAudit, CompatIssueKind, CompatSeverity, severity_rank};

// ---------------------------------------------------------------------------
// Batch Compatibility Audit Report Rendering
// ---------------------------------------------------------------------------

/// Per-shader audit record used to build a batch compatibility Markdown report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderAuditRecord {
    pub source_path: String,
    pub stage: Option<String>,
    pub lowered_to_wgsl: bool,
    pub stream_error: Option<String>,
    pub naga_error: Option<String>,
    pub audit: CompatAudit,
}

/// Render a structured Markdown WebGPU compatibility & rewrite audit report.
pub fn render_compat_audit_report_md(records: &[ShaderAuditRecord]) -> String {
    let total = records.len();
    let lowered_ok = records.iter().filter(|r| r.lowered_to_wgsl).count();
    let shaders_rewritten = records
        .iter()
        .filter(|r| r.audit.rewritten_instructions > 0)
        .count();
    let total_rewritten_insts: usize = records
        .iter()
        .fold(0usize, |acc, r| acc.saturating_add(r.audit.rewritten_instructions));
    let shaders_with_blockers = records
        .iter()
        .filter(|r| r.audit.has_blockers() || r.stream_error.is_some() || !r.lowered_to_wgsl)
        .count();
    let shaders_with_warnings = records
        .iter()
        .filter(|r| r.audit.warning_count() > 0)
        .count();
    let malformed_streams = records.iter().filter(|r| r.stream_error.is_some()).count();

    let pass_rate = if total == 0 {
        0.0
    } else {
        (lowered_ok as f64 / total as f64) * 100.0
    };

    let mut out = String::new();
    out.push_str("# SPIR-V WebGPU Compatibility Audit Report\n\n");
    out.push_str("## Summary\n\n");
    out.push_str("| Metric | Count |\n");
    out.push_str("| :--- | ---: |\n");
    let _ = writeln!(out, "| Total `.spv` files audited | {total} |");
    let _ = writeln!(
        out,
        "| Lowered to WebGPU WGSL | {lowered_ok} ({pass_rate:.1}%) |"
    );
    let _ = writeln!(out, "| Shaders sanitized/rewritten | {shaders_rewritten} |");
    let _ = writeln!(
        out,
        "| Total SPIR-V instructions rewritten | {total_rewritten_insts} |"
    );
    let _ = writeln!(
        out,
        "| Shaders with blockers / failures | {shaders_with_blockers} |"
    );
    let _ = writeln!(
        out,
        "| Shaders with limit warnings | {shaders_with_warnings} |"
    );
    let _ = writeln!(out, "| Malformed SPIR-V streams | {malformed_streams} |");
    out.push('\n');

    // Group issues by (severity, kind).
    struct IssueBucket {
        severity: CompatSeverity,
        kind: CompatIssueKind,
        shader_paths: BTreeSet<String>,
        occurrences: usize,
        hint: Option<String>,
    }

    let mut buckets: BTreeMap<(CompatSeverity, CompatIssueKind), IssueBucket> = BTreeMap::new();
    for record in records {
        for issue in &record.audit.issues {
            let bucket = buckets
                .entry((issue.severity, issue.kind))
                .or_insert_with(|| IssueBucket {
                    severity: issue.severity,
                    kind: issue.kind,
                    shader_paths: BTreeSet::new(),
                    occurrences: 0,
                    hint: issue.hint.clone(),
                });
            bucket.occurrences = bucket.occurrences.saturating_add(1);
            bucket.shader_paths.insert(record.source_path.clone());
            if bucket.hint.is_none() && issue.hint.is_some() {
                bucket.hint = issue.hint.clone();
            }
        }
    }

    let mut ranked: Vec<IssueBucket> = buckets.into_values().collect();
    ranked.sort_by(|a, b| {
        severity_rank(a.severity)
            .cmp(&severity_rank(b.severity))
            .then_with(|| b.shader_paths.len().cmp(&a.shader_paths.len()))
            .then_with(|| a.kind.cmp(&b.kind))
    });

    out.push_str("## Compatibility Findings & Rewrites\n\n");
    if ranked.is_empty() {
        out.push_str("No compatibility issues or rewrites recorded.\n\n");
    } else {
        out.push_str("| Severity | Issue Kind | Shaders | Findings | Guidance | Sample Shaders |\n");
        out.push_str("| :--- | :--- | ---: | ---: | :--- | :--- |\n");
        for bucket in &ranked {
            let hint_cell = bucket
                .hint
                .as_deref()
                .map(escape_md_cell)
                .unwrap_or_else(|| "-".to_string());
            let samples = bucket
                .shader_paths
                .iter()
                .take(5)
                .map(|p| format!("`{}`", escape_md_cell(p)))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {} | {} | {} |",
                bucket.severity,
                bucket.kind,
                bucket.shader_paths.len(),
                bucket.occurrences,
                hint_cell,
                samples
            );
        }
        out.push('\n');
    }

    let mut failing_records: Vec<&ShaderAuditRecord> = records
        .iter()
        .filter(|r| !r.lowered_to_wgsl || r.audit.has_blockers() || r.stream_error.is_some())
        .collect();
    failing_records.sort_by(|a, b| {
        a.source_path
            .cmp(&b.source_path)
            .then_with(|| a.stage.cmp(&b.stage))
            .then_with(|| a.stream_error.cmp(&b.stream_error))
            .then_with(|| a.naga_error.cmp(&b.naga_error))
    });

    if !failing_records.is_empty() {
        out.push_str("## Shaders Requiring Attention\n\n");
        for rec in failing_records {
            let status = if let Some(err) = &rec.stream_error {
                format!("malformed SPIR-V: {}", first_non_empty_line(err))
            } else if let Some(err) = &rec.naga_error {
                format!("Naga error: {}", first_non_empty_line(err))
            } else {
                "lowered with baseline blockers".to_string()
            };
            let unique_blocker_kinds: BTreeSet<CompatIssueKind> =
                rec.audit.blockers().map(|b| b.kind).collect();
            let blocker_kinds = unique_blocker_kinds
                .into_iter()
                .map(|kind| format!("`{kind}`"))
                .collect::<Vec<_>>()
                .join(", ");
            if blocker_kinds.is_empty() {
                let _ = writeln!(
                    out,
                    "- `{}` — {}",
                    escape_md_cell(&rec.source_path),
                    escape_md_cell(&status)
                );
            } else {
                let _ = writeln!(
                    out,
                    "- `{}` — {} (blockers: {})",
                    escape_md_cell(&rec.source_path),
                    escape_md_cell(&status),
                    blocker_kinds
                );
            }
        }
    }

    out
}

fn first_non_empty_line(text: &str) -> &str {
    text.lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or(text)
        .trim()
}

fn escape_md_cell(text: &str) -> String {
    text.replace('|', "\\|").replace(['\r', '\n'], " ")
}
