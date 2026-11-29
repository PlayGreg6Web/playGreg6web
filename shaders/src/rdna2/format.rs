//! Sanitized human-readable RDNA2 disassembly and deterministic JSON serializers.

use std::fmt::Write as _;

use crate::convert::format_shader_hash;
use crate::pack::write_json_string;

use super::analysis::analyze_instructions;
use super::decode::decode_program;
use super::types::{Rdna2Instruction, Rdna2ProgramSummary};

// ---------------------------------------------------------------------------
// Sanitized human-readable disassembly & JSON formatters
// ---------------------------------------------------------------------------

/// Format a decoded RDNA2 program as strictly sanitized human-readable disassembly text
/// (zero host paths, zero raw bytecode dumps).
pub fn format_disasm(bytes: &[u8], max_instructions: Option<usize>) -> String {
    let all_instructions = decode_program(bytes);
    let summary = analyze_instructions(bytes, &all_instructions);
    format_disasm_with_summary(&summary, &all_instructions, max_instructions)
}

/// Format disassembly from a precomputed summary and decoded instruction slice.
pub fn format_disasm_with_summary(
    summary: &Rdna2ProgramSummary,
    instructions: &[Rdna2Instruction],
    max_instructions: Option<usize>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "; RDNA2 (GFX10.3) Disassembly Summary");
    let _ = writeln!(out, "; hash:         {}", format_shader_hash(summary.fnv1a_hash));
    let _ = writeln!(out, "; stage:        {}", summary.inferred_stage);
    let _ = writeln!(
        out,
        "; bytes:        {} (trailing: {})",
        summary.byte_len, summary.trailing_bytes
    );
    if summary.code_start_offset != 0 {
        let _ = writeln!(
            out,
            "; code start:   {:#06x} (xbox preamble skipped)",
            summary.code_start_offset
        );
    }
    let _ = writeln!(
        out,
        "; instructions: {} (endpgm: {}, truncated: {}, unknown: {})",
        summary.instruction_count,
        summary.endpgm_count,
        summary.truncated_instructions,
        summary.unknown_instructions
    );
    let sgpr_label = summary
        .max_sgpr
        .map_or_else(|| "none".to_string(), |r| format!("s0..s{r}"));
    let vgpr_label = summary
        .max_vgpr
        .map_or_else(|| "none".to_string(), |r| format!("v0..v{r}"));
    let _ = writeln!(out, "; registers:    sgpr={sgpr_label}, vgpr={vgpr_label}");

    if !summary.exports.is_empty() {
        let targets: Vec<String> = summary
            .exports
            .iter()
            .map(|e| {
                if e.done {
                    format!("{}(done)", e.target)
                } else {
                    e.target.name()
                }
            })
            .collect();
        let _ = writeln!(out, "; exports:      {}", targets.join(", "));
    }

    if !summary.smem_base_sgprs.is_empty() {
        let bases: Vec<String> = summary
            .smem_base_sgprs
            .iter()
            .map(|b| format!("s[{}:{}]", b, b.saturating_add(1)))
            .collect();
        let _ = writeln!(out, "; smem_bases:   {}", bases.join(", "));
    }

    if !summary.resource_refs.is_empty() {
        let _ = writeln!(
            out,
            "; resources:    {} ref(s)",
            summary.resource_refs.len()
        );
    }

    out.push('\n');

    let limit = max_instructions.unwrap_or(instructions.len());
    let shown = instructions.len().min(limit);
    for inst in &instructions[..shown] {
        let _ = writeln!(
            out,
            "  0x{:04x}  [{:<6}]  {}",
            inst.offset,
            inst.encoding.as_str(),
            inst.format_text()
        );
    }
    if shown < instructions.len() {
        let _ = writeln!(
            out,
            "  ; ... ({} more instruction(s) omitted by --max-instructions)",
            instructions.len() - shown
        );
    }

    out
}

/// Serialize an [`Rdna2ProgramSummary`] to strictly sanitized deterministic JSON
/// (zero host paths, zero raw byte dumps).
pub fn to_json(summary: &Rdna2ProgramSummary) -> String {
    to_json_inner(summary, None, None)
}

/// Serialize an [`Rdna2ProgramSummary`] together with sanitized disassembled instruction
/// entries (optionally capped by `max_instructions`) to deterministic JSON.
pub fn to_json_with_disasm(
    summary: &Rdna2ProgramSummary,
    instructions: &[Rdna2Instruction],
    max_instructions: Option<usize>,
) -> String {
    to_json_inner(summary, Some(instructions), max_instructions)
}

fn to_json_inner(
    summary: &Rdna2ProgramSummary,
    instructions: Option<&[Rdna2Instruction]>,
    max_instructions: Option<usize>,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"isa\": \"rdna2_gfx10_3\",\n");
    out.push_str("  \"fnv1a_hash\": ");
    write_json_string(&mut out, &format_shader_hash(summary.fnv1a_hash));
    out.push_str(",\n");
    let _ = writeln!(out, "  \"byte_len\": {},", summary.byte_len);
    let _ = writeln!(out, "  \"trailing_bytes\": {},", summary.trailing_bytes);
    let _ = writeln!(out, "  \"code_start_offset\": {},", summary.code_start_offset);
    let _ = writeln!(out, "  \"instruction_count\": {},", summary.instruction_count);
    let _ = writeln!(
        out,
        "  \"truncated_instructions\": {},",
        summary.truncated_instructions
    );
    let _ = writeln!(
        out,
        "  \"unknown_instructions\": {},",
        summary.unknown_instructions
    );
    let _ = writeln!(out, "  \"endpgm_count\": {},", summary.endpgm_count);
    match summary.first_endpgm_offset {
        Some(off) => {
            let _ = writeln!(out, "  \"first_endpgm_offset\": {off},");
        }
        None => {
            out.push_str("  \"first_endpgm_offset\": null,\n");
        }
    }
    out.push_str("  \"inferred_stage\": ");
    write_json_string(&mut out, summary.inferred_stage.as_str());
    out.push_str(",\n");

    match summary.max_sgpr {
        Some(r) => {
            let _ = writeln!(out, "  \"max_sgpr\": {r},");
        }
        None => {
            out.push_str("  \"max_sgpr\": null,\n");
        }
    }
    match summary.max_vgpr {
        Some(r) => {
            let _ = writeln!(out, "  \"max_vgpr\": {r},");
        }
        None => {
            out.push_str("  \"max_vgpr\": null,\n");
        }
    }
    let _ = writeln!(out, "  \"has_vintrp\": {},", summary.has_vintrp);
    let _ = writeln!(out, "  \"has_barriers\": {},", summary.has_barriers);
    let _ = writeln!(out, "  \"has_lds\": {},", summary.has_lds);

    // encoding_counts
    if summary.encoding_counts.is_empty() {
        out.push_str("  \"encoding_counts\": {},\n");
    } else {
        out.push_str("  \"encoding_counts\": {\n");
        for (i, (enc, count)) in summary.encoding_counts.iter().enumerate() {
            out.push_str("    ");
            write_json_string(&mut out, enc.as_str());
            let comma = if i + 1 < summary.encoding_counts.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(out, ": {count}{comma}");
        }
        out.push_str("  },\n");
    }

    // exports
    if summary.exports.is_empty() {
        out.push_str("  \"exports\": [],\n");
    } else {
        out.push_str("  \"exports\": [\n");
        for (i, exp) in summary.exports.iter().enumerate() {
            out.push_str("    {\"offset\": ");
            let _ = write!(out, "{}, \"target\": ", exp.offset);
            write_json_string(&mut out, &exp.target.name());
            let comma = if i + 1 < summary.exports.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                ", \"en\": {}, \"compr\": {}, \"done\": {}, \"vm\": {}, \"vsrc\": [{}, {}, {}, {}]}}{comma}",
                exp.en, exp.compr, exp.done, exp.vm, exp.vsrc[0], exp.vsrc[1], exp.vsrc[2], exp.vsrc[3]
            );
        }
        out.push_str("  ],\n");
    }

    // smem_base_sgprs
    out.push_str("  \"smem_base_sgprs\": [");
    for (i, sgpr) in summary.smem_base_sgprs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{sgpr}");
    }
    out.push_str("],\n");

    // smem_refs
    if summary.smem_refs.is_empty() {
        out.push_str("  \"smem_refs\": [],\n");
    } else {
        out.push_str("  \"smem_refs\": [\n");
        for (i, sref) in summary.smem_refs.iter().enumerate() {
            out.push_str("    {\"offset\": ");
            let _ = write!(out, "{}, \"mnemonic\": ", sref.offset);
            write_json_string(&mut out, &sref.mnemonic);
            let comma = if i + 1 < summary.smem_refs.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                ", \"sbase_sgpr\": {}, \"sdata_sgpr\": {}, \"byte_offset\": {}, \"is_buffer\": {}, \"glc\": {}, \"dlc\": {}}}{comma}",
                sref.sbase_sgpr, sref.sdata_sgpr, sref.byte_offset, sref.is_buffer, sref.glc, sref.dlc
            );
        }
        out.push_str("  ],\n");
    }

    // resource_refs
    if summary.resource_refs.is_empty() {
        out.push_str("  \"resource_refs\": [],\n");
    } else {
        out.push_str("  \"resource_refs\": [\n");
        for (i, rref) in summary.resource_refs.iter().enumerate() {
            out.push_str("    {\"offset\": ");
            let _ = write!(out, "{}, \"encoding\": ", rref.offset);
            write_json_string(&mut out, rref.encoding.as_str());
            out.push_str(", \"mnemonic\": ");
            write_json_string(&mut out, &rref.mnemonic);
            let _ = write!(out, ", \"srsrc_sgpr\": {}, \"ssamp_sgpr\": ", rref.srsrc_sgpr);
            match rref.ssamp_sgpr {
                Some(s) => {
                    let _ = write!(out, "{s}");
                }
                None => out.push_str("null"),
            }
            out.push_str(", \"dmask\": ");
            match rref.dmask {
                Some(dm) => {
                    let _ = write!(out, "{dm}");
                }
                None => out.push_str("null"),
            }
            let comma = if i + 1 < summary.resource_refs.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                ", \"vaddr\": {}, \"vdata\": {}}}{comma}",
                rref.vaddr, rref.vdata
            );
        }
        out.push_str("  ],\n");
    }

    // branches
    let branches_comma = if instructions.is_some() { "," } else { "" };
    if summary.branches.is_empty() {
        let _ = writeln!(out, "  \"branches\": []{branches_comma}");
    } else {
        out.push_str("  \"branches\": [\n");
        for (i, br) in summary.branches.iter().enumerate() {
            out.push_str("    {\"offset\": ");
            let _ = write!(out, "{}, \"mnemonic\": ", br.offset);
            write_json_string(&mut out, &br.mnemonic);
            let comma = if i + 1 < summary.branches.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                ", \"target_offset\": {}, \"conditional\": {}}}{comma}",
                br.target_offset, br.conditional
            );
        }
        let _ = writeln!(out, "  ]{branches_comma}");
    }

    // Optional sanitized disassembly array
    if let Some(insts) = instructions {
        let limit = max_instructions.unwrap_or(insts.len());
        let shown = insts.len().min(limit);
        let _ = writeln!(out, "  \"shown_instructions\": {shown},");
        if shown == 0 {
            out.push_str("  \"instructions\": []\n");
        } else {
            out.push_str("  \"instructions\": [\n");
            for (i, inst) in insts[..shown].iter().enumerate() {
                out.push_str("    {\"offset\": ");
                let _ = write!(out, "{}, \"size\": {}, \"encoding\": ", inst.offset, inst.size);
                write_json_string(&mut out, inst.encoding.as_str());
                out.push_str(", \"mnemonic\": ");
                write_json_string(&mut out, &inst.mnemonic);
                out.push_str(", \"text\": ");
                write_json_string(&mut out, &inst.format_text());
                let comma = if i + 1 < shown { "," } else { "" };
                let _ = writeln!(out, ", \"truncated\": {}}}{comma}", inst.truncated);
            }
            out.push_str("  ]\n");
        }
    }

    out.push_str("}\n");
    out
}
