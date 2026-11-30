//! `pack-rdna2 --json` plus the per-binding unresolved reasons the summary JSON does not carry yet.
//!
//! Usage: pack_rdna2_reasons <input-dir> [--manifest <manifest.json>] [--best-effort] [--jobs <N>]
//!        --out <out.wgsl.pack> --json-out <pack.json> --reasons-out <reasons.json>
//!
//! Same options as `playgta6-shaders pack-rdna2` (default wave emulation, auto pack version). `--json-out` is that
//! command's `--json` summary; `--reasons-out` is `{"0x<hash>": {"<group>:<binding>": "<reason>"}}` for every binding
//! whose descriptor origin was not resolved, and tools/stage_reflection_sidecar.py `--unresolved-reasons` folds it into
//! `{"unresolved": "<reason>"}`. Drop this example once the summary JSON emits `unresolved_reason` itself.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use playgta6_shaders::rdna2_pack::{Rdna2PackOptions, pack_rdna2_sources_to_file};

fn main() {
    let mut input_dir: Option<PathBuf> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut reasons_out: Option<PathBuf> = None;
    let mut options = Rdna2PackOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| panic!("{name} needs a value"))
        };
        match arg.as_str() {
            "--manifest" => manifest = Some(value("--manifest").into()),
            "--out" => out = Some(value("--out").into()),
            "--json-out" => json_out = Some(value("--json-out").into()),
            "--reasons-out" => reasons_out = Some(value("--reasons-out").into()),
            "--jobs" => options.jobs = Some(value("--jobs").parse().expect("--jobs <N>")),
            "--best-effort" => options.best_effort = true,
            other if !other.starts_with("--") && input_dir.is_none() => {
                input_dir = Some(other.into())
            }
            other => panic!("unknown argument {other}"),
        }
    }
    let out = out.expect("--out is required");
    let result =
        pack_rdna2_sources_to_file(input_dir.as_deref(), manifest.as_deref(), &out, &options)
            .unwrap_or_else(|err| panic!("pack failed: {err}"));
    if let Some(path) = json_out {
        std::fs::write(path, result.summary.to_json()).expect("write --json-out");
    }
    if let Some(path) = reasons_out {
        let mut text = String::from("{");
        let mut first_stage = true;
        for entry in &result.summary.entries {
            let reasons: BTreeMap<(u32, u32), &str> = entry
                .bindings
                .iter()
                .filter(|b| b.source.is_none())
                .filter_map(|b| b.unresolved_reason.map(|r| ((b.group, b.binding), r)))
                .collect();
            if reasons.is_empty() {
                continue;
            }
            let _ = write!(
                text,
                "{}\n\"0x{:016x}\": {{",
                if first_stage { "" } else { "," },
                entry.hash_fnv1a64
            );
            first_stage = false;
            for (i, ((group, binding), reason)) in reasons.iter().enumerate() {
                let _ = write!(
                    text,
                    "{}\"{group}:{binding}\": \"{reason}\"",
                    if i == 0 { "" } else { ", " }
                );
            }
            text.push('}');
        }
        text.push_str("\n}\n");
        std::fs::write(path, text).expect("write --reasons-out");
    }
}
