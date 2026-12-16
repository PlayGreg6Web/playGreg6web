//! `pack-rdna2` subcommand driver: loads the hint and hash files, opens the optional
//! `--shader-cache` (ROADMAP B1), runs the pack and prints the WGSL check report (ROADMAP S4;
//! `--strict-wgsl` fails on WGSL check failures). Kept out of `main.rs`, a budgeted monolith.

use std::process::ExitCode;

use playgta6_shaders::rdna2_pack::{
    HintApplyTracker, Rdna2PackOptions, SampleTypeHints, ShaderDiskCache, SrvSwizzleHints,
    StorageFormatHints, WgslCheckCounts, load_sample_type_hints_file,
    load_storage_format_hints_file, load_swizzle_hints_file, render_hint_apply_report,
    render_wgsl_check_report,
};
use playgta6_shaders::rdna2_to_wgsl::roundtrip_stats;

use super::{Command, load_cli_only_hashes, load_cli_priority_hashes, run_pack_rdna2};

pub(super) fn run_pack_rdna2_command(command: Command) -> ExitCode {
    let Command::PackRdna2 {
    input_dir,
    manifest_path,
    out_path,
    pack_version,
    wave_mode,
    best_effort,
    strict_barriers,
    strict_wgsl,
    strict_hints,
    bisect, browser_target,
    max_wgsl_bytes,
    max_pack_bytes,
    budget_order,
    priority_hashes_path,
    only_hashes_path,
    sample_type_hints_path,
    storage_format_hints_path,
    swizzle_hints_path,
    shader_cache_dir,
    jobs,
    json,
    } = command
    else {
        unreachable!("run_pack_rdna2_command takes Command::PackRdna2");
    };
    let priority_hashes = match load_cli_priority_hashes(priority_hashes_path.as_deref()) {
        Ok(hashes) => hashes,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let only_hashes = match load_cli_only_hashes(only_hashes_path.as_deref()) {
        Ok(hashes) => hashes,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let sample_type_hints = match sample_type_hints_path.as_deref() {
        Some(p) => match load_sample_type_hints_file(p) {
            Ok(hints) => hints,
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => SampleTypeHints::default(),
    };
    let storage_format_hints = match storage_format_hints_path.as_deref() {
        Some(p) => match load_storage_format_hints_file(p) {
            Ok(hints) => hints,
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => StorageFormatHints::default(),
    };
    let swizzle_hints = match swizzle_hints_path.as_deref() {
        Some(p) => match load_swizzle_hints_file(p) {
            Ok(hints) => hints,
            Err(err) => { eprintln!("error: {err}"); return ExitCode::FAILURE; }
        },
        None => SrvSwizzleHints::default(),
    };
    let has_any_hints = !sample_type_hints.is_empty()
        || !storage_format_hints.is_empty()
        || !swizzle_hints.is_empty();
    let hint_tracker = (has_any_hints || strict_hints)
        .then(|| std::sync::Arc::new(HintApplyTracker::new()));
    let mut options = Rdna2PackOptions {
        pack_version,
        best_effort,
        max_wgsl_bytes,
        max_pack_bytes,
        budget_order,
        priority_hashes,
        only_hashes,
        jobs,
        sample_type_hints,
        storage_format_hints,
        swizzle_hints,
        strict_hints,
        hint_tracker: hint_tracker.clone(),
        ..Rdna2PackOptions::default()
    };
    options.translate.wave_emul_mode = wave_mode;
    options.translate.strict_barrier_uniformity = strict_barriers;
    options.translate.tint_robust_indexing = browser_target == Some(true);
    options.translate.dyn_heap = browser_target == Some(false);  // only the native runtime has the dyn_heap view
    options.translate.bisect = bisect;
    if let Some(dir) = shader_cache_dir.as_deref() {
        match ShaderDiskCache::open(dir) {
            Ok(cache) => options.shader_cache = Some(std::sync::Arc::new(cache)),
            Err(err) => {
                eprintln!("error: cannot open --shader-cache directory: {}", err.kind());
                return ExitCode::FAILURE;
            }
        }
    }
    let result = run_pack_rdna2(
        input_dir.as_deref(),
        manifest_path.as_deref(),
        &out_path,
        &options,
        json,
    );
    if let Some(cache) = options.shader_cache.as_deref() {
        let s = cache.stats();
        eprintln!(
            "[shader-cache] hits={} misses={} written={} write_errors={}",
            s.hits, s.misses, s.writes, s.write_errors
        );
    }
    if let Some(tracker) = hint_tracker.as_deref() {
        eprint!("{}", render_hint_apply_report(&tracker.snapshot()));
    }
    match result {
        Ok(summary) => {
            eprint!(
                "{}",
                render_wgsl_check_report(&summary.failures, summary.translated_ok, roundtrip_stats())
            );
            let wgsl_failures = WgslCheckCounts::from_failures(&summary.failures).wgsl_failures();
            if strict_wgsl && wgsl_failures > 0 {
                eprintln!(
                    "error: --strict-wgsl: {wgsl_failures} stage(s) failed the WGSL parse/validation check (pack written, but do not use it)"
                );
                return ExitCode::FAILURE;
            }
            if strict_hints
                && let Some(tracker) = hint_tracker.as_deref()
            {
                let h = tracker.snapshot();
                if h.stages_failed_validation > 0 || h.stages_partial_applied > 0 {
                    eprintln!(
                        "error: --strict-hints: {} hinted stage(s) failed Pass-2 validation",
                        h.stages_failed_validation + h.stages_partial_applied
                    );
                    return ExitCode::FAILURE;
                }
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
