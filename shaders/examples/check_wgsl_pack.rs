//! Offline WGSL gate for a `.wgsl.pack` (WGPK v1/v2): parse every module with naga's WGSL front end and validate it.
//!
//! Usage: check_wgsl_pack <pack> [--samples <N>] [--jobs <N>] [--json-out <report.json>]
//!        check_wgsl_pack <pack> --explain <0xhash>   (one module: its unmasked front-end message, no source)
//!        check_wgsl_pack <pack> --detail-out <file.tsv>   (every failing module: hash, stage, unmasked first message line)
//!        check_wgsl_pack <pack> --tint <tint.exe> [--tint-timeout <secs>]   (also run every module through Dawn's Tint)
//!
//! Streams the pack (multi-GiB packs are fine: only the TOC and one module per worker are in memory). Prints counts by
//! stage and by error class with up to N sample hashes per class (default 5). Shader source is never printed; a class is
//! the front-end message with quoted names and numbers masked. Exit status: 0 all modules pass, 1 at least one failed,
//! 2 usage or pack-format error.
//!
//! Why: the translator's own `naga_validated` checks the IR before it writes WGSL, so text the WGSL parser (and Dawn/Tint)
//! rejects only showed up as `invalid_module` async pipeline failures in a boot. naga is not Tint, so counts can differ
//! slightly, but a module naga rejects is a strong lead.
//!
//! `--tint <tint.exe>` (Dawn's CLI, found in a Dawn build tree) additionally runs every module through Tint, the
//! compiler the native runtime really uses, in parallel with a per-module timeout (`--tint-timeout`, default 30 s).
//! Tint is then authoritative: the built-in nesting-depth gate (a stand-in for Tint's parser limit) is off, and
//! modules the two disagree on get their own classes (Tint rejects what naga accepts, and the reverse).
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::format_shader_hash;
use playgta6_shaders::pack::{
    PACK_HEADER_BYTES, ShaderPackToc, TocEntry, pack_entry_bytes, parse_pack_header, read_pack_toc,
};

#[derive(Default)]
struct Failures {
    // class -> (count, sample hashes)
    classes: BTreeMap<String, (u64, Vec<u64>)>,
    by_stage: BTreeMap<&'static str, u64>,
}

/// Quoted names are masked (`_`) so one defect groups into one class, except the translator's own helpers (`pg6_*`):
/// those say which helper a module calls without defining it. Temporaries (`v123`, `_a0`) are shader-specific.
fn is_helper_name(name: &str) -> bool {
    name.starts_with("pg6_")
}

/// Mask quoted names (except `pg6_*` helpers) and numbers so one defect groups into one class.
fn classify(kind: &str, message: &str) -> String {
    let first = message.lines().next().unwrap_or("").trim();
    let mut out = String::with_capacity(first.len() + kind.len() + 2);
    out.push_str(kind);
    out.push_str(": ");
    let mut quote: Option<char> = None;
    let mut quoted = String::new();
    let mut prev_word = false;
    for c in first.chars() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
                if is_helper_name(&quoted) {
                    out.push_str(&quoted);
                } else {
                    out.push('_');
                }
                out.push(c);
                prev_word = false;
            } else {
                quoted.push(c);
            }
            continue;
        }
        match c {
            '`' | '\'' | '"' => {
                quote = Some(c);
                quoted.clear();
                out.push(c);
                prev_word = false;
            }
            '0'..='9' if !prev_word => {
                if !out.ends_with('#') {
                    out.push('#');
                }
            }
            '0'..='9' => {
                if !out.ends_with('#') {
                    out.push(c);
                }
            }
            _ => {
                prev_word = c.is_alphanumeric() || c == '_';
                out.push(c);
            }
        }
    }
    out
}

/// The runtime's RT prelude (`pg6_load32`, `pg6_bvh_intersect`, bindings), read from its single source of truth,
/// `rt_bvh.cpp::prelude_wgsl()`, so this gate cannot drift from what a boot prepends.
const RT_BVH_CPP: &str = include_str!("../../runtime/gpu/rt_bvh.cpp");

fn rt_prelude() -> &'static str {
    static PRELUDE: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    PRELUDE.get_or_init(|| {
        let fn_at = RT_BVH_CPP
            .find("const char* prelude_wgsl()")
            .expect("rt_bvh.cpp: prelude_wgsl() not found");
        let body = &RT_BVH_CPP[fn_at..];
        let open = "R\"WGSL(";
        let start = body.find(open).expect("rt_bvh.cpp: prelude raw string") + open.len();
        let end = body
            .find(")WGSL\"")
            .expect("rt_bvh.cpp: prelude raw string end");
        &body[start..end]
    })
}

/// Occurrences of `name(` in `wgsl` as a call (`call`) or a definition (`fn name(`); `.name(` and longer identifiers
/// do not count. Comments are not stripped: translator output has none that mention these helpers.
fn helper_uses(wgsl: &str, name: &str) -> (bool, bool) {
    let b = wgsl.as_bytes();
    let (mut call, mut def) = (false, false);
    for (i, _) in wgsl.match_indices(name) {
        if i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.') {
            continue;
        }
        if !wgsl[i + name.len()..].trim_start().starts_with('(') {
            continue;
        }
        let head = &wgsl[..i];
        if head.trim_end().ends_with("fn") && head.len() > head.trim_end().len() {
            def = true;
        } else {
            call = true;
        }
    }
    (call, def)
}

/// Mirror of the runtime's load-time injection (`web/workers/rt_bvh_prelude.js` `applyRtBvhPrelude`,
/// `runtime/gpu/native_exec/rt_prelude_model.h`): a module that calls `pg6_load32` / `pg6_bvh_intersect` without
/// defining them gets the prelude placed after its leading `enable` / `requires` / `diagnostic` directives.
/// Translated packs deliberately omit these helpers, so checking the raw text reports them as undefined.
fn with_rt_prelude(wgsl: &str) -> Cow<'_, str> {
    let uses = ["pg6_load32", "pg6_bvh_intersect"].map(|h| helper_uses(wgsl, h));
    if uses.iter().any(|u| u.1) || !uses.iter().any(|u| u.0) {
        return Cow::Borrowed(wgsl);
    }
    let mut at = 0;
    for line in wgsl.split_inclusive('\n') {
        let t = line.trim_start_matches(['\u{feff}', ' ', '\t']);
        let directive = ["enable", "requires", "diagnostic"]
            .iter()
            .any(|k| t.starts_with(k));
        if !(directive || t.trim().is_empty() || t.starts_with("//")) {
            break;
        }
        at += line.len();
    }
    let mut out = String::with_capacity(wgsl.len() + rt_prelude().len() + 2);
    out.push_str(&wgsl[..at]);
    out.push_str(rt_prelude());
    out.push('\n');
    out.push_str(&wgsl[at..]);
    Cow::Owned(out)
}

/// `Ok(())` or the failure class; never panics out. The module is checked as the runtime loads it.
fn check_module(wgsl: &str) -> Result<(), String> {
    check_module_detail(wgsl, true).map_err(|(class, _)| class)
}

/// naga's front-end message. An internal error (parser recursion limit, stray rule stack) carries its cause only in a
/// note, so the bare message ("internal WGSL front end error") would hide it; append the note.
fn parse_message(err: &naga::front::wgsl::ParseError) -> String {
    let msg = err.message();
    match err.notes().next() {
        Some(note) if msg.starts_with("internal") => format!("{msg}: {note}"),
        _ => msg.to_string(),
    }
}

/// Tint (Dawn) stops parsing at a recursion depth of 128 ("maximum parser recursive depth reached"); naga's limit is
/// about twice that, so a deeply folded expression can pass here and still be an `invalid_module` in a boot. Measured
/// with Dawn's `tint.exe`: `min(s[1], min(s[1], ... s[0]))` inside `fn main() {}` fails at 126 calls and passes at 125,
/// i.e. when the open `(`/`[`/`{` nesting reaches 128.
const TINT_MAX_NESTING: usize = 128;

/// Deepest open `(`, `[` and `{` nesting in `wgsl`, ignoring `//` comments.
fn nesting_depth(wgsl: &str) -> usize {
    let (mut depth, mut deepest) = (0usize, 0usize);
    for line in wgsl.lines() {
        let code = line.split("//").next().unwrap_or("");
        for c in code.chars() {
            match c {
                '(' | '[' | '{' => {
                    depth += 1;
                    deepest = deepest.max(depth);
                }
                ')' | ']' | '}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    deepest
}

/// Like `check_module`, plus the unmasked first line of the front-end message (identifier names, no source) on a parse
/// failure, for `--detail-out`. Other failures repeat the class. `nesting_gate` stands in for Tint's parser limit; it is
/// off when the real Tint runs (`--tint`).
fn check_module_detail(wgsl: &str, nesting_gate: bool) -> Result<(), (String, String)> {
    let wgsl = with_rt_prelude(wgsl);
    let run = || -> Result<(), (String, String)> {
        let nesting = nesting_depth(&wgsl);
        let module = naga::front::wgsl::parse_str(&wgsl).map_err(|e| {
            let msg = parse_message(&e);
            let detail = msg.lines().next().unwrap_or("").trim().replace('\t', " ");
            (classify("parse", &msg), detail)
        })?;
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .map_err(|e| {
                // The Debug of the inner error starts with the variant path; keep the first few tokens.
                let dbg = format!("{:?}", e.as_inner());
                let head: Vec<&str> = dbg
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|t| !t.is_empty())
                    .take(3)
                    .collect();
                let class = format!("validate: {}", head.join("::"));
                (class.clone(), class)
            })?;
        if nesting_gate && nesting >= TINT_MAX_NESTING {
            let class = format!(
                "tint: nesting depth >= {TINT_MAX_NESTING} (Dawn's parser rejects it, naga does not)"
            );
            return Err((class, format!("nesting depth {nesting}")));
        }
        Ok(())
    };
    match panic::catch_unwind(AssertUnwindSafe(run)) {
        Ok(r) => r,
        Err(_) => {
            let class = "panic: naga panicked".to_string();
            Err((class.clone(), class))
        }
    }
}

/// What Tint (Dawn's compiler) made of one module.
#[derive(Debug, PartialEq)]
enum TintOutcome {
    Ok,
    /// Masked class and the unmasked first message line (identifier names, never source).
    Reject(String, String),
    /// Tint gave no verdict (timeout, cannot start); excluded from the naga comparison.
    Unavailable(String),
}

/// Tint's first error message without the `file:line:col` prefix and without the echoed source line, which carries
/// shader text. Falls back to the first non-empty line, then to the exit code.
fn tint_message(stderr: &str, code: Option<i32>) -> String {
    let msg = stderr
        .lines()
        .find_map(|l| l.split_once(" error: ").map(|(_, m)| m))
        .or_else(|| stderr.lines().map(str::trim).find(|l| !l.is_empty()));
    match msg {
        Some(m) => m.trim().chars().take(200).collect(),
        None => format!(
            "exit code {}",
            code.map_or("none".into(), |c| c.to_string())
        ),
    }
}

/// Run `tint --format wgsl <input>` (parse, resolve, validate, lower, emit; stdout discarded, diagnostics read back
/// from `err_path`) with a timeout.
fn run_tint(tint: &PathBuf, input: &PathBuf, err_path: &PathBuf, timeout: Duration) -> TintOutcome {
    let unavailable = |what: String| TintOutcome::Unavailable(format!("tint: {what}"));
    let err_file = match File::create(err_path) {
        Ok(f) => f,
        Err(e) => return unavailable(format!("cannot write temp file: {}", e.kind())),
    };
    let mut child = match Command::new(tint)
        .args(["--format", "wgsl"])
        .arg(input)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(err_file)
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return unavailable(format!("cannot run: {}", e.kind())),
    };
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return unavailable(format!("timeout after {} s", timeout.as_secs_f64()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(2)),
            Err(e) => return unavailable(format!("wait failed: {}", e.kind())),
        }
    };
    if status.success() {
        return TintOutcome::Ok;
    }
    let mut text = Vec::new();
    if let Ok(f) = File::open(err_path) {
        let _ = f.take(64 << 10).read_to_end(&mut text);
    }
    let msg = tint_message(&String::from_utf8_lossy(&text), status.code());
    let detail = msg.lines().next().unwrap_or("").replace('\t', " ");
    TintOutcome::Reject(classify("tint", &msg), detail)
}

/// How naga and Tint relate on one module (`None` when Tint gave no verdict).
fn agreement(naga_failed: bool, tint: &TintOutcome) -> Option<&'static str> {
    match (naga_failed, tint) {
        (_, TintOutcome::Unavailable(_)) => None,
        (false, TintOutcome::Ok) => Some("both-accept"),
        (true, TintOutcome::Ok) => Some("naga-only"),
        (false, TintOutcome::Reject(..)) => Some("tint-only"),
        (true, TintOutcome::Reject(..)) => Some("both-reject"),
    }
}

type Classes = BTreeMap<String, (u64, Vec<u64>)>;

fn note_class(classes: &mut Classes, class: String, hash: u64, samples: usize) {
    let slot = classes.entry(class).or_default();
    slot.0 += 1;
    if slot.1.len() < samples {
        slot.1.push(hash);
    }
}

fn class_total(c: &Classes) -> u64 {
    c.values().map(|(n, _)| n).sum()
}

fn sorted_classes(classes: &Classes) -> Vec<(&String, &(u64, Vec<u64>))> {
    let mut v: Vec<_> = classes.iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    v
}

/// Results of the Tint pass (`--tint`).
#[derive(Default)]
struct TintStats {
    ok: u64,
    // Every Tint rejection, by Tint class.
    rejected: Classes,
    // Tint gave no verdict (timeout, cannot start).
    unavailable: Classes,
    // Disagreements: Tint rejects what naga accepts (by Tint class); naga rejects what Tint accepts (by naga class).
    tint_only: Classes,
    naga_only: Classes,
    both_reject: u64,
}

fn print_classes(title: &str, classes: &Classes) {
    if classes.is_empty() {
        return;
    }
    println!("{title}");
    for (class, (count, hashes)) in sorted_classes(classes) {
        let hs: Vec<String> = hashes.iter().map(|h| format_shader_hash(*h)).collect();
        println!("{count:>7}  {class}\n         e.g. {}", hs.join(" "));
    }
}

fn json_classes(classes: &Classes) -> String {
    let items: Vec<String> = sorted_classes(classes)
        .into_iter()
        .map(|(class, (count, hashes))| {
            let hs: Vec<String> = hashes
                .iter()
                .map(|h| json_str(&format_shader_hash(*h)))
                .collect();
            format!(
                "{{\"class\":{},\"count\":{count},\"samples\":[{}]}}",
                json_str(class),
                hs.join(",")
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

const PROBE_WGSL: &str = "@compute @workgroup_size(1) fn main() {}";

fn main() -> ExitCode {
    let mut pack: Option<PathBuf> = None;
    let mut samples = 5usize;
    let mut jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut json_out: Option<PathBuf> = None;
    let mut explain: Option<u64> = None;
    let mut detail_out: Option<PathBuf> = None;
    let mut tint: Option<PathBuf> = None;
    let mut tint_timeout = Duration::from_secs(30);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| usage(&format!("{name} needs a value")))
        };
        match arg.as_str() {
            "--samples" => {
                samples = value("--samples")
                    .parse()
                    .unwrap_or_else(|_| usage("--samples <N>"))
            }
            "--jobs" => {
                jobs = value("--jobs")
                    .parse()
                    .unwrap_or_else(|_| usage("--jobs <N>"))
            }
            "--explain" => {
                let v = value("--explain");
                explain = Some(
                    u64::from_str_radix(v.trim_start_matches("0x"), 16)
                        .unwrap_or_else(|_| usage("--explain <0xhash>")),
                );
            }
            "--json-out" => json_out = Some(value("--json-out").into()),
            "--detail-out" => detail_out = Some(value("--detail-out").into()),
            "--tint" => tint = Some(value("--tint").into()),
            "--tint-timeout" => {
                tint_timeout = value("--tint-timeout")
                    .parse::<f64>()
                    .ok()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(Duration::from_secs_f64)
                    .unwrap_or_else(|| usage("--tint-timeout <seconds>"))
            }
            other if !other.starts_with("--") && pack.is_none() => pack = Some(other.into()),
            other => usage(&format!("unknown argument {other}")),
        }
    }
    let Some(pack) = pack else {
        usage("pack path required")
    };
    let jobs = jobs.max(1);
    let tmp = std::env::temp_dir();
    let tmp_name = |tag: &str, ext: &str| {
        tmp.join(format!(
            "check_wgsl_pack-{}-{tag}.{ext}",
            std::process::id()
        ))
    };
    if let Some(exe) = &tint {
        // Fail fast on a wrong path instead of reporting every module as "cannot run".
        let (probe, probe_err) = (tmp_name("probe", "wgsl"), tmp_name("probe", "err"));
        let ok = std::fs::write(&probe, PROBE_WGSL).is_ok()
            && run_tint(exe, &probe, &probe_err, tint_timeout) == TintOutcome::Ok;
        let _ = std::fs::remove_file(&probe);
        let _ = std::fs::remove_file(&probe_err);
        if !ok {
            eprintln!(
                "check_wgsl_pack: --tint {}: cannot run Tint on a trivial module",
                exe.display()
            );
            return ExitCode::from(2);
        }
    }

    let toc = match read_toc(&pack) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("check_wgsl_pack: {}: {e}", pack.display());
            return ExitCode::from(2);
        }
    };
    let entries: &[TocEntry] = &toc.entries;
    if let Some(hash) = explain {
        let Some(e) = entries.iter().find(|e| e.hash == hash) else {
            eprintln!(
                "check_wgsl_pack: hash {} not in the pack",
                format_shader_hash(hash)
            );
            return ExitCode::from(2);
        };
        let mut buf = vec![0u8; e.length as usize];
        let text = File::open(&pack)
            .and_then(|mut f| {
                f.seek(SeekFrom::Start(e.offset))
                    .and_then(|_| f.read_exact(&mut buf))
            })
            .map_err(|err| err.to_string())
            .and_then(|_| String::from_utf8(buf).map_err(|_| "not UTF-8".to_string()));
        let Ok(text) = text else {
            eprintln!("check_wgsl_pack: cannot read module");
            return ExitCode::from(2);
        };
        return match naga::front::wgsl::parse_str(&with_rt_prelude(&text)) {
            Err(err) => {
                println!(
                    "{} ({}): parse: {}",
                    format_shader_hash(hash),
                    e.stage.as_str(),
                    parse_message(&err)
                );
                ExitCode::from(1)
            }
            Ok(_) => {
                println!(
                    "{} ({}): parses; validate: {}",
                    format_shader_hash(hash),
                    e.stage.as_str(),
                    check_module(&text).map_or_else(|c| c, |_| "ok".into())
                );
                ExitCode::SUCCESS
            }
        };
    }
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Failures::default());
    let failed = AtomicUsize::new(0);
    // hash, stage, unmasked first message line per failing module (only with --detail-out).
    let details = Mutex::new(Vec::<(u64, &'static str, String)>::new());
    // Tint pass (--tint): stats, and per module hash, stage, naga message, Tint verdict, agreement for --detail-out.
    let tint_stats = Mutex::new(TintStats::default());
    let tags: Vec<String> = (0..jobs).map(|w| format!("w{w}")).collect();
    let tint_rows = Mutex::new(Vec::<(u64, &'static str, String, String, &'static str)>::new());
    // naga panics are caught and counted; keep their default stderr noise out of the report.
    panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|scope| {
        let (
            pack,
            next,
            failures,
            failed,
            details,
            detail_out,
            tint,
            tint_stats,
            tint_rows,
            tmp_name,
        ) = (
            &pack,
            &next,
            &failures,
            &failed,
            &details,
            &detail_out,
            &tint,
            &tint_stats,
            &tint_rows,
            &tmp_name,
        );
        for tag in &tags {
            // naga's parser recurses on expression depth; give workers room.
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(scope, move || {
                    let Ok(mut file) = File::open(pack) else {
                        return;
                    };
                    let tint_in = tmp_name(tag, "wgsl");
                    let tint_err = tmp_name(tag, "err");
                    let mut buf = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(e) = entries.get(i) else { break };
                        buf.clear();
                        buf.resize(e.length as usize, 0);
                        let read = file
                            .seek(SeekFrom::Start(e.offset))
                            .and_then(|_| file.read_exact(&mut buf))
                            .map_err(|err| format!("io: {}", err.kind()));
                        let result =
                            read.map_err(|c| (c.clone(), c)).and_then(
                                |_| match std::str::from_utf8(&buf) {
                                    Ok(text) => check_module_detail(text, tint.is_none()),
                                    Err(_) => {
                                        let c = "io: not UTF-8".to_string();
                                        Err((c.clone(), c))
                                    }
                                },
                            );
                        if let Some(exe) = tint {
                            let outcome = match std::str::from_utf8(&buf) {
                                Err(_) => None,
                                Ok(text) => Some(
                                    match std::fs::write(&tint_in, with_rt_prelude(text).as_bytes())
                                    {
                                        Ok(()) => run_tint(exe, &tint_in, &tint_err, tint_timeout),
                                        Err(e) => TintOutcome::Unavailable(format!(
                                            "tint: cannot write temp file: {}",
                                            e.kind()
                                        )),
                                    },
                                ),
                            };
                            if let Some(outcome) = outcome {
                                let naga_class = result.as_ref().err().map(|(c, _)| c.clone());
                                let verdict = agreement(naga_class.is_some(), &outcome);
                                let mut st = tint_stats.lock().unwrap();
                                let tint_cell = match &outcome {
                                    TintOutcome::Ok => {
                                        st.ok += 1;
                                        "ok".to_string()
                                    }
                                    TintOutcome::Reject(class, detail) => {
                                        note_class(
                                            &mut st.rejected,
                                            class.clone(),
                                            e.hash,
                                            samples,
                                        );
                                        detail.clone()
                                    }
                                    TintOutcome::Unavailable(why) => {
                                        note_class(
                                            &mut st.unavailable,
                                            why.clone(),
                                            e.hash,
                                            samples,
                                        );
                                        why.clone()
                                    }
                                };
                                match (verdict, &outcome, naga_class) {
                                    (Some("tint-only"), TintOutcome::Reject(class, _), _) => {
                                        note_class(
                                            &mut st.tint_only,
                                            class.clone(),
                                            e.hash,
                                            samples,
                                        )
                                    }
                                    (Some("naga-only"), _, Some(class)) => {
                                        note_class(&mut st.naga_only, class, e.hash, samples)
                                    }
                                    (Some("both-reject"), _, _) => st.both_reject += 1,
                                    _ => {}
                                }
                                drop(st);
                                if detail_out.is_some() && verdict != Some("both-accept") {
                                    let naga_detail = result
                                        .as_ref()
                                        .err()
                                        .map(|(_, d)| d.clone())
                                        .unwrap_or_default();
                                    tint_rows.lock().unwrap().push((
                                        e.hash,
                                        e.stage.as_str(),
                                        naga_detail,
                                        tint_cell,
                                        verdict.unwrap_or("tint-unavailable"),
                                    ));
                                }
                            }
                        }
                        if let Err((class, detail)) = result {
                            if detail_out.is_some() && tint.is_none() {
                                details
                                    .lock()
                                    .unwrap()
                                    .push((e.hash, e.stage.as_str(), detail));
                            }
                            failed.fetch_add(1, Ordering::Relaxed);
                            let mut f = failures.lock().unwrap();
                            *f.by_stage.entry(e.stage.as_str()).or_default() += 1;
                            let slot = f.classes.entry(class).or_default();
                            slot.0 += 1;
                            if slot.1.len() < samples {
                                slot.1.push(e.hash);
                            }
                        }
                    }
                })
                .expect("spawn worker");
        }
    });
    let _ = panic::take_hook();
    for tag in &tags {
        let _ = std::fs::remove_file(tmp_name(tag, "wgsl"));
        let _ = std::fs::remove_file(tmp_name(tag, "err"));
    }

    if let Some(path) = &detail_out {
        let mut tsv = String::new();
        if tint.is_some() {
            // Every module naga rejects or Tint did not accept, with how the two compare.
            let mut rows = tint_rows.into_inner().unwrap();
            rows.sort();
            tsv.push_str("hash\tstage\tmessage\ttint\tagreement\n");
            for (hash, stage, naga, tint_cell, agree) in rows {
                tsv.push_str(&format!(
                    "{}\t{stage}\t{naga}\t{tint_cell}\t{agree}\n",
                    format_shader_hash(hash)
                ));
            }
        } else {
            let mut rows = details.into_inner().unwrap();
            rows.sort();
            tsv.push_str("hash\tstage\tmessage\n");
            for (hash, stage, detail) in rows {
                tsv.push_str(&format!(
                    "{}\t{stage}\t{detail}\n",
                    format_shader_hash(hash)
                ));
            }
        }
        if let Err(e) = std::fs::write(path, tsv) {
            eprintln!("check_wgsl_pack: --detail-out {}: {e}", path.display());
            return ExitCode::from(2);
        }
    }
    let failures = failures.into_inner().unwrap();
    let total = entries.len();
    let failed = failed.load(Ordering::Relaxed);
    println!(
        "pack: {} (WGPK v{}, {} modules)",
        pack.display(),
        toc.version,
        total
    );
    println!(
        "naga parse + validate: {} ok, {} failed",
        total - failed,
        failed
    );
    for (stage, n) in &failures.by_stage {
        println!("  failed {stage}: {n}");
    }
    let mut classes: Vec<_> = failures.classes.iter().collect();
    classes.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    for (class, (count, hashes)) in &classes {
        let hs: Vec<String> = hashes.iter().map(|h| format_shader_hash(*h)).collect();
        println!("{count:>7}  {class}\n         e.g. {}", hs.join(" "));
    }
    let tint_stats = tint_stats.into_inner().unwrap();
    let tint_rejected = class_total(&tint_stats.rejected);
    let tint_unavailable = class_total(&tint_stats.unavailable);
    if tint.is_some() {
        println!(
            "tint: {} ok, {} rejected, {} no verdict (timeout / cannot run)",
            tint_stats.ok, tint_rejected, tint_unavailable
        );
        println!(
            "naga vs tint: {} reject only in Tint, {} reject only in naga, {} reject in both",
            class_total(&tint_stats.tint_only),
            class_total(&tint_stats.naga_only),
            tint_stats.both_reject
        );
        print_classes("tint rejects, by Tint class:", &tint_stats.rejected);
        print_classes(
            "tint rejects, naga accepts (naga false negatives), by Tint class:",
            &tint_stats.tint_only,
        );
        print_classes(
            "naga rejects, tint accepts (naga false positives), by naga class:",
            &tint_stats.naga_only,
        );
        print_classes("tint gave no verdict:", &tint_stats.unavailable);
    }
    if let Some(path) = json_out {
        let mut j = format!(
            "{{\"pack\":{},\"version\":{},\"total\":{total},\"failed\":{failed},\"classes\":[",
            json_str(&pack.display().to_string()),
            toc.version
        );
        for (i, (class, (count, hashes))) in classes.iter().enumerate() {
            if i > 0 {
                j.push(',');
            }
            let hs: Vec<String> = hashes
                .iter()
                .map(|h| json_str(&format_shader_hash(*h)))
                .collect();
            j.push_str(&format!(
                "{{\"class\":{},\"count\":{count},\"samples\":[{}]}}",
                json_str(class),
                hs.join(",")
            ));
        }
        j.push(']');
        if tint.is_some() {
            j.push_str(&format!(
                ",\"tint\":{{\"ok\":{},\"rejected\":{tint_rejected},\"unavailable\":{tint_unavailable},\"both_reject\":{},\"rejected_classes\":{},\"tint_only\":{},\"naga_only\":{},\"unavailable_classes\":{}}}",
                tint_stats.ok,
                tint_stats.both_reject,
                json_classes(&tint_stats.rejected),
                json_classes(&tint_stats.tint_only),
                json_classes(&tint_stats.naga_only),
                json_classes(&tint_stats.unavailable)
            ));
        }
        j.push_str("}\n");
        if let Err(e) = std::fs::write(&path, j) {
            eprintln!("check_wgsl_pack: --json-out {}: {e}", path.display());
            return ExitCode::from(2);
        }
    }
    if failed == 0 && tint_rejected == 0 && tint_unavailable == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn usage(msg: &str) -> ! {
    eprintln!(
        "check_wgsl_pack: {msg}\nusage: check_wgsl_pack <pack> [--samples <N>] [--jobs <N>] [--json-out <report.json>] [--detail-out <file.tsv>] [--tint <tint.exe>] [--tint-timeout <secs>]"
    );
    std::process::exit(2);
}

fn read_toc(path: &PathBuf) -> Result<ShaderPackToc, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut header = [0u8; PACK_HEADER_BYTES];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    let (version, count, _flags) = parse_pack_header(&header).map_err(|e| e.to_string())?;
    let rec = pack_entry_bytes(version).ok_or("unsupported WGPK version")?;
    let mut bytes = vec![0u8; PACK_HEADER_BYTES + count as usize * rec];
    bytes[..PACK_HEADER_BYTES].copy_from_slice(&header);
    file.read_exact(&mut bytes[PACK_HEADER_BYTES..])
        .map_err(|e| e.to_string())?;
    read_pack_toc(&bytes, size).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use playgta6_shaders::convert::ShaderStage;
    use playgta6_shaders::pack::{PackEntry, PackVersion, write_pack_versioned};

    const GOOD: &str = "@compute @workgroup_size(1) fn main() { var x: u32 = 1u; x = x << 2u; }";
    // Names an identifier that is not declared (the "unresolved" shape seen in translated packs).
    const BAD_UNRESOLVED: &str =
        "@compute @workgroup_size(1) fn main() { var x: u32 = 1u; x = x << tmp7; }";
    // Parses but fails validation: a compute entry point may not return a value.
    const BAD_VALIDATE: &str = "@compute @workgroup_size(1) fn main() -> u32 { return 1u; }";
    const BAD_SYNTAX: &str = "@compute @workgroup_size(1) fn main( { }";

    #[test]
    fn good_module_passes() {
        assert_eq!(check_module(GOOD), Ok(()));
    }

    #[test]
    fn bad_modules_fail_with_a_class_and_no_source() {
        for src in [BAD_UNRESOLVED, BAD_VALIDATE, BAD_SYNTAX] {
            let err = check_module(src).unwrap_err();
            assert!(
                err.starts_with("parse: ") || err.starts_with("validate: "),
                "{err}"
            );
            assert!(!err.contains("tmp7"), "class leaks an identifier: {err}");
        }
    }

    #[test]
    fn same_defect_with_other_names_and_numbers_is_one_class() {
        let a = check_module(BAD_UNRESOLVED).unwrap_err();
        let b = check_module(&BAD_UNRESOLVED.replace("tmp7", "tmp42")).unwrap_err();
        assert_eq!(a, b);
    }

    // What the translator emits for an RT shader: calls the runtime-owned helpers without defining them.
    const CALLS_LOAD32: &str = "enable f16;\n@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n\
        @compute @workgroup_size(1) fn main() { o[0] = pg6_load32(vec2<u32>(0u, 0u)); }";
    const CALLS_BVH: &str = "@compute @workgroup_size(1) fn main() { \
        let h = pg6_bvh_intersect(vec4<u32>(0u), vec2<u32>(0u), 1.0, vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0)); }";

    #[test]
    fn rt_helper_calls_get_the_runtime_prelude() {
        assert!(rt_prelude().contains("fn pg6_load32("));
        assert!(rt_prelude().contains("fn pg6_bvh_intersect("));
        let loaded = with_rt_prelude(CALLS_LOAD32);
        // The directive stays first; the prelude follows it.
        assert!(loaded.starts_with("enable f16;\n// pg6 runtime prelude"));
        assert_eq!(check_module(CALLS_LOAD32), Ok(()));
        assert_eq!(check_module(CALLS_BVH), Ok(()));
    }

    #[test]
    fn prelude_is_not_added_when_not_needed_or_already_defined() {
        assert!(matches!(with_rt_prelude(GOOD), Cow::Borrowed(_)));
        let defined = format!("{}\n{CALLS_LOAD32}", rt_prelude());
        assert!(matches!(with_rt_prelude(&defined), Cow::Borrowed(_)));
        // A method-style call or a longer identifier is not a helper call.
        let other = "fn f() { x.pg6_load32(1); pg6_load32_stub(1); }";
        assert!(matches!(with_rt_prelude(other), Cow::Borrowed(_)));
    }

    #[test]
    fn other_undefined_identifiers_still_fail_with_the_prelude() {
        let src = format!("{CALLS_LOAD32} fn g() {{ pg6_missing_helper(1u); }}");
        assert!(
            check_module(&src)
                .unwrap_err()
                .contains("pg6_missing_helper")
        );
    }

    #[test]
    fn detail_keeps_the_identifier_the_class_masks() {
        let (class, detail) = check_module_detail(BAD_UNRESOLVED, true).unwrap_err();
        assert!(!class.contains("tmp7"), "{class}");
        assert!(
            detail.contains("tmp7") && !detail.contains('\n'),
            "{detail}"
        );
        assert!(check_module_detail(GOOD, true).is_ok());
    }

    // Nesting past the front end's recursion limit (the translator folds a long single-use v_min3/v_max3 chain into one
    // expression): naga reports only "internal WGSL front end error", the cause is in its note.
    fn deeply_nested(levels: usize) -> String {
        nested_module(levels, "min(min(s[1], s[2]), {})")
    }

    // One call per level (a naga-accepted depth that Tint rejects).
    fn deeply_nested_calls(levels: usize) -> String {
        nested_module(levels, "min(s[1], {})")
    }

    fn nested_module(levels: usize, wrap: &str) -> String {
        let mut e = String::from("s[0]");
        for _ in 0..levels {
            e = wrap.replace("{}", &e);
        }
        format!(
            "@group(0) @binding(0) var<storage, read_write> o: array<f32>;
             @group(0) @binding(1) var<storage, read> s: array<f32>;
             @compute @workgroup_size(1) fn main() {{ o[0] = {e}; }}"
        )
    }

    // The workers get 64 MiB for naga's recursive-descent parser; a debug-build test thread's default stack is too small.
    fn on_big_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(scope, f)
                .unwrap()
                .join()
                .unwrap()
        })
    }

    #[test]
    fn nesting_past_tints_limit_fails_even_when_naga_accepts() {
        // 125 nested calls pass Tint, 126 do not (measured with tint.exe); naga accepts both.
        assert_eq!(on_big_stack(|| check_module(&deeply_nested(100))), Ok(()));
        let (class, detail) =
            on_big_stack(|| check_module_detail(&deeply_nested_calls(130), true)).unwrap_err();
        assert!(class.starts_with("tint: nesting depth >= 128"), "{class}");
        assert!(detail.starts_with("nesting depth 13"), "{detail}");
        assert_eq!(nesting_depth("fn f() { x[(a + (b))]; } // ((((("), 4);
    }

    #[test]
    fn internal_front_end_error_names_its_cause() {
        assert_eq!(on_big_stack(|| check_module(&deeply_nested(20))), Ok(()));
        let (class, detail) =
            on_big_stack(|| check_module_detail(&deeply_nested(400), true)).unwrap_err();
        assert_eq!(
            class,
            "parse: internal WGSL front end error: Parser recursion limit exceeded"
        );
        assert_eq!(detail, class.trim_start_matches("parse: "));
    }

    #[test]
    fn classify_masks_quotes_and_numbers() {
        assert_eq!(
            classify("parse", "no definition in scope for identifier: `v123`"),
            "parse: no definition in scope for identifier: `_`"
        );
        assert_eq!(
            classify(
                "parse",
                "no definition in scope for identifier: `pg6_load32`"
            ),
            "parse: no definition in scope for identifier: `pg6_load32`"
        );
        assert_eq!(
            classify("parse", "expected 5 got 12\nsecond line"),
            "parse: expected # got #"
        );
    }

    #[test]
    fn nesting_gate_is_off_when_tint_runs() {
        // Without the stand-in gate naga accepts the 130-deep module; the real Tint is then the judge.
        let src = deeply_nested_calls(130);
        assert_eq!(on_big_stack(|| check_module_detail(&src, false)), Ok(()));
    }

    #[test]
    fn tint_message_drops_location_and_echoed_source() {
        let stderr = "m.wgsl:1:67 error: unresolved value 'ident_7'\n@compute fn main() { secret }\n    ^^^\n";
        let msg = tint_message(stderr, Some(1));
        assert_eq!(msg, "unresolved value 'ident_7'");
        assert!(!classify("tint", &msg).contains("ident_7"));
        assert_eq!(tint_message("", Some(3)), "exit code 3");
        assert_eq!(tint_message("boom\nmore", Some(1)), "boom");
    }

    #[test]
    fn agreement_classes() {
        let rej = TintOutcome::Reject("c".into(), "d".into());
        let un = TintOutcome::Unavailable("u".into());
        assert_eq!(agreement(false, &TintOutcome::Ok), Some("both-accept"));
        assert_eq!(agreement(false, &rej), Some("tint-only"));
        assert_eq!(agreement(true, &TintOutcome::Ok), Some("naga-only"));
        assert_eq!(agreement(true, &rej), Some("both-reject"));
        assert_eq!(agreement(true, &un), None);
    }

    #[test]
    fn missing_tint_exe_is_unavailable_not_a_verdict() {
        let tmp = std::env::temp_dir();
        let out = run_tint(
            &tmp.join("no_such_tint_exe"),
            &tmp.join("x.wgsl"),
            &tmp.join(format!("check_wgsl_pack_{}_t.err", std::process::id())),
            Duration::from_secs(5),
        );
        let _ =
            std::fs::remove_file(tmp.join(format!("check_wgsl_pack_{}_t.err", std::process::id())));
        assert!(matches!(out, TintOutcome::Unavailable(_)), "{out:?}");
    }

    #[test]
    fn reads_v1_and_v2_packs() {
        for version in [PackVersion::V1, PackVersion::V2] {
            let entries = vec![
                PackEntry {
                    hash: 1,
                    stage: ShaderStage::Compute,
                    wgsl: GOOD.into(),
                },
                PackEntry {
                    hash: 2,
                    stage: ShaderStage::Compute,
                    wgsl: BAD_UNRESOLVED.into(),
                },
            ];
            let bytes = write_pack_versioned(&entries, 0, version).unwrap();
            let path = std::env::temp_dir().join(format!(
                "check_wgsl_pack_{}_{}.pack",
                std::process::id(),
                version.as_str()
            ));
            std::fs::write(&path, bytes).unwrap();
            let toc = read_toc(&path).unwrap();
            assert_eq!(toc.entries.len(), 2);
            let _ = std::fs::remove_file(&path);
        }
    }
}
