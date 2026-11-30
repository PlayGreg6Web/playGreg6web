//! Offline WGSL gate for a `.wgsl.pack` (WGPK v1/v2): parse every module with naga's WGSL front end and validate it.
//!
//! Usage: check_wgsl_pack <pack> [--samples <N>] [--jobs <N>] [--json-out <report.json>]
//!        check_wgsl_pack <pack> --explain <0xhash>   (one module: its unmasked front-end message, no source)
//!        check_wgsl_pack <pack> --detail-out <file.tsv>   (every failing module: hash, stage, unmasked first message line)
//!
//! Streams the pack (multi-GiB packs are fine: only the TOC and one module per worker are in memory). Prints counts by
//! stage and by error class with up to N sample hashes per class (default 5). Shader source is never printed; a class is
//! the front-end message with quoted names and numbers masked. Exit status: 0 all modules pass, 1 at least one failed,
//! 2 usage or pack-format error.
//!
//! Why: the translator's own `naga_validated` checks the IR before it writes WGSL, so text the WGSL parser (and Dawn/Tint)
//! rejects only showed up as `invalid_module` async pipeline failures in a boot. naga is not Tint, so counts can differ
//! slightly, but a module naga rejects is a strong lead.
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    check_module_detail(wgsl).map_err(|(class, _)| class)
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
/// failure, for `--detail-out`. Other failures repeat the class.
fn check_module_detail(wgsl: &str) -> Result<(), (String, String)> {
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
        if nesting >= TINT_MAX_NESTING {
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

fn main() -> ExitCode {
    let mut pack: Option<PathBuf> = None;
    let mut samples = 5usize;
    let mut jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut json_out: Option<PathBuf> = None;
    let mut explain: Option<u64> = None;
    let mut detail_out: Option<PathBuf> = None;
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
            other if !other.starts_with("--") && pack.is_none() => pack = Some(other.into()),
            other => usage(&format!("unknown argument {other}")),
        }
    }
    let Some(pack) = pack else {
        usage("pack path required")
    };
    let jobs = jobs.max(1);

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
    // naga panics are caught and counted; keep their default stderr noise out of the report.
    panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            // naga's parser recurses on expression depth; give workers room.
            std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn_scoped(scope, || {
                    let Ok(mut file) = File::open(&pack) else {
                        return;
                    };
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
                                    Ok(text) => check_module_detail(text),
                                    Err(_) => {
                                        let c = "io: not UTF-8".to_string();
                                        Err((c.clone(), c))
                                    }
                                },
                            );
                        if let Err((class, detail)) = result {
                            if detail_out.is_some() {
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

    if let Some(path) = &detail_out {
        let mut rows = details.into_inner().unwrap();
        rows.sort();
        let mut tsv = String::from(
            "hash	stage	message
",
        );
        for (hash, stage, detail) in rows {
            tsv.push_str(&format!(
                "{}	{stage}	{detail}
",
                format_shader_hash(hash)
            ));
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
        j.push_str("]}\n");
        if let Err(e) = std::fs::write(&path, j) {
            eprintln!("check_wgsl_pack: --json-out {}: {e}", path.display());
            return ExitCode::from(2);
        }
    }
    if failed == 0 {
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
        "check_wgsl_pack: {msg}\nusage: check_wgsl_pack <pack> [--samples <N>] [--jobs <N>] [--json-out <report.json>] [--detail-out <file.tsv>]"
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
        let (class, detail) = check_module_detail(BAD_UNRESOLVED).unwrap_err();
        assert!(!class.contains("tmp7"), "{class}");
        assert!(
            detail.contains("tmp7") && !detail.contains('\n'),
            "{detail}"
        );
        assert!(check_module_detail(GOOD).is_ok());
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
            on_big_stack(|| check_module_detail(&deeply_nested_calls(130))).unwrap_err();
        assert!(class.starts_with("tint: nesting depth >= 128"), "{class}");
        assert!(detail.starts_with("nesting depth 13"), "{detail}");
        assert_eq!(nesting_depth("fn f() { x[(a + (b))]; } // ((((("), 4);
    }

    #[test]
    fn internal_front_end_error_names_its_cause() {
        assert_eq!(on_big_stack(|| check_module(&deeply_nested(20))), Ok(()));
        let (class, detail) = on_big_stack(|| check_module_detail(&deeply_nested(400))).unwrap_err();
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
