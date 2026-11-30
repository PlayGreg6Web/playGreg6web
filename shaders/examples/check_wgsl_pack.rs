//! Offline WGSL gate for a `.wgsl.pack` (WGPK v1/v2): parse every module with naga's WGSL front end and validate it.
//!
//! Usage: check_wgsl_pack <pack> [--samples <N>] [--jobs <N>] [--json-out <report.json>]
//!        check_wgsl_pack <pack> --explain <0xhash>   (one module: its unmasked front-end message, no source)
//!
//! Streams the pack (multi-GiB packs are fine: only the TOC and one module per worker are in memory). Prints counts by
//! stage and by error class with up to N sample hashes per class (default 5). Shader source is never printed; a class is
//! the front-end message with quoted names and numbers masked. Exit status: 0 all modules pass, 1 at least one failed,
//! 2 usage or pack-format error.
//!
//! Why: the translator's own `naga_validated` checks the IR before it writes WGSL, so text the WGSL parser (and Dawn/Tint)
//! rejects only showed up as `invalid_module` async pipeline failures in a boot. naga is not Tint, so counts can differ
//! slightly, but a module naga rejects is a strong lead.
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

/// A quoted name that reads as a per-shader temporary (letters then digits, no `_`: `v123`, `r45`) is masked so one defect
/// groups into one class; helper names (`pg6_load32`, `_dx`) are kept, they say which translator helper is missing.
fn is_temporary_name(name: &str) -> bool {
    let digits = name.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    !digits.is_empty() && digits.len() < name.len() && digits.chars().all(|c| c.is_ascii_digit())
}

/// Mask quoted temporaries and numbers so one defect groups into one class.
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
                if is_temporary_name(&quoted) {
                    out.push('_');
                } else {
                    out.push_str(&quoted);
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

/// `Ok(())` or the failure class; never panics out.
fn check_module(wgsl: &str) -> Result<(), String> {
    let run = || -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(wgsl)
            .map_err(|e| classify("parse", &e.message().to_string()))?;
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .map(|_| ())
            .map_err(|e| {
                // The Debug of the inner error starts with the variant path; keep the first few tokens.
                let dbg = format!("{:?}", e.as_inner());
                let head: Vec<&str> = dbg
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|t| !t.is_empty())
                    .take(3)
                    .collect();
                format!("validate: {}", head.join("::"))
            })
    };
    match panic::catch_unwind(AssertUnwindSafe(run)) {
        Ok(r) => r,
        Err(_) => Err("panic: naga panicked".to_string()),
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
        return match naga::front::wgsl::parse_str(&text) {
            Err(err) => {
                println!(
                    "{} ({}): parse: {}",
                    format_shader_hash(hash),
                    e.stage.as_str(),
                    err.message()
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
                        let result = read.and_then(|_| match std::str::from_utf8(&buf) {
                            Ok(text) => check_module(text),
                            Err(_) => Err("io: not UTF-8".to_string()),
                        });
                        if let Err(class) = result {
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
        "check_wgsl_pack: {msg}\nusage: check_wgsl_pack <pack> [--samples <N>] [--jobs <N>] [--json-out <report.json>]"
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
