use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::tests::{find, kinds, named, synthetic_pe, temp_dir};
use super::*;
use crate::pe::{ImportModule, ImportedSymbol, Pe64};

pub(in crate::stubs) fn runtime_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("runtime")
}

fn real_headers() -> Vec<ShimHeader> {
    let root = runtime_root();
    let mut paths = Vec::new();
    for dir in ["abi", "os", "gpu"] {
        let entries = fs::read_dir(root.join(dir)).expect("runtime header dir");
        for entry in entries {
            let path = entry.expect("dir entry").path();
            if path.extension().is_some_and(|e| e == "h") {
                paths.push(path);
            }
        }
    }
    paths.sort();
    paths
        .iter()
        .map(|p| load_shim_header(p, Some(&root)).expect("read runtime header"))
        .collect()
}

/// Catalogue of the real runtime headers plus a PE that imports every shim of the
/// `pg6_win32_` / `pg6_gdk_` families by a name that keys to it.
pub(super) fn real_catalogue_and_pe() -> (Catalogue, Pe64) {
    let catalogue = Catalogue::scan(&real_headers());
    let mut pe = synthetic_pe(false);
    let mut iat = 0x10_000;
    for (dll, prefix) in [
        ("KERNEL32.dll", PREFIX_WIN32),
        ("xgameruntime.dll", PREFIX_GDK),
    ] {
        let names: Vec<String> = catalogue
            .family(prefix)
            .map(|s| s.name[prefix.len()..].replace('_', ""))
            .collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        pe.imports.push(ImportModule {
            dll_name: dll.to_string(),
            iat_rva: iat,
            symbols: named(&refs),
        });
        iat += 0x1000;
    }
    pe.imports.push(ImportModule {
        dll_name: "api-ms-win-core-synch-l1-2-0.dll".to_string(),
        iat_rva: iat,
        symbols: named(&[
            "CreateFileW",
            "GetTickCount64",
            "InitializeSRWLock",
            "AcquireSRWLockExclusive",
        ]),
    });
    pe.imports.push(ImportModule {
        dll_name: "WS2_32.dll".to_string(),
        iat_rva: iat + 0x1000,
        symbols: named(&["WSAStartup", "closesocket"]),
    });
    (catalogue, pe)
}

#[test]
fn scans_real_runtime_headers() {
    use TypeKind::*;
    let (catalogue, pe) = real_catalogue_and_pe();
    let win32 = catalogue.family(PREFIX_WIN32).count();
    let gdk = catalogue.family(PREFIX_GDK).count();
    let d3d12 = catalogue.family(PREFIX_D3D12).count();
    let unsupported: Vec<String> = catalogue
        .iter()
        .filter_map(|s| Some(format!("{}: {}", s.name, s.unsupported_reason()?)))
        .collect();
    println!(
        "real runtime headers: {} headers, {} extern \"C\" shims ({win32} pg6_win32_, {gdk} \
         pg6_gdk_, {d3d12} pg6_d3d12_), {} not marshalable: {unsupported:#?}",
        catalogue.header_count,
        catalogue.len(),
        unsupported.len()
    );
    assert!(win32 >= 38, "O5 win32 shims present: {win32}");
    assert!(gdk >= 18, "O5 gdk shims present: {gdk}");
    assert!(
        catalogue.diagnostics.is_empty(),
        "{:?}",
        catalogue.diagnostics
    );

    let create = catalogue
        .get("pg6_win32_create_file_w")
        .expect("CreateFileW shim");
    assert_eq!(create.include, "os/win32_kernel.h");
    assert_eq!(kinds(create), [Ptr, Int, Int, Ptr, Int, Int, Int]);
    assert_eq!(create.ret.spelling, "Pg6Handle");
    assert_eq!(create.ret.kind, Int);
    let tls = catalogue.get("pg6_win32_tls_get_value").unwrap();
    assert_eq!((kinds(tls), tls.ret.kind), (vec![Int], Ptr));
    assert!(
        catalogue
            .get("pg6_win32_get_tick_count64")
            .unwrap()
            .params
            .is_empty()
    );
    let queue = catalogue.get("pg6_gdk_xtask_queue_create").unwrap();
    assert_eq!(queue.include, "os/xgameruntime.h");
    assert_eq!(kinds(queue), [Int, Int, Ptr]);
    assert!(
        catalogue
            .get("pg6_gdk_xsystem_get_analytics_info")
            .unwrap()
            .unsupported_reason()
            .unwrap()
            .contains("by value")
    );
    assert!(
        catalogue
            .get("pg6_gdk_xtask_queue_submit_callback")
            .unwrap()
            .unsupported_reason()
            .unwrap()
            .contains("function pointer")
    );

    // Every marshalable win32/gdk shim binds; the rest are reported, never bound.
    let plan = plan_bridge(&pe, &catalogue);
    for import in plan
        .imports
        .iter()
        .filter(|i| i.dll != "d3d12_xs.dll" && i.slot_rva.unwrap_or(0) >= 0x10_000)
    {
        match &import.resolution {
            Resolution::Bound { shim } => {
                assert_eq!(catalogue.get(shim).unwrap().unsupported_reason(), None);
            }
            Resolution::Unresolved(why) => {
                assert_eq!(
                    why.code(),
                    "unmarshalable",
                    "{}: {}",
                    import.label(),
                    why.describe()
                );
            }
        }
    }
    let api = "api-ms-win-core-synch-l1-2-0.dll";
    for (name, shim) in [
        ("CreateFileW", "pg6_win32_create_file_w"),
        ("GetTickCount64", "pg6_win32_get_tick_count64"),
        ("InitializeSRWLock", "pg6_win32_initialize_srw_lock"),
        (
            "AcquireSRWLockExclusive",
            "pg6_win32_acquire_srw_lock_exclusive",
        ),
    ] {
        assert_eq!(
            find(&plan, &format!("{api}!{name}")).bound_shim(),
            Some(shim)
        );
    }
    assert_eq!(
        find(&plan, "WS2_32.dll!WSAStartup").bound_shim(),
        Some("pg6_win32_wsa_startup")
    );
    assert_eq!(
        find(&plan, "WS2_32.dll!closesocket").bound_shim(),
        Some("pg6_win32_closesocket")
    );
    assert_eq!(
        find(&plan, "xgameruntime.dll!XTaskQueueCreate").bound_shim(),
        Some("pg6_gdk_xtask_queue_create")
    );
    assert_eq!(
        find(&plan, "d3d12_xs.dll!D3D12CreateDevice").resolution,
        Resolution::Unresolved(Unresolved::NoShim {
            prefix: "pg6_d3d12_"
        }),
        "d3d12_xs exports D3D12XboxCreateDevice, not D3D12CreateDevice"
    );
}

/// The default shim set of this checkout (headers and export-table sources).
pub(in crate::stubs) fn checkout_catalogue() -> Catalogue {
    let start = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (paths, root) =
        crate::pipeline::checkout_shim_headers(start).expect("playgta6web checkout");
    let headers: Vec<ShimHeader> = paths
        .iter()
        .map(|p| load_shim_header(p, Some(&root)).expect("read runtime file"))
        .collect();
    Catalogue::scan(&headers)
}

/// O29: the windowed thunks' marshaling of this checkout's shims, on representatives of each
/// class, plus the coverage (printed with `--nocapture`).
#[test]
fn window_marshaling_of_the_checkout_shims() {
    use ParamMarshal::{CString, Plain, Pointee, Range, StringOut};
    let catalogue = checkout_catalogue();
    let plan = |name: &str| param_marshal(catalogue.get(name).expect(name));
    // A file read into a guest buffer: the buffer's extent is bytes_to_read; bytes_read is
    // one uint32_t, not another user of that length.
    assert_eq!(
        plan("pg6_win32_read_file"),
        [
            Plain,
            Range {
                len: 2,
                elements: false
            },
            Plain,
            Pointee,
            Pointee
        ]
    );
    // memcpy class: one length for both buffers.
    assert_eq!(
        plan("pg6_crt_memcpy"),
        [
            Range {
                len: 2,
                elements: true
            },
            Range {
                len: 2,
                elements: true
            },
            Plain
        ]
    );
    // String functions: a read-only string, and a bounded copy.
    assert_eq!(plan("pg6_crt_strlen"), [CString]);
    assert_eq!(
        plan("pg6_crt_strncpy"),
        [
            Range {
                len: 2,
                elements: true
            },
            Range {
                len: 2,
                elements: true
            },
            Plain
        ]
    );
    // memset class: the length follows another integer (O31: the windowed boot of the title
    // hands memset destinations in the CPU window).
    assert_eq!(
        plan("pg6_crt_memset"),
        [
            Range {
                len: 2,
                elements: true
            },
            Plain,
            Plain
        ]
    );
    // A count before its array.
    assert_eq!(
        plan("pg6_xbox_XMemFreePhysicalPages"),
        [
            Plain,
            Range {
                len: 0,
                elements: true
            }
        ]
    );

    let mut pointer_shims = 0;
    let mut ranges = 0;
    let mut strings = 0;
    for shim in catalogue.shims.values() {
        let p = param_marshal(shim);
        if p.iter().any(|m| *m != Plain) {
            pointer_shims += 1;
        }
        if p.iter().any(|m| matches!(m, Range { .. })) {
            ranges += 1;
        }
        if p.contains(&CString) {
            strings += 1;
        }
    }
    // Writable strings without a length: string destinations get room for the result;
    // what remains one pointee is printed (strtok keeps its pointer, itoa has no source).
    assert_eq!(plan("pg6_crt_strcpy"), [StringOut { src: 1 }, CString]);
    assert_eq!(plan("pg6_crt_strcat"), [StringOut { src: 1 }, CString]);
    for shim in catalogue.shims.values() {
        for (i, m) in param_marshal(shim).iter().enumerate() {
            let s = shim.params[i].spelling.as_str();
            if *m == Pointee && (s == "char*" || s == "char16_t*" || s == "wchar_t*") {
                println!(
                    "window marshaling: writable string without extent: {} {:?}",
                    shim.name, shim.param_names
                );
            }
        }
    }
    println!(
        "window marshaling: {} shims, {pointer_shims} with data pointers, {ranges} with a \
         (pointer, length) pair, {strings} with a read-only C string",
        catalogue.shims.len()
    );
    assert!(ranges >= 80, "{ranges} (pointer, length) shims");
}

#[test]
fn window_marshaling_uses_numeric_string_for_crt_conversions() {
    use ParamMarshal::{CString, NumericString, Plain, Pointee};
    let catalogue = checkout_catalogue();
    let plan = |name: &str| param_marshal(catalogue.get(name).expect(name));

    let single_arg_numeric = [
        "pg6_crt_atof",
        "pg6_crt_atoi",
        "pg6_crt_atol",
        "pg6_crt_atoll",
    ];
    for name in single_arg_numeric {
        assert_eq!(plan(name), [NumericString], "{name}");
    }

    let float_endptr_numeric = ["pg6_crt_strtod", "pg6_crt_strtof"];
    for name in float_endptr_numeric {
        assert_eq!(plan(name), [NumericString, Pointee], "{name}");
    }

    let int_base_numeric = [
        "pg6_crt_strtol",
        "pg6_crt_strtoll",
        "pg6_crt_strtoul",
        "pg6_crt_strtoull",
        "pg6_crt_strtoi64",
        "pg6_crt_strtoui64",
        "pg6_crt_wcstoul",
    ];
    for name in int_base_numeric {
        assert_eq!(plan(name), [NumericString, Pointee, Plain], "{name}");
    }

    // General string shims must remain full CString.
    assert_eq!(plan("pg6_crt_strlen"), [CString]);
    assert_eq!(plan("pg6_crt_strcmp"), [CString, CString]);
    assert_eq!(plan("pg6_crt_strchr"), [CString, Plain]);
    assert_eq!(plan("pg6_crt_strstr"), [CString, CString]);

    // Verify rendered windowed vs flat thunk C++ for strtoul and wcstoul.
    let selectors = vec![
        "api-ms-win-crt-convert-l1-1-0.dll!strtoul".to_string(),
        "api-ms-win-crt-convert-l1-1-0.dll!wcstoul".to_string(),
        "api-ms-win-crt-string-l1-1-0.dll!strlen".to_string(),
    ];
    let export_plan = plan_exports(&catalogue)
        .only(&selectors)
        .expect("numeric and string exports are registered");

    let windowed = render_exports_for(
        &export_plan,
        &catalogue,
        &crate::lift::MemoryModel::translated_window(false),
    );
    assert!(
        windowed
            .seam
            .contains("P pg6_seam_numeric_string(Pg6SeamBuffers& buffers, uint64_t guest_va)"),
        "window seam must declare pg6_seam_numeric_string"
    );
    assert!(
        windowed
            .seam
            .contains("buffers.numeric_string(guest_va, sizeof(std::remove_pointer_t<P>))"),
        "window seam must forward to buffers.numeric_string"
    );
    assert!(
        windowed
            .source
            .contains("pg6_seam_numeric_string<const char*>(pg6_buffers, pg6_seam_get_gpr(state, 1))"),
        "strtoul windowed thunk must use pg6_seam_numeric_string<const char*>"
    );
    assert!(
        windowed
            .source
            .contains("pg6_seam_numeric_string<const uint16_t*>(pg6_buffers, pg6_seam_get_gpr(state, 1))"),
        "wcstoul windowed thunk must use pg6_seam_numeric_string<const uint16_t*>"
    );
    assert!(
        windowed
            .source
            .contains("pg6_seam_string<const char*>(pg6_buffers, pg6_seam_get_gpr(state, 1))"),
        "strlen windowed thunk must keep pg6_seam_string<const char*>"
    );

    let flat = render_exports(&export_plan, &catalogue);
    assert!(
        !flat.source.contains("pg6_seam_numeric_string") && !flat.source.contains("Pg6SeamBuffers"),
        "non-windowed thunks must remain unchanged"
    );
}

#[test]
fn real_export_tables_and_audit_cover_every_family_shim() {
    let catalogue = checkout_catalogue();
    assert!(
        catalogue.diagnostics.is_empty(),
        "{:#?}",
        catalogue.diagnostics
    );
    let mut per_family: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for entry in &catalogue.exports {
        if let Some(family) = family_of_symbol(&entry.symbol) {
            per_family
                .entry(family.prefix)
                .or_default()
                .insert(entry.symbol.as_str());
        }
    }
    let count = |prefix: &str| per_family.get(prefix).map_or(0, BTreeSet::len);
    println!(
        "export tables: {} entries; symbols per family: {:?}",
        catalogue.exports.len(),
        per_family
            .iter()
            .map(|(k, v)| (*k, v.len()))
            .collect::<Vec<_>>()
    );
    assert!(count(PREFIX_CRT) >= 186, "ucrt_bridge table");
    assert!(count(PREFIX_MW) >= 98, "xbox_middleware table");
    assert!(count(PREFIX_XBOX) >= 16, "xbox_scarlett table");
    assert!(count(PREFIX_WS2) >= 25, "winsock_ordinals table");
    assert!(count(PREFIX_WIN32) >= 150, "shim_exports table");

    // Every exported shim of an audited family is declared and has exactly one audit row;
    // every audit row names a declared shim of an audited family.
    let mut problems = Vec::new();
    for family in SHIM_FAMILIES.iter().filter(|f| f.audited) {
        for symbol in per_family.get(family.prefix).into_iter().flatten() {
            if catalogue.get(symbol).is_none() {
                problems.push(format!("{symbol}: exported but not declared in a header"));
            }
            if !catalogue.audit.contains_key(*symbol) {
                problems.push(format!("{symbol}: no PG6_SHIM_AUDIT row"));
            }
        }
    }
    for row in catalogue.audit.values() {
        if catalogue.get(&row.symbol).is_none() {
            problems.push(format!("audit row {}: no such shim", row.symbol));
        }
        if !family_of_symbol(&row.symbol).is_some_and(|f| f.audited) {
            problems.push(format!("audit row {}: not an audited family", row.symbol));
        }
        if row.verdict != Verdict::Ok && row.note.trim().is_empty() {
            problems.push(format!(
                "audit row {}: {} without a reason",
                row.symbol,
                row.verdict.as_str()
            ));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));

    // A guest-state thunk registered for an export wins over the family shim registered for
    // the same export (static bridge; tests/test_shim_exports.cpp checks the registry).
    let resolver = ShimResolver::new(&catalogue);
    let mut both = 0;
    for entry in catalogue
        .exports
        .iter()
        .filter(|e| e.symbol.starts_with(PREFIX_GTHUNK))
    {
        let symbol = ImportedSymbol::ByName {
            hint: 0,
            name: entry.name.clone(),
        };
        assert_eq!(
            resolver.resolve(&entry.dll, &symbol),
            Resolution::Bound {
                shim: entry.symbol.clone()
            },
            "{}!{}",
            entry.dll,
            entry.name
        );
        if catalogue.exports.iter().any(|e| {
            e.name == entry.name
                && dll_key(&e.dll) == dll_key(&entry.dll)
                && family_of_symbol(&e.symbol).is_some()
        }) {
            both += 1;
        }
    }
    assert!(
        both >= 4,
        "DStorageGetFactory, GameInputCreate, XG*: {both}"
    );
    let game_input = ImportedSymbol::ByOrdinal { ordinal: 1 };
    assert_eq!(
        resolver.resolve("GameInput.dll", &game_input),
        Resolution::Bound {
            shim: "pg6_gthunk_game_input_create".to_string()
        }
    );
    assert_eq!(
        catalogue.ordinal_import_name("WS2_32.dll", 115),
        Some("WSAStartup")
    );
}

/// DLLs of `docs/imports_required.md` that a program build loads as guest modules (the
/// redistributable C++ runtime shipped with the game, R12): their imports bind to guest
/// code, so the bridge is not asked.
const DOC_GUEST_DLLS: [&str; 3] = ["msvcp140", "vcruntime140", "vcruntime140_1"];

#[test]
fn imports_required_doc_binds_or_records_a_reason() {
    let catalogue = checkout_catalogue();
    let doc = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("docs")
        .join("imports_required.md");
    let imports = parse_import_list(&fs::read_to_string(doc).expect("read imports doc"));
    assert_eq!(imports.len(), 587);
    let plan = plan_import_list(&imports, &catalogue);
    let mut by_status: BTreeMap<String, usize> = BTreeMap::new();
    let mut unrecorded = Vec::new();
    for import in &plan.imports {
        let status = if DOC_GUEST_DLLS.contains(&dll_key(&import.dll).as_str()) {
            "guest".to_string()
        } else if crate::pipeline::program::runtime_exception_api(&import.dll, &import.symbol)
            .is_some()
        {
            // Bound to R11's exception thunks by the runtime program loader.
            "runtime".to_string()
        } else {
            match &import.resolution {
                Resolution::Bound { shim } if shim.starts_with(PREFIX_GTHUNK) => {
                    "gthunk".to_string()
                }
                Resolution::Bound { .. } => "host".to_string(),
                Resolution::Unresolved(why) => {
                    if why.recorded().is_none() {
                        unrecorded.push(format!("{}: {}", import.label(), why.describe()));
                    }
                    format!("unresolved:{}", why.code())
                }
            }
        };
        *by_status.entry(status).or_default() += 1;
    }
    println!("docs/imports_required.md: {by_status:?}");
    assert!(
        unrecorded.is_empty(),
        "imports unresolved without a recorded reason (add a shim, an audit row or a \
         PG6_IMPORT_GAPS row):\n{}",
        unrecorded.join("\n")
    );

    // The repository's coverage auditor reaches the same verdict from the bridge manifest
    // (tools/check_import_coverage.py --bridge-manifest), when a Python 3 is available.
    let dir = temp_dir("doc_manifest");
    let manifest = dir.join(MANIFEST_FILE);
    fs::write(&manifest, render_bridge(&plan, &catalogue).manifest).expect("write manifest");
    let tool = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("tools")
        .join("check_import_coverage.py");
    let ran = ["python3", "python"].iter().find_map(|python| {
        Command::new(python)
            .arg(&tool)
            .arg("--bridge-manifest")
            .arg(&manifest)
            .output()
            .ok()
            .filter(|o| {
                // Windows' `python3` app-execution alias exists but cannot run scripts.
                !String::from_utf8_lossy(&o.stderr).contains("Microsoft Store")
            })
    });
    match ran {
        Some(output) => assert!(
            output.status.success(),
            "check_import_coverage.py --bridge-manifest failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ),
        None => println!("no python found; skipping check_import_coverage.py"),
    }
    let _ = fs::remove_dir_all(&dir);
}
