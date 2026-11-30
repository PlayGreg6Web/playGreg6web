//! Bridge file rendering: C++ header/source, JSON binding manifest, and text coverage summary.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::lift::MemoryModel;
use crate::pe::ImportedSymbol;

use super::catalogue::Catalogue;
use super::marshal::{SOURCE_HELPERS, is_windowed, render_bound_thunk, render_seam_text};
use super::resolve::{BridgePlan, ImportBinding, Resolution};
use super::{HEADER_FILE, MANIFEST_FILE, SEAM_FILE, SOURCE_FILE};

/// The generated files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeOutput {
    pub header: String,
    pub source: String,
    pub seam: String,
    pub manifest: String,
}

impl BridgeOutput {
    /// Write all files into `dir` (created if missing). Returns the written paths.
    pub fn write_to(&self, dir: &Path) -> io::Result<Vec<PathBuf>> {
        fs::create_dir_all(dir)?;
        let files = [
            (HEADER_FILE, &self.header),
            (SOURCE_FILE, &self.source),
            (SEAM_FILE, &self.seam),
            (MANIFEST_FILE, &self.manifest),
        ];
        let mut written = Vec::with_capacity(files.len());
        for (name, text) in files {
            let path = dir.join(name);
            fs::write(&path, text)?;
            written.push(path);
        }
        Ok(written)
    }
}

/// Render the thunk header/source, default seam and manifest for `plan`.
pub fn render_bridge(plan: &BridgePlan, catalogue: &Catalogue) -> BridgeOutput {
    render_bridge_with(plan, catalogue, Names::default())
}

/// [`render_bridge`] for one module of a multi-module program: every generated global name
/// carries the module name, so the bridges of several modules link into one program.
///
/// | Default name | Namespaced name |
/// | :--- | :--- |
/// | `pg6_import_<n>` (thunk) | `pg6_import_<ns>_<n>` |
/// | `pg6_import_thunks`, `pg6_import_thunk_count` | `pg6_import_thunks_<ns>`, `pg6_import_thunk_count_<ns>` |
/// | `pg6_find_import_thunk` | `pg6_find_import_thunk_<ns>` |
///
/// The header guards its shared type definitions (`PG6_IMPORT_THUNK_TYPES_DEFINED`) so several
/// modules' headers can be included together (the program descriptor does). Imports bound to a
/// guest module ([`ImportBinding::guest`]) get no thunk and no table entry, and the manifest
/// records them with `"status": "guest"`.
pub fn render_bridge_namespaced(
    plan: &BridgePlan,
    catalogue: &Catalogue,
    namespace: &str,
) -> BridgeOutput {
    render_bridge_with(
        plan,
        catalogue,
        Names {
            ns: Some(namespace),
            window: false,
        },
    )
}

/// [`render_bridge`] / [`render_bridge_namespaced`] for code lifted with `model`: under
/// [`MemoryModel::Windowed`] the seam translates through the runtime's window-aware translation
/// ([`super::render_seam_for`]) and the thunks marshal guest buffers ([`super::param_marshal`]); any other model
/// gives the default output.
pub fn render_bridge_for(
    plan: &BridgePlan,
    catalogue: &Catalogue,
    namespace: Option<&str>,
    model: &MemoryModel,
) -> BridgeOutput {
    render_bridge_with(
        plan,
        catalogue,
        Names {
            ns: namespace,
            window: is_windowed(model),
        },
    )
}

fn render_bridge_with(plan: &BridgePlan, catalogue: &Catalogue, names: Names<'_>) -> BridgeOutput {
    BridgeOutput {
        header: render_header(names),
        source: render_source(plan, catalogue, names),
        seam: render_seam_text(names.window),
        manifest: render_manifest(plan, catalogue, names),
    }
}

/// Generated global names, optionally suffixed with a module namespace, and whether the thunks
/// marshal for the translated window.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Names<'a> {
    ns: Option<&'a str>,
    window: bool,
}

impl Names<'_> {
    fn global(&self, base: &str) -> String {
        match self.ns {
            Some(ns) => format!("{base}_{ns}"),
            None => base.to_string(),
        }
    }

    pub(super) fn thunk(&self, index: usize) -> String {
        let mut out = String::with_capacity(24);
        self.push_thunk(&mut out, index);
        out
    }

    fn push_thunk(&self, out: &mut String, index: usize) {
        out.push_str("pg6_import_");
        if let Some(ns) = self.ns {
            out.push_str(ns);
            out.push('_');
        }
        let _ = write!(out, "{index}");
    }
}

/// Append a C++ string literal directly into `out`.
pub(super) fn push_cpp_str(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if !(0x20..=0x7e).contains(&b) || b == b'"' || b == b'\\' {
            if start < i {
                out.push_str(&s[start..i]);
            }
            match b {
                b'"' | b'\\' => {
                    out.push('\\');
                    out.push(char::from(b));
                }
                _ => {
                    let _ = write!(out, "\\{b:03o}");
                }
            }
            start = i + 1;
        }
    }
    if start < s.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}

/// C++ string literal (printable ASCII kept, everything else as octal escapes).
pub(super) fn cpp_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_cpp_str(&mut out, s);
    out
}

/// Text safe inside a `//` comment (no line breaks, no trailing line continuation).
pub(super) fn comment_text(s: &str) -> String {
    s.chars()
        .map(|c| {
            if (c.is_ascii_graphic() && c != '\\') || c == ' ' {
                c
            } else {
                '?'
            }
        })
        .collect()
}

/// Append a JSON string literal directly into `out`.
pub(super) fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b < 0x20 || b == b'"' || b == b'\\' {
            if start < i {
                out.push_str(&s[start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => {
                    let _ = write!(out, "\\u{:04x}", b);
                }
            }
            start = i + 1;
        }
    }
    if start < s.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}

pub(super) fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_json_str(&mut out, s);
    out
}

const HEADER_TYPES: &str = "\
using Pg6ImportThunkFn = void (*)(void* state);

inline constexpr uint32_t kPg6ImportBound = 1u;      // thunk calls a runtime shim
inline constexpr uint32_t kPg6ImportDelayLoad = 2u;  // slot belongs to a delay-load IAT
inline constexpr uint32_t kPg6ImportByOrdinal = 4u;  // `ordinal` is set, `symbol` is null

struct Pg6ImportThunk {
    uint32_t slot_rva;
    uint32_t flags;
    uint32_t ordinal;
    const char* dll;
    const char* symbol;
    const char* shim;  // null when unresolved
    Pg6ImportThunkFn thunk;
};
";

fn render_header(names: Names<'_>) -> String {
    let mut out = String::new();
    match names.ns {
        None => out.push_str("// Generated by playgta6-recomp stubs. Do not edit.\n"),
        Some(ns) => {
            let _ = writeln!(
                out,
                "// Generated by playgta6-recomp stubs for module {ns}. Do not edit."
            );
        }
    }
    out.push_str(
        "//
// Import thunks: one per IAT slot of the recompiled image, called with the guest CPU state
// after the guest pushed its return address (see pg6_guest_seam.h).
#pragma once

#include <cstddef>
#include <cstdint>

",
    );
    if names.ns.is_some() {
        out.push_str(
            "#ifndef PG6_IMPORT_THUNK_TYPES_DEFINED\n#define PG6_IMPORT_THUNK_TYPES_DEFINED\n",
        );
        out.push_str(HEADER_TYPES);
        out.push_str("#endif\n");
    } else {
        out.push_str(HEADER_TYPES);
    }
    let _ = write!(
        out,
        "
// All thunks with an IAT slot, sorted by slot_rva.
extern const Pg6ImportThunk* const {thunks};
extern const std::size_t {count};

// Thunk bound to the IAT slot at `slot_rva`, or null.
const Pg6ImportThunk* {find}(uint32_t slot_rva);
",
        thunks = names.global("pg6_import_thunks"),
        count = names.global("pg6_import_thunk_count"),
        find = names.global("pg6_find_import_thunk"),
    );
    out
}

fn slot_text(slot_rva: Option<u32>) -> String {
    slot_rva.map_or_else(|| "none".to_string(), |s| format!("0x{s:x}"))
}

fn render_source(plan: &BridgePlan, catalogue: &Catalogue, names: Names<'_>) -> String {
    let mut out = String::with_capacity(2048 + plan.imports.len() * 256);
    match names.ns {
        None => out.push_str("// Generated by playgta6-recomp stubs. Do not edit.\n"),
        Some(ns) => {
            let _ = writeln!(
                out,
                "// Generated by playgta6-recomp stubs for module {ns}. Do not edit."
            );
        }
    }
    let _ = write!(
        out,
        "// {} imports: {} bound, {} unresolved",
        plan.imports.len(),
        plan.bound_count(),
        plan.unresolved_count()
    );
    match plan.guest_count() {
        0 => out.push_str(".\n"),
        guest => {
            let _ = writeln!(out, ", {guest} bound to guest modules.");
        }
    }
    let _ = writeln!(out, "#include \"{HEADER_FILE}\"");
    out.push('\n');
    for system in ["atomic", "cstddef", "cstdint", "cstring", "type_traits"] {
        let _ = writeln!(out, "#include <{system}>");
    }
    out.push('\n');
    out.push_str("#ifdef PG6_GUEST_SEAM_HEADER\n#include PG6_GUEST_SEAM_HEADER\n#else\n");
    let _ = writeln!(out, "#include \"{SEAM_FILE}\"\n#endif");

    let includes: BTreeSet<&str> = plan
        .imports
        .iter()
        .filter(|i| i.tabled())
        .filter_map(|i| catalogue.get(i.bound_shim()?))
        .map(|s| s.include.as_str())
        .collect();
    if !includes.is_empty() {
        out.push('\n');
        for include in includes {
            let _ = writeln!(out, "#include {}", cpp_str(include));
        }
    }
    out.push('\n');
    out.push_str(SOURCE_HELPERS);

    let tabled: Vec<&ImportBinding> = plan.imports.iter().filter(|i| i.tabled()).collect();
    for import in &tabled {
        let slot = slot_text(import.slot_rva);
        let thunk = names.thunk(import.index);
        match (
            &import.resolution,
            import.bound_shim().and_then(|s| catalogue.get(s)),
        ) {
            (Resolution::Bound { .. }, Some(shim)) => {
                let _ = writeln!(
                    out,
                    "// {} -> {} (slot {slot})",
                    comment_text(&import.label()),
                    shim.name
                );
                render_bound_thunk(&mut out, &thunk, shim, names.window);
            }
            (resolution, _) => {
                let reason = match resolution {
                    Resolution::Unresolved(why) => why.describe(),
                    Resolution::Bound { shim } => format!("{shim} missing from catalogue"),
                };
                let _ = writeln!(
                    out,
                    "// {} -> unresolved (slot {slot})",
                    comment_text(&import.label())
                );
                let message = format!(
                    "unresolved import {} (slot {slot}): {reason}",
                    import.label()
                );
                let _ = writeln!(out, "void {thunk}(void* state) {{");
                out.push_str("    static std::atomic<bool> logged{false};\n");
                let _ = writeln!(
                    out,
                    "    pg6_unresolved(state, logged, {});",
                    cpp_str(&message)
                );
                out.push_str("}\n");
            }
        }
        out.push('\n');
    }

    let mut sorted = tabled;
    sorted.sort_by_key(|i| (i.slot_rva, i.index));
    let thunks = names.global("pg6_import_thunks");
    let count = names.global("pg6_import_thunk_count");
    let find = names.global("pg6_find_import_thunk");
    if sorted.is_empty() {
        let _ = writeln!(
            out,
            "}}  // namespace\n\nconst Pg6ImportThunk* const {thunks} = nullptr;"
        );
    } else {
        out.push_str("const Pg6ImportThunk kThunks[] = {\n");
        for import in &sorted {
            let bound = import.bound_shim().is_some();
            let by_ordinal = matches!(import.symbol, ImportedSymbol::ByOrdinal { .. });
            let _ = write!(out, "    {{0x{:08x}u, ", import.slot_rva.unwrap_or(0));
            let mut wrote_flag = false;
            if bound {
                out.push_str("kPg6ImportBound");
                wrote_flag = true;
            }
            if import.delay_load {
                if wrote_flag {
                    out.push_str(" | ");
                }
                out.push_str("kPg6ImportDelayLoad");
                wrote_flag = true;
            }
            if by_ordinal {
                if wrote_flag {
                    out.push_str(" | ");
                }
                out.push_str("kPg6ImportByOrdinal");
                wrote_flag = true;
            }
            if !wrote_flag {
                out.push_str("0u");
            }
            let ordinal = match &import.symbol {
                ImportedSymbol::ByName { .. } => 0,
                ImportedSymbol::ByOrdinal { ordinal } => *ordinal,
            };
            let _ = write!(out, ", {ordinal}u, ");
            push_cpp_str(&mut out, &import.dll);
            out.push_str(", ");
            match &import.symbol {
                ImportedSymbol::ByName { name, .. } => push_cpp_str(&mut out, name),
                ImportedSymbol::ByOrdinal { .. } => out.push_str("nullptr"),
            }
            out.push_str(", ");
            match import.bound_shim() {
                Some(shim) => push_cpp_str(&mut out, shim),
                None => out.push_str("nullptr"),
            }
            out.push_str(", &");
            names.push_thunk(&mut out, import.index);
            out.push_str("},\n");
        }
        let _ = writeln!(
            out,
            "}};\n\n}}  // namespace\n\nconst Pg6ImportThunk* const {thunks} = kThunks;"
        );
    }
    let _ = writeln!(out, "const std::size_t {count} = {};", sorted.len());
    let _ = write!(
        out,
        "
const Pg6ImportThunk* {find}(uint32_t slot_rva) {{
    std::size_t lo = 0;
    std::size_t hi = {count};
    while (lo < hi) {{
        const std::size_t mid = lo + (hi - lo) / 2;
        if ({thunks}[mid].slot_rva < slot_rva) {{
            lo = mid + 1;
        }} else {{
            hi = mid;
        }}
    }}
    if (lo < {count} && {thunks}[lo].slot_rva == slot_rva) {{
        return &{thunks}[lo];
    }}
    return nullptr;
}}
"
    );
    out
}

fn render_manifest(plan: &BridgePlan, catalogue: &Catalogue, names: Names<'_>) -> String {
    let mut out = String::with_capacity(1024 + plan.imports.len() * 192);
    out.push_str("{\n  \"format\": \"playgta6-import-bridge\",\n  \"version\": 1,\n");
    if let Some(ns) = names.ns {
        out.push_str("  \"namespace\": ");
        push_json_str(&mut out, ns);
        out.push_str(",\n");
    }
    let _ = writeln!(
        out,
        "  \"catalogue\": {{\"headers\": {}, \"shims\": {}}},",
        catalogue.header_count,
        catalogue.len()
    );
    let _ = write!(
        out,
        "  \"summary\": {{\"imports\": {}, \"bound\": {}, \"unresolved\": {}",
        plan.imports.len(),
        plan.bound_count(),
        plan.unresolved_count()
    );
    if names.ns.is_some() {
        let _ = write!(out, ", \"guest\": {}", plan.guest_count());
    }
    out.push_str("},\n  \"dlls\": [");
    let dlls = plan.coverage_by_dll();
    for (i, (dll, bound, unresolved)) in dlls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"dll\": ");
        push_json_str(&mut out, dll);
        let _ = write!(out, ", \"bound\": {bound}, \"unresolved\": {unresolved}}}");
    }
    out.push_str(if dlls.is_empty() { "],\n" } else { "\n  ],\n" });
    out.push_str("  \"imports\": [");
    for (i, import) in plan.imports.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\n    {{\"index\": {}, \"dll\": ", import.index);
        push_json_str(&mut out, &import.dll);
        out.push_str(", \"name\": ");
        match &import.symbol {
            ImportedSymbol::ByName { name, .. } => {
                push_json_str(&mut out, name);
                out.push_str(", \"ordinal\": null");
            }
            ImportedSymbol::ByOrdinal { ordinal } => {
                let _ = write!(out, "null, \"ordinal\": {ordinal}");
            }
        }
        out.push_str(", \"slot_rva\": ");
        match import.slot_rva {
            Some(s) => {
                let _ = write!(out, "\"0x{s:x}\"");
            }
            None => out.push_str("null"),
        }
        let _ = write!(out, ", \"delay_load\": {}, \"thunk\": ", import.delay_load);
        if import.tabled() {
            out.push('"');
            names.push_thunk(&mut out, import.index);
            out.push('"');
        } else {
            out.push_str("null");
        }
        out.push_str(", ");
        if let Some(target) = &import.guest {
            out.push_str("\"status\": \"guest\", \"module\": ");
            push_json_str(&mut out, &target.module);
            let _ = write!(out, ", \"target\": \"0x{:x}\"}}", target.va);
            continue;
        }
        match &import.resolution {
            Resolution::Bound { shim } => {
                let decl = catalogue.get(shim);
                out.push_str("\"status\": \"bound\", \"shim\": ");
                push_json_str(&mut out, shim);
                out.push_str(", \"header\": ");
                match decl {
                    Some(d) => push_json_str(&mut out, &d.include),
                    None => out.push_str("null"),
                }
                out.push_str(", \"params\": [");
                if let Some(d) = decl {
                    for (pi, p) in d.params.iter().enumerate() {
                        if pi > 0 {
                            out.push_str(", ");
                        }
                        push_json_str(&mut out, p.kind.as_str());
                    }
                }
                out.push_str("], \"ret\": ");
                push_json_str(&mut out, decl.map_or("unknown", |d| d.ret.kind.as_str()));
                out.push('}');
            }
            Resolution::Unresolved(why) => {
                out.push_str("\"status\": \"unresolved\", \"reason\": ");
                push_json_str(&mut out, why.code());
                out.push_str(", \"detail\": ");
                push_json_str(&mut out, &why.describe());
                out.push_str(", \"recorded\": ");
                match why.recorded() {
                    Some(r) => push_json_str(&mut out, &r),
                    None => out.push_str("null"),
                }
                out.push('}');
            }
        }
    }
    out.push_str(if plan.imports.is_empty() {
        "]\n}\n"
    } else {
        "\n  ]\n}\n"
    });
    out
}

/// Plain-text coverage summary (DLL and symbol names only).
pub fn render_coverage(plan: &BridgePlan, catalogue: &Catalogue) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Import bridge: {} imports, {} bound, {} unresolved ({} shims from {} headers)",
        plan.imports.len(),
        plan.bound_count(),
        plan.unresolved_count(),
        catalogue.len(),
        catalogue.header_count
    );
    let dlls = plan.coverage_by_dll();
    let width = dlls
        .iter()
        .map(|(d, _, _)| d.len())
        .max()
        .unwrap_or(3)
        .max(3);
    let _ = writeln!(
        out,
        "  {:<width$}  {:>5}  {:>10}",
        "DLL", "bound", "unresolved"
    );
    for (dll, bound, unresolved) in &dlls {
        let _ = writeln!(out, "  {dll:<width$}  {bound:>5}  {unresolved:>10}");
    }
    let unresolved: Vec<&ImportBinding> = plan
        .imports
        .iter()
        .filter(|i| i.guest.is_none() && i.bound_shim().is_none())
        .collect();
    if !unresolved.is_empty() {
        out.push_str("Unresolved:\n");
        for import in unresolved {
            if let Resolution::Unresolved(why) = &import.resolution {
                let _ = writeln!(out, "  {}: {}", import.label(), why.describe());
            }
        }
    }
    for note in &catalogue.diagnostics {
        let _ = writeln!(out, "Note: {note}");
    }
    out
}
