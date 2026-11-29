//! Runtime shim catalogue: header loading, declared C-ABI types, and scanned shim tables.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

use crate::pe::ImportedSymbol;

use super::resolve::dll_key;
use super::scanner::{TypeEnv, scan_scope, tokenize};
use super::tables::{self, AuditEntry, ExportEntry, GapEntry};

/// One runtime header: its `#include` spelling and its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShimHeader {
    /// How generated code includes the header (e.g. `os/win32_kernel.h`).
    pub include: String,
    /// Header source text.
    pub text: String,
}

/// Read a header. The include spelling is the path relative to `include_root` when given and
/// the header lies below it, otherwise `<parent dir>/<file name>` (the runtime's `os/...`,
/// `gpu/...` convention).
pub fn load_shim_header(path: &Path, include_root: Option<&Path>) -> io::Result<ShimHeader> {
    let text = fs::read_to_string(path)?;
    let relative = include_root.and_then(|root| path.strip_prefix(root).ok());
    let parts: Vec<String> = match relative {
        Some(rel) => rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect(),
        None => {
            let mut parts = Vec::new();
            if let Some(dir) = path.parent().and_then(Path::file_name) {
                parts.push(dir.to_string_lossy().into_owned());
            }
            if let Some(name) = path.file_name() {
                parts.push(name.to_string_lossy().into_owned());
            }
            parts
        }
    };
    Ok(ShimHeader {
        include: parts.join("/"),
        text,
    })
}

/// How a C type crosses the guest/host boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TypeKind {
    Void,
    /// Integer, `bool`, character or enum type (passed in a GPR / 8-byte stack slot).
    Int,
    /// Data pointer (a guest address, translated with `pg6_seam_host_ptr`).
    Ptr,
    F32,
    F64,
    /// Host function pointer.
    FnPtr,
    /// Struct, class or union by value.
    Struct,
    /// Anything the scanner could not classify.
    Unknown,
}

impl TypeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Int => "int",
            Self::Ptr => "ptr",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::FnPtr => "fn_ptr",
            Self::Struct => "struct",
            Self::Unknown => "unknown",
        }
    }
}

/// A parameter or return type: its spelling in the header and its kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CType {
    pub spelling: String,
    pub kind: TypeKind,
}

/// One `extern "C"` function declared by a runtime header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShimDecl {
    pub name: String,
    /// Include spelling of the declaring header.
    pub include: String,
    pub ret: CType,
    pub params: Vec<CType>,
    /// Declared parameter names (empty when unnamed), parallel to `params`; they only steer
    /// marshaling (see [`super::param_marshal`]), so redeclarations may differ in them.
    pub param_names: Vec<String>,
    pub variadic: bool,
}

impl ShimDecl {
    /// Why this shim cannot be called from guest state, or `None` when it can.
    pub fn unsupported_reason(&self) -> Option<String> {
        if self.variadic {
            return Some("variadic parameter list".to_string());
        }
        match self.ret.kind {
            TypeKind::Void | TypeKind::Int | TypeKind::Ptr | TypeKind::F32 | TypeKind::F64 => {}
            TypeKind::Struct => {
                return Some(format!("returns `{}` by value", self.ret.spelling));
            }
            TypeKind::FnPtr => {
                return Some(format!(
                    "returns host function pointer `{}`",
                    self.ret.spelling
                ));
            }
            TypeKind::Unknown => {
                return Some(format!("unknown return type `{}`", self.ret.spelling));
            }
        }
        for (i, param) in self.params.iter().enumerate() {
            let why = match param.kind {
                TypeKind::Int | TypeKind::Ptr | TypeKind::F32 | TypeKind::F64 => continue,
                TypeKind::FnPtr => "is a host function pointer (guest callbacks need a trampoline)",
                TypeKind::Struct => "passes a struct by value",
                TypeKind::Void | TypeKind::Unknown => "has an unknown type",
            };
            return Some(format!("parameter {i} `{}` {why}", param.spelling));
        }
        None
    }
}

/// All `extern "C"` functions declared by a set of runtime headers, plus the export tables and
/// audit rows found in the runtime sources scanned with them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Catalogue {
    pub(super) shims: BTreeMap<String, ShimDecl>,
    /// Number of files scanned (headers and sources).
    pub header_count: usize,
    /// Scanner notes (e.g. a function redeclared with a different signature).
    pub diagnostics: Vec<String>,
    /// Export-table registrations ([`tables::scan_tables`]), in scan order.
    pub exports: Vec<ExportEntry>,
    /// `PG6_SHIM_AUDIT` rows by symbol.
    pub audit: BTreeMap<String, AuditEntry>,
    /// `PG6_IMPORT_GAPS` rows.
    pub gaps: Vec<GapEntry>,
}

/// Whether an include spelling names a header (scanned for declarations); any other file (a
/// `.cpp` source) is scanned for export tables only.
fn is_header_file(include: &str) -> bool {
    let lower = include.to_ascii_lowercase();
    lower.ends_with(".h") || lower.ends_with(".hpp") || lower.ends_with(".hh")
}

impl Catalogue {
    /// Scan `headers` (all aliases and type names are collected before any signature is
    /// classified, so declaration order across headers does not matter). The first declaration
    /// of a name wins; conflicting redeclarations are reported in [`Catalogue::diagnostics`].
    /// Every file (header or source) is also scanned for export and audit tables.
    pub fn scan(headers: &[ShimHeader]) -> Self {
        let mut env = TypeEnv::default();
        let mut raw = Vec::new();
        let mut catalogue = Self {
            header_count: headers.len(),
            ..Self::default()
        };
        for (index, header) in headers.iter().enumerate() {
            if is_header_file(&header.include) {
                let tokens = tokenize(&header.text);
                scan_scope(&tokens, false, index, &mut env, &mut raw);
            }
            let found = tables::scan_tables(&header.text, &header.include);
            catalogue.exports.extend(found.exports);
            catalogue.gaps.extend(found.gaps);
            catalogue.diagnostics.extend(found.diagnostics);
            for row in found.audit {
                match catalogue.audit.get(&row.symbol) {
                    Some(existing) => catalogue.diagnostics.push(format!(
                        "audit row for {} repeated in {} (keeping {})",
                        row.symbol, row.source, existing.source
                    )),
                    None => {
                        catalogue.audit.insert(row.symbol.clone(), row);
                    }
                }
            }
        }

        for decl in raw {
            let shim = ShimDecl {
                name: decl.name,
                include: headers[decl.header].include.clone(),
                ret: env.ctype(&decl.ret),
                params: decl.params.iter().map(|p| env.ctype(p)).collect(),
                param_names: decl.param_names,
                variadic: decl.variadic,
            };
            match catalogue.shims.get(&shim.name) {
                Some(existing) => {
                    if existing.ret != shim.ret
                        || existing.params != shim.params
                        || existing.variadic != shim.variadic
                    {
                        catalogue.diagnostics.push(format!(
                            "`{}` redeclared in {} with a different signature (keeping {})",
                            shim.name, shim.include, existing.include
                        ));
                    }
                }
                None => {
                    catalogue.shims.insert(shim.name.clone(), shim);
                }
            }
        }
        catalogue
    }

    /// Number of declared `extern "C"` functions.
    pub fn len(&self) -> usize {
        self.shims.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shims.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&ShimDecl> {
        self.shims.get(name)
    }

    /// Declarations sorted by name.
    pub fn iter(&self) -> impl Iterator<Item = &ShimDecl> {
        self.shims.values()
    }

    /// Declarations of one shim family (`pg6_win32_`, ...), sorted by name.
    pub fn family<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = &'a ShimDecl> {
        self.shims
            .values()
            .filter(move |s| s.name.starts_with(prefix))
    }

    /// Export name of ordinal `ordinal` of `dll`, from the runtime's export tables (an entry
    /// registering that name under that ordinal, e.g. `export_entry("GameInputCreate", ...,
    /// 1u)` under `GameInput.dll`). `None` when no table declares the ordinal or two tables
    /// disagree. Ordinal imports resolve under this name.
    pub fn ordinal_import_name(&self, dll: &str, ordinal: u16) -> Option<&str> {
        let key = dll_key(dll);
        let mut names = self
            .exports
            .iter()
            .filter(|e| e.ordinal == Some(ordinal) && dll_key(&e.dll) == key)
            .map(|e| e.name.as_str());
        let first = names.next()?;
        names.all(|n| n == first).then_some(first)
    }

    /// Recorded gap reason for an import without a shim (`PG6_IMPORT_GAPS`).
    pub fn gap_for(&self, dll: &str, symbol: &ImportedSymbol) -> Option<&GapEntry> {
        self.gaps.iter().find(|g| g.matches(dll, symbol))
    }
}
