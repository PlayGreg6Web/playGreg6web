//! Import-to-shim resolution, audit enforcement, and bridge planning.

use std::collections::BTreeMap;

use crate::pe::{ImportedSymbol, Pe64};

use super::PREFIX_GTHUNK;
use super::catalogue::{Catalogue, ShimDecl, TypeKind};
#[cfg(test)]
use super::render::Names;
use super::tables::{
    self, ExportEntry, NameRule, SHIM_FAMILIES, ShimFamily, Verdict, shim_families_for_dll,
};

/// DLL identity: ASCII-lowercased with an optional `.dll` suffix removed.
pub(super) fn dll_key(dll: &str) -> String {
    let lower = dll.to_ascii_lowercase();
    match lower.strip_suffix(".dll") {
        Some(stem) => stem.to_string(),
        None => lower,
    }
}

/// First (highest-priority) shim family prefix for an imported DLL, or `None` when the runtime
/// has no family for it ([`shim_families_for_dll`] lists all of them).
pub fn shim_prefix_for_dll(dll: &str) -> Option<&'static str> {
    shim_families_for_dll(dll).first().copied()
}

/// Matching key: ASCII-lowercased with underscores removed (`CreateFileW` and `create_file_w`
/// both give `createfilew`).
pub fn name_key(name: &str) -> String {
    name.chars()
        .filter(|&c| c != '_')
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Why an import has no shim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unresolved {
    /// The DLL maps to no shim family.
    UnknownDll,
    /// Imported by ordinal: there is no name to bind.
    ByOrdinal,
    /// The family has no shim with a matching name.
    NoShim { prefix: &'static str },
    /// Several shims match the name.
    Ambiguous { candidates: Vec<String> },
    /// The matching shim's signature cannot be marshaled from guest state.
    Unmarshalable { shim: String, reason: String },
    /// The shim's audit (`PG6_SHIM_AUDIT`) says it must not be called from recompiled code.
    Denied { shim: String, reason: String },
    /// The shim belongs to an audited family and is not audited yet (`note` is the `pending`
    /// row's note, `None` when the shim has no audit row at all).
    PendingAudit { shim: String, note: Option<String> },
    /// No shim, with a recorded reason (`PG6_IMPORT_GAPS`); `code`/`detail` say why it failed.
    Gap {
        code: &'static str,
        detail: String,
        reason: String,
    },
}

impl Unresolved {
    /// Stable machine-readable code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnknownDll => "unknown_dll",
            Self::ByOrdinal => "ordinal",
            Self::NoShim { .. } => "no_shim",
            Self::Ambiguous { .. } => "ambiguous",
            Self::Unmarshalable { .. } => "unmarshalable",
            Self::Denied { .. } => "denied",
            Self::PendingAudit { .. } => "pending_audit",
            Self::Gap { code, .. } => code,
        }
    }

    /// Human-readable explanation.
    pub fn describe(&self) -> String {
        match self {
            Self::UnknownDll => "no runtime shim family for this DLL".to_string(),
            Self::ByOrdinal => {
                "imported by ordinal; no runtime export table declares this ordinal".to_string()
            }
            Self::NoShim { prefix } => format!("no {prefix}* shim with a matching name"),
            Self::Ambiguous { candidates } => {
                format!("ambiguous shims: {}", candidates.join(", "))
            }
            Self::Unmarshalable { shim, reason } => format!("{shim}: {reason}"),
            Self::Denied { shim, reason } => format!("{shim}: denied by the shim audit: {reason}"),
            Self::PendingAudit { shim, note } => match note {
                Some(note) if !note.is_empty() => format!("{shim}: pending audit: {note}"),
                Some(_) => format!("{shim}: pending audit"),
                None => format!("{shim}: no PG6_SHIM_AUDIT row (unaudited shims never bind)"),
            },
            Self::Gap { detail, reason, .. } => format!("{detail}; recorded gap: {reason}"),
        }
    }

    /// The explicitly recorded reason this import stays unbound: an audit verdict (`deny` or a
    /// `pending` row), the shim's signature, or a `PG6_IMPORT_GAPS` row. `None` means nobody
    /// decided it (no shim and no gap row, an ambiguity, or a shim without an audit row).
    pub fn recorded(&self) -> Option<String> {
        match self {
            Self::Denied { reason, .. } => Some(format!("denied: {reason}")),
            Self::PendingAudit {
                note: Some(note), ..
            } => Some(if note.is_empty() {
                "pending audit".to_string()
            } else {
                format!("pending audit: {note}")
            }),
            Self::Unmarshalable { reason, .. } => Some(format!("unmarshalable: {reason}")),
            Self::Gap { reason, .. } => Some(format!("gap: {reason}")),
            _ => None,
        }
    }
}

/// Outcome of resolving one import.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    Bound { shim: String },
    Unresolved(Unresolved),
}

/// The export of another guest module an import is bound to by a program build
/// (`pipeline::program`): the IAT slot is pre-filled with `va` in the guest image, so the import
/// needs no thunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestTarget {
    /// Build module name of the exporting guest module.
    pub module: String,
    /// Guest VA of the exported function or data.
    pub va: u64,
}

/// One import with its IAT slot and binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportBinding {
    /// Position in the plan; the thunk is `pg6_import_<index>`.
    pub index: usize,
    pub dll: String,
    pub symbol: ImportedSymbol,
    /// RVA of the 8-byte IAT slot, `None` when the descriptor has no IAT.
    pub slot_rva: Option<u32>,
    pub delay_load: bool,
    /// Host shim binding (meaningless while `guest` is set).
    pub resolution: Resolution,
    /// Set when a program build binds the import to another guest module; such an import gets
    /// no thunk and no slot table entry and counts as neither bound nor unresolved.
    pub guest: Option<GuestTarget>,
}

impl ImportBinding {
    /// `DLL!name` or `DLL!#ordinal`.
    pub fn label(&self) -> String {
        match &self.symbol {
            ImportedSymbol::ByName { name, .. } => format!("{}!{name}", self.dll),
            ImportedSymbol::ByOrdinal { ordinal } => format!("{}!#{ordinal}", self.dll),
        }
    }

    pub fn bound_shim(&self) -> Option<&str> {
        match &self.resolution {
            Resolution::Bound { shim } => Some(shim),
            Resolution::Unresolved(_) => None,
        }
    }

    #[cfg(test)]
    pub(super) fn thunk_name(&self) -> String {
        Names::default().thunk(self.index)
    }

    /// Bound to a host shim (and not to a guest module).
    pub(super) fn host_bound(&self) -> bool {
        self.guest.is_none() && self.bound_shim().is_some()
    }

    /// Gets a thunk and a slot table entry.
    pub(super) fn tabled(&self) -> bool {
        self.slot_rva.is_some() && self.guest.is_none()
    }
}

/// Bindings for every import of an image: normal imports first, then delay-load imports, each
/// in table order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgePlan {
    pub imports: Vec<ImportBinding>,
}

impl BridgePlan {
    pub fn bound_count(&self) -> usize {
        self.imports.iter().filter(|b| b.host_bound()).count()
    }

    pub fn unresolved_count(&self) -> usize {
        self.imports.len() - self.bound_count() - self.guest_count()
    }

    /// Imports bound to another guest module ([`ImportBinding::guest`]).
    pub fn guest_count(&self) -> usize {
        self.imports.iter().filter(|b| b.guest.is_some()).count()
    }

    /// Binds the import whose IAT slot is at `slot_rva` to a guest module's export. Returns
    /// false when no import uses that slot.
    pub fn bind_guest(&mut self, slot_rva: u32, target: GuestTarget) -> bool {
        match self
            .imports
            .iter_mut()
            .find(|b| b.slot_rva == Some(slot_rva))
        {
            Some(import) => {
                import.guest = Some(target);
                true
            }
            None => false,
        }
    }

    /// Per-DLL `(dll, bound, unresolved)` over the imports not bound to a guest module, sorted.
    /// Spellings of one DLL (case, `.dll` suffix) are merged under the first spelling seen.
    pub fn coverage_by_dll(&self) -> Vec<(String, usize, usize)> {
        let mut by_dll: BTreeMap<String, (String, usize, usize)> = BTreeMap::new();
        for import in self.imports.iter().filter(|i| i.guest.is_none()) {
            let entry = by_dll
                .entry(dll_key(&import.dll))
                .or_insert_with(|| (import.dll.clone(), 0, 0));
            if import.bound_shim().is_some() {
                entry.1 += 1;
            } else {
                entry.2 += 1;
            }
        }
        by_dll.into_values().collect()
    }
}

/// Shim lookup: export tables, name keys and guest-state thunks.
pub(super) struct ShimIndex<'a> {
    catalogue: &'a Catalogue,
    /// `(family prefix, name key)` -> shims, for [`NameRule::TablesThenKey`] families.
    by_key: BTreeMap<(&'static str, String), Vec<&'a ShimDecl>>,
    /// Guest-state thunks by name key (only `void (void*)` declarations).
    gthunks: BTreeMap<String, Vec<&'a ShimDecl>>,
    /// Export name -> table entries whose symbol is declared.
    by_name: BTreeMap<&'a str, Vec<&'a ExportEntry>>,
}

impl<'a> ShimIndex<'a> {
    pub(super) fn new(catalogue: &'a Catalogue) -> Self {
        let mut by_key: BTreeMap<(&'static str, String), Vec<&'a ShimDecl>> = BTreeMap::new();
        for family in SHIM_FAMILIES
            .iter()
            .filter(|f| f.rule == NameRule::TablesThenKey)
        {
            let prefix = family.prefix;
            for shim in catalogue.family(prefix) {
                by_key
                    .entry((prefix, name_key(&shim.name[prefix.len()..])))
                    .or_default()
                    .push(shim);
            }
        }
        let mut gthunks: BTreeMap<String, Vec<&'a ShimDecl>> = BTreeMap::new();
        for shim in catalogue
            .family(PREFIX_GTHUNK)
            .filter(|s| is_guest_state_thunk(s))
        {
            gthunks
                .entry(name_key(&shim.name[PREFIX_GTHUNK.len()..]))
                .or_default()
                .push(shim);
        }
        let mut by_name: BTreeMap<&'a str, Vec<&'a ExportEntry>> = BTreeMap::new();
        for entry in &catalogue.exports {
            if catalogue.get(&entry.symbol).is_some() {
                by_name.entry(entry.name.as_str()).or_default().push(entry);
            }
        }
        Self {
            catalogue,
            by_key,
            gthunks,
            by_name,
        }
    }

    /// Distinct declared symbols the export tables register for `name` whose symbol satisfies
    /// `accept`: those registered under `dll` itself when there are any, else all of them.
    fn table_symbols(&self, dll: &str, name: &str, accept: impl Fn(&str) -> bool) -> Vec<&'a str> {
        let Some(entries) = self.by_name.get(name) else {
            return Vec::new();
        };
        let key = dll_key(dll);
        let matching: Vec<&ExportEntry> = entries
            .iter()
            .copied()
            .filter(|e| accept(&e.symbol))
            .collect();
        let same_dll: Vec<&ExportEntry> = matching
            .iter()
            .copied()
            .filter(|e| dll_key(&e.dll) == key)
            .collect();
        let chosen = if same_dll.is_empty() {
            matching
        } else {
            same_dll
        };
        let mut symbols: Vec<&'a str> = chosen.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        symbols.dedup();
        symbols
    }

    pub(super) fn resolve(&self, dll: &str, symbol: &ImportedSymbol) -> Resolution {
        match self.resolve_inner(dll, symbol) {
            Resolution::Unresolved(why) if why.recorded().is_none() => {
                match self.catalogue.gap_for(dll, symbol) {
                    Some(gap) => Resolution::Unresolved(Unresolved::Gap {
                        code: why.code(),
                        detail: why.describe(),
                        reason: gap.reason.clone(),
                    }),
                    None => Resolution::Unresolved(why),
                }
            }
            other => other,
        }
    }

    fn resolve_inner(&self, dll: &str, symbol: &ImportedSymbol) -> Resolution {
        let families = shim_families_for_dll(dll);
        let name: Option<&str> = match symbol {
            ImportedSymbol::ByName { name, .. } => Some(name),
            ImportedSymbol::ByOrdinal { ordinal } => {
                self.catalogue.ordinal_import_name(dll, *ordinal)
            }
        };
        // A table entry registering a guest-state thunk under exactly this DLL and name.
        if let Some(name) = name {
            let key = dll_key(dll);
            let mut exact: Vec<&str> = self
                .by_name
                .get(name)
                .into_iter()
                .flatten()
                .filter(|e| dll_key(&e.dll) == key)
                .filter(|e| {
                    self.catalogue
                        .get(&e.symbol)
                        .is_some_and(is_guest_state_thunk)
                })
                .map(|e| e.symbol.as_str())
                .collect();
            exact.sort_unstable();
            exact.dedup();
            if let [gthunk] = exact.as_slice() {
                return Resolution::Bound {
                    shim: (*gthunk).to_string(),
                };
            }
        }
        if families.is_empty() {
            return Resolution::Unresolved(Unresolved::UnknownDll);
        }
        let Some(name) = name else {
            return Resolution::Unresolved(Unresolved::ByOrdinal);
        };
        match self.gthunks.get(&name_key(name)).map(Vec::as_slice) {
            None | Some([]) => {}
            Some([gthunk]) => {
                return Resolution::Bound {
                    shim: gthunk.name.clone(),
                };
            }
            // Names that differ only in underscores (`exit` / `_exit`): the thunk whose name
            // after the prefix is exactly the import name.
            Some(many) => {
                return match many.iter().find(|s| &s.name[PREFIX_GTHUNK.len()..] == name) {
                    Some(gthunk) => Resolution::Bound {
                        shim: gthunk.name.clone(),
                    },
                    None => Resolution::Unresolved(Unresolved::Ambiguous {
                        candidates: many.iter().map(|s| s.name.clone()).collect(),
                    }),
                };
            }
        }
        // The families in priority order: the first one with a bindable shim wins; when none
        // has one, the first family's reason is reported.
        let mut first_failure: Option<Unresolved> = None;
        for &prefix in families {
            let Some(fam) = tables::family(prefix) else {
                continue;
            };
            let mut candidates: Vec<&'a str> =
                self.table_symbols(dll, name, |s| s.starts_with(prefix));
            if candidates.is_empty() && fam.rule == NameRule::TablesThenKey {
                candidates = self
                    .by_key
                    .get(&(prefix, name_key(name)))
                    .map(|v| v.iter().map(|s| s.name.as_str()).collect())
                    .unwrap_or_default();
            }
            let outcome = match candidates.as_slice() {
                [] => continue,
                [shim] => self.check(fam, shim),
                many => Err(Unresolved::Ambiguous {
                    candidates: many.iter().map(|s| (*s).to_string()).collect(),
                }),
            };
            match outcome {
                Ok(shim) => return Resolution::Bound { shim },
                Err(why) => {
                    first_failure.get_or_insert(why);
                }
            }
        }
        Resolution::Unresolved(first_failure.unwrap_or(Unresolved::NoShim {
            prefix: families[0],
        }))
    }

    /// Whether `shim` of `family` may bind: marshalable and, for audited families, audited `ok`.
    fn check(&self, family: &ShimFamily, shim: &str) -> Result<String, Unresolved> {
        let Some(decl) = self.catalogue.get(shim) else {
            return Err(Unresolved::NoShim {
                prefix: family.prefix,
            });
        };
        if let Some(reason) = decl.unsupported_reason() {
            return Err(Unresolved::Unmarshalable {
                shim: shim.to_string(),
                reason,
            });
        }
        if family.audited {
            match self.catalogue.audit.get(shim) {
                Some(row) if row.verdict == Verdict::Ok => {}
                Some(row) if row.verdict == Verdict::Deny => {
                    return Err(Unresolved::Denied {
                        shim: shim.to_string(),
                        reason: row.note.clone(),
                    });
                }
                row => {
                    return Err(Unresolved::PendingAudit {
                        shim: shim.to_string(),
                        note: row.map(|r| r.note.clone()),
                    });
                }
            }
        }
        Ok(shim.to_string())
    }
}

/// `void pg6_gthunk_<name>(void* state)`: a complete import thunk written by the runtime.
pub(super) fn is_guest_state_thunk(decl: &ShimDecl) -> bool {
    decl.name.starts_with(PREFIX_GTHUNK)
        && !decl.variadic
        && decl.ret.kind == TypeKind::Void
        && decl.params.len() == 1
        && decl.params[0].kind == TypeKind::Ptr
}

/// Resolve every import and delay-load import of `pe` against `catalogue`.
pub fn plan_bridge(pe: &Pe64, catalogue: &Catalogue) -> BridgePlan {
    let index = ShimIndex::new(catalogue);
    let normal = pe
        .imports
        .iter()
        .map(|m| (m.dll_name.as_str(), m.iat_rva, false, m.symbols.as_slice()));
    let delayed = pe
        .delay_imports
        .iter()
        .map(|m| (m.dll_name.as_str(), m.iat_rva, true, m.symbols.as_slice()));
    let mut imports = Vec::new();
    for (dll, iat_rva, delay_load, symbols) in normal.chain(delayed) {
        for (i, symbol) in symbols.iter().enumerate() {
            let slot_rva = (iat_rva != 0)
                .then(|| {
                    u32::try_from(i * 8)
                        .ok()
                        .and_then(|o| iat_rva.checked_add(o))
                })
                .flatten();
            imports.push(ImportBinding {
                index: imports.len(),
                dll: dll.to_string(),
                symbol: symbol.clone(),
                slot_rva,
                delay_load,
                resolution: index.resolve(dll, symbol),
                guest: None,
            });
        }
    }
    BridgePlan { imports }
}

/// Resolve an import list without a PE (e.g. [`parse_import_list`] of
/// `docs/imports_required.md`): every import gets no IAT slot, so the rendered bridge has no
/// thunks and the manifest lists each import with its binding.
pub fn plan_import_list(imports: &[(String, ImportedSymbol)], catalogue: &Catalogue) -> BridgePlan {
    let index = ShimIndex::new(catalogue);
    let imports = imports
        .iter()
        .enumerate()
        .map(|(i, (dll, symbol))| ImportBinding {
            index: i,
            dll: dll.clone(),
            symbol: symbol.clone(),
            slot_rva: None,
            delay_load: false,
            resolution: index.resolve(dll, symbol),
            guest: None,
        })
        .collect();
    BridgePlan { imports }
}

/// Resolves `(dll, symbol)` pairs against a catalogue the way [`plan_bridge`] does, e.g. for an
/// import whose guest export forwards to a runtime DLL.
pub struct ShimResolver<'a> {
    index: ShimIndex<'a>,
}

impl<'a> ShimResolver<'a> {
    pub fn new(catalogue: &'a Catalogue) -> Self {
        Self {
            index: ShimIndex::new(catalogue),
        }
    }

    pub fn resolve(&self, dll: &str, symbol: &ImportedSymbol) -> Resolution {
        self.index.resolve(dll, symbol)
    }
}
