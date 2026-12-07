//! RT arena `address_sources` reflection types, JSON serialization/parsing, and validation.
//!
//! Wire format matches `runtime/gpu/stage_reflection.cpp` (`"address_sources"` array on a stage)
//! and `runtime/gpu/rt_residency.h` (`playgta6::gpu::rt_residency::AddressSource`) identically:
//! ```json
//! "address_sources": [
//!   {"kind": "root_param",     "index": 3, "extent": 65536},
//!   {"kind": "root_constants", "index": 0, "dword": 2, "bvh_root": true},
//!   {"kind": "user_data",      "index": 4, "bvh_root": true}
//! ]
//! ```

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::sidecar::SidecarJson;

/// Maximum `address_sources` entries accepted per stage (matching `kMaxAddressSources` in
/// `runtime/gpu/prewarm_pipeline_desc.cpp`).
pub const MAX_RT_ADDRESS_SOURCES: usize = 256;

/// Wire kind of an RT address source (`runtime/gpu/rt_residency.h` `SourceKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RtAddressSourceKind {
    /// 64-bit GPU VA bound at compute root parameter `index`.
    RootParam,
    /// 64-bit GPU VA stored at `(dword, dword + 1)` of root-constants parameter `index`.
    RootConstants,
    /// Console user-data SGPR index (`index`, `index + 1` for 64-bit VA or descriptor table at `index`).
    UserData,
}

impl RtAddressSourceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RootParam => "root_param",
            Self::RootConstants => "root_constants",
            Self::UserData => "user_data",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "root_param" => Some(Self::RootParam),
            "root_constants" => Some(Self::RootConstants),
            "user_data" => Some(Self::UserData),
            _ => None,
        }
    }
}

/// One reflected RT address source entry (`runtime/gpu/rt_residency.h` `AddressSource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RtAddressSource {
    pub kind: RtAddressSourceKind,
    pub index: u32,
    /// Dword offset within root constants (`RootConstants` only; `0` otherwise).
    pub dword: u32,
    /// Resident byte extent starting at the address (`>= 1`; `1` = page containing the address).
    pub extent: u64,
    /// When `true`, the runtime walks the BVH header and any TLAS -> BLAS instances at this address.
    pub bvh_root: bool,
}

impl RtAddressSource {
    /// Construct a `"user_data"` address source for console user-data SGPR `index`.
    #[inline]
    pub const fn user_data(index: u32, bvh_root: bool) -> Self {
        Self {
            kind: RtAddressSourceKind::UserData,
            index,
            dword: 0,
            extent: 1,
            bvh_root,
        }
    }

    /// Construct a `"root_param"` address source for root parameter `index`.
    #[inline]
    pub const fn root_param(index: u32, extent: u64, bvh_root: bool) -> Self {
        Self {
            kind: RtAddressSourceKind::RootParam,
            index,
            dword: 0,
            extent: if extent == 0 { 1 } else { extent },
            bvh_root,
        }
    }

    /// Construct a `"root_constants"` address source at `(index, dword)`.
    #[inline]
    pub const fn root_constants(index: u32, dword: u32, bvh_root: bool) -> Self {
        Self {
            kind: RtAddressSourceKind::RootConstants,
            index,
            dword,
            extent: 1,
            bvh_root,
        }
    }

    /// Append this record as a compact JSON object matching `stage_reflection.cpp`.
    pub fn write_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"kind\": \"{}\", \"index\": {}",
            self.kind.as_str(),
            self.index
        );
        if self.kind == RtAddressSourceKind::RootConstants || self.dword != 0 {
            let _ = write!(out, ", \"dword\": {}", self.dword);
        }
        if self.extent > 1 {
            let _ = write!(out, ", \"extent\": {}", self.extent);
        }
        if self.bvh_root {
            out.push_str(", \"bvh_root\": true");
        }
        out.push('}');
    }
}

/// Deduplicate and canonically sort RT address sources by `(kind, index, dword)`.
///
/// Duplicate entries targeting the same `(kind, index, dword)` merge conservatively:
/// `bvh_root` is OR'd (so BVH root walking wins over plain page residency) and `extent`
/// takes the maximum (clamped to `>= 1`).
pub fn dedup_and_sort_address_sources(sources: &mut Vec<RtAddressSource>) {
    if sources.is_empty() {
        return;
    }
    let mut merged: BTreeMap<(RtAddressSourceKind, u32, u32), (u64, bool)> = BTreeMap::new();
    for s in sources.drain(..) {
        let dword = if s.kind == RtAddressSourceKind::RootConstants {
            s.dword
        } else {
            0
        };
        let ext = s.extent.max(1);
        merged
            .entry((s.kind, s.index, dword))
            .and_modify(|(cur_ext, cur_bvh)| {
                *cur_ext = (*cur_ext).max(ext);
                *cur_bvh |= s.bvh_root;
            })
            .or_insert((ext, s.bvh_root));
    }
    sources.extend(
        merged
            .into_iter()
            .take(MAX_RT_ADDRESS_SOURCES)
            .map(|((kind, index, dword), (extent, bvh_root))| RtAddressSource {
                kind,
                index,
                dword,
                extent,
                bvh_root,
            }),
    );
}

/// Write a formatted JSON array of [`RtAddressSource`] records.
pub(crate) fn write_address_sources_json(
    out: &mut String,
    sources: &[RtAddressSource],
    indent: &str,
) {
    if sources.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    for (i, src) in sources.iter().enumerate() {
        let _ = write!(out, "{indent}  ");
        src.write_json(out);
        out.push_str(if i + 1 < sources.len() { ",\n" } else { "\n" });
    }
    let _ = write!(out, "{indent}]");
}

/// Parse a sidecar `"address_sources"` JSON array matching `runtime/gpu/stage_reflection.cpp`.
pub(super) fn parse_sidecar_address_sources(
    val: &SidecarJson,
) -> Result<Vec<RtAddressSource>, String> {
    let items = val
        .as_array()
        .ok_or_else(|| "address_sources must be an array".to_string())?;
    if items.len() > MAX_RT_ADDRESS_SOURCES {
        return Err(format!(
            "address_sources count {} exceeds maximum {}",
            items.len(),
            MAX_RT_ADDRESS_SOURCES
        ));
    }
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(format!(
                "address_sources[{idx}]: an address source needs a string kind and a numeric index"
            ));
        }
        let kind_str = item
            .get("kind")
            .and_then(SidecarJson::as_str)
            .ok_or_else(|| {
                format!(
                    "address_sources[{idx}]: an address source needs a string kind and a numeric index"
                )
            })?;
        let kind = RtAddressSourceKind::parse_str(kind_str).ok_or_else(|| {
            format!("address_sources[{idx}]: unknown address source kind \"{kind_str}\"")
        })?;
        let index = item
            .get("index")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| {
                format!(
                    "address_sources[{idx}]: an address source needs a string kind and a numeric index"
                )
            })?;
        let dword = match item.get("dword") {
            Some(v) => v
                .as_u32()
                .ok_or_else(|| format!("address_sources[{idx}]: invalid u32 \"dword\""))?,
            None => 0,
        };
        let extent = match item.get("extent") {
            Some(v) => v
                .as_u64()
                .filter(|&e| e >= 1)
                .ok_or_else(|| format!("address_sources[{idx}]: invalid u64 \"extent\" (>= 1)"))?,
            None => 1,
        };
        let bvh_root = match item.get("bvh_root") {
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("address_sources[{idx}]: invalid bool \"bvh_root\""))?,
            None => false,
        };
        out.push(RtAddressSource {
            kind,
            index,
            dword,
            extent,
            bvh_root,
        });
    }
    Ok(out)
}

/// Validate a stage's `address_sources` invariants for [`super::StageReflectionSidecar::validate`].
pub(super) fn validate_stage_address_sources(
    hash_hex: &str,
    sources: &[RtAddressSource],
    errors: &mut Vec<String>,
) {
    if sources.len() > MAX_RT_ADDRESS_SOURCES {
        errors.push(format!(
            "stage {hash_hex}: address_sources count {} exceeds maximum {}",
            sources.len(),
            MAX_RT_ADDRESS_SOURCES
        ));
    }
    for (idx, s) in sources.iter().enumerate() {
        if s.extent == 0 {
            errors.push(format!(
                "stage {hash_hex}: address_sources[{idx}] extent must be >= 1"
            ));
        }
        if s.kind != RtAddressSourceKind::RootConstants && s.dword != 0 {
            errors.push(format!(
                "stage {hash_hex}: address_sources[{idx}] kind '{}' cannot set non-zero dword {}",
                s.kind.as_str(),
                s.dword
            ));
        }
    }
}
