//! `--swizzle-hints`: D3D12 SRV `Shader4ComponentMapping` swizzles recorded by the runtime (`#2419`).
//!
//! When a D3D12 SRV uses a non-default `Shader4ComponentMapping` (e.g., `BGRA`, `XXX1`, `000R`),
//! the runtime records each `(stage hash, group, binding)` in `swizzle_hints.json`:
//!
//! ```json
//! {
//!   "version": 1,
//!   "hints": [
//!     { "hash": "0x0123456789abcdef", "stage": "fragment", "group": 0, "binding": 1, "swizzle": "bgra" },
//!     { "hash": "0x0123456789abcdef", "stage": "fragment", "group": 0, "binding": 2, "component_mapping": "0x1a00" }
//!   ]
//! }
//! ```
//!
//! Identity mappings (`"rgba"`, `"0x1688"`, `0`, `5768`) are skipped cleanly so they never trigger
//! a Pass-2 re-translation. Non-identity hints are resolved from Pass-1 `(group, binding)` to
//! their underlying descriptor-table / root-descriptor / resource-heap source and merged into the
//! single Pass-2 re-translation alongside `--sample-type-hints` and `--storage-format-hints`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::binding_pack::canonicalize_source_hint_key;
use crate::dxil_reflect::sanitize_source_path;
use crate::rdna2_to_wgsl::{
    Rdna2WgslOutput, SrvComponentMapping, SrvSwizzleOverrides, WgslBindingSource,
};

use super::json::{JsonParser, JsonValue};
use super::types::Rdna2PackError;

/// Non-identity SRV component mapping swizzles keyed by `stage_hash -> (group, binding)`.
pub type SrvSwizzleHints = BTreeMap<u64, BTreeMap<(u32, u32), SrvComponentMapping>>;

fn parse_hint_mapping(val: &JsonValue) -> Option<SrvComponentMapping> {
    if let Some(s) = val.as_str() {
        return SrvComponentMapping::parse_swizzle_str(s);
    }
    if let Some(n) = val.as_u64() {
        return u32::try_from(n)
            .ok()
            .and_then(SrvComponentMapping::from_d3d12_mapping);
    }
    None
}

/// Parse a `swizzle_hints.json` document.
///
/// Accepts either `"swizzle"` (`"bgra"`, `"xxx1"`, `"000r"`, `"0x160a"`, or integer) or
/// `"component_mapping"` (`"0x160a"`, `5642`, or 4-char swizzle). Identity mappings are skipped
/// cleanly; malformed JSON, invalid hashes/indices, or invalid swizzle codes return an error.
pub fn parse_swizzle_hints_json(text: &str) -> Result<SrvSwizzleHints, Rdna2PackError> {
    let bad = |msg: &str| Rdna2PackError::InvalidSwizzleHints(msg.to_string());
    let root = JsonParser::new(text).parse_root().map_err(|e| bad(&e))?;
    if root.get("version").and_then(JsonValue::as_u64) != Some(1) {
        return Err(bad("expected \"version\": 1"));
    }
    let list = root
        .get("hints")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| bad("expected a \"hints\" array"))?;
    let mut hints = SrvSwizzleHints::new();
    for (i, item) in list.iter().enumerate() {
        let hash = item
            .get("hash")
            .and_then(JsonValue::as_str)
            .and_then(|s| {
                let hex = s
                    .strip_prefix("0x")
                    .or_else(|| s.strip_prefix("0X"))
                    .unwrap_or(s);
                (hex.len() == 16).then(|| u64::from_str_radix(hex, 16).ok())?
            })
            .ok_or_else(|| bad(&format!("hints[{i}].hash must be 16 hex digits")))?;
        let field = |key: &str| {
            item.get(key)
                .and_then(JsonValue::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| bad(&format!("hints[{i}].{key} must be a uint32")))
        };
        let (group, binding) = (field("group")?, field("binding")?);
        let raw_val = item
            .get("swizzle")
            .or_else(|| item.get("component_mapping"))
            .ok_or_else(|| {
                bad(&format!(
                    "hints[{i}] must specify \"swizzle\" or \"component_mapping\""
                ))
            })?;
        let mapping = parse_hint_mapping(raw_val).ok_or_else(|| {
            bad(&format!(
                "hints[{i}] has invalid SRV component mapping swizzle"
            ))
        })?;
        if mapping.is_identity() {
            continue;
        }
        hints
            .entry(hash)
            .or_default()
            .entry((group, binding))
            .or_insert(mapping);
    }
    Ok(hints)
}

/// Read and parse a `--swizzle-hints` file via [`parse_swizzle_hints_json`].
pub fn load_swizzle_hints_file(path: &Path) -> Result<SrvSwizzleHints, Rdna2PackError> {
    let label = sanitize_source_path(path, None);
    let text = fs::read_to_string(path).map_err(|err| {
        Rdna2PackError::Io(format!(
            "failed to read swizzle hints file '{label}': {}",
            err.kind()
        ))
    })?;
    parse_swizzle_hints_json(&text)
}

fn is_swizzlable_texture_kind(kind: &str) -> bool {
    matches!(
        kind,
        "texture"
            | "texture_1d"
            | "texture_2d"
            | "texture_2d_array"
            | "texture_3d"
            | "texture_cube"
            | "texture_cube_array"
            | "texture_multisampled_2d"
            | "texture_depth_2d"
            | "texture_depth_2d_array"
            | "texture_depth_cube"
            | "texture_depth_cube_array"
            | "texture_depth_multisampled_2d"
    )
}

/// Match Pass-1 sampled texture bindings (including `texture_depth_*`, excluding `storage-texture`)
/// against `slots` and return their descriptor-table / source-keyed [`SrvSwizzleOverrides`].
pub(super) fn hinted_swizzle_slots(
    out: &Rdna2WgslOutput,
    slots: &BTreeMap<(u32, u32), SrvComponentMapping>,
) -> SrvSwizzleOverrides {
    let mut matched = SrvSwizzleOverrides::default();
    for b in out
        .bindings
        .iter()
        .filter(|b| is_swizzlable_texture_kind(b.kind) && b.storage_format.is_none())
    {
        let Some(&mapping) = slots.get(&(b.group, b.binding)) else {
            continue;
        };
        if mapping.is_identity() {
            continue;
        }
        let Some(src) = b.source else {
            continue;
        };
        match src {
            WgslBindingSource::Table {
                user_sgpr,
                table_byte_offset,
            } => {
                matched
                    .by_table
                    .insert((user_sgpr, table_byte_offset), mapping);
            }
            WgslBindingSource::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            } => {
                matched
                    .by_table
                    .insert((user_sgpr, table_byte_offset.unwrap_or(0)), mapping);
            }
            other => {
                if let Some(canon) = canonicalize_source_hint_key(other) {
                    matched.by_source.insert(canon, mapping);
                }
            }
        }
    }
    matched
}
