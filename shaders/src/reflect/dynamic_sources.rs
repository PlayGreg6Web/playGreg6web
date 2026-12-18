//! Preservation, JSON parsing/rendering, and validation for dynamic sidecar binding sources
//! (`{"index_chain": {...}}` and `{"dyn_heap": "<part>"}`) inside [`StageReflectionSidecar`].
//!
//! Keeps [`SidecarBindingSource`] enum layout unchanged for `disk_cache_codec.rs` while ensuring
//! `StageReflectionSidecar::build`, `render_json`, `parse_json`, `validate`, and census counts
//! round-trip `index_chain` and `dyn_heap` bindings losslessly instead of degrading them to
//! `{"unresolved": "dynamic_offset_unbounded"}` or failing JSON parse.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::pack::write_json_string;
use crate::rdna2_to_wgsl::WgslBindingSource;

use super::sidecar::{SidecarBinding, SidecarBindingKind, SidecarBindingSource, SidecarJson};

/// Runtime-owned `dyn_heap` bind group index (`@group(3)`, matching `stage_reflection.cpp`).
const DYN_HEAP_BIND_GROUP: u32 = 3;

/// Per-binding dynamic sidecar sources keyed by `(stage_hash, group, binding)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct SidecarDynamicSources {
    /// Full source JSON object (`{"index_chain": {...}}`) for per-draw index-chain bindings.
    pub index_chains: BTreeMap<(u64, u32, u32), String>,
    /// Canonical `dyn_heap` part name (`meta`, `arena`, `ctx`, `arena1`, `arena2`, `arena3`).
    pub dyn_heap_parts: BTreeMap<(u64, u32, u32), &'static str>,
}

impl SidecarDynamicSources {
    pub fn record_wgsl_source(&mut self, hash: u64, group: u32, binding: u32, src: WgslBindingSource) {
        match src {
            WgslBindingSource::IndexChain(raw_json) => {
                self.index_chains.insert((hash, group, binding), raw_json.to_string());
            }
            WgslBindingSource::DynHeap(part) => {
                self.dyn_heap_parts.insert((hash, group, binding), part.as_str());
            }
            _ => {}
        }
    }

    pub fn remove_stage(&mut self, hash: u64) {
        self.index_chains.retain(|&(h, _, _), _| h != hash);
        self.dyn_heap_parts.retain(|&(h, _, _), _| h != hash);
    }

    pub fn has_any(&self, hash: u64, group: u32, binding: u32) -> bool {
        let key = (hash, group, binding);
        self.index_chains.contains_key(&key) || self.dyn_heap_parts.contains_key(&key)
    }

    pub fn index_chain(&self, hash: u64, group: u32, binding: u32) -> Option<&str> {
        self.index_chains.get(&(hash, group, binding)).map(String::as_str)
    }

    pub fn dyn_heap_part(&self, hash: u64, group: u32, binding: u32) -> Option<&'static str> {
        self.dyn_heap_parts.get(&(hash, group, binding)).copied()
    }

    pub fn write_override_source(&self, hash: u64, group: u32, binding: u32, out: &mut String) -> bool {
        let key = (hash, group, binding);
        if let Some(chain_json) = self.index_chains.get(&key) {
            out.push_str(chain_json);
            return true;
        }
        if let Some(part) = self.dyn_heap_parts.get(&key) {
            let _ = write!(out, "{{\"dyn_heap\": \"{part}\"}}");
            return true;
        }
        false
    }

    pub fn validate_stage(
        &self,
        hash: u64,
        hash_hex: &str,
        bindings: &[SidecarBinding],
        errors: &mut Vec<String>,
    ) {
        for b in bindings {
            let key = (hash, b.group, b.binding);
            if self.index_chains.contains_key(&key)
                && !matches!(
                    b.kind,
                    SidecarBindingKind::Texture
                        | SidecarBindingKind::Sampler
                        | SidecarBindingKind::ComparisonSampler
                )
            {
                errors.push(format!(
                    "stage {hash_hex}: index_chain @group({}) @binding({}) must be texture or sampler, got {}",
                    b.group,
                    b.binding,
                    b.kind.as_str()
                ));
            }
            if let Some(&part) = self.dyn_heap_parts.get(&key) {
                let expected_kind = if part == "ctx" {
                    SidecarBindingKind::Uniform
                } else {
                    SidecarBindingKind::ReadOnlyStorage
                };
                if b.group != DYN_HEAP_BIND_GROUP || b.kind != expected_kind {
                    errors.push(format!(
                        "stage {hash_hex}: dyn_heap({part}) @group({}) @binding({}) must be @group({DYN_HEAP_BIND_GROUP}) {}, got {}",
                        b.group,
                        b.binding,
                        expected_kind.as_str(),
                        b.kind.as_str()
                    ));
                }
            }
        }
    }
}

pub(super) fn intern_dyn_heap_part(part: &str) -> Option<&'static str> {
    match part {
        "meta" => Some("meta"),
        "arena" => Some("arena"),
        "ctx" => Some("ctx"),
        "arena1" => Some("arena1"),
        "arena2" => Some("arena2"),
        "arena3" => Some("arena3"),
        _ => None,
    }
}

/// Try parsing `{"index_chain": {...}}` or `{"dyn_heap": "<part>"}` from a sidecar binding source.
pub(super) fn try_parse_dynamic_source(
    val: &SidecarJson,
    hash: u64,
    group: u32,
    binding: u32,
    out_dyn: &mut SidecarDynamicSources,
) -> Option<Result<SidecarBindingSource, String>> {
    if let Some(chain_val) = val.get("index_chain") {
        if val.as_object().map(|o| o.len()) != Some(1) {
            return Some(Err("\"index_chain\" source must stand alone".to_string()));
        }
        if chain_val.as_object().is_none() {
            return Some(Err("\"index_chain\" must be a JSON object".to_string()));
        }
        if chain_val.get("version").and_then(SidecarJson::as_u32) != Some(1) {
            return Some(Err("\"index_chain.version\" must be 1".to_string()));
        }
        match chain_val.get("heap").and_then(SidecarJson::as_str) {
            Some("resource" | "sampler") => {}
            _ => return Some(Err("\"index_chain.heap\" must be \"resource\" or \"sampler\"".to_string())),
        }
        match chain_val.get("ops").and_then(SidecarJson::as_array) {
            Some(ops) if !ops.is_empty() => {}
            _ => return Some(Err("\"index_chain.ops\" must be a non-empty array".to_string())),
        }
        let mut rendered = String::new();
        render_sidecar_json(val, &mut rendered);
        out_dyn.index_chains.insert((hash, group, binding), rendered);
        return Some(Ok(SidecarBindingSource::Unresolved {
            reason: Some("dynamic_offset_unbounded".to_string()),
        }));
    }
    if let Some(part_val) = val.get("dyn_heap") {
        if val.as_object().map(|o| o.len()) != Some(1) {
            return Some(Err("\"dyn_heap\" source must stand alone".to_string()));
        }
        let Some(part_str) = part_val.as_str() else {
            return Some(Err("\"dyn_heap\" must be a string".to_string()));
        };
        let Some(part) = intern_dyn_heap_part(part_str) else {
            return Some(Err(format!("unknown dyn_heap part '{part_str}'")));
        };
        out_dyn.dyn_heap_parts.insert((hash, group, binding), part);
        return Some(Ok(SidecarBindingSource::Unresolved {
            reason: Some("dyn_heap".to_string()),
        }));
    }
    None
}

fn render_sidecar_json(val: &SidecarJson, out: &mut String) {
    match val {
        SidecarJson::Null => out.push_str("null"),
        SidecarJson::Bool(true) => out.push_str("true"),
        SidecarJson::Bool(false) => out.push_str("false"),
        SidecarJson::Number(raw) => out.push_str(raw),
        SidecarJson::String(s) => write_json_string(out, s),
        SidecarJson::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                render_sidecar_json(item, out);
            }
            out.push(']');
        }
        SidecarJson::Object(entries) => {
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json_string(out, k);
                out.push_str(": ");
                render_sidecar_json(v, out);
            }
            out.push('}');
        }
    }
}
