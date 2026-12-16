//! Structured-buffer runtime `V#.STRIDE` table reflection (`pg6_sbuf_strides`).
//!
//! When an RDNA2 shader executes `idxen` `MUBUF`/`MTBUF` instructions on storage buffers, hardware
//! computes `vindex * V#.STRIDE + ...`. Static field-offset heuristics cannot recover `V#.STRIDE`
//! when a shader only loads a subset of struct fields (e.g. a single `offset:0` `dwordx3` or
//! 16-byte-padded `dwordx3` rows). This sidecar metadata describes the per-stage `@group(0)`
//! uniform stride table `pg6_sbuf_strides` and maps each 32-bit stride slot `0..N-1` back to the
//! corresponding live `@group(0)` binding or `ro_pack` entry whose runtime `V#.STRIDE` populates it.

use std::fmt::Write as _;

use super::sidecar::{SidecarBinding, SidecarBindingKind, SidecarBindingSource, SidecarJson, StageRoPack};

/// Canonical WGSL global name of the per-stage `V#.STRIDE` uniform table.
pub const SBUF_STRIDE_GLOBAL_NAME: &str = "pg6_sbuf_strides";
/// Maximum number of `u32` stride slots per stage (16 `vec4<u32>` = 256 bytes).
pub const SBUF_STRIDE_MAX_SLOTS: usize = 64;

/// Which resolved binding supplies the runtime `V#.STRIDE` for a slot in `pg6_sbuf_strides`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SbufStrideTarget {
    /// A direct `@group(0) @binding(b)` storage buffer binding.
    Binding(u32),
    /// A read-only storage buffer hoisted into `@group(3) @binding(5)` `ro_pack.entries[slot]`.
    RoPackSlot(u32),
}

/// One entry in [`StageSbufStrides`], mapping `pg6_sbuf_strides.data[slot >> 2][slot & 3]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SbufStrideEntry {
    pub slot: u8,
    pub target: SbufStrideTarget,
}

/// Optional stage-level structured-buffer runtime stride table (`"sbuf_strides"` in `.reflect.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSbufStrides {
    pub group: u32,
    pub binding: u32,
    pub entries: Vec<SbufStrideEntry>,
}

impl StageSbufStrides {
    /// Emit compact deterministic JSON for `"sbuf_strides"`.
    pub fn write_json(&self, out: &mut String, indent: &str) {
        let _ = write!(
            out,
            "{{\n{indent}  \"group\": {},\n{indent}  \"binding\": {},\n{indent}  \"entries\": [",
            self.group, self.binding
        );
        if !self.entries.is_empty() {
            out.push('\n');
            for (i, e) in self.entries.iter().enumerate() {
                match e.target {
                    SbufStrideTarget::Binding(b) => {
                        let _ = write!(out, "{indent}    {{\"slot\": {}, \"binding\": {b}}}", e.slot);
                    }
                    SbufStrideTarget::RoPackSlot(r) => {
                        let _ = write!(out, "{indent}    {{\"slot\": {}, \"ro_pack_slot\": {r}}}", e.slot);
                    }
                }
                if i + 1 < self.entries.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            let _ = write!(out, "{indent}  ]");
        } else {
            out.push(']');
        }
        let _ = write!(out, "\n{indent}}}");
    }
}

pub(super) fn parse_stage_sbuf_strides(val: &SidecarJson) -> Result<StageSbufStrides, String> {
    let group = val
        .get("group")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"group\"".to_string())?;
    let binding = val
        .get("binding")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"binding\"".to_string())?;
    let arr = val
        .get("entries")
        .and_then(SidecarJson::as_array)
        .ok_or_else(|| "missing array \"entries\"".to_string())?;
    let mut entries = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let slot_u32 = item
            .get("slot")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| format!("entries[{idx}]: missing \"slot\""))?;
        if slot_u32 as usize >= SBUF_STRIDE_MAX_SLOTS {
            return Err(format!("entries[{idx}]: slot {slot_u32} >= {SBUF_STRIDE_MAX_SLOTS}"));
        }
        let b = item.get("binding").and_then(SidecarJson::as_u32);
        let r = item.get("ro_pack_slot").and_then(SidecarJson::as_u32);
        let target = match (b, r) {
            (Some(binding_num), None) => SbufStrideTarget::Binding(binding_num),
            (None, Some(ro_slot)) => SbufStrideTarget::RoPackSlot(ro_slot),
            (Some(_), Some(_)) => {
                return Err(format!(
                    "entries[{idx}]: cannot specify both \"binding\" and \"ro_pack_slot\""
                ));
            }
            (None, None) => {
                return Err(format!(
                    "entries[{idx}]: must specify \"binding\" or \"ro_pack_slot\""
                ));
            }
        };
        entries.push(SbufStrideEntry {
            slot: slot_u32 as u8,
            target,
        });
    }
    Ok(StageSbufStrides {
        group,
        binding,
        entries,
    })
}

pub(super) fn validate_stage_sbuf_strides(
    hash_hex: &str,
    sbuf_strides: Option<&StageSbufStrides>,
    bindings: &[SidecarBinding],
    ro_pack: Option<&StageRoPack>,
    errors: &mut Vec<String>,
) {
    let table_binding = bindings
        .iter()
        .find(|b| b.source == SidecarBindingSource::SbufStrideTable);
    if let Some(st) = sbuf_strides {
        if st.group != 0 {
            errors.push(format!(
                "stage {hash_hex}: sbuf_strides table must be in @group(0), got @group({})",
                st.group
            ));
        }
        match table_binding {
            Some(tb) if tb.group == st.group && tb.binding == st.binding => {
                if tb.kind != SidecarBindingKind::Uniform {
                    errors.push(format!(
                        "stage {hash_hex}: sbuf_stride_table @group({}) @binding({}) must be uniform",
                        tb.group, tb.binding
                    ));
                }
            }
            _ => errors.push(format!(
                "stage {hash_hex}: sbuf_strides references missing sbuf_stride_table binding @group({}) @binding({})",
                st.group, st.binding
            )),
        }
        let mut seen_slots = 0u64;
        for e in &st.entries {
            if usize::from(e.slot) >= SBUF_STRIDE_MAX_SLOTS {
                errors.push(format!(
                    "stage {hash_hex}: sbuf_strides slot {} exceeds max {SBUF_STRIDE_MAX_SLOTS}",
                    e.slot
                ));
                continue;
            }
            let bit = 1u64 << e.slot;
            if (seen_slots & bit) != 0 {
                errors.push(format!("stage {hash_hex}: duplicate sbuf_strides slot {}", e.slot));
            }
            seen_slots |= bit;
            match e.target {
                SbufStrideTarget::Binding(b) => {
                    if !bindings.iter().any(|x| x.group == 0 && x.binding == b) {
                        errors.push(format!(
                            "stage {hash_hex}: sbuf_strides slot {} targets missing @group(0) @binding({b})",
                            e.slot
                        ));
                    }
                }
                SbufStrideTarget::RoPackSlot(r) => {
                    let ok = ro_pack.is_some_and(|rp| rp.entries.iter().any(|x| x.slot == r));
                    if !ok {
                        errors.push(format!(
                            "stage {hash_hex}: sbuf_strides slot {} targets missing ro_pack slot {r}",
                            e.slot
                        ));
                    }
                }
            }
        }
    }
}
