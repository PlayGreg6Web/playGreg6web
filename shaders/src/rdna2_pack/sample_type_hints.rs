//! `--sample-type-hints`: integer texture slots recorded by the runtime (Refs `#663`).
//!
//! The translator cannot see a texture's format, so it declares every non-depth texture
//! `texture_*<f32>`; an integer view bound there (e.g. an `rg32uint` visibility target) is
//! rejected by WebGPU and the runtime binds a zero dummy. The native executor records each
//! `(stage hash, group, binding)` that met such a view in `sample_type_hints.json`:
//!
//! ```json
//! {"version": 1, "hints": [{"hash": "0xâ€¦", "stage": "compute", "group": 0, "binding": 12,
//!   "sample_type": "uint", "format": "rg32uint"}]}
//! ```
//!
//! A hinted stage is translated once to learn which descriptor-table slot
//! `(user_sgpr, table_byte_offset)` its `(group, binding)` reads, then again with that slot in
//! [`Rdna2TranslateOptions::tex_component_types`]. Loads are bitcast and samples / gathers become
//! point-filtered loads; depth / compare and sampled cube textures stay `f32`, so a hint the stage
//! cannot honor is a no-op.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::binding_pack::canonicalize_source_hint_key;
use crate::dxil_reflect::sanitize_source_path;
use crate::rdna2_to_wgsl::{MrtOutputType, Rdna2WgslOutput, WgslBindingSource};
#[cfg(test)]
use crate::rdna2_to_wgsl::{Rdna2TranslateError, Rdna2TranslateOptions};

use super::json::{JsonParser, JsonValue};
use super::types::Rdna2PackError;

/// Integer component type per `(group, binding)` of each hinted stage hash.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SampleTypeHints {
    by_hash: BTreeMap<u64, BTreeMap<(u32, u32), MrtOutputType>>,
}

impl SampleTypeHints {
    pub fn is_empty(&self) -> bool {
        self.by_hash.is_empty()
    }

    /// Number of hinted `(hash, group, binding)` slots.
    pub fn len(&self) -> usize {
        self.by_hash.values().map(BTreeMap::len).sum()
    }

    pub fn insert(&mut self, hash: u64, group: u32, binding: u32, ty: MrtOutputType) {
        self.by_hash
            .entry(hash)
            .or_default()
            .entry((group, binding))
            .or_insert(ty);
    }

    /// The hinted slots of the stage packed under `hash`.
    pub fn for_hash(&self, hash: u64) -> Option<&BTreeMap<(u32, u32), MrtOutputType>> {
        self.by_hash.get(&hash)
    }
}

/// Parse a `sample_type_hints.json` document. Hints with an unknown `sample_type` are skipped;
/// a malformed document or hint is an error.
pub fn parse_sample_type_hints(text: &str) -> Result<SampleTypeHints, Rdna2PackError> {
    let bad = |msg: &str| Rdna2PackError::InvalidSampleTypeHints(msg.to_string());
    let root = JsonParser::new(text).parse_root().map_err(|e| bad(&e))?;
    if root.get("version").and_then(JsonValue::as_u64) != Some(1) {
        return Err(bad("expected \"version\": 1"));
    }
    let list = root
        .get("hints")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| bad("expected a \"hints\" array"))?;
    let mut hints = SampleTypeHints::default();
    for (i, item) in list.iter().enumerate() {
        let hash = item
            .get("hash")
            .and_then(JsonValue::as_str)
            .and_then(|s| {
                let hex = s.strip_prefix("0x").unwrap_or(s);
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
        let ty = match item.get("sample_type").and_then(JsonValue::as_str) {
            Some("uint") => MrtOutputType::Uint,
            Some("sint") => MrtOutputType::Sint,
            _ => continue,
        };
        hints.insert(hash, group, binding, ty);
    }
    Ok(hints)
}

/// Read and parse a `--sample-type-hints` file via [`parse_sample_type_hints`].
pub fn load_sample_type_hints_file(path: &Path) -> Result<SampleTypeHints, Rdna2PackError> {
    let label = sanitize_source_path(path, None);
    let text = fs::read_to_string(path).map_err(|err| {
        Rdna2PackError::Io(format!(
            "failed to read sample type hints file '{label}': {}",
            err.kind()
        ))
    })?;
    parse_sample_type_hints(&text)
}

/// Matched sample-type hint slots split by descriptor-table `(user_sgpr, byte_offset)` and
/// canonicalized non-table resource-heap [`WgslBindingSource`] (e.g. `cbv_indexed_resource_heap`).
#[derive(Default)]
pub(super) struct HintedSampleSlots {
    pub table_slots: BTreeMap<(u32, u32), MrtOutputType>,
    pub source_slots: BTreeMap<WgslBindingSource, MrtOutputType>,
}

impl HintedSampleSlots {
    pub fn is_empty(&self) -> bool {
        self.table_slots.is_empty() && self.source_slots.is_empty()
    }
}

/// The descriptor-table and resource-heap slots of `out`'s texture bindings named by `slots`.
pub(super) fn hinted_sample_slots(
    out: &Rdna2WgslOutput,
    slots: &BTreeMap<(u32, u32), MrtOutputType>,
) -> HintedSampleSlots {
    let mut matched = HintedSampleSlots::default();
    for b in out.bindings.iter().filter(|b| {
        matches!(
            b.kind,
            "texture"
                | "texture_1d"
                | "texture_2d"
                | "texture_2d_array"
                | "texture_3d"
                | "texture_cube"
                | "texture_cube_array"
                | "texture_multisampled_2d"
        )
    }) {
        let Some(&ty) = slots.get(&(b.group, b.binding)) else {
            continue;
        };
        let Some(src) = b.source else {
            continue;
        };
        match src {
            WgslBindingSource::Table {
                user_sgpr,
                table_byte_offset,
            } => {
                matched.table_slots.insert((user_sgpr, table_byte_offset), ty);
            }
            WgslBindingSource::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            } => {
                matched
                    .table_slots
                    .insert((user_sgpr, table_byte_offset.unwrap_or(0)), ty);
            }
            other => {
                if let Some(canon) = canonicalize_source_hint_key(other) {
                    matched.source_slots.insert(canon, ty);
                }
            }
        }
    }
    matched
}

/// [`translate_rdna2_to_wgsl`], plus the `slots` hinted for this stage: when any of them is a
/// table-sourced texture, the stage is translated again with those slots integer-typed. A
/// second translation that fails or does not validate keeps the first one.
#[cfg(test)]
pub(super) fn translate_with_sample_type_hints(
    bytes: &[u8],
    options: &Rdna2TranslateOptions,
    slots: Option<&BTreeMap<(u32, u32), MrtOutputType>>,
) -> Result<Rdna2WgslOutput, Rdna2TranslateError> {
    super::storage_format_hints::translate_with_hints(bytes, options, slots, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2_pack::tests::{enc_mimg, enc_smem, enc_sopp, words_to_bytes};
    use crate::rdna2_to_wgsl::Rdna2StageOverride;

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0b1_0111_1101_u32 << 23)
            | (u32::from(sdst) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    }

    /// A compute stage that `image_load`s one SRV (table slot 0x40 of the table in s4) and
    /// `image_store`s the texel to a UAV (slot 0x00): the SRV is load-only.
    fn load_only_srv_program() -> Vec<u8> {
        let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)]; // s[20:21] = table
        words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x40, false, false)); // SRV T#
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // UAV T#
        words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 10, 0)); // image_load v[8:11]
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0)); // image_store v[8:11]
        words.push(enc_sopp(0x01, 0));
        words_to_bytes(&words)
    }

    fn compute_options() -> Rdna2TranslateOptions {
        Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        }
    }

    #[test]
    fn parses_hints_and_skips_unknown_sample_types() {
        let hints = parse_sample_type_hints(
            r#"{"version": 1, "hints": [
              {"hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 12, "sample_type": "uint", "format": "rg32uint"},
              {"hash": "0123456789abcdef", "stage": "compute", "group": 1, "binding": 3, "sample_type": "sint", "format": "r32sint"},
              {"hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 12, "sample_type": "sint"},
              {"hash": "0x00000000000000ff", "stage": "fragment", "group": 0, "binding": 1, "sample_type": "float"}
            ]}"#,
        )
        .expect("valid hints");
        assert_eq!(hints.len(), 2);
        let slots = hints.for_hash(0x0123_4567_89ab_cdef).expect("hinted hash");
        assert_eq!(slots.get(&(0, 12)), Some(&MrtOutputType::Uint)); // first hint wins
        assert_eq!(slots.get(&(1, 3)), Some(&MrtOutputType::Sint));
        assert!(hints.for_hash(0xff).is_none());

        assert!(parse_sample_type_hints(r#"{"version": 2, "hints": []}"#).is_err());
        assert!(
            parse_sample_type_hints(
                r#"{"version": 1, "hints": [{"hash": "0x12", "group": 0, "binding": 0, "sample_type": "uint"}]}"#
            )
            .is_err()
        );
    }

    #[test]
    fn hinted_load_only_texture_becomes_uint_with_bitcast_and_unhinted_stays_f32() {
        let bytes = load_only_srv_program();
        let opts = compute_options();

        let plain = translate_with_sample_type_hints(&bytes, &opts, None).expect("translates");
        assert!(plain.naga_validated);
        let tex = plain
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("one sampled-texture binding");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x40
            })
        );
        assert!(tex.sample_type.is_none());
        assert!(
            plain.wgsl.contains("texture_2d<f32>"),
            "WGSL:\n{}",
            plain.wgsl
        );
        assert!(!plain.wgsl.contains("texture_2d<u32>"));
        let (group, binding) = (tex.group, tex.binding);

        // A hint for a binding that is not a sampled texture changes nothing.
        let mut other = BTreeMap::new();
        other.insert((group, binding + 100), MrtOutputType::Uint);
        let unchanged = translate_with_sample_type_hints(&bytes, &opts, Some(&other)).unwrap();
        assert_eq!(unchanged.wgsl, plain.wgsl);

        let mut slots = BTreeMap::new();
        slots.insert((group, binding), MrtOutputType::Uint);
        let hinted = translate_with_sample_type_hints(&bytes, &opts, Some(&slots)).unwrap();
        assert!(hinted.naga_validated);
        assert!(
            hinted.wgsl.contains("texture_2d<u32>"),
            "WGSL:\n{}",
            hinted.wgsl
        );
        assert!(
            !hinted.wgsl.contains("texture_2d<f32>"),
            "WGSL:\n{}",
            hinted.wgsl
        );
        assert!(
            hinted.wgsl.contains("bitcast<vec4<f32>>"),
            "WGSL:\n{}",
            hinted.wgsl
        );
        let htex = hinted
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("texture binding");
        assert_eq!((htex.group, htex.binding), (group, binding));
        assert_eq!(htex.sample_type, Some("uint"));
        let mut json = String::new();
        crate::rdna2_to_wgsl::write_wgsl_bindings_json(&mut json, &hinted.bindings, "");
        assert!(json.contains("\"sample_type\": \"uint\""), "{json}");
    }

    /// A compute stage that samples one SRV (table slot 0x40) with one sampler (slot 0x80)
    /// through `sample_op` / `dim` and `image_store`s the result to a UAV (slot 0x00).
    fn sampled_srv_program(sample_op: u8, dim: u8) -> Vec<u8> {
        let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)]; // s[20:21] = table
        words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x40, false, false)); // SRV T#
        words.extend_from_slice(&enc_smem(0x02, 48, 10, 0x7D, 0x80, false, false)); // S#
        words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // UAV T#
        words.extend_from_slice(&enc_mimg(sample_op, 0xF, dim, 0, 8, 10, 12)); // sample v[8:11]
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0)); // image_store v[8:11]
        words.push(enc_sopp(0x01, 0));
        words_to_bytes(&words)
    }

    /// Translates `bytes` plain, then with its one sampled texture hinted `uint`; returns the
    /// plain texture kind and the hinted output.
    fn hint_sampled_texture(bytes: &[u8]) -> (&'static str, Rdna2WgslOutput) {
        let opts = compute_options();
        let plain = translate_with_sample_type_hints(bytes, &opts, None).expect("translates");
        assert!(plain.naga_validated, "WGSL:\n{}", plain.wgsl);
        let tex = plain
            .bindings
            .iter()
            .find(|b| b.kind.starts_with("texture_") && b.storage_format.is_none())
            .expect("one sampled-texture binding");
        let mut slots = BTreeMap::new();
        slots.insert((tex.group, tex.binding), MrtOutputType::Uint);
        let hinted = translate_with_sample_type_hints(bytes, &opts, Some(&slots)).unwrap();
        assert!(hinted.naga_validated, "WGSL:\n{}", hinted.wgsl);
        (tex.kind, hinted)
    }

    fn assert_point_loaded(out: &Rdna2WgslOutput, ty: &str, loads: usize) {
        assert!(
            out.wgsl.contains(&format!("{ty}<u32>")),
            "WGSL:\n{}",
            out.wgsl
        );
        assert!(!out.wgsl.contains("textureSample"), "WGSL:\n{}", out.wgsl);
        assert!(!out.wgsl.contains("textureGather"), "WGSL:\n{}", out.wgsl);
        assert_eq!(
            out.wgsl.matches("textureLoad(").count(),
            loads,
            "WGSL:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("bitcast<vec4<f32>>"),
            "WGSL:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureDimensions("),
            "WGSL:\n{}",
            out.wgsl
        );
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == ty)
            .expect("texture binding");
        assert_eq!(tex.sample_type, Some("uint"));
    }

    #[test]
    fn hinted_sampled_2d_texture_becomes_uint_with_point_load() {
        let (kind, out) = hint_sampled_texture(&sampled_srv_program(0x27, 1)); // image_sample_lz
        assert_eq!(kind, "texture_2d");
        assert_point_loaded(&out, "texture_2d", 1);
        assert!(
            !out.wgsl.contains("textureNumLevels"),
            "WGSL:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_sampled_2d_array_texture_clamps_the_layer() {
        let (kind, out) = hint_sampled_texture(&sampled_srv_program(0x27, 5)); // 2D-array
        assert_eq!(kind, "texture_2d_array");
        assert_point_loaded(&out, "texture_2d_array", 1);
        assert!(
            out.wgsl.contains("textureNumLayers("),
            "WGSL:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_explicit_lod_sample_loads_the_rounded_clamped_mip() {
        let (_, out) = hint_sampled_texture(&sampled_srv_program(0x24, 1)); // image_sample_l
        assert_point_loaded(&out, "texture_2d", 1);
        assert!(
            out.wgsl.contains("textureNumLevels("),
            "WGSL:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_gather_loads_the_2x2_footprint() {
        let (_, out) = hint_sampled_texture(&sampled_srv_program(0x47, 1)); // image_gather4_lz
        assert_point_loaded(&out, "texture_2d", 4);
    }

    #[test]
    fn hinted_compare_sample_stays_f32() {
        let (_, out) = hint_sampled_texture(&sampled_srv_program(0x2F, 1)); // image_sample_c_lz
        assert!(!out.wgsl.contains("texture_2d<u32>"), "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| !matches!(b.sample_type, Some("uint" | "sint")))
        );
    }
}
