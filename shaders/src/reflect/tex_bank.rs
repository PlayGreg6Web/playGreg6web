//! Shared contract types, JSON serialization/parsing, and sidecar validation for
//! standard WebGPU 1.0 bindless Texture/Sampler Banks (`tex_bank_lut` / `tex_bank_slot`).

use std::fmt::Write as _;

use super::sidecar::{SidecarBinding, SidecarBindingKind, SidecarBindingSource, SidecarJson};

/// Resource class of a standard WebGPU 1.0 bindless Texture/Sampler Bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TexBankKind {
    Tex2d,
    Tex2dArray,
    Depth2dArray,
    Sampler,
    ComparisonSampler,
    CubeArray,
}

impl TexBankKind {
    /// Exact JSON string tag matching the runtime bindless Texture/Sampler Bank contract.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tex2d => "2d",
            Self::Tex2dArray => "2d-array",
            Self::Depth2dArray => "depth-2d-array",
            Self::Sampler => "sampler",
            Self::ComparisonSampler => "comparison-sampler",
            Self::CubeArray => "cube-array",
        }
    }

    /// Parse from the exact JSON string tag.
    #[inline]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "2d" => Some(Self::Tex2d),
            "2d-array" => Some(Self::Tex2dArray),
            "depth-2d-array" => Some(Self::Depth2dArray),
            "sampler" => Some(Self::Sampler),
            "comparison-sampler" => Some(Self::ComparisonSampler),
            "cube-array" => Some(Self::CubeArray),
            _ => None,
        }
    }

    /// Compact binary codec tag (`rdna2_pack/disk_cache_codec.rs`).
    #[inline]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Tex2d => 0,
            Self::Tex2dArray => 1,
            Self::Depth2dArray => 2,
            Self::Sampler => 3,
            Self::ComparisonSampler => 4,
            Self::CubeArray => 5,
        }
    }

    /// Decode from compact binary codec tag.
    #[inline]
    pub const fn from_u8(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Tex2d),
            1 => Some(Self::Tex2dArray),
            2 => Some(Self::Depth2dArray),
            3 => Some(Self::Sampler),
            4 => Some(Self::ComparisonSampler),
            5 => Some(Self::CubeArray),
            _ => None,
        }
    }

    /// Canonical WGSL global name of the LUT buffer for this bank.
    #[inline]
    pub const fn lut_name(self) -> &'static str {
        match self {
            Self::Tex2d => "pg6_tex2d_lut",
            Self::Tex2dArray => "pg6_tex2da_lut",
            Self::Depth2dArray => "pg6_depth2da_lut",
            Self::Sampler => "pg6_samp_lut",
            Self::ComparisonSampler => "pg6_csamp_lut",
            Self::CubeArray => "pg6_cubearr_lut",
        }
    }

    /// WGSL global variable name prefix for bank slots `0..K-1`.
    #[inline]
    pub const fn slot_prefix(self) -> &'static str {
        match self {
            Self::Tex2d => "pg6_tb_2d_",
            Self::Tex2dArray => "pg6_tb_2da_",
            Self::Depth2dArray => "pg6_tb_d2da_",
            Self::Sampler => "pg6_tb_samp_",
            Self::ComparisonSampler => "pg6_tb_csamp_",
            Self::CubeArray => "pg6_tb_ca_",
        }
    }

    /// Default adaptive bank size `K` when the stage has sufficient headroom.
    /// Sized to fit comfortably within Dawn D3D12's 48 sampled-textures-per-stage limit
    /// and avoid excessive switch fan-out during DXC compilation of large lighting shaders.
    #[inline]
    pub const fn default_k(self) -> usize {
        match self {
            Self::Tex2d => 16,
            Self::Tex2dArray | Self::Depth2dArray => 8,
            Self::CubeArray | Self::Sampler | Self::ComparisonSampler => 4,
        }
    }

    /// Maximum runtime-supported bank size `K` (`1..64` textures, `1..16` samplers).
    #[inline]
    pub const fn max_k(self) -> usize {
        match self {
            Self::Tex2d | Self::Tex2dArray | Self::Depth2dArray | Self::CubeArray => 64,
            Self::Sampler | Self::ComparisonSampler => 16,
        }
    }

    /// `true` for sampler / comparison-sampler banks.
    #[inline]
    pub const fn is_sampler(self) -> bool {
        matches!(self, Self::Sampler | Self::ComparisonSampler)
    }

    /// Write `{"tex_bank_lut": "<kind>"}` JSON.
    pub fn write_lut_json(self, out: &mut String) {
        let _ = write!(out, "{{\"tex_bank_lut\": \"{}\"}}", self.as_str());
    }

    /// Write `{"tex_bank_slot": {"kind": "<kind>", "slot": s}}` JSON.
    pub fn write_slot_json(self, slot: u32, out: &mut String) {
        let _ = write!(
            out,
            "{{\"tex_bank_slot\": {{\"kind\": \"{}\", \"slot\": {slot}}}}}",
            self.as_str()
        );
    }
}

/// Parse `{"tex_bank_lut": "..."}` or `{"tex_bank_slot": {"kind": "...", "slot": s}}`.
pub(super) fn parse_tex_bank_source_json(
    val: &SidecarJson,
) -> Option<Result<SidecarBindingSource, String>> {
    if let Some(lut_val) = val.get("tex_bank_lut") {
        let Some(kind_str) = lut_val.as_str() else {
            return Some(Err("\"tex_bank_lut\" must be a string".to_string()));
        };
        let Some(kind) = TexBankKind::parse(kind_str) else {
            return Some(Err(format!("unknown tex_bank_lut kind '{kind_str}'")));
        };
        return Some(Ok(SidecarBindingSource::TexBankLut(kind)));
    }
    if let Some(slot_val) = val.get("tex_bank_slot") {
        let Some(kind_str) = slot_val.get("kind").and_then(SidecarJson::as_str) else {
            return Some(Err(
                "\"tex_bank_slot.kind\" must be a string".to_string(),
            ));
        };
        let Some(kind) = TexBankKind::parse(kind_str) else {
            return Some(Err(format!("unknown tex_bank_slot kind '{kind_str}'")));
        };
        let Some(slot) = slot_val.get("slot").and_then(SidecarJson::as_u32) else {
            return Some(Err(
                "\"tex_bank_slot.slot\" must be an integer".to_string(),
            ));
        };
        return Some(Ok(SidecarBindingSource::TexBankSlot { kind, slot }));
    }
    None
}

/// Validate a `tex_bank_lut` binding in a stage-reflection sidecar.
pub(super) fn validate_tex_bank_lut_binding(
    hash_hex: &str,
    b: &SidecarBinding,
    kind: TexBankKind,
    errors: &mut Vec<String>,
) {
    if !matches!(
        b.kind,
        SidecarBindingKind::ReadOnlyStorage | SidecarBindingKind::Uniform
    ) {
        errors.push(format!(
            "stage {hash_hex}: tex_bank_lut({}) @group({}) @binding({}) must be read_only_storage or uniform, got {}",
            kind.as_str(),
            b.group,
            b.binding,
            b.kind.as_str()
        ));
    }
}

/// Validate a `tex_bank_slot` binding in a stage-reflection sidecar.
pub(super) fn validate_tex_bank_slot_binding(
    hash_hex: &str,
    b: &SidecarBinding,
    kind: TexBankKind,
    slot: u32,
    errors: &mut Vec<String>,
) {
    if usize::try_from(slot).unwrap_or(usize::MAX) >= kind.max_k() {
        errors.push(format!(
            "stage {hash_hex}: tex_bank_slot({}, {slot}) exceeds max_k {}",
            kind.as_str(),
            kind.max_k()
        ));
    }
    match kind {
        TexBankKind::Tex2d => {
            if b.kind != SidecarBindingKind::Texture
                || b.view_dimension != Some("2d")
                || !matches!(b.sample_type, None | Some("float") | Some("unfilterable-float"))
            {
                errors.push(format!(
                    "stage {hash_hex}: tex_bank_slot(2d, {slot}) must be float texture/2d"
                ));
            }
        }
        TexBankKind::Tex2dArray => {
            if b.kind != SidecarBindingKind::Texture
                || b.view_dimension != Some("2d-array")
                || !matches!(b.sample_type, None | Some("float") | Some("unfilterable-float"))
            {
                errors.push(format!(
                    "stage {hash_hex}: tex_bank_slot(2d-array, {slot}) must be float texture/2d-array"
                ));
            }
        }
        TexBankKind::Depth2dArray => {
            if b.kind != SidecarBindingKind::Texture
                || b.view_dimension != Some("2d-array")
                || b.sample_type != Some("depth")
            {
                errors.push(format!(
                    "stage {hash_hex}: tex_bank_slot(depth-2d-array, {slot}) must be depth texture/2d-array"
                ));
            }
        }
        TexBankKind::Sampler => {
            if b.kind != SidecarBindingKind::Sampler {
                errors.push(format!(
                    "stage {hash_hex}: tex_bank_slot(sampler, {slot}) must have kind sampler"
                ));
            }
        }
        TexBankKind::ComparisonSampler => {
            if b.kind != SidecarBindingKind::ComparisonSampler {
                errors.push(format!(
                    "stage {hash_hex}: tex_bank_slot(comparison-sampler, {slot}) must have kind comparison_sampler"
                ));
            }
        }
        TexBankKind::CubeArray => {
            if b.kind != SidecarBindingKind::Texture
                || b.view_dimension != Some("cube-array")
                || !matches!(b.sample_type, None | Some("float") | Some("unfilterable-float"))
            {
                errors.push(format!(
                    "stage {hash_hex}: tex_bank_slot(cube-array, {slot}) must be float texture/cube-array"
                ));
            }
        }
    }
}
