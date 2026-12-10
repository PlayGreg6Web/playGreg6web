//! Bit-exact D3D12 SRV `Shader4ComponentMapping` swizzle lowering (`#2419`).
//!
//! Lowers D3D12 4-component SRV swizzles (`BGRA`, `XXX1`, `000R`, etc.) into Naga IR on
//! `image_load*`, `image_sample*`, and `image_gather4*` without swizzling hardware depth
//! comparisons (`textureSampleCompare*` / `textureGatherCompare`).
//!
//! * Pure channel permutations (`R..A`) emit `Expression::Swizzle`, preserving `-0.0` and `NaN`.
//! * Integer SRVs (`texture_*<u32|i32>`) swizzle in native `vec4<u32>` / `vec4<i32>` using
//!   `0u`/`1u` or `0i`/`1i` BEFORE `bitcast<vec4<f32>>`.
//! * Depth SRVs (`texture_depth_*`) keep existing `Splat` when unswizzled and compose from
//!   `(R=depth, G=0.0, B=0.0, A=1.0, Zero=0.0, One=1.0)` when swizzled.

use std::collections::BTreeMap;
use std::fmt;

use naga::{
    BinaryOperator, Expression, GlobalVariable, Handle, ImageClass, SampleLevel, ScalarKind,
    SwizzleComponent, TypeInner, VectorSize,
};

use super::ir_state::IrEmitter;
use super::isa_helpers::{ResourceKey, TexDim};
use super::types::WgslBindingSource;

/// Default D3D12 `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`: `(R, G, B, A)` with bit 12 set.
pub const D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING: u32 = 0x1688;

/// Single source channel in a D3D12 `Shader4ComponentMapping`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SrvChannel {
    R,
    G,
    B,
    A,
    Zero,
    One,
}

impl SrvChannel {
    #[inline]
    pub const fn from_d3d12_bits(bits: u32) -> Option<Self> {
        match bits & 0x7 {
            0 => Some(Self::R), 1 => Some(Self::G), 2 => Some(Self::B),
            3 => Some(Self::A), 4 => Some(Self::Zero), 5 => Some(Self::One),
            _ => None,
        }
    }

    #[inline]
    pub const fn to_d3d12_bits(self) -> u32 {
        match self { Self::R => 0, Self::G => 1, Self::B => 2, Self::A => 3, Self::Zero => 4, Self::One => 5 }
    }

    #[inline]
    pub const fn to_swizzle_component(self) -> Option<SwizzleComponent> {
        match self {
            Self::R => Some(SwizzleComponent::X), Self::G => Some(SwizzleComponent::Y),
            Self::B => Some(SwizzleComponent::Z), Self::A => Some(SwizzleComponent::W),
            Self::Zero | Self::One => None,
        }
    }

    #[inline]
    pub const fn to_char(self) -> char {
        match self { Self::R => 'r', Self::G => 'g', Self::B => 'b', Self::A => 'a', Self::Zero => '0', Self::One => '1' }
    }

    #[inline]
    const fn from_ascii(b: u8) -> Option<Self> {
        match b {
            b'r' | b'R' | b'x' | b'X' => Some(Self::R),
            b'g' | b'G' | b'y' | b'Y' => Some(Self::G),
            b'b' | b'B' | b'z' | b'Z' => Some(Self::B),
            b'a' | b'A' | b'w' | b'W' => Some(Self::A),
            b'0' => Some(Self::Zero),
            b'1' => Some(Self::One),
            _ => None,
        }
    }
}

/// 4-channel D3D12 SRV component mapping `[out_r, out_g, out_b, out_a]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SrvComponentMapping(pub [SrvChannel; 4]);

impl SrvComponentMapping {
    /// Identity RGBA mapping (`D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING == 0x1688`).
    pub const IDENTITY: Self = Self([SrvChannel::R, SrvChannel::G, SrvChannel::B, SrvChannel::A]);

    /// Decode a D3D12 `Shader4ComponentMapping` word (`0` normalizes to `0x1688`).
    /// Rejects reserved 3-bit channel codes `6` / `7` and bits above bit 12.
    #[inline]
    pub const fn from_d3d12_mapping(raw: u32) -> Option<Self> {
        let word = if raw == 0 { D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING } else { raw };
        if (word & !0x1FFF) != 0 {
            return None;
        }
        let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
            SrvChannel::from_d3d12_bits(word),
            SrvChannel::from_d3d12_bits(word >> 3),
            SrvChannel::from_d3d12_bits(word >> 6),
            SrvChannel::from_d3d12_bits(word >> 9),
        ) else {
            return None;
        };
        Some(Self([c0, c1, c2, c3]))
    }

    /// Encode into D3D12 `Shader4ComponentMapping` with bit 12 (`0x1000`) always set.
    #[inline]
    pub const fn to_d3d12_mapping(self) -> u32 {
        0x1000
            | self.0[0].to_d3d12_bits()
            | (self.0[1].to_d3d12_bits() << 3)
            | (self.0[2].to_d3d12_bits() << 6)
            | (self.0[3].to_d3d12_bits() << 9)
    }

    /// Parse a 4-char swizzle (`"bgra"`, `"xxx1"`, `"000r"`), `"0x..."` hex, or decimal integer.
    pub fn parse_swizzle_str(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        let bytes = trimmed.as_bytes();
        if bytes.len() == 4
            && let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
                SrvChannel::from_ascii(bytes[0]),
                SrvChannel::from_ascii(bytes[1]),
                SrvChannel::from_ascii(bytes[2]),
                SrvChannel::from_ascii(bytes[3]),
            )
        {
            return Some(Self([c0, c1, c2, c3]));
        }
        if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
            return u32::from_str_radix(hex, 16).ok().and_then(Self::from_d3d12_mapping);
        }
        trimmed.parse::<u32>().ok().and_then(Self::from_d3d12_mapping)
    }

    /// Returns `true` when this mapping is the identity `(R, G, B, A)`.
    #[inline]
    pub const fn is_identity(self) -> bool {
        matches!(self.0, [SrvChannel::R, SrvChannel::G, SrvChannel::B, SrvChannel::A])
    }

    /// Canonical lowercase 4-character representation (`"rgba"`, `"bgra"`, `"rrr1"`, `"000r"`).
    pub fn canonical_str(self) -> String {
        self.0.iter().map(|ch| ch.to_char()).collect()
    }
}

impl Default for SrvComponentMapping {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl fmt::Display for SrvComponentMapping {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_str())
    }
}

/// Per-SRV `Shader4ComponentMapping` overrides passed into [`super::Rdna2TranslateOptions`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SrvSwizzleOverrides {
    pub by_table: BTreeMap<(u32, u32), SrvComponentMapping>,
    pub by_source: BTreeMap<WgslBindingSource, SrvComponentMapping>,
}

impl SrvSwizzleOverrides {
    pub fn is_empty(&self) -> bool {
        self.by_table.is_empty() && self.by_source.is_empty()
    }
}

/// Resolve non-identity SRV component swizzles for every planned texture resource key.
pub(super) fn resolve_tex_swizzles(
    tex_slots: &[ResourceKey],
    overrides: &SrvSwizzleOverrides,
) -> BTreeMap<ResourceKey, SrvComponentMapping> {
    if overrides.is_empty() {
        return BTreeMap::new();
    }
    let canonical_source_swizzles: BTreeMap<WgslBindingSource, SrvComponentMapping> = overrides
        .by_source
        .iter()
        .filter_map(|(&src, &sw)| {
            (!sw.is_identity())
                .then(|| crate::binding_pack::canonicalize_source_hint_key(src).map(|c| (c, sw)))
                .flatten()
        })
        .collect();
    tex_slots
        .iter()
        .filter_map(|&k| {
            let sw = match k {
                ResourceKey::Table { user_sgpr, table_byte_offset } => {
                    overrides.by_table.get(&(user_sgpr, table_byte_offset)).copied()
                }
                ResourceKey::RootDescriptor { user_sgpr, table_byte_offset } => {
                    overrides.by_table.get(&(user_sgpr, table_byte_offset.unwrap_or(0))).copied()
                }
                other => other
                    .to_source()
                    .and_then(crate::binding_pack::canonicalize_source_hint_key)
                    .and_then(|src| canonical_source_swizzles.get(&src).copied()),
            }?;
            (!sw.is_identity()).then_some((k, sw))
        })
        .collect()
}

/// Map planned per-`ResourceKey` SRV swizzles onto emitted `GlobalVariable` handles.
pub(super) fn bind_tex_swizzles(
    plan_swizzles: &BTreeMap<ResourceKey, SrvComponentMapping>,
    tex_globals: &BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim, bool)>,
) -> BTreeMap<Handle<GlobalVariable>, SrvComponentMapping> {
    plan_swizzles
        .iter()
        .filter_map(|(k, &sw)| {
            (!sw.is_identity()).then(|| tex_globals.get(k).map(|&(g, ..)| (g, sw))).flatten()
        })
        .collect()
}

#[inline]
pub(super) const fn swizzle_component_index(c: SwizzleComponent) -> usize {
    match c { SwizzleComponent::X => 0, SwizzleComponent::Y => 1, SwizzleComponent::Z => 2, SwizzleComponent::W => 3 }
}

/// Result of resolving an integer `image_gather4` channel against an SRV component swizzle.
pub(super) enum IntGatherSwizzle {
    Channel(SwizzleComponent),
    ConstVec4F32(Handle<Expression>),
}

impl IrEmitter {
    pub(super) fn tex_sampled_scalar_kind(&self, tex_global: Handle<GlobalVariable>) -> ScalarKind {
        match self.module.types[self.module.global_variables[tex_global].ty].inner {
            TypeInner::Image { class: ImageClass::Sampled { kind, .. }, .. } => kind,
            _ => ScalarKind::Float,
        }
    }

    pub(super) fn apply_vec4_swizzle(
        &mut self,
        vec: Handle<Expression>,
        kind: ScalarKind,
        mapping: SrvComponentMapping,
    ) -> Handle<Expression> {
        if mapping.is_identity() {
            return vec;
        }
        if let (Some(c0), Some(c1), Some(c2), Some(c3)) = (
            mapping.0[0].to_swizzle_component(),
            mapping.0[1].to_swizzle_component(),
            mapping.0[2].to_swizzle_component(),
            mapping.0[3].to_swizzle_component(),
        ) {
            return self.emit_expr(Expression::Swizzle {
                size: VectorSize::Quad,
                vector: vec,
                pattern: [c0, c1, c2, c3],
            });
        }
        let vec_ty = match kind {
            ScalarKind::Uint => self.types.vec4_u32_ty,
            ScalarKind::Sint => self.types.vec4_i32_ty,
            _ => self.types.vec4_f32_ty,
        };
        let (mut zero_lit, mut one_lit) = (None, None);
        let mut components = Vec::with_capacity(4);
        for ch in mapping.0 {
            let expr = match ch {
                SrvChannel::R | SrvChannel::G | SrvChannel::B | SrvChannel::A => {
                    self.emit_expr(Expression::AccessIndex { base: vec, index: ch.to_d3d12_bits() })
                }
                SrvChannel::Zero => *zero_lit.get_or_insert_with(|| match kind {
                    ScalarKind::Uint => self.lit_u32(0),
                    ScalarKind::Sint => self.lit_i32(0),
                    _ => self.lit_f32(0.0),
                }),
                SrvChannel::One => *one_lit.get_or_insert_with(|| match kind {
                    ScalarKind::Uint => self.lit_u32(1),
                    ScalarKind::Sint => self.lit_i32(1),
                    _ => self.lit_f32(1.0),
                }),
            };
            components.push(expr);
        }
        self.emit_expr(Expression::Compose { ty: vec_ty, components })
    }

    fn finalize_depth_scalar(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        scalar: Handle<Expression>,
    ) -> Handle<Expression> {
        let Some(&mapping) = self.tex_swizzles.get(&tex_global) else {
            return self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: scalar });
        };
        let (mut zero_f, mut one_f) = (None, None);
        let mut components = Vec::with_capacity(4);
        for ch in mapping.0 {
            let expr = match ch {
                SrvChannel::R => scalar,
                SrvChannel::G | SrvChannel::B | SrvChannel::Zero => {
                    *zero_f.get_or_insert_with(|| self.lit_f32(0.0))
                }
                SrvChannel::A | SrvChannel::One => *one_f.get_or_insert_with(|| self.lit_f32(1.0)),
            };
            components.push(expr);
        }
        self.emit_expr(Expression::Compose { ty: self.types.vec4_f32_ty, components })
    }

    /// Swizzle a native `vec4<u32|i32>` integer texel (if mapped) and bitcast to `vec4<f32>`.
    /// Pure constant `Zero`/`One` mappings emit `vec4<f32>` from `0.0` / `lit_f32_from_bits(1)`
    /// directly to avoid scalar-only const-bitcast folding on constant vectors.
    pub(super) fn finalize_int_tex_vec4(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        raw: Handle<Expression>,
        kind: ScalarKind,
    ) -> Handle<Expression> {
        let Some(mapping) = self.tex_swizzles.get(&tex_global).copied() else {
            return self.emit_expr_raw(Expression::As { expr: raw, kind: ScalarKind::Float, convert: None });
        };
        if mapping.0.iter().all(|&c| matches!(c, SrvChannel::Zero | SrvChannel::One)) {
            let (mut zero_f, mut one_bits_f) = (None, None);
            let components = mapping
                .0
                .iter()
                .map(|&ch| {
                    if ch == SrvChannel::One {
                        *one_bits_f.get_or_insert_with(|| self.lit_f32_from_bits(1))
                    } else {
                        *zero_f.get_or_insert_with(|| self.lit_f32(0.0))
                    }
                })
                .collect();
            return self.emit_expr(Expression::Compose { ty: self.types.vec4_f32_ty, components });
        }
        let swizzled = self.apply_vec4_swizzle(raw, kind, mapping);
        self.emit_expr_raw(Expression::As { expr: swizzled, kind: ScalarKind::Float, convert: None })
    }

    /// Finalize an `Expression::ImageLoad` result into VGPR `vec4<f32>` bits, applying any
    /// SRV component mapping swizzle (in native `vec4<u32|i32>` before bitcast for integer SRVs).
    pub(super) fn finalize_tex_load(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        loaded: Handle<Expression>,
        is_depth: bool,
    ) -> Handle<Expression> {
        if is_depth {
            return self.finalize_depth_scalar(tex_global, loaded);
        }
        if self.int_tex_globals.contains(&tex_global) {
            let kind = self.tex_sampled_scalar_kind(tex_global);
            self.finalize_int_tex_vec4(tex_global, loaded, kind)
        } else {
            match self.tex_swizzles.get(&tex_global).copied() {
                Some(mapping) => self.apply_vec4_swizzle(loaded, ScalarKind::Float, mapping),
                None => loaded,
            }
        }
    }

    /// Finalize a non-hardware-compare `Expression::ImageSample` result into `vec4<f32>`.
    pub(super) fn finalize_tex_sample(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        raw_sample: Handle<Expression>,
        is_depth: bool,
    ) -> Handle<Expression> {
        if is_depth {
            return self.finalize_depth_scalar(tex_global, raw_sample);
        }
        match self.tex_swizzles.get(&tex_global).copied() {
            Some(mapping) => self.apply_vec4_swizzle(raw_sample, ScalarKind::Float, mapping),
            None => raw_sample,
        }
    }

    /// Resolve an integer SRV `image_gather4` channel against its swizzle mapping.
    pub(super) fn resolve_int_gather_swizzle(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        comp: SwizzleComponent,
    ) -> IntGatherSwizzle {
        let Some(mapping) = self.tex_swizzles.get(&tex_global).copied() else {
            return IntGatherSwizzle::Channel(comp);
        };
        let target = mapping.0[swizzle_component_index(comp)];
        match target {
            SrvChannel::Zero => {
                let zero = self.lit_f32(0.0);
                IntGatherSwizzle::ConstVec4F32(self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: zero }))
            }
            SrvChannel::One => {
                let one_bits_f = self.lit_f32_from_bits(1);
                IntGatherSwizzle::ConstVec4F32(self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: one_bits_f }))
            }
            _ => IntGatherSwizzle::Channel(target.to_swizzle_component().unwrap_or(comp)),
        }
    }

    /// Emit non-hardware-compare `textureGather` for 2D / 2DArray / Cube / CubeArray with
    /// D3D12 SRV component mapping swizzle and optional software depth compare.
    /// `level` (an explicit `image_gather4_l*` level) gathers that mip with loads instead (level_gather_2d).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_swizzled_gather(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        image: Handle<Expression>,
        sampler: Handle<Expression>,
        gather_comp: SwizzleComponent,
        coord: Handle<Expression>,
        array_index: Option<Handle<Expression>>,
        is_depth: bool,
        software_cmp_z_ref: Option<Handle<Expression>>,
        level: Option<Handle<Expression>>,
    ) -> Handle<Expression> {
        let emit_raw_gather = |s: &mut Self, comp: SwizzleComponent| -> Handle<Expression> {
            match level {
                Some(level) => s.level_gather_2d(image, coord, array_index, level, comp),
                None => s.emit_expr(Expression::ImageSample {
                    image, sampler, gather: Some(comp), coordinate: coord, array_index,
                    offset: None, level: SampleLevel::Zero, depth_ref: None, clamp_to_edge: false,
                }),
            }
        };
        let gathered = match self.tex_swizzles.get(&tex_global).copied() {
            Some(mapping) => {
                let target = mapping.0[swizzle_component_index(gather_comp)];
                let mapped_opt = if is_depth {
                    (target == SrvChannel::R).then_some(SwizzleComponent::X)
                } else {
                    target.to_swizzle_component()
                };
                match mapped_opt {
                    Some(mapped) => emit_raw_gather(self, mapped),
                    None => {
                        let is_one =
                            target == SrvChannel::One || (is_depth && target == SrvChannel::A);
                        let c = self.lit_f32(if is_one { 1.0 } else { 0.0 });
                        self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: c })
                    }
                }
            }
            None => emit_raw_gather(self, gather_comp),
        };
        if let Some(z_ref) = software_cmp_z_ref {
            let (one, zero) = (self.lit_f32(1.0), self.lit_f32(0.0));
            let cmp_comps = (0..4u32)
                .map(|ch| {
                    let tap = self.emit_expr(Expression::AccessIndex { base: gathered, index: ch });
                    let passed = self.emit_bin(BinaryOperator::LessEqual, z_ref, tap);
                    self.emit_select(passed, one, zero)
                })
                .collect();
            self.emit_expr(Expression::Compose { ty: self.types.vec4_f32_ty, components: cmp_comps })
        } else {
            gathered
        }
    }

    /// Emit 3D `image_gather4` fallback (`textureSampleLevel(..., 0.0)` + component splat)
    /// honoring SRV component mapping swizzles and optional software depth compare.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_swizzled_gather_3d(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        image: Handle<Expression>,
        sampler: Handle<Expression>,
        gather_comp: SwizzleComponent,
        coord: Handle<Expression>,
        software_cmp_z_ref: Option<Handle<Expression>>,
    ) -> Handle<Expression> {
        let target = self.tex_swizzles.get(&tex_global).map(|m| m.0[swizzle_component_index(gather_comp)]);
        let val = match target {
            Some(SrvChannel::Zero) => self.lit_f32(0.0),
            Some(SrvChannel::One) => self.lit_f32(1.0),
            _ => {
                let mapped = target.and_then(SrvChannel::to_swizzle_component).unwrap_or(gather_comp);
                let zero_lod = self.lit_f32(0.0);
                let raw_sample = self.emit_expr(Expression::ImageSample {
                    image, sampler, gather: None, coordinate: coord, array_index: None,
                    offset: None, level: SampleLevel::Exact(zero_lod), depth_ref: None, clamp_to_edge: false,
                });
                self.emit_expr(Expression::AccessIndex { base: raw_sample, index: swizzle_component_index(mapped) as u32 })
            }
        };
        let lane_val = if let Some(z_ref) = software_cmp_z_ref {
            let passed = self.emit_bin(BinaryOperator::LessEqual, z_ref, val);
            let (one, zero) = (self.lit_f32(1.0), self.lit_f32(0.0));
            self.emit_select(passed, one, zero)
        } else {
            val
        };
        self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: lane_val })
    }
}
