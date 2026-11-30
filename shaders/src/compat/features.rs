use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;

use crate::convert::SPIRV_MAGIC;

use super::spirv::{
    CAP_CLIP_DISTANCE, CAP_FLOAT16, CAP_GROUP_NON_UNIFORM, CAP_GROUP_NON_UNIFORM_ARITHMETIC,
    CAP_GROUP_NON_UNIFORM_BALLOT, CAP_GROUP_NON_UNIFORM_CLUSTERED,
    CAP_GROUP_NON_UNIFORM_PARTITIONED_EXT, CAP_GROUP_NON_UNIFORM_QUAD,
    CAP_GROUP_NON_UNIFORM_ROTATE_KHR, CAP_GROUP_NON_UNIFORM_SHUFFLE,
    CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE, CAP_GROUP_NON_UNIFORM_VOTE, CAP_SUBGROUP_BALLOT_KHR,
    CAP_SUBGROUP_DISPATCH, CAP_SUBGROUP_VOTE_KHR, EXEC_MODE_SUBGROUP_SIZE,
    EXEC_MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR, EXEC_MODE_SUBGROUPS_PER_WORKGROUP,
    EXEC_MODE_SUBGROUPS_PER_WORKGROUP_ID, OP_CAPABILITY, OP_EXECUTION_MODE,
    OP_EXECUTION_MODE_ID, OP_EXTENSION, OP_TYPE_FLOAT, SPIRV_HEADER_WORDS, decode_spirv_string,
};
use super::types::SpirvStreamError;

// ---------------------------------------------------------------------------
// WebGPU Feature-Compatibility & Limit Guards (3D Main Menu & In-Game Shaders)
// ---------------------------------------------------------------------------

/// Optional WebGPU `GPUFeatureName` flags required by 3D Main Menu and playable in-game shaders.
///
/// Variants are declared in strict ascending lexicographical order of their canonical WebGPU
/// feature name (`as_str()`), guaranteeing deterministic ordering in `BTreeSet`s and reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WebGpuFeature {
    /// `bgra8unorm-storage` — `texture_storage_2d<bgra8unorm, ...>` read/write storage textures.
    Bgra8UnormStorage,
    /// `binding-array` — bindless `binding_array<T, N>` / non-uniform descriptor indexing extension.
    BindingArray,
    /// `clip-distances` — `@builtin(clip_distances)` vertex clipping planes.
    ClipDistances,
    /// `depth-clip-control` — unclipped depth (`unclippedDepth: true`).
    DepthClipControl,
    /// `depth32float-stencil8` — combined 32-bit float depth + 8-bit stencil attachments/textures.
    Depth32FloatStencil8,
    /// `dual-source-blending` — `@blend_src(0/1)` fragment outputs.
    DualSourceBlending,
    /// `float32-filterable` — linear filtering of 32-bit float textures (`r32float`/`rg32float`/`rgba32float`).
    Float32Filterable,
    /// `indirect-first-instance` — non-zero `firstInstance` in indirect draws.
    IndirectFirstInstance,
    /// `rg11b10ufloat-renderable` — HDR `rg11b10ufloat` render attachments.
    Rg11b10UfloatRenderable,
    /// `shader-f16` — `enable f16;` 16-bit floating-point WGSL arithmetic.
    ShaderF16,
    /// `subgroups` — `enable subgroups;` native subgroup operations & built-ins.
    Subgroups,
    /// `texture-compression-astc` — ASTC compressed textures.
    TextureCompressionAstc,
    /// `texture-compression-bc` — BC1–BC7 block-compressed textures (Xbox/D3D12 standard).
    TextureCompressionBc,
    /// `texture-compression-etc2` — ETC2/EAC compressed textures.
    TextureCompressionEtc2,
    /// `timestamp-query` — GPU pass/command timestamp queries.
    TimestampQuery,
}

impl WebGpuFeature {
    /// All known optional WebGPU features in canonical ascending order.
    pub const ALL: &'static [Self] = &[
        Self::Bgra8UnormStorage,
        Self::BindingArray,
        Self::ClipDistances,
        Self::DepthClipControl,
        Self::Depth32FloatStencil8,
        Self::DualSourceBlending,
        Self::Float32Filterable,
        Self::IndirectFirstInstance,
        Self::Rg11b10UfloatRenderable,
        Self::ShaderF16,
        Self::Subgroups,
        Self::TextureCompressionAstc,
        Self::TextureCompressionBc,
        Self::TextureCompressionEtc2,
        Self::TimestampQuery,
    ];

    /// Canonical WebGPU `GPUFeatureName` string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bgra8UnormStorage => "bgra8unorm-storage",
            Self::BindingArray => "binding-array",
            Self::ClipDistances => "clip-distances",
            Self::DepthClipControl => "depth-clip-control",
            Self::Depth32FloatStencil8 => "depth32float-stencil8",
            Self::DualSourceBlending => "dual-source-blending",
            Self::Float32Filterable => "float32-filterable",
            Self::IndirectFirstInstance => "indirect-first-instance",
            Self::Rg11b10UfloatRenderable => "rg11b10ufloat-renderable",
            Self::ShaderF16 => "shader-f16",
            Self::Subgroups => "subgroups",
            Self::TextureCompressionAstc => "texture-compression-astc",
            Self::TextureCompressionBc => "texture-compression-bc",
            Self::TextureCompressionEtc2 => "texture-compression-etc2",
            Self::TimestampQuery => "timestamp-query",
        }
    }

    /// Parse a WebGPU `GPUFeatureName` string (case-insensitive, trimmed).
    pub fn from_name(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return None;
        }
        Self::ALL
            .iter()
            .copied()
            .find(|feature| feature.as_str().eq_ignore_ascii_case(trimmed))
    }

    /// Return the optional WebGPU feature required to create or sample a texture with `format`.
    ///
    /// Returns `None` for baseline core WebGPU texture formats as well as empty or unknown strings.
    pub fn required_for_texture_format(format: &str) -> Option<Self> {
        let trimmed = format.trim();
        let len = trimmed.len();
        if len == 0 || len > 32 || !trimmed.is_ascii() {
            return None;
        }
        let mut buf = [0u8; 32];
        for (dst, &b) in buf[..len].iter_mut().zip(trimmed.as_bytes()) {
            *dst = b.to_ascii_lowercase();
        }
        match &buf[..len] {
            b"bc1-rgba-unorm"
            | b"bc1-rgba-unorm-srgb"
            | b"bc2-rgba-unorm"
            | b"bc2-rgba-unorm-srgb"
            | b"bc3-rgba-unorm"
            | b"bc3-rgba-unorm-srgb"
            | b"bc4-r-unorm"
            | b"bc4-r-snorm"
            | b"bc5-rg-unorm"
            | b"bc5-rg-snorm"
            | b"bc6h-rgb-ufloat"
            | b"bc6h-rgb-float"
            | b"bc7-rgba-unorm"
            | b"bc7-rgba-unorm-srgb" => Some(Self::TextureCompressionBc),
            b"depth32float-stencil8" => Some(Self::Depth32FloatStencil8),
            b"etc2-rgb8unorm"
            | b"etc2-rgb8unorm-srgb"
            | b"etc2-rgb8a1unorm"
            | b"etc2-rgb8a1unorm-srgb"
            | b"etc2-rgba8unorm"
            | b"etc2-rgba8unorm-srgb"
            | b"eac-r11unorm"
            | b"eac-r11snorm"
            | b"eac-rg11unorm"
            | b"eac-rg11snorm" => Some(Self::TextureCompressionEtc2),
            other if is_astc_texture_format_bytes(other) => Some(Self::TextureCompressionAstc),
            _ => None,
        }
    }

    /// Return the optional WebGPU feature required to bind a storage texture with `format`.
    pub fn required_for_storage_texture_format(format: &str) -> Option<Self> {
        if format.trim().eq_ignore_ascii_case("bgra8unorm") {
            Some(Self::Bgra8UnormStorage)
        } else {
            None
        }
    }

    /// Return the optional WebGPU feature required to use `format` as a render/depth attachment.
    pub fn required_for_render_attachment_format(format: &str) -> Option<Self> {
        let trimmed = format.trim();
        if trimmed.eq_ignore_ascii_case("depth32float-stencil8") {
            Some(Self::Depth32FloatStencil8)
        } else if trimmed.eq_ignore_ascii_case("rg11b10ufloat") {
            Some(Self::Rg11b10UfloatRenderable)
        } else {
            None
        }
    }

    /// Return `Some(Float32Filterable)` when `format` is a 32-bit float texture sampled with a
    /// filtering sampler (`r32float`, `rg32float`, `rgba32float`).
    pub fn required_for_filterable_float_format(format: &str) -> Option<Self> {
        let trimmed = format.trim();
        if trimmed.eq_ignore_ascii_case("r32float")
            || trimmed.eq_ignore_ascii_case("rg32float")
            || trimmed.eq_ignore_ascii_case("rgba32float")
        {
            Some(Self::Float32Filterable)
        } else {
            None
        }
    }

    /// Deterministically detect optional WebGPU features required by a WGSL source module.
    ///
    /// Safely ignores empty inputs, line comments (`//`), and nested block comments (`/* ... */`).
    pub fn required_for_wgsl_source(wgsl: &str) -> BTreeSet<Self> {
        if wgsl.trim().is_empty() {
            return BTreeSet::new();
        }

        let stripped = strip_wgsl_comments(wgsl);
        let src: &str = stripped.as_ref();
        let bytes = src.as_bytes();

        let mut mask = FeatureMask::EMPTY;
        let mut at_stmt_start = true;
        let mut has_blend_src_ident = false;
        let mut has_at_blend_src = false;

        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if is_wgsl_ident_char(b) {
                let start = i;
                i += 1;
                while i < bytes.len() && is_wgsl_ident_char(bytes[i]) {
                    i += 1;
                }
                let ident = &bytes[start..i];

                // 1. Parse `enable <ext1>, <ext2>;` directives at statement boundaries.
                if at_stmt_start
                    && ident == b"enable"
                    && i < bytes.len()
                    && bytes[i].is_ascii_whitespace()
                {
                    let stmt_end = bytes[i..]
                        .iter()
                        .position(|&c| c == b';')
                        .map_or(bytes.len(), |rel| i + rel);
                    for item in src[i..stmt_end].split(',') {
                        match item.trim() {
                            "f16" => mask.insert(Self::ShaderF16),
                            "subgroups" => mask.insert(Self::Subgroups),
                            "clip_distances" => mask.insert(Self::ClipDistances),
                            "dual_source_blending" => mask.insert(Self::DualSourceBlending),
                            _ => {}
                        }
                    }
                }
                at_stmt_start = false;

                // 2. Single-pass token-boundary defense-in-depth detection for feature-gated constructs.
                if !has_at_blend_src
                    && start > 0
                    && bytes[start - 1] == b'@'
                    && ident.starts_with(b"blend_src")
                {
                    has_at_blend_src = true;
                }

                match ident[0] {
                    b'f' if ident == b"f16" => mask.insert(Self::ShaderF16),
                    b'b' => {
                        if ident == b"blend_src" {
                            has_blend_src_ident = true;
                        } else if ident == b"binding_array" {
                            mask.insert(Self::BindingArray);
                        }
                    }
                    b'c' if ident == b"clip_distances" => mask.insert(Self::ClipDistances),
                    b's' if !mask.contains(Self::Subgroups) && is_wgsl_subgroup_ident(ident) => {
                        mask.insert(Self::Subgroups);
                    }
                    b'q' if !mask.contains(Self::Subgroups) && is_wgsl_quad_ident(ident) => {
                        mask.insert(Self::Subgroups);
                    }
                    _ => {}
                }

                if !mask.contains(Self::Bgra8UnormStorage)
                    && ident.len() >= 18
                    && (ident.ends_with(b"texture_storage_1d")
                        || ident.ends_with(b"texture_storage_2d")
                        || ident.ends_with(b"texture_storage_2d_array")
                        || ident.ends_with(b"texture_storage_3d"))
                {
                    let tail = src[i..].trim_start();
                    if let Some(after_lt) = tail.strip_prefix('<')
                        && let Some(close_idx) = after_lt.find('>')
                        && contains_wgsl_ident(&after_lt[..close_idx], "bgra8unorm")
                    {
                        mask.insert(Self::Bgra8UnormStorage);
                    }
                }
            } else if b == b';' {
                at_stmt_start = true;
                i += 1;
            } else if b.is_ascii_whitespace() {
                i += 1;
            } else if b < 0x80 {
                at_stmt_start = false;
                i += 1;
            } else {
                let ch = src[i..].chars().next().unwrap_or('\0');
                if !ch.is_whitespace() {
                    at_stmt_start = false;
                }
                i += ch.len_utf8();
            }
        }

        if has_blend_src_ident && has_at_blend_src {
            mask.insert(Self::DualSourceBlending);
        }

        mask.to_btree_set()
    }

    /// Deterministically detect optional WebGPU features required by a SPIR-V 32-bit word stream.
    ///
    /// Performs full bounds-checked framing validation without panicking on empty or malformed data.
    pub fn required_for_spirv_words(words: &[u32]) -> Result<BTreeSet<Self>, SpirvStreamError> {
        if words.len() < SPIRV_HEADER_WORDS {
            return Err(SpirvStreamError::TooShort {
                actual_words: words.len(),
                min_words: SPIRV_HEADER_WORDS,
            });
        }
        let magic = words[0];
        if magic != SPIRV_MAGIC {
            return Err(SpirvStreamError::InvalidMagic {
                magic,
                is_big_endian: magic == SPIRV_MAGIC.swap_bytes(),
            });
        }

        let mut mask = FeatureMask::EMPTY;
        let mut offset = SPIRV_HEADER_WORDS;
        while offset < words.len() {
            let header = words[offset];
            let word_count = (header >> 16) as usize;
            let opcode = (header & 0xffff) as u16;
            if word_count == 0 {
                return Err(SpirvStreamError::InvalidWordCount {
                    word_offset: offset,
                    opcode,
                });
            }
            let Some(end) = offset.checked_add(word_count) else {
                return Err(SpirvStreamError::TruncatedInstruction {
                    word_offset: offset,
                    opcode,
                    declared_words: word_count,
                    available_words: words.len() - offset,
                });
            };
            if end > words.len() {
                return Err(SpirvStreamError::TruncatedInstruction {
                    word_offset: offset,
                    opcode,
                    declared_words: word_count,
                    available_words: words.len() - offset,
                });
            }

            let inst = &words[offset..end];
            match opcode {
                OP_CAPABILITY => {
                    if let Some(&cap) = inst.get(1) {
                        match cap {
                            CAP_FLOAT16 => mask.insert(Self::ShaderF16),
                            CAP_CLIP_DISTANCE => mask.insert(Self::ClipDistances),
                            CAP_SUBGROUP_DISPATCH
                            | CAP_GROUP_NON_UNIFORM
                            | CAP_GROUP_NON_UNIFORM_VOTE
                            | CAP_GROUP_NON_UNIFORM_ARITHMETIC
                            | CAP_GROUP_NON_UNIFORM_BALLOT
                            | CAP_GROUP_NON_UNIFORM_SHUFFLE
                            | CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE
                            | CAP_GROUP_NON_UNIFORM_CLUSTERED
                            | CAP_GROUP_NON_UNIFORM_QUAD
                            | CAP_SUBGROUP_BALLOT_KHR
                            | CAP_SUBGROUP_VOTE_KHR
                            | CAP_GROUP_NON_UNIFORM_PARTITIONED_EXT
                            | CAP_GROUP_NON_UNIFORM_ROTATE_KHR => mask.insert(Self::Subgroups),
                            _ => {}
                        }
                    }
                }
                OP_EXTENSION => {
                    if !mask.contains(Self::Subgroups)
                        && let Some(ext_name) = decode_spirv_string(&inst[1..])
                    {
                        match ext_name.as_str() {
                            "SPV_KHR_shader_ballot"
                            | "SPV_KHR_shader_vote"
                            | "SPV_KHR_subgroup_uniform_control_flow"
                            | "SPV_KHR_subgroup_rotate"
                            | "SPV_KHR_shader_subgroup_extended_types" => {
                                mask.insert(Self::Subgroups);
                            }
                            _ => {}
                        }
                    }
                }
                OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                    if !mask.contains(Self::Subgroups)
                        && let Some(&mode) = inst.get(2)
                        && matches!(
                            mode,
                            EXEC_MODE_SUBGROUP_SIZE
                                | EXEC_MODE_SUBGROUPS_PER_WORKGROUP
                                | EXEC_MODE_SUBGROUPS_PER_WORKGROUP_ID
                                | EXEC_MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR
                        )
                    {
                        mask.insert(Self::Subgroups);
                    }
                }
                OP_TYPE_FLOAT => {
                    if let Some(&width) = inst.get(2)
                        && width == 16
                    {
                        mask.insert(Self::ShaderF16);
                    }
                }
                _ => {}
            }

            offset = end;
        }

        Ok(mask.to_btree_set())
    }

    /// Deterministically detect optional WebGPU features required by a parsed [`naga::Module`].
    pub fn required_for_naga_module(module: &naga::Module) -> BTreeSet<Self> {
        let mut mask = FeatureMask::EMPTY;

        for (_, ty) in module.types.iter() {
            match &ty.inner {
                naga::TypeInner::Scalar(scalar)
                | naga::TypeInner::Vector { scalar, .. }
                | naga::TypeInner::Matrix { scalar, .. }
                | naga::TypeInner::Atomic(scalar) => {
                    if scalar.kind == naga::ScalarKind::Float && scalar.width == 2 {
                        mask.insert(Self::ShaderF16);
                    }
                }
                naga::TypeInner::Image {
                    class:
                        naga::ImageClass::Storage {
                            format: naga::StorageFormat::Bgra8Unorm,
                            ..
                        },
                    ..
                } => {
                    mask.insert(Self::Bgra8UnormStorage);
                }
                naga::TypeInner::Struct { members, .. } => {
                    for member in members {
                        if let Some(binding) = &member.binding {
                            collect_naga_binding_features(binding, &mut mask);
                        }
                    }
                }
                naga::TypeInner::BindingArray { .. } => {
                    mask.insert(Self::BindingArray);
                }
                _ => {}
            }
        }

        let mut worklist: Vec<&naga::Block> = Vec::new();
        for ep in &module.entry_points {
            collect_naga_function_features(&ep.function, &mut mask, &mut worklist);
        }
        for (_, func) in module.functions.iter() {
            collect_naga_function_features(func, &mut mask, &mut worklist);
        }

        mask.to_btree_set()
    }
}

impl fmt::Display for WebGpuFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compact bitset over [`WebGpuFeature`] (15 variants) used during hot scanning passes before
/// materializing the final canonical `BTreeSet`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FeatureMask(u16);

impl FeatureMask {
    const EMPTY: Self = Self(0);

    #[inline]
    const fn bit(feature: WebGpuFeature) -> u16 {
        1u16 << (feature as u8)
    }

    #[inline]
    fn insert(&mut self, feature: WebGpuFeature) {
        self.0 |= Self::bit(feature);
    }

    #[inline]
    const fn contains(self, feature: WebGpuFeature) -> bool {
        (self.0 & Self::bit(feature)) != 0
    }

    fn to_btree_set(self) -> BTreeSet<WebGpuFeature> {
        let mut out = BTreeSet::new();
        if self.0 == 0 {
            return out;
        }
        for &feature in WebGpuFeature::ALL {
            if self.contains(feature) {
                out.insert(feature);
            }
        }
        out
    }
}

fn is_astc_texture_format_bytes(fmt: &[u8]) -> bool {
    let Some(rest) = fmt.strip_prefix(b"astc-") else {
        return false;
    };
    let Some(dims) = rest
        .strip_suffix(b"-unorm-srgb")
        .or_else(|| rest.strip_suffix(b"-unorm"))
    else {
        return false;
    };
    matches!(
        dims,
        b"4x4"
            | b"5x4"
            | b"5x5"
            | b"6x5"
            | b"6x6"
            | b"8x5"
            | b"8x6"
            | b"8x8"
            | b"10x5"
            | b"10x6"
            | b"10x8"
            | b"10x10"
            | b"12x10"
            | b"12x12"
    )
}

#[inline]
fn has_wgsl_comment(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'/' && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') {
            return true;
        }
        i += 1;
    }
    false
}

fn strip_wgsl_comments(src: &str) -> Cow<'_, str> {
    let bytes = src.as_bytes();
    if !has_wgsl_comment(bytes) {
        return Cow::Borrowed(src);
    }

    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut chunk_start = 0usize;
    let mut block_depth: usize = 0;

    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth = block_depth.saturating_add(1);
                out.push_str("  ");
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                out.push_str("  ");
                i += 2;
                if block_depth == 0 {
                    chunk_start = i;
                }
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
                i += 1;
            }
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            if chunk_start < i {
                out.push_str(&src[chunk_start..i]);
            }
            out.push_str("  ");
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
            chunk_start = i;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            if chunk_start < i {
                out.push_str(&src[chunk_start..i]);
            }
            block_depth = 1;
            out.push_str("  ");
            i += 2;
        } else {
            i += 1;
        }
    }

    if block_depth == 0 && chunk_start < bytes.len() {
        out.push_str(&src[chunk_start..]);
    }

    Cow::Owned(out)
}

#[inline]
fn is_wgsl_ident_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn contains_wgsl_ident(src: &str, ident: &str) -> bool {
    if ident.is_empty() || src.len() < ident.len() {
        return false;
    }
    let bytes = src.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = src[start..].find(ident) {
        let idx = start + rel;
        let end = idx + ident.len();
        let before_ok = idx == 0 || !is_wgsl_ident_char(bytes[idx - 1]);
        let after_ok = end == bytes.len() || !is_wgsl_ident_char(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

#[inline]
fn is_wgsl_subgroup_ident(ident: &[u8]) -> bool {
    let Some(suffix) = ident.strip_prefix(b"subgroup") else {
        return false;
    };
    matches!(
        suffix,
        b"_size"
            | b"_invocation_id"
            | b"Ballot"
            | b"Add"
            | b"Mul"
            | b"Min"
            | b"Max"
            | b"And"
            | b"Or"
            | b"Xor"
            | b"All"
            | b"Any"
            | b"Elect"
            | b"Broadcast"
            | b"BroadcastFirst"
            | b"Shuffle"
            | b"ShuffleXor"
            | b"ShuffleUp"
            | b"ShuffleDown"
            | b"ExclusiveAdd"
            | b"ExclusiveMul"
            | b"InclusiveAdd"
            | b"InclusiveMul"
    )
}

#[inline]
fn is_wgsl_quad_ident(ident: &[u8]) -> bool {
    let Some(suffix) = ident.strip_prefix(b"quad") else {
        return false;
    };
    matches!(
        suffix,
        b"Broadcast" | b"SwapX" | b"SwapY" | b"SwapDiagonal"
    )
}

fn collect_naga_binding_features(binding: &naga::Binding, mask: &mut FeatureMask) {
    match binding {
        naga::Binding::BuiltIn(builtin) => match builtin {
            naga::BuiltIn::SubgroupSize
            | naga::BuiltIn::SubgroupInvocationId
            | naga::BuiltIn::NumSubgroups
            | naga::BuiltIn::SubgroupId => {
                mask.insert(WebGpuFeature::Subgroups);
            }
            naga::BuiltIn::ClipDistances => {
                mask.insert(WebGpuFeature::ClipDistances);
            }
            _ => {}
        },
        naga::Binding::Location {
            blend_src: Some(_), ..
        } => {
            mask.insert(WebGpuFeature::DualSourceBlending);
        }
        _ => {}
    }
}

fn collect_naga_function_features<'a>(
    func: &'a naga::Function,
    mask: &mut FeatureMask,
    worklist: &mut Vec<&'a naga::Block>,
) {
    for arg in &func.arguments {
        if let Some(binding) = &arg.binding {
            collect_naga_binding_features(binding, mask);
        }
    }
    if let Some(result) = &func.result
        && let Some(binding) = &result.binding
    {
        collect_naga_binding_features(binding, mask);
    }

    // Expressions and statements inside function bodies only ever contribute `Subgroups`;
    // skip scanning them once `Subgroups` is already detected.
    if mask.contains(WebGpuFeature::Subgroups) {
        return;
    }

    for (_, expr) in func.expressions.iter() {
        if matches!(expr, naga::Expression::SubgroupOperationResult { .. }) {
            mask.insert(WebGpuFeature::Subgroups);
            return;
        }
    }

    worklist.clear();
    worklist.push(&func.body);
    while let Some(block) = worklist.pop() {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::SubgroupBallot { .. }
                | naga::Statement::SubgroupCollectiveOperation { .. }
                | naga::Statement::SubgroupGather { .. } => {
                    mask.insert(WebGpuFeature::Subgroups);
                    worklist.clear();
                    return;
                }
                naga::Statement::Block(inner) => worklist.push(inner),
                naga::Statement::If { accept, reject, .. } => {
                    worklist.push(reject);
                    worklist.push(accept);
                }
                naga::Statement::Switch { cases, .. } => {
                    for case in cases.iter().rev() {
                        worklist.push(&case.body);
                    }
                }
                naga::Statement::Loop {
                    body, continuing, ..
                } => {
                    worklist.push(continuing);
                    worklist.push(body);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_alloc_format_and_name_classifiers_match_case_insensitively() {
        assert_eq!(
            WebGpuFeature::from_name("  TEXTURE-COMPRESSION-BC "),
            Some(WebGpuFeature::TextureCompressionBc)
        );
        assert_eq!(WebGpuFeature::from_name("   "), None);
        assert_eq!(
            WebGpuFeature::required_for_texture_format(" BC7-RGBA-UNORM-SRGB "),
            Some(WebGpuFeature::TextureCompressionBc)
        );
        assert_eq!(
            WebGpuFeature::required_for_texture_format("ASTC-12x12-UNORM-SRGB"),
            Some(WebGpuFeature::TextureCompressionAstc)
        );
        assert_eq!(
            WebGpuFeature::required_for_texture_format("rgba8unorm"),
            None
        );
        assert_eq!(
            WebGpuFeature::required_for_texture_format(
                "extremely-long-non-existent-texture-format-name-over-32-bytes"
            ),
            None
        );
        assert_eq!(
            WebGpuFeature::required_for_storage_texture_format(" BGRA8UNORM "),
            Some(WebGpuFeature::Bgra8UnormStorage)
        );
        assert_eq!(
            WebGpuFeature::required_for_render_attachment_format("RG11B10UFLOAT"),
            Some(WebGpuFeature::Rg11b10UfloatRenderable)
        );
        assert_eq!(
            WebGpuFeature::required_for_filterable_float_format(" RGBA32FLOAT "),
            Some(WebGpuFeature::Float32Filterable)
        );
    }

    #[test]
    fn single_pass_wgsl_scanner_ignores_comments_and_non_boundary_identifiers() {
        let clean = r#"
// enable f16;
/* enable subgroups; /* nested @blend_src(1) */ texture_storage_2d<bgra8unorm, write> */
fn main() {
    let my_f16 = 1.0;
    let f16_val = 2.0;
    let clip_distances2 = 3.0;
    let binding_array_len = 4u;
    let blend_src = 5u;
    let subgroupAdded = 6u;
}
"#;
        assert!(
            WebGpuFeature::required_for_wgsl_source(clean).is_empty(),
            "commented directives and partial identifiers must NOT trigger features"
        );

        let full = r#"
enable f16, dual_source_blending;
@group(0) @binding(0) var stex: texture_storage_2d_array<bgra8unorm, write>;
@group(0) @binding(1) var arr: binding_array<texture_2d<f32>, 4>;
struct Out {
    @location(0) @blend_src(0) c0: vec4<f32>,
    @builtin(clip_distances) clips: array<f32, 4>,
}
fn work(x: u32) -> u32 {
    return quadSwapDiagonal(x);
}
"#;
        let feats = WebGpuFeature::required_for_wgsl_source(full);
        assert!(feats.contains(&WebGpuFeature::ShaderF16));
        assert!(feats.contains(&WebGpuFeature::DualSourceBlending));
        assert!(feats.contains(&WebGpuFeature::Bgra8UnormStorage));
        assert!(feats.contains(&WebGpuFeature::BindingArray));
        assert!(feats.contains(&WebGpuFeature::ClipDistances));
        assert!(feats.contains(&WebGpuFeature::Subgroups));
        assert_eq!(feats.len(), 6);

        // No-comment fast path borrows without allocating.
        assert!(matches!(
            strip_wgsl_comments("fn main() { let x = 1u; }"),
            Cow::Borrowed(_)
        ));
    }
}
