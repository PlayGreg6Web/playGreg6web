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
        let normalized = name.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return None;
        }
        Self::ALL
            .iter()
            .copied()
            .find(|feature| feature.as_str() == normalized)
    }

    /// Return the optional WebGPU feature required to create or sample a texture with `format`.
    ///
    /// Returns `None` for baseline core WebGPU texture formats as well as empty or unknown strings.
    pub fn required_for_texture_format(format: &str) -> Option<Self> {
        let normalized = format.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            return None;
        }
        match normalized.as_str() {
            "bc1-rgba-unorm"
            | "bc1-rgba-unorm-srgb"
            | "bc2-rgba-unorm"
            | "bc2-rgba-unorm-srgb"
            | "bc3-rgba-unorm"
            | "bc3-rgba-unorm-srgb"
            | "bc4-r-unorm"
            | "bc4-r-snorm"
            | "bc5-rg-unorm"
            | "bc5-rg-snorm"
            | "bc6h-rgb-ufloat"
            | "bc6h-rgb-float"
            | "bc7-rgba-unorm"
            | "bc7-rgba-unorm-srgb" => Some(Self::TextureCompressionBc),
            "depth32float-stencil8" => Some(Self::Depth32FloatStencil8),
            "etc2-rgb8unorm"
            | "etc2-rgb8unorm-srgb"
            | "etc2-rgb8a1unorm"
            | "etc2-rgb8a1unorm-srgb"
            | "etc2-rgba8unorm"
            | "etc2-rgba8unorm-srgb"
            | "eac-r11unorm"
            | "eac-r11snorm"
            | "eac-rg11unorm"
            | "eac-rg11snorm" => Some(Self::TextureCompressionEtc2),
            other if is_astc_texture_format(other) => Some(Self::TextureCompressionAstc),
            _ => None,
        }
    }

    /// Return the optional WebGPU feature required to bind a storage texture with `format`.
    pub fn required_for_storage_texture_format(format: &str) -> Option<Self> {
        let normalized = format.trim().to_ascii_lowercase();
        if normalized == "bgra8unorm" {
            Some(Self::Bgra8UnormStorage)
        } else {
            None
        }
    }

    /// Return the optional WebGPU feature required to use `format` as a render/depth attachment.
    pub fn required_for_render_attachment_format(format: &str) -> Option<Self> {
        let normalized = format.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "depth32float-stencil8" => Some(Self::Depth32FloatStencil8),
            "rg11b10ufloat" => Some(Self::Rg11b10UfloatRenderable),
            _ => None,
        }
    }

    /// Return `Some(Float32Filterable)` when `format` is a 32-bit float texture sampled with a
    /// filtering sampler (`r32float`, `rg32float`, `rgba32float`).
    pub fn required_for_filterable_float_format(format: &str) -> Option<Self> {
        let normalized = format.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "r32float" | "rg32float" | "rgba32float" => Some(Self::Float32Filterable),
            _ => None,
        }
    }

    /// Deterministically detect optional WebGPU features required by a WGSL source module.
    ///
    /// Safely ignores empty inputs, line comments (`//`), and nested block comments (`/* ... */`).
    pub fn required_for_wgsl_source(wgsl: &str) -> BTreeSet<Self> {
        let mut features = BTreeSet::new();
        if wgsl.trim().is_empty() {
            return features;
        }

        let stripped = strip_wgsl_comments(wgsl);

        // 1. Parse `enable <ext1>, <ext2>;` directives.
        for stmt in stripped.split(';') {
            let trimmed = stmt.trim_start();
            if let Some(rest) = trimmed.strip_prefix("enable")
                && rest.starts_with(|c: char| c.is_ascii_whitespace())
            {
                for item in rest.split(',') {
                    match item.trim() {
                        "f16" => {
                            features.insert(Self::ShaderF16);
                        }
                        "subgroups" => {
                            features.insert(Self::Subgroups);
                        }
                        "clip_distances" => {
                            features.insert(Self::ClipDistances);
                        }
                        "dual_source_blending" => {
                            features.insert(Self::DualSourceBlending);
                        }
                        _ => {}
                    }
                }
            }
        }

        // 2. Token-boundary defense-in-depth detection for feature-gated WGSL constructs.
        if contains_wgsl_ident(&stripped, "f16") {
            features.insert(Self::ShaderF16);
        }
        if contains_wgsl_ident(&stripped, "blend_src") && stripped.contains("@blend_src") {
            features.insert(Self::DualSourceBlending);
        }
        if contains_wgsl_ident(&stripped, "clip_distances") {
            features.insert(Self::ClipDistances);
        }
        if uses_wgsl_bgra8unorm_storage(&stripped) {
            features.insert(Self::Bgra8UnormStorage);
        }
        if uses_wgsl_subgroups(&stripped) {
            features.insert(Self::Subgroups);
        }
        if contains_wgsl_ident(&stripped, "binding_array") {
            features.insert(Self::BindingArray);
        }

        features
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

        let mut features = BTreeSet::new();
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
                            CAP_FLOAT16 => {
                                features.insert(Self::ShaderF16);
                            }
                            CAP_CLIP_DISTANCE => {
                                features.insert(Self::ClipDistances);
                            }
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
                            | CAP_GROUP_NON_UNIFORM_ROTATE_KHR => {
                                features.insert(Self::Subgroups);
                            }
                            _ => {}
                        }
                    }
                }
                OP_EXTENSION => {
                    if let Some(ext_name) = decode_spirv_string(&inst[1..]) {
                        match ext_name.as_str() {
                            "SPV_KHR_shader_ballot"
                            | "SPV_KHR_shader_vote"
                            | "SPV_KHR_subgroup_uniform_control_flow"
                            | "SPV_KHR_subgroup_rotate"
                            | "SPV_KHR_shader_subgroup_extended_types" => {
                                features.insert(Self::Subgroups);
                            }
                            _ => {}
                        }
                    }
                }
                OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                    if let Some(&mode) = inst.get(2)
                        && matches!(
                            mode,
                            EXEC_MODE_SUBGROUP_SIZE
                                | EXEC_MODE_SUBGROUPS_PER_WORKGROUP
                                | EXEC_MODE_SUBGROUPS_PER_WORKGROUP_ID
                                | EXEC_MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR
                        )
                    {
                        features.insert(Self::Subgroups);
                    }
                }
                OP_TYPE_FLOAT => {
                    if let Some(&width) = inst.get(2)
                        && width == 16
                    {
                        features.insert(Self::ShaderF16);
                    }
                }
                _ => {}
            }

            offset = end;
        }

        Ok(features)
    }

    /// Deterministically detect optional WebGPU features required by a parsed [`naga::Module`].
    pub fn required_for_naga_module(module: &naga::Module) -> BTreeSet<Self> {
        let mut features = BTreeSet::new();

        for (_, ty) in module.types.iter() {
            match &ty.inner {
                naga::TypeInner::Scalar(scalar)
                | naga::TypeInner::Vector { scalar, .. }
                | naga::TypeInner::Matrix { scalar, .. }
                | naga::TypeInner::Atomic(scalar) => {
                    if scalar.kind == naga::ScalarKind::Float && scalar.width == 2 {
                        features.insert(Self::ShaderF16);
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
                    features.insert(Self::Bgra8UnormStorage);
                }
                naga::TypeInner::Struct { members, .. } => {
                    for member in members {
                        if let Some(binding) = &member.binding {
                            collect_naga_binding_features(binding, &mut features);
                        }
                    }
                }
                naga::TypeInner::BindingArray { .. } => {
                    features.insert(Self::BindingArray);
                }
                _ => {}
            }
        }

        for ep in &module.entry_points {
            collect_naga_function_features(&ep.function, &mut features);
        }
        for (_, func) in module.functions.iter() {
            collect_naga_function_features(func, &mut features);
        }

        features
    }
}

impl fmt::Display for WebGpuFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn is_astc_texture_format(fmt: &str) -> bool {
    let Some(rest) = fmt.strip_prefix("astc-") else {
        return false;
    };
    let Some(dims) = rest
        .strip_suffix("-unorm-srgb")
        .or_else(|| rest.strip_suffix("-unorm"))
    else {
        return false;
    };
    matches!(
        dims,
        "4x4"
            | "5x4"
            | "5x5"
            | "6x5"
            | "6x6"
            | "8x5"
            | "8x6"
            | "8x8"
            | "10x5"
            | "10x6"
            | "10x8"
            | "10x10"
            | "12x10"
            | "12x12"
    )
}

fn strip_wgsl_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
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
            out.push_str("  ");
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                out.push(' ');
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            out.push_str("  ");
            i += 2;
        } else {
            let ch = src[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    out
}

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

fn uses_wgsl_bgra8unorm_storage(stripped: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "texture_storage_1d",
        "texture_storage_2d",
        "texture_storage_2d_array",
        "texture_storage_3d",
    ];
    for prefix in PREFIXES {
        let mut start = 0usize;
        while let Some(rel) = stripped[start..].find(prefix) {
            let after_prefix = start + rel + prefix.len();
            let tail = stripped[after_prefix..].trim_start();
            if let Some(after_lt) = tail.strip_prefix('<')
                && let Some(close_idx) = after_lt.find('>')
                && contains_wgsl_ident(&after_lt[..close_idx], "bgra8unorm")
            {
                return true;
            }
            start = after_prefix;
        }
    }
    false
}

fn uses_wgsl_subgroups(stripped: &str) -> bool {
    const SUBGROUP_TOKENS: &[&str] = &[
        "subgroup_size",
        "subgroup_invocation_id",
        "subgroupBallot",
        "subgroupAdd",
        "subgroupMul",
        "subgroupMin",
        "subgroupMax",
        "subgroupAnd",
        "subgroupOr",
        "subgroupXor",
        "subgroupAll",
        "subgroupAny",
        "subgroupElect",
        "subgroupBroadcast",
        "subgroupBroadcastFirst",
        "subgroupShuffle",
        "subgroupShuffleXor",
        "subgroupShuffleUp",
        "subgroupShuffleDown",
        "subgroupExclusiveAdd",
        "subgroupExclusiveMul",
        "subgroupInclusiveAdd",
        "subgroupInclusiveMul",
        "quadBroadcast",
        "quadSwapX",
        "quadSwapY",
        "quadSwapDiagonal",
    ];
    SUBGROUP_TOKENS
        .iter()
        .any(|token| contains_wgsl_ident(stripped, token))
}

fn collect_naga_binding_features(binding: &naga::Binding, features: &mut BTreeSet<WebGpuFeature>) {
    match binding {
        naga::Binding::BuiltIn(builtin) => match builtin {
            naga::BuiltIn::SubgroupSize
            | naga::BuiltIn::SubgroupInvocationId
            | naga::BuiltIn::NumSubgroups
            | naga::BuiltIn::SubgroupId => {
                features.insert(WebGpuFeature::Subgroups);
            }
            naga::BuiltIn::ClipDistances => {
                features.insert(WebGpuFeature::ClipDistances);
            }
            _ => {}
        },
        naga::Binding::Location {
            blend_src: Some(_), ..
        } => {
            features.insert(WebGpuFeature::DualSourceBlending);
        }
        _ => {}
    }
}

fn collect_naga_function_features(func: &naga::Function, features: &mut BTreeSet<WebGpuFeature>) {
    for arg in &func.arguments {
        if let Some(binding) = &arg.binding {
            collect_naga_binding_features(binding, features);
        }
    }
    if let Some(result) = &func.result
        && let Some(binding) = &result.binding
    {
        collect_naga_binding_features(binding, features);
    }

    for (_, expr) in func.expressions.iter() {
        if matches!(expr, naga::Expression::SubgroupOperationResult { .. }) {
            features.insert(WebGpuFeature::Subgroups);
        }
    }

    let mut worklist: Vec<&naga::Block> = vec![&func.body];
    while let Some(block) = worklist.pop() {
        for stmt in block.iter() {
            match stmt {
                naga::Statement::SubgroupBallot { .. }
                | naga::Statement::SubgroupCollectiveOperation { .. }
                | naga::Statement::SubgroupGather { .. } => {
                    features.insert(WebGpuFeature::Subgroups);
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
