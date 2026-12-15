//! Over-limit lossless inline-sampler compaction (`maxSamplersPerShaderStage = 16`).
//!
//! WebGPU 1.0 / D3D12 caps every shader stage at `16` sampler bindings, whereas RDNA2/Xbox
//! shaders have no 16-sampler hardware ceiling because S# descriptors live in SGPRs. Shaders
//! combining descriptor-table samplers, a lane-indexed sampler heap, and multiple static
//! (`InlineSampler`) descriptors can reach `17+` live samplers even after exact-source dedup
//! and dead-binding pruning.
//!
//! When `counts.samplers > limits.max_samplers`, this pass losslessly compacts eligible
//! `WgslBindingSource::InlineSampler { sdwords }` globals (never touching table/heap/unresolved
//! samplers or group-3 runtime bindings, and never mixing `sampler` with `sampler_comparison`)
//! across four strictly ordered tiers, stopping as soon as `counts.samplers <= limits.max_samplers`:
//!
//! 1. **Tier 1 (Exact API-independent S# equivalence):** Two plausible inline samplers whose
//!    decoded D3D12/WebGPU sampler state is identical (differing only in hardware-internal/unused
//!    S# bits such as `perf_mip`, `perf_z`, `z_filter`, or `depth_compare_func` on non-comparison
//!    samplers).
//! 2. **Tier 2 (Cube-only address-mode invariance):** An inline sampler with
//!    `disable_cube_wrap == false` whose every reference in the module is an `ImageSample` on an
//!    `ImageDimension::Cube` texture (`texture_cube` / `texture_cube_array`) ignores address modes
//!    (`clamp_x/y/z`) and border color across WebGPU, D3D12, Vulkan, Metal, and RDNA2. It folds
//!    losslessly onto any inline sampler with identical non-address properties.
//! 3. **Tier 3 (Integer-LOD mipmap-filter invariance):** An inline sampler (`max_anisotropy == 1`,
//!    `lod_bias == 0`) whose every reference is a non-gather `ImageSample` at a compile-time
//!    integer LOD (`SampleLevel::Zero` or `SampleLevel::Exact(const_int)`) produces the exact same
//!    texel under `mipmapFilter = Nearest` and `mipmapFilter = Linear` whenever both samplers
//!    clamp every used LOD to the exact same integer level.
//! 4. **Tier 4 (WebGPU 1.0 effective descriptor equivalence):** Inline samplers that map to the
//!    bit-identical WebGPU 1.0 `GPUSamplerDescriptor` in `runtime/gpu/state_bridge_format_helpers.cpp`
//!    (e.g., `SQ_TEX_CLAMP_BORDER` and `SQ_TEX_CLAMP_LAST_TEXEL` both map to `ClampToEdge`;
//!    `lod_bias` is unsupported in WebGPU 1.0).

use naga::{
    AddressSpace, Expression, Function, GlobalVariable, Handle, ImageDimension, Literal, Module,
    SampleLevel, TypeInner,
};

use super::{
    GlobalAction, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts, StageBindingLimits,
    collect_call_arg_globals, rebuild_globals_with_remap, sync_bindings_with_module,
    visit_expr_children_bp,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

#[inline]
const fn bits(word: u32, lo: u32, width: u32) -> u32 {
    (word >> lo) & ((1u32 << width) - 1)
}

/// Mirror `gfx10::plausible_sampler` (`runtime/gpu/gfx10_descriptors.cpp:501`) and
/// `bridge::decode_sampler_words` (`runtime/gpu/descriptor_words.cpp:555`).
#[inline]
const fn is_plausible_sampler(w: [u32; 4]) -> bool {
    (w[0] | w[1] | w[2] | w[3]) != 0
        && (w[3] & 0x3fff_f000) == 0
        && bits(w[0], 9, 3) <= 4
        && bits(w[0], 29, 2) <= 2
        && bits(w[2], 24, 2) <= 2
}

/// Mirror `gfx10::d3d12_from_clamp` (`runtime/gpu/gfx10_descriptors.cpp:663`):
/// `1=Wrap, 2=Mirror, 3=Clamp, 4=Border, 5=MirrorOnce`.
#[inline]
const fn d3d12_from_clamp(clamp: u32) -> u8 {
    const TABLE: [u8; 8] = [1, 2, 3, 5, 4, 5, 4, 5];
    if clamp < 8 { TABLE[clamp as usize] } else { 1 }
}

/// Mirror `bridge::to_address_mode` (`runtime/gpu/state_bridge_format_helpers.cpp:32`):
/// `0=Repeat, 1=MirrorRepeat, 2=ClampToEdge`.
#[inline]
const fn wgpu_from_d3d12_address(d3d12_mode: u8) -> u8 {
    match d3d12_mode {
        1 => 0,     // WRAP -> Repeat
        2 | 5 => 1, // MIRROR / MIRROR_ONCE -> MirrorRepeat
        _ => 2,     // CLAMP / BORDER -> ClampToEdge
    }
}

/// Mirror `gfx10::s6_8_to_bias` sign-extension (`runtime/gpu/gfx10_descriptors.cpp:647`).
#[inline]
const fn sign_extend_s6_8(raw: u32) -> i16 {
    let v = (raw & 0x3fff) as i16;
    if (v & 0x2000) != 0 {
        v - 0x4000
    } else {
        v
    }
}

/// Decoded GFX10 S# inline sampler state matching `gfx10_descriptors.cpp` and
/// `state_bridge_format_helpers.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodedInlineSampler {
    comparison: bool,
    compare_func: u8,
    d3d12_address: [u8; 3],
    wgpu_address: [u8; 3],
    border_color_type: u8,
    border_color_ptr: u16,
    mag_linear: bool,
    min_linear: bool,
    mip_linear: bool,
    max_anisotropy: u8,
    lod_min_raw: u16,
    lod_max_raw: u16,
    lod_bias_raw: i16,
    filter_mode: u8,
    force_degamma: bool,
    skip_degamma: bool,
    force_unnormalized: bool,
    disable_cube_wrap: bool,
}

impl DecodedInlineSampler {
    fn decode(w: [u32; 4], comparison: bool) -> Option<Self> {
        if !is_plausible_sampler(w) {
            return None;
        }
        let clamp_x = bits(w[0], 0, 3);
        let clamp_y = bits(w[0], 3, 3);
        let clamp_z = bits(w[0], 6, 3);
        let d3d12_address = [
            d3d12_from_clamp(clamp_x),
            d3d12_from_clamp(clamp_y),
            d3d12_from_clamp(clamp_z),
        ];
        let wgpu_address = [
            wgpu_from_d3d12_address(d3d12_address[0]),
            wgpu_from_d3d12_address(d3d12_address[1]),
            wgpu_from_d3d12_address(d3d12_address[2]),
        ];
        let uses_border = d3d12_address.contains(&4);
        let border_color_type = if uses_border {
            bits(w[3], 30, 2) as u8
        } else {
            0
        };
        let border_color_ptr = if uses_border && border_color_type == 3 {
            bits(w[3], 0, 12) as u16
        } else {
            0
        };

        let max_aniso_ratio = bits(w[0], 9, 3);
        let depth_compare_func = bits(w[0], 12, 3);
        let force_unnormalized = bits(w[0], 15, 1) != 0;
        let force_degamma = bits(w[0], 20, 1) != 0;
        let disable_cube_wrap = bits(w[0], 28, 1) != 0;
        let filter_mode = bits(w[0], 29, 2) as u8;
        let skip_degamma = bits(w[0], 31, 1) != 0;

        let min_lod_bits = bits(w[1], 0, 12) as u16;
        let max_lod_bits = bits(w[1], 12, 12) as u16;
        let lod_bias_raw = sign_extend_s6_8(bits(w[2], 0, 14));
        let xy_mag_filter = bits(w[2], 20, 2);
        let xy_min_filter = bits(w[2], 22, 2);
        let mip_filter = bits(w[2], 26, 2);

        let aniso = xy_mag_filter >= 2 || xy_min_filter >= 2;
        let mag_linear = aniso || (xy_mag_filter & 1) != 0;
        let min_linear = aniso || (xy_min_filter & 1) != 0;
        let mip_linear = aniso || mip_filter == 2;
        let max_anisotropy = if aniso {
            1u8 << max_aniso_ratio.min(4)
        } else {
            1
        };
        let (lod_min_raw, lod_max_raw) = if mip_filter == 0 {
            (0, 0)
        } else {
            (min_lod_bits, max_lod_bits.max(min_lod_bits))
        };
        let compare_func = if comparison {
            (depth_compare_func & 7) as u8
        } else {
            0
        };

        Some(Self {
            comparison,
            compare_func,
            d3d12_address,
            wgpu_address,
            border_color_type,
            border_color_ptr,
            mag_linear,
            min_linear,
            mip_linear,
            max_anisotropy,
            lod_min_raw,
            lod_max_raw,
            lod_bias_raw,
            filter_mode,
            force_degamma,
            skip_degamma,
            force_unnormalized,
            disable_cube_wrap,
        })
    }

    #[inline]
    fn has_exact_wgpu_address(&self) -> bool {
        self.d3d12_address.iter().all(|&m| (1..=3).contains(&m))
    }

    #[inline]
    fn is_clamp_to_edge(&self) -> bool {
        self.d3d12_address == [3, 3, 3]
    }

    #[inline]
    fn lod_min_f32(&self) -> f32 {
        f32::from(self.lod_min_raw) / 256.0
    }

    #[inline]
    fn lod_max_f32(&self) -> f32 {
        f32::from(self.lod_max_raw) / 256.0
    }

    /// True if every constant integer LOD in `[min_lod, max_lod]` clamps identically under `self`
    /// and `target` to an exact integer mip level.
    fn clamps_int_lods_identically(&self, target: &Self, min_lod: f32, max_lod: f32) -> bool {
        let s_min = self.lod_min_f32();
        let s_max = self.lod_max_f32();
        let t_min = target.lod_min_f32();
        let t_max = target.lod_max_f32();
        if s_min <= min_lod && max_lod <= s_max && t_min <= min_lod && max_lod <= t_max {
            return true;
        }
        self.lod_min_raw == target.lod_min_raw
            && self.lod_max_raw == target.lod_max_raw
            && (self.lod_min_raw & 0xff) == 0
            && (self.lod_max_raw & 0xff) == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ExactApiKey {
    comparison: bool,
    compare_func: u8,
    d3d12_address: [u8; 3],
    border_color_type: u8,
    border_color_ptr: u16,
    mag_linear: bool,
    min_linear: bool,
    mip_linear: bool,
    max_anisotropy: u8,
    lod_min_raw: u16,
    lod_max_raw: u16,
    lod_bias_raw: i16,
    filter_mode: u8,
    force_degamma: bool,
    skip_degamma: bool,
    force_unnormalized: bool,
    disable_cube_wrap: bool,
}

impl From<DecodedInlineSampler> for ExactApiKey {
    fn from(d: DecodedInlineSampler) -> Self {
        Self {
            comparison: d.comparison,
            compare_func: d.compare_func,
            d3d12_address: d.d3d12_address,
            border_color_type: d.border_color_type,
            border_color_ptr: d.border_color_ptr,
            mag_linear: d.mag_linear,
            min_linear: d.min_linear,
            mip_linear: d.mip_linear,
            max_anisotropy: d.max_anisotropy,
            lod_min_raw: d.lod_min_raw,
            lod_max_raw: d.lod_max_raw,
            lod_bias_raw: d.lod_bias_raw,
            filter_mode: d.filter_mode,
            force_degamma: d.force_degamma,
            skip_degamma: d.skip_degamma,
            force_unnormalized: d.force_unnormalized,
            disable_cube_wrap: d.disable_cube_wrap,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CubeInvariantKey {
    comparison: bool,
    compare_func: u8,
    mag_linear: bool,
    min_linear: bool,
    mip_linear: bool,
    max_anisotropy: u8,
    lod_min_raw: u16,
    lod_max_raw: u16,
    lod_bias_raw: i16,
    filter_mode: u8,
    force_degamma: bool,
    skip_degamma: bool,
    force_unnormalized: bool,
}

impl From<DecodedInlineSampler> for CubeInvariantKey {
    fn from(d: DecodedInlineSampler) -> Self {
        Self {
            comparison: d.comparison,
            compare_func: d.compare_func,
            mag_linear: d.mag_linear,
            min_linear: d.min_linear,
            mip_linear: d.mip_linear,
            max_anisotropy: d.max_anisotropy,
            lod_min_raw: d.lod_min_raw,
            lod_max_raw: d.lod_max_raw,
            lod_bias_raw: d.lod_bias_raw,
            filter_mode: d.filter_mode,
            force_degamma: d.force_degamma,
            skip_degamma: d.skip_degamma,
            force_unnormalized: d.force_unnormalized,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MipInvariantKey {
    comparison: bool,
    compare_func: u8,
    d3d12_address: [u8; 3],
    border_color_type: u8,
    border_color_ptr: u16,
    mag_linear: bool,
    min_linear: bool,
    filter_mode: u8,
    force_degamma: bool,
    skip_degamma: bool,
    force_unnormalized: bool,
    disable_cube_wrap: bool,
}

impl From<DecodedInlineSampler> for MipInvariantKey {
    fn from(d: DecodedInlineSampler) -> Self {
        Self {
            comparison: d.comparison,
            compare_func: d.compare_func,
            d3d12_address: d.d3d12_address,
            border_color_type: d.border_color_type,
            border_color_ptr: d.border_color_ptr,
            mag_linear: d.mag_linear,
            min_linear: d.min_linear,
            filter_mode: d.filter_mode,
            force_degamma: d.force_degamma,
            skip_degamma: d.skip_degamma,
            force_unnormalized: d.force_unnormalized,
            disable_cube_wrap: d.disable_cube_wrap,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WgpuEffectiveKey {
    comparison: bool,
    compare_func: u8,
    wgpu_address: [u8; 3],
    mag_linear: bool,
    min_linear: bool,
    mip_linear: bool,
    max_anisotropy: u8,
    lod_min_raw: u16,
    lod_max_raw: u16,
    filter_mode: u8,
    force_degamma: bool,
    skip_degamma: bool,
    force_unnormalized: bool,
    disable_cube_wrap: bool,
}

impl From<DecodedInlineSampler> for WgpuEffectiveKey {
    fn from(d: DecodedInlineSampler) -> Self {
        Self {
            comparison: d.comparison,
            compare_func: d.compare_func,
            wgpu_address: d.wgpu_address,
            mag_linear: d.mag_linear,
            min_linear: d.min_linear,
            mip_linear: d.mip_linear,
            max_anisotropy: d.max_anisotropy,
            lod_min_raw: d.lod_min_raw,
            lod_max_raw: d.lod_max_raw,
            filter_mode: d.filter_mode,
            force_degamma: d.force_degamma,
            skip_degamma: d.skip_degamma,
            force_unnormalized: d.force_unnormalized,
            disable_cube_wrap: d.disable_cube_wrap,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SamplerUsage {
    sample_uses: usize,
    all_cube: bool,
    all_exact_int_lod: bool,
    min_const_lod: f32,
    max_const_lod: f32,
    has_other_use: bool,
}

impl Default for SamplerUsage {
    fn default() -> Self {
        Self {
            sample_uses: 0,
            all_cube: true,
            all_exact_int_lod: true,
            min_const_lod: f32::INFINITY,
            max_const_lod: f32::NEG_INFINITY,
            has_other_use: false,
        }
    }
}

impl SamplerUsage {
    #[inline]
    fn is_cube_only(&self) -> bool {
        self.sample_uses > 0 && self.all_cube && !self.has_other_use
    }

    #[inline]
    fn is_exact_int_lod_only(&self) -> bool {
        self.sample_uses > 0
            && self.all_exact_int_lod
            && !self.has_other_use
            && self.min_const_lod <= self.max_const_lod
    }

    #[inline]
    fn record_const_lod(&mut self, lod: f32) {
        self.min_const_lod = self.min_const_lod.min(lod);
        self.max_const_lod = self.max_const_lod.max(lod);
    }
}

struct InlineSamplerEntry {
    slot: (u32, u32),
    handle: Handle<GlobalVariable>,
    decoded: DecodedInlineSampler,
    usage: SamplerUsage,
}

fn eval_const_int_lod_expr(expr: &Expression) -> Option<f32> {
    match *expr {
        Expression::Literal(Literal::F32(v)) if v.is_finite() && v >= 0.0 && v.fract() == 0.0 => {
            Some(v)
        }
        Expression::Literal(Literal::AbstractFloat(v))
            if v.is_finite() && v >= 0.0 && v.fract() == 0.0 =>
        {
            Some(v as f32)
        }
        Expression::Literal(Literal::I32(v)) if v >= 0 => Some(v as f32),
        Expression::Literal(Literal::U32(v)) => Some(v as f32),
        Expression::ZeroValue(_) => Some(0.0),
        _ => None,
    }
}

fn const_exact_integer_lod(
    module: &Module,
    func: &Function,
    expr_h: Handle<Expression>,
) -> Option<f32> {
    let expr = func.expressions.try_get(expr_h).ok()?;
    if let Some(v) = eval_const_int_lod_expr(expr) {
        return Some(v);
    }
    if let Expression::Constant(c) = *expr {
        let init = module.constants[c].init;
        let gexpr = module.global_expressions.try_get(init).ok()?;
        return eval_const_int_lod_expr(gexpr);
    }
    None
}

fn image_is_cube(module: &Module, func: &Function, image_h: Handle<Expression>) -> bool {
    let Ok(Expression::GlobalVariable(img_g)) = func.expressions.try_get(image_h) else {
        return false;
    };
    let ty = module.global_variables[*img_g].ty;
    matches!(
        module.types[ty].inner,
        TypeInner::Image {
            dim: ImageDimension::Cube,
            ..
        }
    )
}

fn collect_inline_sampler_entries(
    module: &Module,
    bindings: &[WgslBindingInfo],
    scan_uses: bool,
) -> Vec<InlineSamplerEntry> {
    let slot_index = SlotIndex::new(bindings);
    let mut entries: Vec<InlineSamplerEntry> = Vec::new();

    for (handle, var) in module.global_variables.iter() {
        if var.space != AddressSpace::Handle {
            continue;
        }
        let TypeInner::Sampler { comparison } = module.types[var.ty].inner else {
            continue;
        };
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP {
            continue;
        }
        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
            continue;
        };
        let Some(WgslBindingSource::InlineSampler { sdwords }) = bindings[b_idx].source else {
            continue;
        };
        let Some(decoded) = DecodedInlineSampler::decode(sdwords, comparison) else {
            continue;
        };
        entries.push(InlineSamplerEntry {
            slot: (rb.group, rb.binding),
            handle,
            decoded,
            usage: SamplerUsage::default(),
        });
    }

    if !scan_uses || entries.len() < 2 {
        return entries;
    }

    let call_args = collect_call_arg_globals(module);
    let mut global_to_entry: Vec<Option<usize>> = vec![None; module.global_variables.len()];
    for (ei, entry) in entries.iter_mut().enumerate() {
        global_to_entry[entry.handle.index()] = Some(ei);
        if call_args[entry.handle.index()] {
            entry.usage.has_other_use = true;
            entry.usage.all_cube = false;
            entry.usage.all_exact_int_lod = false;
        }
    }

    let mut expr_to_entry: Vec<Option<usize>> = Vec::new();
    let all_funcs = module
        .functions
        .iter()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter().map(|ep| &ep.function));

    for func in all_funcs {
        expr_to_entry.clear();
        expr_to_entry.resize(func.expressions.len(), None);
        for (eh, expr) in func.expressions.iter() {
            if let Expression::GlobalVariable(g) = *expr {
                expr_to_entry[eh.index()] = global_to_entry[g.index()];
            }
        }
        for (_, expr) in func.expressions.iter() {
            if let Expression::ImageSample {
                image,
                sampler,
                gather,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                ..
            } = expr
            {
                if let Some(ei) = expr_to_entry[sampler.index()] {
                    let u = &mut entries[ei].usage;
                    u.sample_uses += 1;
                    if !image_is_cube(module, func, *image) {
                        u.all_cube = false;
                    }
                    if gather.is_some() {
                        u.all_exact_int_lod = false;
                    } else {
                        match *level {
                            SampleLevel::Zero => u.record_const_lod(0.0),
                            SampleLevel::Exact(lvl_h) => {
                                if let Some(k) = const_exact_integer_lod(module, func, lvl_h) {
                                    u.record_const_lod(k);
                                } else {
                                    u.all_exact_int_lod = false;
                                }
                            }
                            SampleLevel::Auto
                            | SampleLevel::Bias(_)
                            | SampleLevel::Gradient { .. } => {
                                u.all_exact_int_lod = false;
                            }
                        }
                    }
                }
                let mut mark_unexpected = |child: Handle<Expression>| {
                    if let Some(ei) = expr_to_entry[child.index()] {
                        let u = &mut entries[ei].usage;
                        u.has_other_use = true;
                        u.all_cube = false;
                        u.all_exact_int_lod = false;
                    }
                };
                mark_unexpected(*image);
                mark_unexpected(*coordinate);
                if let Some(a) = *array_index {
                    mark_unexpected(a);
                }
                if let Some(o) = *offset {
                    mark_unexpected(o);
                }
                match *level {
                    SampleLevel::Exact(e) | SampleLevel::Bias(e) => mark_unexpected(e),
                    SampleLevel::Gradient { x, y } => {
                        mark_unexpected(x);
                        mark_unexpected(y);
                    }
                    SampleLevel::Auto | SampleLevel::Zero => {}
                }
                if let Some(d) = *depth_ref {
                    mark_unexpected(d);
                }
            } else {
                visit_expr_children_bp(expr, |child| {
                    if let Some(ei) = expr_to_entry[child.index()] {
                        let u = &mut entries[ei].usage;
                        u.has_other_use = true;
                        u.all_cube = false;
                        u.all_exact_int_lod = false;
                    }
                });
            }
        }
    }

    entries
}

fn apply_redirects(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    redirects: &[(Handle<GlobalVariable>, Handle<GlobalVariable>)],
) -> usize {
    if redirects.is_empty() {
        return 0;
    }
    let mut actions = vec![GlobalAction::Keep; module.global_variables.len()];
    let mut folded = 0usize;
    for &(dup, target) in redirects {
        if dup != target && actions[dup.index()] == GlobalAction::Keep {
            actions[dup.index()] = GlobalAction::Redirect(target);
            folded += 1;
        }
    }
    if folded > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    folded
}

/// Tier 1: fold inline samplers with identical API-independent decoded sampler state.
fn fold_exact_api_inline_samplers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
) -> usize {
    let mut entries = collect_inline_sampler_entries(module, bindings, false);
    if entries.len() < 2 {
        return 0;
    }
    entries.sort_unstable_by_key(|e| (ExactApiKey::from(e.decoded), e.slot));

    let mut redirects: Vec<(Handle<GlobalVariable>, Handle<GlobalVariable>)> = Vec::new();
    let mut primary_idx = 0usize;
    for i in 1..entries.len() {
        if ExactApiKey::from(entries[i].decoded) == ExactApiKey::from(entries[primary_idx].decoded)
        {
            redirects.push((entries[i].handle, entries[primary_idx].handle));
        } else {
            primary_idx = i;
        }
    }
    apply_redirects(module, bindings, &redirects)
}

/// Tier 2: fold cube-only inline samplers (`disable_cube_wrap == false`, every use on
/// `texture_cube` / `texture_cube_array`) onto any inline sampler sharing identical non-address
/// properties.
fn fold_cube_only_inline_samplers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
) -> usize {
    let entries = collect_inline_sampler_entries(module, bindings, true);
    let mut candidates: Vec<InlineSamplerEntry> = entries
        .into_iter()
        .filter(|e| !e.decoded.disable_cube_wrap)
        .collect();
    if candidates.len() < 2 {
        return 0;
    }
    // Sort by `(CubeInvariantKey, is_cube_only, !exact_wgpu_address, !is_clamp_to_edge, slot)`.
    // Thus within each key group:
    // - Any non-cube-only sampler comes first (`is_cube_only == false`) and serves as the survivor
    //   for every cube-only sampler in that group.
    // - If all samplers in the group are cube-only, exact non-border `ClampToEdge` wins first,
    //   then other exact address modes, then lowest `(group, binding)`.
    candidates.sort_unstable_by_key(|e| {
        (
            CubeInvariantKey::from(e.decoded),
            e.usage.is_cube_only(),
            !e.decoded.has_exact_wgpu_address(),
            !e.decoded.is_clamp_to_edge(),
            e.slot,
        )
    });

    let mut redirects: Vec<(Handle<GlobalVariable>, Handle<GlobalVariable>)> = Vec::new();
    let mut group_start = 0usize;
    while group_start < candidates.len() {
        let key = CubeInvariantKey::from(candidates[group_start].decoded);
        let mut group_end = group_start + 1;
        while group_end < candidates.len()
            && CubeInvariantKey::from(candidates[group_end].decoded) == key
        {
            group_end += 1;
        }
        if group_end - group_start >= 2 {
            let survivor = candidates[group_start].handle;
            for entry in &candidates[(group_start + 1)..group_end] {
                if entry.usage.is_cube_only() {
                    redirects.push((entry.handle, survivor));
                }
            }
        }
        group_start = group_end;
    }
    apply_redirects(module, bindings, &redirects)
}

/// Tier 3: fold integer-LOD-only inline samplers (`max_anisotropy == 1`, `lod_bias == 0`) onto
/// compatible inline samplers differing only in `mipmapFilter` (and compatible LOD clamp range).
fn fold_int_lod_mip_invariant_inline_samplers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
) -> usize {
    let entries = collect_inline_sampler_entries(module, bindings, true);
    let mut candidates: Vec<InlineSamplerEntry> = entries
        .into_iter()
        .filter(|e| e.decoded.max_anisotropy == 1 && e.decoded.lod_bias_raw == 0)
        .collect();
    if candidates.len() < 2 {
        return 0;
    }
    // Non-foldable samplers (`!is_exact_int_lod_only`) sort first so they are always kept as
    // targets; among foldable samplers, prefer `mip_linear == true`, wider LOD range, lowest slot.
    candidates.sort_unstable_by_key(|e| {
        (
            MipInvariantKey::from(e.decoded),
            e.usage.is_exact_int_lod_only(),
            !e.decoded.mip_linear,
            e.decoded.lod_min_raw,
            std::cmp::Reverse(e.decoded.lod_max_raw),
            e.slot,
        )
    });

    let mut redirects: Vec<(Handle<GlobalVariable>, Handle<GlobalVariable>)> = Vec::new();
    let mut group_start = 0usize;
    while group_start < candidates.len() {
        let key = MipInvariantKey::from(candidates[group_start].decoded);
        let mut group_end = group_start + 1;
        while group_end < candidates.len()
            && MipInvariantKey::from(candidates[group_end].decoded) == key
        {
            group_end += 1;
        }
        if group_end - group_start >= 2 {
            let mut kept: Vec<usize> = Vec::new();
            for idx in group_start..group_end {
                let entry = &candidates[idx];
                if !entry.usage.is_exact_int_lod_only() {
                    kept.push(idx);
                    continue;
                }
                let target = kept.iter().copied().find(|&ki| {
                    entry.decoded.clamps_int_lods_identically(
                        &candidates[ki].decoded,
                        entry.usage.min_const_lod,
                        entry.usage.max_const_lod,
                    )
                });
                if let Some(ki) = target {
                    redirects.push((entry.handle, candidates[ki].handle));
                } else {
                    kept.push(idx);
                }
            }
        }
        group_start = group_end;
    }
    apply_redirects(module, bindings, &redirects)
}

/// Tier 4: fold inline samplers whose decoded WebGPU 1.0 `GPUSamplerDescriptor` is bit-identical
/// under `runtime/gpu/state_bridge_format_helpers.cpp`.
fn fold_wgpu_equivalent_inline_samplers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
) -> usize {
    let mut entries = collect_inline_sampler_entries(module, bindings, false);
    if entries.len() < 2 {
        return 0;
    }
    entries.sort_unstable_by_key(|e| {
        (
            WgpuEffectiveKey::from(e.decoded),
            !e.decoded.has_exact_wgpu_address(),
            e.decoded.lod_bias_raw != 0,
            e.slot,
        )
    });

    let mut redirects: Vec<(Handle<GlobalVariable>, Handle<GlobalVariable>)> = Vec::new();
    let mut primary_idx = 0usize;
    for i in 1..entries.len() {
        if WgpuEffectiveKey::from(entries[i].decoded)
            == WgpuEffectiveKey::from(entries[primary_idx].decoded)
        {
            redirects.push((entries[i].handle, entries[primary_idx].handle));
        } else {
            primary_idx = i;
        }
    }
    apply_redirects(module, bindings, &redirects)
}

/// Losslessly compact over-limit inline sampler bindings (`counts.samplers > limits.max_samplers`)
/// across Tiers 1..4, stopping as soon as the stage fits within `limits.max_samplers`.
///
/// Returns the number of folded sampler bindings.
pub(super) fn compact_over_limit_inline_samplers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> usize {
    let over_limit = |bindings: &[WgslBindingInfo]| {
        StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output).samplers
            > limits.max_samplers
    };
    if !over_limit(bindings) {
        return 0;
    }

    let mut total_folded = 0usize;

    // Tier 1: Exact API-independent S# equivalence.
    total_folded += fold_exact_api_inline_samplers(module, bindings);
    if !over_limit(bindings) {
        return total_folded;
    }

    // Tier 2: Cube-only address-mode invariance (lossless across WebGPU, D3D12, Vulkan, Metal).
    total_folded += fold_cube_only_inline_samplers(module, bindings);
    if !over_limit(bindings) {
        return total_folded;
    }

    // Tier 3: Integer-LOD mipmap-filter invariance.
    total_folded += fold_int_lod_mip_invariant_inline_samplers(module, bindings);
    if !over_limit(bindings) {
        return total_folded;
    }

    // Tier 4: WebGPU 1.0 effective descriptor equivalence.
    total_folded += fold_wgpu_equivalent_inline_samplers(module, bindings);
    total_folded
}
