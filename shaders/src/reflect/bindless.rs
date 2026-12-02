//! GFX10.3 bindless texture and sampler array descriptor stride validation.

use std::collections::BTreeMap;

use crate::rdna2_to_wgsl::{MAX_LANE_INDEXED_WINDOW, WgslBindingInfo, WgslBindingSource};

/// AMD GFX10.3 (RDNA2) `S#` sampler descriptor byte size (4 dwords = 16 bytes).
pub const GFX10_SAMPLER_STRIDE_BYTES: u32 = 16;

/// AMD GFX10.3 (RDNA2) `V#` buffer descriptor byte size (4 dwords = 16 bytes).
pub const GFX10_BUFFER_STRIDE_BYTES: u32 = 16;

/// AMD GFX10.3 (RDNA2) `T#` image descriptor / D3D12 table slot byte size (8 dwords = 32 bytes).
pub const GFX10_IMAGE_STRIDE_BYTES: u32 = 32;

/// Maximum aligned GFX10.3 heap descriptor stride accepted by bindless stride validation (64 bytes).
pub const GFX10_MAX_DESCRIPTOR_STRIDE_BYTES: u32 = 64;

/// Descriptor heap family for GFX10.3 bindless descriptor stride validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BindlessHeapKind {
    /// `SamplerDescriptorHeap` (`S#` = 16 bytes minimum, 16/32/64B aligned).
    Sampler,
    /// `ResourceDescriptorHeap` for buffer `V#` descriptors (16 bytes minimum, 16/32/64B aligned).
    ResourceBuffer,
    /// `ResourceDescriptorHeap` for image `T#` descriptors (32 bytes minimum, 32/64B aligned).
    ResourceImage,
}

impl BindlessHeapKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sampler => "sampler_heap",
            Self::ResourceBuffer => "resource_buffer_heap",
            Self::ResourceImage => "resource_image_heap",
        }
    }

    pub const fn min_stride_bytes(self) -> u32 {
        match self {
            Self::Sampler => GFX10_SAMPLER_STRIDE_BYTES,
            Self::ResourceBuffer => GFX10_BUFFER_STRIDE_BYTES,
            Self::ResourceImage => GFX10_IMAGE_STRIDE_BYTES,
        }
    }

    /// `true` for sampler heap, `false` for resource heap (used to check cross-binding heap consistency).
    pub const fn is_sampler_heap(self) -> bool {
        matches!(self, Self::Sampler)
    }
}

/// Specific reason a bindless texture/sampler array descriptor stride failed validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BindlessStrideErrorKind {
    ZeroStride,
    NotPowerOfTwo,
    BelowMinDescriptorSize,
    ExceedsMaxDescriptorSize,
    ShiftStrideMismatch,
    InconsistentHeapStride,
    InvalidWindowCount,
}

impl BindlessStrideErrorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZeroStride => "ZeroStride",
            Self::NotPowerOfTwo => "NotPowerOfTwo",
            Self::BelowMinDescriptorSize => "BelowMinDescriptorSize",
            Self::ExceedsMaxDescriptorSize => "ExceedsMaxDescriptorSize",
            Self::ShiftStrideMismatch => "ShiftStrideMismatch",
            Self::InconsistentHeapStride => "InconsistentHeapStride",
            Self::InvalidWindowCount => "InvalidWindowCount",
        }
    }
}

/// Structured diagnostic for an invalid or inconsistent bindless descriptor stride.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct BindlessStrideViolation {
    pub group: u32,
    pub binding: u32,
    pub name: String,
    pub heap_kind: BindlessHeapKind,
    pub stride: u32,
    pub expected_min: u32,
    pub kind: BindlessStrideErrorKind,
    pub detail: String,
}

/// Input specification for validating a bindless `binding_array` or heap-indexed descriptor stride.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindlessArrayStrideSpec {
    pub group: u32,
    pub binding: u32,
    pub name: String,
    pub heap_kind: BindlessHeapKind,
    pub stride_bytes: u32,
    pub shift: Option<u32>,
    pub max_count: Option<u32>,
}

/// Returns `true` iff `stride` is a valid non-zero power-of-two GFX10.3 descriptor stride for
/// `heap_kind` (`16`/`32`/`64` for samplers and buffers; `32`/`64` for textures/images).
pub const fn is_valid_gfx10_descriptor_stride(heap_kind: BindlessHeapKind, stride: u32) -> bool {
    stride >= heap_kind.min_stride_bytes()
        && stride <= GFX10_MAX_DESCRIPTOR_STRIDE_BYTES
        && stride.is_power_of_two()
}

/// Validate a set of bindless descriptor array / heap-indexed stride specifications for:
/// * non-zero power-of-two alignment within GFX10.3 bounds (`16`/`32`/`64` B),
/// * consistency between `shift` and `stride_bytes` (`1 << shift == stride_bytes`),
/// * valid lane-indexed window count (`1..=MAX_LANE_INDEXED_WINDOW`), and
/// * consistent stride across all bindings sharing the same `(group, sampler_vs_resource_heap)`.
pub fn validate_bindless_array_strides(
    specs: &[BindlessArrayStrideSpec],
) -> Vec<BindlessStrideViolation> {
    let mut violations = Vec::new();
    // Track canonical first-seen valid stride per `(group, is_sampler_heap)`.
    let mut heap_strides: BTreeMap<(u32, bool), (u32, String)> = BTreeMap::new();

    for spec in specs {
        let min_stride = spec.heap_kind.min_stride_bytes();
        let stride = spec.stride_bytes;

        if let Some(count) = spec.max_count
            && (count == 0 || count > MAX_LANE_INDEXED_WINDOW)
        {
            violations.push(BindlessStrideViolation {
                group: spec.group,
                binding: spec.binding,
                name: spec.name.clone(),
                heap_kind: spec.heap_kind,
                stride,
                expected_min: min_stride,
                kind: BindlessStrideErrorKind::InvalidWindowCount,
                detail: format!(
                    "bindless binding '{}' @group({}) @binding({}) has invalid window max_count={} (expected 1..={})",
                    spec.name, spec.group, spec.binding, count, MAX_LANE_INDEXED_WINDOW
                ),
            });
        }

        if stride == 0 {
            violations.push(BindlessStrideViolation {
                group: spec.group,
                binding: spec.binding,
                name: spec.name.clone(),
                heap_kind: spec.heap_kind,
                stride,
                expected_min: min_stride,
                kind: BindlessStrideErrorKind::ZeroStride,
                detail: format!(
                    "bindless {} binding '{}' @group({}) @binding({}) has zero descriptor stride (minimum {} bytes)",
                    spec.heap_kind.as_str(),
                    spec.name,
                    spec.group,
                    spec.binding,
                    min_stride
                ),
            });
            continue;
        }

        if !stride.is_power_of_two() {
            violations.push(BindlessStrideViolation {
                group: spec.group,
                binding: spec.binding,
                name: spec.name.clone(),
                heap_kind: spec.heap_kind,
                stride,
                expected_min: min_stride,
                kind: BindlessStrideErrorKind::NotPowerOfTwo,
                detail: format!(
                    "bindless {} binding '{}' @group({}) @binding({}) has non-power-of-two stride {} bytes (expected 16/32/64)",
                    spec.heap_kind.as_str(),
                    spec.name,
                    spec.group,
                    spec.binding,
                    stride
                ),
            });
        } else if stride < min_stride {
            violations.push(BindlessStrideViolation {
                group: spec.group,
                binding: spec.binding,
                name: spec.name.clone(),
                heap_kind: spec.heap_kind,
                stride,
                expected_min: min_stride,
                kind: BindlessStrideErrorKind::BelowMinDescriptorSize,
                detail: format!(
                    "bindless {} binding '{}' @group({}) @binding({}) stride {} bytes is smaller than GFX10.3 minimum {} bytes",
                    spec.heap_kind.as_str(),
                    spec.name,
                    spec.group,
                    spec.binding,
                    stride,
                    min_stride
                ),
            });
        } else if stride > GFX10_MAX_DESCRIPTOR_STRIDE_BYTES {
            violations.push(BindlessStrideViolation {
                group: spec.group,
                binding: spec.binding,
                name: spec.name.clone(),
                heap_kind: spec.heap_kind,
                stride,
                expected_min: min_stride,
                kind: BindlessStrideErrorKind::ExceedsMaxDescriptorSize,
                detail: format!(
                    "bindless {} binding '{}' @group({}) @binding({}) stride {} bytes exceeds GFX10.3 maximum {} bytes",
                    spec.heap_kind.as_str(),
                    spec.name,
                    spec.group,
                    spec.binding,
                    stride,
                    GFX10_MAX_DESCRIPTOR_STRIDE_BYTES
                ),
            });
        }

        if let Some(shift) = spec.shift {
            let expected_from_shift = if shift < 32 {
                Some(1u32 << shift)
            } else {
                None
            };
            if expected_from_shift != Some(stride) {
                violations.push(BindlessStrideViolation {
                    group: spec.group,
                    binding: spec.binding,
                    name: spec.name.clone(),
                    heap_kind: spec.heap_kind,
                    stride,
                    expected_min: min_stride,
                    kind: BindlessStrideErrorKind::ShiftStrideMismatch,
                    detail: format!(
                        "bindless {} binding '{}' @group({}) @binding({}) shift {} (1<<{} = {:?}B) disagrees with stride {}B",
                        spec.heap_kind.as_str(),
                        spec.name,
                        spec.group,
                        spec.binding,
                        shift,
                        shift,
                        expected_from_shift,
                        stride
                    ),
                });
            }
        }

        if is_valid_gfx10_descriptor_stride(spec.heap_kind, stride) {
            let key = (spec.group, spec.heap_kind.is_sampler_heap());
            match heap_strides.get(&key) {
                Some((prev_stride, prev_name)) if *prev_stride != stride => {
                    violations.push(BindlessStrideViolation {
                        group: spec.group,
                        binding: spec.binding,
                        name: spec.name.clone(),
                        heap_kind: spec.heap_kind,
                        stride,
                        expected_min: *prev_stride,
                        kind: BindlessStrideErrorKind::InconsistentHeapStride,
                        detail: format!(
                            "bindless {} binding '{}' @group({}) @binding({}) uses stride {}B, conflicting with '{}' stride {}B in the same heap/group",
                            spec.heap_kind.as_str(),
                            spec.name,
                            spec.group,
                            spec.binding,
                            stride,
                            prev_name,
                            prev_stride
                        ),
                    });
                }
                Some(_) => {}
                None => {
                    heap_strides.insert(key, (stride, spec.name.clone()));
                }
            }
        }
    }

    violations.sort();
    violations
}

pub(super) fn infer_resource_heap_kind(wgsl_kind: &str) -> BindlessHeapKind {
    match wgsl_kind {
        "uniform" | "storage" | "read-only-storage" | "read_only_storage" => {
            BindlessHeapKind::ResourceBuffer
        }
        "sampler" | "comparison_sampler" | "sampler_comparison" => BindlessHeapKind::Sampler,
        _ => BindlessHeapKind::ResourceImage,
    }
}

/// Normalize a heap-indexed binding's `(stride, shift, max_count)` into a
/// [`BindlessArrayStrideSpec`] or direct window-count violation, matching `origin_analysis.rs`
/// and `runtime/gpu/stage_reflection.cpp`:
/// - Pre-scaled byte-offset heap accesses (`shift == 0 && stride == 1`, or `shift == 0 && stride == 0`
///   for `cbv_indexed_*` / `lane_indexed_*` where `stride == 0` derives `1 << shift`) skip
///   descriptor-stride checks while still validating `max_count` in `1..=MAX_LANE_INDEXED_WINDOW`.
/// - Explicit byte-stride heap accesses with `shift == 0 && stride > 1` validate `stride` directly
///   without requiring `1 << 0 == stride`.
/// - Shift-encoded heap accesses (`shift > 0`) validate `stride` against `1 << shift`.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_heap_stride_check(
    specs: &mut Vec<BindlessArrayStrideSpec>,
    direct_violations: &mut Vec<BindlessStrideViolation>,
    group: u32,
    binding: u32,
    name: String,
    heap_kind: BindlessHeapKind,
    stride: u32,
    shift: u32,
    allow_zero_stride_from_shift: bool,
    max_count: Option<u32>,
) {
    let is_prescaled_byte_offset =
        shift == 0 && (stride == 1 || (allow_zero_stride_from_shift && stride == 0));
    if is_prescaled_byte_offset {
        if let Some(count) = max_count
            && (count == 0 || count > MAX_LANE_INDEXED_WINDOW)
        {
            direct_violations.push(BindlessStrideViolation {
                group,
                binding,
                name: name.clone(),
                heap_kind,
                stride,
                expected_min: heap_kind.min_stride_bytes(),
                kind: BindlessStrideErrorKind::InvalidWindowCount,
                detail: format!(
                    "bindless {} binding '{}' @group({}) @binding({}) has invalid lane_indexed max_count {} (expected 1..={})",
                    heap_kind.as_str(),
                    name,
                    group,
                    binding,
                    count,
                    MAX_LANE_INDEXED_WINDOW
                ),
            });
        }
        return;
    }

    let (effective_stride, checked_shift) = if shift == 0 {
        (stride, None)
    } else if allow_zero_stride_from_shift && stride == 0 && shift < 32 {
        (1u32 << shift, Some(shift))
    } else {
        (stride, Some(shift))
    };

    specs.push(BindlessArrayStrideSpec {
        group,
        binding,
        name,
        heap_kind,
        stride_bytes: effective_stride,
        shift: checked_shift,
        max_count,
    });
}

/// Validate all heap-indexed (`sampler_heap`, `resource_heap`, `cbv_indexed_*_heap`,
/// `lane_indexed_*_heap`) descriptor strides on a slice of translated [`WgslBindingInfo`] records.
pub fn validate_bindless_binding_strides(
    bindings: &[WgslBindingInfo],
) -> Vec<BindlessStrideViolation> {
    let mut specs = Vec::new();
    let mut violations = Vec::new();
    for b in bindings {
        let Some(src) = b.source else {
            continue;
        };
        match src {
            WgslBindingSource::SamplerHeap {
                stride,
                index_shift,
                ..
            } => {
                push_heap_stride_check(
                    &mut specs,
                    &mut violations,
                    b.group,
                    b.binding,
                    b.name.clone(),
                    BindlessHeapKind::Sampler,
                    stride,
                    index_shift,
                    false,
                    None,
                );
            }
            WgslBindingSource::ResourceHeap {
                stride,
                index_shift,
                ..
            } => {
                push_heap_stride_check(
                    &mut specs,
                    &mut violations,
                    b.group,
                    b.binding,
                    b.name.clone(),
                    infer_resource_heap_kind(b.kind),
                    stride,
                    index_shift,
                    false,
                    None,
                );
            }
            WgslBindingSource::CbvIndexedSamplerHeap(h)
            | WgslBindingSource::Cbv2IndexedSamplerHeap { heap: h, .. } => {
                push_heap_stride_check(
                    &mut specs,
                    &mut violations,
                    b.group,
                    b.binding,
                    b.name.clone(),
                    BindlessHeapKind::Sampler,
                    h.stride,
                    h.shift,
                    true,
                    None,
                );
            }
            WgslBindingSource::CbvIndexedResourceHeap(h)
            | WgslBindingSource::Cbv2IndexedResourceHeap { heap: h, .. } => {
                push_heap_stride_check(
                    &mut specs,
                    &mut violations,
                    b.group,
                    b.binding,
                    b.name.clone(),
                    infer_resource_heap_kind(b.kind),
                    h.stride,
                    h.shift,
                    true,
                    None,
                );
            }
            WgslBindingSource::LaneIndexedSamplerHeap(h)
            | WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset { heap: h, .. } => {
                push_heap_stride_check(
                    &mut specs,
                    &mut violations,
                    b.group,
                    b.binding,
                    b.name.clone(),
                    BindlessHeapKind::Sampler,
                    h.stride,
                    h.shift,
                    true,
                    Some(h.max_count),
                );
            }
            WgslBindingSource::LaneIndexedResourceHeap(h)
            | WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { heap: h, .. } => {
                push_heap_stride_check(
                    &mut specs,
                    &mut violations,
                    b.group,
                    b.binding,
                    b.name.clone(),
                    infer_resource_heap_kind(b.kind),
                    h.stride,
                    h.shift,
                    true,
                    Some(h.max_count),
                );
            }
            _ => {}
        }
    }
    violations.extend(validate_bindless_array_strides(&specs));
    violations.sort();
    violations
}
