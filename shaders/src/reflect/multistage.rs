//! Multi-stage reflection binding collision detection and automatic stage-offset resolution.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::convert::ShaderStage;

use super::pipeline::{LimitViolation, check_pipeline_limits, merge_stages};
use super::types::{
    BindingArraySize, BindingLayout, BindingSide, EntryPointReflection, MAX_REFLECTED_GROUPS,
    PipelineLayoutDesc, ReflectError, ReflectedBinding, ResourceKind, TextureSampleType,
    binding_side_for,
};

/// Default binding-index base used when deterministically remapping a secondary stage's
/// colliding bindings (matches `FRAGMENT_REFLECTED_BINDING_OFFSET` in `rdna2_to_wgsl.rs`).
pub const DEFAULT_SECONDARY_STAGE_BINDING_OFFSET: u32 = 128;

/// Classification of a cross-stage or intra-stage binding collision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BindingCollisionKind {
    DuplicateWithinStage,
    ResourceKindMismatch,
    BufferTypeMismatch,
    DynamicOffsetMismatch,
    MinBindingSizeMismatch,
    SamplerTypeMismatch,
    TextureSampleTypeMismatch,
    TextureViewDimensionMismatch,
    TextureMultisampledMismatch,
    StorageTextureAccessMismatch,
    StorageTextureFormatMismatch,
    StorageTextureViewDimensionMismatch,
    BindingArrayMismatch,
}

impl BindingCollisionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DuplicateWithinStage => "DuplicateWithinStage",
            Self::ResourceKindMismatch => "ResourceKindMismatch",
            Self::BufferTypeMismatch => "BufferTypeMismatch",
            Self::DynamicOffsetMismatch => "DynamicOffsetMismatch",
            Self::MinBindingSizeMismatch => "MinBindingSizeMismatch",
            Self::SamplerTypeMismatch => "SamplerTypeMismatch",
            Self::TextureSampleTypeMismatch => "TextureSampleTypeMismatch",
            Self::TextureViewDimensionMismatch => "TextureViewDimensionMismatch",
            Self::TextureMultisampledMismatch => "TextureMultisampledMismatch",
            Self::StorageTextureAccessMismatch => "StorageTextureAccessMismatch",
            Self::StorageTextureFormatMismatch => "StorageTextureFormatMismatch",
            Self::StorageTextureViewDimensionMismatch => "StorageTextureViewDimensionMismatch",
            Self::BindingArrayMismatch => "BindingArrayMismatch",
        }
    }
}

/// Deterministic diagnostic describing a `(group, binding)` collision across or within stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingCollision {
    pub group: u32,
    pub binding: u32,
    pub kind: BindingCollisionKind,
    pub first: BindingSide,
    pub second: BindingSide,
    /// `true` when baseline WebGPU layout merging can reconcile both sides without remapping
    /// (for example taking `max(minBindingSize)` when `strict_min_binding_size == false`, or
    /// promoting `unfilterable-float` + `float` -> `float`).
    pub resolvable_by_merge: bool,
    pub detail: String,
}

/// Deterministic record of a secondary-stage binding remapped to avoid a cross-stage collision.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct StageBindingRemap {
    pub stage: ShaderStage,
    pub entry_point: String,
    pub group: u32,
    pub old_binding: u32,
    pub new_binding: u32,
    pub name: Option<String>,
}

/// Policy controlling multi-stage reflection collision detection and stage-offset resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiStageMergeOptions {
    /// When `true`, mismatched `min_binding_size` across stages is treated as a hard collision
    /// requiring stage-offset remapping instead of taking `max(min_a, min_b)`.
    pub strict_min_binding_size: bool,
    /// When `true`, `TextureSampleType::Float` + `TextureSampleType::UnfilterableFloat` on the
    /// same `(group, binding)` reconciles to `Float` without remapping.
    pub allow_float_filterability_promotion: bool,
    /// When `true`, permits `[Compute, Fragment]` pipelines (mesh shaders lowered to compute
    /// paired with a fragment shader, e.g. MS+PS in G66/S62).
    pub allow_mesh_compute_with_fragment: bool,
    /// Starting binding index for remapping colliding secondary-stage bindings within a group.
    pub secondary_stage_binding_offset: u32,
}

impl Default for MultiStageMergeOptions {
    fn default() -> Self {
        Self {
            strict_min_binding_size: false,
            allow_float_filterability_promotion: true,
            allow_mesh_compute_with_fragment: true,
            secondary_stage_binding_offset: DEFAULT_SECONDARY_STAGE_BINDING_OFFSET,
        }
    }
}

/// Complete result of multi-stage collision detection and automatic non-colliding resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiStageMergeReport {
    pub layout: PipelineLayoutDesc,
    pub collisions: Vec<BindingCollision>,
    pub remaps: Vec<StageBindingRemap>,
    pub resolved_stages: Vec<EntryPointReflection>,
    pub limit_violations: Vec<LimitViolation>,
}

impl MultiStageMergeReport {
    /// `true` if any detected collision could not be reconciled by direct layout merging.
    pub fn has_hard_conflicts(&self) -> bool {
        self.collisions.iter().any(|c| !c.resolvable_by_merge)
    }

    /// `true` if any shared buffer binding differed in `min_binding_size` across stages.
    pub fn has_min_binding_size_mismatches(&self) -> bool {
        self.collisions
            .iter()
            .any(|c| c.kind == BindingCollisionKind::MinBindingSizeMismatch)
    }

    /// `true` if one or more secondary-stage bindings were remapped to avoid collisions.
    pub fn was_remapped(&self) -> bool {
        !self.remaps.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotSignature {
    resource: ResourceKind,
    layout: Option<BindingLayout>,
    binding_array: Option<BindingArraySize>,
}

impl SlotSignature {
    #[inline]
    const fn from_binding(b: &ReflectedBinding) -> Self {
        Self {
            resource: b.resource,
            layout: b.layout,
            binding_array: b.binding_array,
        }
    }
}

/// Zero-allocation predicate returning `true` iff two bindings at the same `(group, binding)` have
/// any hard conflict that cannot be reconciled by layout merging (exact equivalent of
/// `push_binding_pair_collisions(...).any(|c| !c.resolvable_by_merge)`).
#[inline]
fn has_hard_binding_conflict(
    a: SlotSignature,
    b: SlotSignature,
    options: &MultiStageMergeOptions,
) -> bool {
    if a.binding_array != b.binding_array || a.resource != b.resource {
        return true;
    }
    match (a.layout, b.layout) {
        (
            Some(BindingLayout::Buffer {
                ty: ty_a,
                has_dynamic_offset: dyn_a,
                min_binding_size: size_a,
            }),
            Some(BindingLayout::Buffer {
                ty: ty_b,
                has_dynamic_offset: dyn_b,
                min_binding_size: size_b,
            }),
        ) => {
            ty_a != ty_b
                || dyn_a != dyn_b
                || (size_a != size_b && options.strict_min_binding_size)
        }
        (Some(BindingLayout::Sampler { ty: ty_a }), Some(BindingLayout::Sampler { ty: ty_b })) => {
            ty_a != ty_b
        }
        (
            Some(BindingLayout::Texture {
                sample_type: st_a,
                view_dimension: vd_a,
                multisampled: ms_a,
            }),
            Some(BindingLayout::Texture {
                sample_type: st_b,
                view_dimension: vd_b,
                multisampled: ms_b,
            }),
        ) => {
            if vd_a != vd_b || ms_a != ms_b {
                return true;
            }
            if st_a != st_b {
                let promotable = options.allow_float_filterability_promotion
                    && matches!(
                        (st_a, st_b),
                        (
                            TextureSampleType::Float,
                            TextureSampleType::UnfilterableFloat
                        ) | (
                            TextureSampleType::UnfilterableFloat,
                            TextureSampleType::Float
                        )
                    );
                return !promotable;
            }
            false
        }
        (
            Some(BindingLayout::StorageTexture {
                access: acc_a,
                format: fmt_a,
                view_dimension: vd_a,
            }),
            Some(BindingLayout::StorageTexture {
                access: acc_b,
                format: fmt_b,
                view_dimension: vd_b,
            }),
        ) => acc_a != acc_b || fmt_a != fmt_b || vd_a != vd_b,
        (Some(la), Some(lb)) if la.member_name() != lb.member_name() => true,
        (Some(_), None) | (None, Some(_)) => true,
        _ => false,
    }
}

/// Push all detected collisions between two bindings sharing `(group, binding)` into `out`,
/// lazily constructing `BindingSide`s only when at least one collision is actually emitted.
#[allow(clippy::too_many_arguments)]
fn push_binding_pair_collisions(
    first_stage: ShaderStage,
    first_ep: &str,
    first_binding: &ReflectedBinding,
    second_stage: ShaderStage,
    second_ep: &str,
    second_binding: &ReflectedBinding,
    options: &MultiStageMergeOptions,
    out: &mut Vec<BindingCollision>,
) {
    // Fast-path: identical signatures have zero collisions -> zero allocations!
    if first_binding.binding_array == second_binding.binding_array
        && first_binding.resource == second_binding.resource
        && first_binding.layout == second_binding.layout
    {
        return;
    }

    let group = first_binding.group;
    let binding = first_binding.binding;
    let mut cached_sides: Option<(BindingSide, BindingSide)> = None;
    let mut push = |kind: BindingCollisionKind, resolvable_by_merge: bool, detail: String| {
        let (first_side, second_side) = cached_sides.get_or_insert_with(|| {
            (
                binding_side_for(first_stage, first_ep, first_binding),
                binding_side_for(second_stage, second_ep, second_binding),
            )
        });
        out.push(BindingCollision {
            group,
            binding,
            kind,
            first: first_side.clone(),
            second: second_side.clone(),
            resolvable_by_merge,
            detail,
        });
    };

    if first_binding.binding_array != second_binding.binding_array {
        push(
            BindingCollisionKind::BindingArrayMismatch,
            false,
            format!(
                "@group({group}) @binding({binding}) binding_array mismatch: {:?} vs {:?}",
                first_binding.binding_array, second_binding.binding_array
            ),
        );
    }

    if first_binding.resource != second_binding.resource {
        push(
            BindingCollisionKind::ResourceKindMismatch,
            false,
            format!(
                "@group({group}) @binding({binding}) resource kind mismatch: {} vs {}",
                first_binding.resource.as_str(),
                second_binding.resource.as_str()
            ),
        );
        return;
    }

    match (first_binding.layout, second_binding.layout) {
        (
            Some(BindingLayout::Buffer {
                ty: ty_a,
                has_dynamic_offset: dyn_a,
                min_binding_size: size_a,
            }),
            Some(BindingLayout::Buffer {
                ty: ty_b,
                has_dynamic_offset: dyn_b,
                min_binding_size: size_b,
            }),
        ) => {
            if ty_a != ty_b {
                push(
                    BindingCollisionKind::BufferTypeMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) buffer type mismatch: {} vs {}",
                        ty_a.as_str(),
                        ty_b.as_str()
                    ),
                );
            }
            if dyn_a != dyn_b {
                push(
                    BindingCollisionKind::DynamicOffsetMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) dynamic offset mismatch: {dyn_a} vs {dyn_b}"
                    ),
                );
            }
            if size_a != size_b {
                push(
                    BindingCollisionKind::MinBindingSizeMismatch,
                    !options.strict_min_binding_size,
                    format!(
                        "@group({group}) @binding({binding}) buffer minBindingSize mismatch: {size_a} vs {size_b} bytes"
                    ),
                );
            }
        }
        (Some(BindingLayout::Sampler { ty: ty_a }), Some(BindingLayout::Sampler { ty: ty_b })) => {
            if ty_a != ty_b {
                push(
                    BindingCollisionKind::SamplerTypeMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) sampler type mismatch: {} vs {}",
                        ty_a.as_str(),
                        ty_b.as_str()
                    ),
                );
            }
        }
        (
            Some(BindingLayout::Texture {
                sample_type: st_a,
                view_dimension: vd_a,
                multisampled: ms_a,
            }),
            Some(BindingLayout::Texture {
                sample_type: st_b,
                view_dimension: vd_b,
                multisampled: ms_b,
            }),
        ) => {
            if vd_a != vd_b {
                push(
                    BindingCollisionKind::TextureViewDimensionMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) texture viewDimension mismatch: {} vs {}",
                        vd_a.as_str(),
                        vd_b.as_str()
                    ),
                );
            }
            if ms_a != ms_b {
                push(
                    BindingCollisionKind::TextureMultisampledMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) texture multisampled mismatch: {ms_a} vs {ms_b}"
                    ),
                );
            }
            if st_a != st_b {
                let promotable = options.allow_float_filterability_promotion
                    && vd_a == vd_b
                    && ms_a == ms_b
                    && matches!(
                        (st_a, st_b),
                        (
                            TextureSampleType::Float,
                            TextureSampleType::UnfilterableFloat
                        ) | (
                            TextureSampleType::UnfilterableFloat,
                            TextureSampleType::Float
                        )
                    );
                push(
                    BindingCollisionKind::TextureSampleTypeMismatch,
                    promotable,
                    format!(
                        "@group({group}) @binding({binding}) texture sampleType mismatch: {} vs {}",
                        st_a.as_str(),
                        st_b.as_str()
                    ),
                );
            }
        }
        (
            Some(BindingLayout::StorageTexture {
                access: acc_a,
                format: fmt_a,
                view_dimension: vd_a,
            }),
            Some(BindingLayout::StorageTexture {
                access: acc_b,
                format: fmt_b,
                view_dimension: vd_b,
            }),
        ) => {
            if acc_a != acc_b {
                push(
                    BindingCollisionKind::StorageTextureAccessMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) storageTexture access mismatch: {} vs {}",
                        acc_a.as_str(),
                        acc_b.as_str()
                    ),
                );
            }
            if fmt_a != fmt_b {
                push(
                    BindingCollisionKind::StorageTextureFormatMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) storageTexture format mismatch: {fmt_a} vs {fmt_b}"
                    ),
                );
            }
            if vd_a != vd_b {
                push(
                    BindingCollisionKind::StorageTextureViewDimensionMismatch,
                    false,
                    format!(
                        "@group({group}) @binding({binding}) storageTexture viewDimension mismatch: {} vs {}",
                        vd_a.as_str(),
                        vd_b.as_str()
                    ),
                );
            }
        }
        (Some(la), Some(lb)) if la.member_name() != lb.member_name() => {
            push(
                BindingCollisionKind::ResourceKindMismatch,
                false,
                format!(
                    "@group({group}) @binding({binding}) layout category mismatch: {} vs {}",
                    la.member_name(),
                    lb.member_name()
                ),
            );
        }
        (Some(_), None) | (None, Some(_)) => {
            push(
                BindingCollisionKind::ResourceKindMismatch,
                false,
                format!("@group({group}) @binding({binding}) lowered/unlowered layout mismatch"),
            );
        }
        _ => {}
    }
}

/// Detect all intra-stage and cross-stage `(group, binding)` collisions across pipeline stages
/// (`VS+PS`, `MS[Compute]+PS`, `VS`, `CS`), returning deterministic diagnostics sorted by
/// `(group, binding, kind)`.
pub fn detect_cross_stage_binding_collisions(
    stages: &[&EntryPointReflection],
    options: &MultiStageMergeOptions,
) -> Vec<BindingCollision> {
    fn visit_binding<'a>(
        ep: &'a EntryPointReflection,
        b: &'a ReflectedBinding,
        prev_first: &mut Option<&'a ReflectedBinding>,
        seen_cross: &mut HashMap<(u32, u32), (ShaderStage, &'a str, &'a ReflectedBinding)>,
        options: &MultiStageMergeOptions,
        collisions: &mut Vec<BindingCollision>,
    ) {
        // Because bindings are visited in canonical ascending `(group, binding, ...)` order,
        // intra-stage duplicates are always adjacent to the first binding at `(group, binding)`.
        if let Some(prev) = *prev_first
            && (prev.group, prev.binding) == (b.group, b.binding)
        {
            collisions.push(BindingCollision {
                group: b.group,
                binding: b.binding,
                kind: BindingCollisionKind::DuplicateWithinStage,
                first: binding_side_for(ep.stage, &ep.name, prev),
                second: binding_side_for(ep.stage, &ep.name, b),
                resolvable_by_merge: false,
                detail: format!(
                    "stage {} '{}' declares duplicate @group({}) @binding({})",
                    ep.stage, ep.name, b.group, b.binding
                ),
            });
            return;
        }
        *prev_first = Some(b);

        if let Some(&(first_stage, first_ep, first_b)) = seen_cross.get(&(b.group, b.binding)) {
            push_binding_pair_collisions(
                first_stage,
                first_ep,
                first_b,
                ep.stage,
                &ep.name,
                b,
                options,
                collisions,
            );
        } else {
            seen_cross.insert((b.group, b.binding), (ep.stage, &ep.name, b));
        }
    }

    let mut ordered_stages: Vec<&EntryPointReflection> = stages.to_vec();
    if ordered_stages.len() > 1 {
        ordered_stages.sort_by(|a, b| (a.stage, a.name.as_str()).cmp(&(b.stage, b.name.as_str())));
    }

    let total_bindings: usize = ordered_stages.iter().map(|ep| ep.bindings.len()).sum();
    let mut collisions = Vec::new();
    let mut seen_cross: HashMap<(u32, u32), (ShaderStage, &str, &ReflectedBinding)> =
        HashMap::with_capacity(total_bindings);
    let mut scratch_bindings: Vec<&ReflectedBinding> = Vec::new();

    for ep in ordered_stages {
        let already_sorted = ep.bindings.windows(2).all(|w| w[0] <= w[1]);
        let mut prev_first: Option<&ReflectedBinding> = None;

        if already_sorted {
            for b in &ep.bindings {
                visit_binding(
                    ep,
                    b,
                    &mut prev_first,
                    &mut seen_cross,
                    options,
                    &mut collisions,
                );
            }
        } else {
            scratch_bindings.clear();
            scratch_bindings.extend(ep.bindings.iter());
            scratch_bindings.sort();
            for &b in &scratch_bindings {
                visit_binding(
                    ep,
                    b,
                    &mut prev_first,
                    &mut seen_cross,
                    options,
                    &mut collisions,
                );
            }
        }
    }

    if collisions.len() > 1 {
        collisions.sort_by(|a, b| {
            (a.group, a.binding, a.kind, a.detail.as_str()).cmp(&(
                b.group,
                b.binding,
                b.kind,
                b.detail.as_str(),
            ))
        });
    }
    collisions
}

/// Validate that all stages in a pipeline have zero incompatible `(group, binding)` overlaps
/// (including strict `min_binding_size` equality check).
pub fn validate_stage_disjoint_bindings(
    stages: &[&EntryPointReflection],
) -> Vec<BindingCollision> {
    let opts = MultiStageMergeOptions {
        strict_min_binding_size: true,
        allow_float_filterability_promotion: false,
        ..MultiStageMergeOptions::default()
    };
    detect_cross_stage_binding_collisions(stages, &opts)
}

fn validate_multistage_kinds(
    stages: &[&EntryPointReflection],
    allow_mesh_compute_with_fragment: bool,
) -> Result<(), ReflectError> {
    let valid = match stages {
        [a] => matches!(a.stage, ShaderStage::Compute | ShaderStage::Vertex),
        [a, b] => {
            let (s0, s1) = if a.stage <= b.stage {
                (a.stage, b.stage)
            } else {
                (b.stage, a.stage)
            };
            matches!((s0, s1), (ShaderStage::Vertex, ShaderStage::Fragment))
                || (allow_mesh_compute_with_fragment
                    && matches!((s0, s1), (ShaderStage::Fragment, ShaderStage::Compute)))
        }
        _ => false,
    };
    if !valid {
        let mut kinds: Vec<ShaderStage> = stages.iter().map(|ep| ep.stage).collect();
        kinds.sort();
        return Err(ReflectError::InvalidPipelineStages { stages: kinds });
    }
    Ok(())
}

fn allocate_non_colliding_binding(occupied: &mut BTreeSet<u32>, preferred_start: u32) -> u32 {
    let mut candidate = preferred_start;
    for &used in occupied.range(preferred_start..) {
        if used != candidate {
            break;
        }
        if candidate == u32::MAX {
            break;
        }
        candidate += 1;
    }
    if occupied.contains(&candidate) {
        candidate = 0;
        for &used in occupied.iter() {
            if used != candidate {
                break;
            }
            candidate = candidate.saturating_add(1);
        }
    }
    occupied.insert(candidate);
    candidate
}

/// Merge multi-stage pipeline reflections (`VS+PS`, `MS[Compute]+PS`, `VS`, `CS`) with
/// deterministic collision detection and automatic non-colliding stage-offset remapping for
/// incompatible cross-stage bindings.
pub fn merge_multistage_pipeline_with_resolution(
    stages: &[&EntryPointReflection],
    options: &MultiStageMergeOptions,
) -> Result<MultiStageMergeReport, ReflectError> {
    validate_multistage_kinds(stages, options.allow_mesh_compute_with_fragment)?;

    let collisions = detect_cross_stage_binding_collisions(stages, options);

    // Order primary stage first (Vertex or Compute), secondary stage second (Fragment).
    let mut resolved: Vec<EntryPointReflection> = stages
        .iter()
        .map(|ep| (*ep).canonicalized())
        .collect();
    if resolved.len() > 1 {
        resolved.sort_by(|a, b| {
            let rank = |s: ShaderStage| match s {
                ShaderStage::Vertex => 0u8,
                ShaderStage::Compute => 1u8,
                ShaderStage::Fragment => 2u8,
            };
            (rank(a.stage), a.name.as_str()).cmp(&(rank(b.stage), b.name.as_str()))
        });
    }

    // Validate bind group bounds and reject intra-stage duplicates first (zero-alloc on valid
    // stages since `ep.canonicalized()` already sorted `ep.bindings` by `(group, binding, ...)`).
    for ep in &resolved {
        for b in &ep.bindings {
            if b.group >= MAX_REFLECTED_GROUPS {
                return Err(ReflectError::GroupIndexTooLarge {
                    group: b.group,
                    max: MAX_REFLECTED_GROUPS,
                });
            }
        }
        for pair in ep.bindings.windows(2) {
            if (pair[0].group, pair[0].binding) == (pair[1].group, pair[1].binding) {
                return Err(ReflectError::BindingConflict {
                    group: pair[1].group,
                    binding: pair[1].binding,
                    first: Box::new(binding_side_for(ep.stage, &ep.name, &pair[0])),
                    second: Box::new(binding_side_for(ep.stage, &ep.name, &pair[1])),
                });
            }
        }
    }

    let mut remaps = Vec::new();
    let has_hard_conflicts = collisions.iter().any(|c| !c.resolvable_by_merge);

    if has_hard_conflicts {
        // Track occupied binding slots per group across all stages so remaps never collide with
        // existing bindings in either stage.
        let mut occupied_per_group: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        let mut total_bindings = 0usize;
        for ep in &resolved {
            total_bindings += ep.bindings.len();
            for b in &ep.bindings {
                occupied_per_group
                    .entry(b.group)
                    .or_default()
                    .insert(b.binding);
            }
        }

        let mut accepted_slots: HashMap<(u32, u32), SlotSignature> =
            HashMap::with_capacity(total_bindings);

        for ep in &mut resolved {
            let mut stage_remapped = false;
            for b in &mut ep.bindings {
                let sig = SlotSignature::from_binding(b);
                let needs_remap = accepted_slots
                    .get(&(b.group, b.binding))
                    .is_some_and(|&existing_sig| {
                        has_hard_binding_conflict(existing_sig, sig, options)
                    });

                if needs_remap {
                    let old_binding = b.binding;
                    let occupied = occupied_per_group.entry(b.group).or_default();
                    let new_binding = allocate_non_colliding_binding(
                        occupied,
                        options.secondary_stage_binding_offset,
                    );
                    b.binding = new_binding;
                    stage_remapped = true;
                    remaps.push(StageBindingRemap {
                        stage: ep.stage,
                        entry_point: ep.name.clone(),
                        group: b.group,
                        old_binding,
                        new_binding,
                        name: b.name.clone(),
                    });
                    accepted_slots.insert((b.group, b.binding), sig);
                } else {
                    accepted_slots.entry((b.group, b.binding)).or_insert(sig);
                }
            }
            if stage_remapped {
                ep.bindings.sort();
            }
        }

        remaps.sort();
    }

    let stage_refs: Vec<&EntryPointReflection> = resolved.iter().collect();
    let layout = merge_stages(&stage_refs)?;
    let limit_violations = check_pipeline_limits(&layout, &stage_refs);

    Ok(MultiStageMergeReport {
        layout,
        collisions,
        remaps,
        resolved_stages: resolved,
        limit_violations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflect::types::{
        BufferBindingType, SamplerBindingType, StorageTextureAccess, TextureViewDimension,
    };

    fn make_binding(
        group: u32,
        binding: u32,
        name: &str,
        resource: ResourceKind,
        layout: Option<BindingLayout>,
    ) -> ReflectedBinding {
        ReflectedBinding {
            group,
            binding,
            name: Some(name.to_string()),
            resource,
            layout,
            binding_array: None,
            register: None,
            spirv: None,
            root_constants: false,
        }
    }

    fn make_ep(
        name: &str,
        stage: ShaderStage,
        bindings: Vec<ReflectedBinding>,
    ) -> EntryPointReflection {
        EntryPointReflection {
            name: name.to_string(),
            stage,
            bindings,
            vertex_inputs: Vec::new(),
            fragment_outputs: Vec::new(),
            workgroup_size: None,
            requires_lowering: Vec::new(),
        }
    }

    #[test]
    fn multistage_resolution_handles_compatible_soft_conflicts_and_hard_remaps() {
        let ubo_small = make_binding(
            0,
            0,
            "cb0",
            ResourceKind::Buffer,
            Some(BindingLayout::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: 64,
            }),
        );
        let ubo_large = make_binding(
            0,
            0,
            "cb0",
            ResourceKind::Buffer,
            Some(BindingLayout::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: 128,
            }),
        );
        let tex_unfilterable = make_binding(
            0,
            1,
            "t0",
            ResourceKind::Texture,
            Some(BindingLayout::Texture {
                sample_type: TextureSampleType::UnfilterableFloat,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            }),
        );
        let tex_filterable = make_binding(
            0,
            1,
            "t0",
            ResourceKind::Texture,
            Some(BindingLayout::Texture {
                sample_type: TextureSampleType::Float,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            }),
        );
        let vs_buf = make_binding(
            0,
            2,
            "vs_ssbo",
            ResourceKind::Buffer,
            Some(BindingLayout::Buffer {
                ty: BufferBindingType::ReadOnlyStorage,
                has_dynamic_offset: false,
                min_binding_size: 16,
            }),
        );
        let ps_samp = make_binding(
            0,
            2,
            "ps_samp",
            ResourceKind::Sampler,
            Some(BindingLayout::Sampler {
                ty: SamplerBindingType::Filtering,
            }),
        );
        let ps_existing_128 = make_binding(
            0,
            DEFAULT_SECONDARY_STAGE_BINDING_OFFSET,
            "ps_stex",
            ResourceKind::StorageTexture,
            Some(BindingLayout::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: "rgba8unorm",
                view_dimension: TextureViewDimension::D2,
            }),
        );

        // Intentionally supply bindings unsorted and stages in reverse order.
        let vs = make_ep("vs_main", ShaderStage::Vertex, vec![vs_buf, tex_unfilterable, ubo_small]);
        let ps = make_ep(
            "ps_main",
            ShaderStage::Fragment,
            vec![ps_existing_128, ps_samp, tex_filterable, ubo_large],
        );

        let report_a = merge_multistage_pipeline_with_resolution(
            &[&ps, &vs],
            &MultiStageMergeOptions::default(),
        )
        .expect("merge must succeed");
        let report_b = merge_multistage_pipeline_with_resolution(
            &[&vs, &ps],
            &MultiStageMergeOptions::default(),
        )
        .expect("merge must succeed regardless of input order");
        assert_eq!(report_a, report_b, "multi-stage merge must be order-independent");
        assert!(report_a.has_min_binding_size_mismatches());
        assert!(report_a.has_hard_conflicts());
        assert_eq!(report_a.remaps.len(), 1);
        // Slot 128 was already occupied, so remap must advance deterministically to 129.
        assert_eq!(report_a.remaps[0].old_binding, 2);
        assert_eq!(
            report_a.remaps[0].new_binding,
            DEFAULT_SECONDARY_STAGE_BINDING_OFFSET + 1
        );
    }

    #[test]
    fn multistage_rejects_intradup_and_wraps_u32_max_slot_allocation() {
        let dup_a = make_binding(
            0,
            0,
            "a",
            ResourceKind::Sampler,
            Some(BindingLayout::Sampler {
                ty: SamplerBindingType::Filtering,
            }),
        );
        let dup_b = make_binding(
            0,
            0,
            "b",
            ResourceKind::Sampler,
            Some(BindingLayout::Sampler {
                ty: SamplerBindingType::Comparison,
            }),
        );
        let ep = make_ep("cs_main", ShaderStage::Compute, vec![dup_b, dup_a]);
        let collisions =
            detect_cross_stage_binding_collisions(&[&ep], &MultiStageMergeOptions::default());
        assert_eq!(collisions.len(), 1);
        assert_eq!(collisions[0].kind, BindingCollisionKind::DuplicateWithinStage);
        assert!(matches!(
            merge_multistage_pipeline_with_resolution(&[&ep], &MultiStageMergeOptions::default()),
            Err(ReflectError::BindingConflict {
                group: 0,
                binding: 0,
                ..
            })
        ));

        // Wrap-around when `preferred_start == u32::MAX` and `u32::MAX` is already occupied.
        let mut occupied = BTreeSet::from([0u32, 1u32, u32::MAX]);
        assert_eq!(allocate_non_colliding_binding(&mut occupied, u32::MAX), 2);
        assert!(occupied.contains(&2));
    }
}
