//! Pipeline layout merging across shader stages and WebGPU baseline limit validation.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::compat::{
    WEBGPU_MAX_BIND_GROUPS, WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE,
    WEBGPU_MAX_UNIFORM_BUFFERS_PER_SHADER_STAGE,
};
use crate::convert::ShaderStage;
use crate::lower::WEBGPU_MAX_BINDINGS_PER_GROUP;

use super::types::{
    BindGroupLayoutDesc, BindingLayout, BufferBindingType, EntryPointReflection, LayoutEntry,
    MAX_REFLECTED_GROUPS, PipelineLayoutDesc, ReflectError, ReflectedBinding, ShaderIo,
    TextureSampleType, WEBGPU_MAX_COLOR_ATTACHMENTS,
    WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT,
    WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT,
    WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE, WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE,
    WEBGPU_MAX_STORAGE_BUFFER_BINDING_SIZE, WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE,
    WEBGPU_MAX_UNIFORM_BUFFER_BINDING_SIZE, WEBGPU_MAX_VERTEX_ATTRIBUTES, binding_side_for,
    stage_visibility,
};

/// Merge the entry points of one pipeline (`[compute]`, `[vertex]` or `[vertex, fragment]`, in
/// any order) into per-group bind group layouts with the union of stage visibilities.
///
/// Bindings without a WebGPU layout (see `requires_lowering`) are skipped. The same
/// `@group/@binding` used by several stages must have the same layout, except that buffer
/// `minBindingSize` takes the maximum and `float` wins over `unfilterable-float`; anything else
/// is a [`ReflectError::BindingConflict`] naming both sides.
pub fn merge_pipeline(
    stages: &[&EntryPointReflection],
) -> Result<PipelineLayoutDesc, ReflectError> {
    let mut kinds: Vec<ShaderStage> = stages.iter().map(|ep| ep.stage).collect();
    kinds.sort();
    let valid = matches!(
        kinds.as_slice(),
        [ShaderStage::Compute]
            | [ShaderStage::Vertex]
            | [ShaderStage::Vertex, ShaderStage::Fragment]
    );
    if !valid {
        return Err(ReflectError::InvalidPipelineStages { stages: kinds });
    }
    merge_stages(stages)
}

/// Bind group layouts for a single entry point on its own (visibility = its stage). This is the
/// per-shader layout stored in the manifest; for fragment shaders it is one half of a pipeline.
pub fn stage_layout(entry: &EntryPointReflection) -> Result<PipelineLayoutDesc, ReflectError> {
    merge_stages(&[entry])
}

pub(super) fn merge_stages(stages: &[&EntryPointReflection]) -> Result<PipelineLayoutDesc, ReflectError> {
    let mut ordered_stages: Vec<&EntryPointReflection> = stages.to_vec();
    if ordered_stages.len() > 1 {
        ordered_stages.sort_by(|a, b| (a.stage, a.name.as_str()).cmp(&(b.stage, b.name.as_str())));
    }

    let mut groups: BTreeMap<
        u32,
        BTreeMap<u32, (LayoutEntry, &EntryPointReflection, &ReflectedBinding)>,
    > = BTreeMap::new();
    for ep in ordered_stages {
        let visibility = stage_visibility(ep.stage);
        let mut ordered_bindings: Vec<&ReflectedBinding> = ep.bindings.iter().collect();
        if !ordered_bindings.is_sorted() {
            ordered_bindings.sort();
        }

        // Since `ordered_bindings` is sorted by `(group, binding, ...)`, any intra-stage
        // duplicate `(group, binding)` appears consecutively.
        let mut prev_slot: Option<(u32, u32, &ReflectedBinding)> = None;
        for b in ordered_bindings {
            if b.group >= MAX_REFLECTED_GROUPS {
                return Err(ReflectError::GroupIndexTooLarge {
                    group: b.group,
                    max: MAX_REFLECTED_GROUPS,
                });
            }
            if let Some((pg, pb, prev_b)) = prev_slot
                && pg == b.group
                && pb == b.binding
            {
                return Err(ReflectError::BindingConflict {
                    group: b.group,
                    binding: b.binding,
                    first: Box::new(binding_side_for(ep.stage, &ep.name, prev_b)),
                    second: Box::new(binding_side_for(ep.stage, &ep.name, b)),
                });
            }
            prev_slot = Some((b.group, b.binding, b));

            let Some(layout) = b.layout else {
                continue;
            };
            let slots = groups.entry(b.group).or_default();
            match slots.get_mut(&b.binding) {
                None => {
                    slots.insert(
                        b.binding,
                        (
                            LayoutEntry {
                                binding: b.binding,
                                visibility,
                                layout,
                            },
                            ep,
                            b,
                        ),
                    );
                }
                Some((entry, first_ep, first_b)) => {
                    let Some(merged) = merge_layouts(entry.layout, layout) else {
                        return Err(ReflectError::BindingConflict {
                            group: b.group,
                            binding: b.binding,
                            first: Box::new(binding_side_for(
                                first_ep.stage,
                                &first_ep.name,
                                first_b,
                            )),
                            second: Box::new(binding_side_for(ep.stage, &ep.name, b)),
                        });
                    };
                    entry.layout = merged;
                    entry.visibility |= visibility;
                }
            }
        }
    }

    let group_count = groups
        .keys()
        .next_back()
        .map_or(0, |&g| g.saturating_add(1));
    let bind_group_layouts = (0..group_count)
        .map(|g| BindGroupLayoutDesc {
            entries: groups
                .get(&g)
                .map(|slots| slots.values().map(|(entry, _, _)| *entry).collect())
                .unwrap_or_default(),
        })
        .collect();
    Ok(PipelineLayoutDesc { bind_group_layouts })
}

pub(super) fn merge_layouts(a: BindingLayout, b: BindingLayout) -> Option<BindingLayout> {
    if a == b {
        return Some(a);
    }
    match (a, b) {
        (
            BindingLayout::Buffer {
                ty: ty_a,
                has_dynamic_offset: dyn_a,
                min_binding_size: size_a,
            },
            BindingLayout::Buffer {
                ty: ty_b,
                has_dynamic_offset: dyn_b,
                min_binding_size: size_b,
            },
        ) if ty_a == ty_b && dyn_a == dyn_b => Some(BindingLayout::Buffer {
            ty: ty_a,
            has_dynamic_offset: dyn_a,
            min_binding_size: size_a.max(size_b),
        }),
        (
            BindingLayout::Texture {
                sample_type: st_a,
                view_dimension: vd_a,
                multisampled: ms_a,
            },
            BindingLayout::Texture {
                sample_type: st_b,
                view_dimension: vd_b,
                multisampled: ms_b,
            },
        ) if vd_a == vd_b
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
            ) =>
        {
            Some(BindingLayout::Texture {
                sample_type: TextureSampleType::Float,
                view_dimension: vd_a,
                multisampled: ms_a,
            })
        }
        _ => None,
    }
}

/// A WebGPU baseline default limit exceeded by a pipeline layout or shader interface.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LimitViolation {
    /// `GPUSupportedLimits` member name.
    pub limit: &'static str,
    /// Stage the count applies to (`None` for pipeline-layout-wide limits).
    pub stage: Option<ShaderStage>,
    pub count: u64,
    pub max: u64,
}

impl LimitViolation {
    pub(crate) fn write_json(&self, out: &mut String) {
        out.push_str("{\"limit\":\"");
        out.push_str(self.limit);
        out.push_str("\",\"stage\":");
        match self.stage {
            Some(stage) => {
                out.push('"');
                out.push_str(stage.as_str());
                out.push('"');
            }
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"count\":{},\"max\":{}}}", self.count, self.max);
    }
}

/// Validate a pipeline layout (and the stages' vertex inputs / fragment outputs) against WebGPU
/// baseline default limits. Returns every overflow with its count, in a deterministic order.
pub fn check_pipeline_limits(
    layout: &PipelineLayoutDesc,
    stages: &[&EntryPointReflection],
) -> Vec<LimitViolation> {
    let mut violations = Vec::new();
    let mut push = |limit, stage, count: u64, max: u64| {
        if count > max {
            violations.push(LimitViolation {
                limit,
                stage,
                count,
                max,
            });
        }
    };

    push(
        "maxBindGroups",
        None,
        layout.bind_group_layouts.len() as u64,
        u64::from(WEBGPU_MAX_BIND_GROUPS),
    );

    const STAGES: [ShaderStage; 3] = [
        ShaderStage::Vertex,
        ShaderStage::Fragment,
        ShaderStage::Compute,
    ];
    let mut highest_binding = 0u64;
    let mut dyn_uniform = 0u64;
    let mut dyn_storage = 0u64;
    let mut max_uniform_size = 0u64;
    let mut max_storage_size = 0u64;
    // Per-stage counts indexed by STAGES order: [sampled, samplers, storage_buffers, uniform_buffers, storage_textures]
    let mut stage_counts = [[0u64; 5]; 3];

    for bgl in &layout.bind_group_layouts {
        for e in &bgl.entries {
            highest_binding = highest_binding.max(u64::from(e.binding) + 1);
            let slot_idx = match e.layout {
                BindingLayout::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset,
                    min_binding_size,
                } => {
                    if has_dynamic_offset {
                        dyn_uniform += 1;
                    }
                    max_uniform_size = max_uniform_size.max(min_binding_size);
                    3
                }
                BindingLayout::Buffer {
                    has_dynamic_offset,
                    min_binding_size,
                    ..
                } => {
                    if has_dynamic_offset {
                        dyn_storage += 1;
                    }
                    max_storage_size = max_storage_size.max(min_binding_size);
                    2
                }
                BindingLayout::Sampler { .. } => 1,
                BindingLayout::Texture { .. } => 0,
                BindingLayout::StorageTexture { .. } => 4,
            };
            let vis = e.visibility;
            if (vis & stage_visibility(ShaderStage::Vertex)) != 0 {
                stage_counts[0][slot_idx] += 1;
            }
            if (vis & stage_visibility(ShaderStage::Fragment)) != 0 {
                stage_counts[1][slot_idx] += 1;
            }
            if (vis & stage_visibility(ShaderStage::Compute)) != 0 {
                stage_counts[2][slot_idx] += 1;
            }
        }
    }

    push(
        "maxBindingsPerBindGroup",
        None,
        highest_binding,
        WEBGPU_MAX_BINDINGS_PER_GROUP as u64,
    );
    push(
        "maxDynamicUniformBuffersPerPipelineLayout",
        None,
        dyn_uniform,
        WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT as u64,
    );
    push(
        "maxDynamicStorageBuffersPerPipelineLayout",
        None,
        dyn_storage,
        WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT as u64,
    );
    push(
        "maxUniformBufferBindingSize",
        None,
        max_uniform_size,
        WEBGPU_MAX_UNIFORM_BUFFER_BINDING_SIZE,
    );
    push(
        "maxStorageBufferBindingSize",
        None,
        max_storage_size,
        WEBGPU_MAX_STORAGE_BUFFER_BINDING_SIZE,
    );

    for (idx, stage) in STAGES.into_iter().enumerate() {
        let [sampled, samplers, storage_buffers, uniform_buffers, storage_textures] =
            stage_counts[idx];
        let stage = Some(stage);
        push(
            "maxSampledTexturesPerShaderStage",
            stage,
            sampled,
            WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE as u64,
        );
        push(
            "maxSamplersPerShaderStage",
            stage,
            samplers,
            WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE as u64,
        );
        push(
            "maxStorageBuffersPerShaderStage",
            stage,
            storage_buffers,
            WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE as u64,
        );
        push(
            "maxUniformBuffersPerShaderStage",
            stage,
            uniform_buffers,
            WEBGPU_MAX_UNIFORM_BUFFERS_PER_SHADER_STAGE as u64,
        );
        push(
            "maxStorageTexturesPerShaderStage",
            stage,
            storage_textures,
            WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE as u64,
        );
    }

    let mut ordered_stages: Vec<&EntryPointReflection> = stages.to_vec();
    if ordered_stages.len() > 1 {
        ordered_stages.sort_by(|a, b| (a.stage, a.name.as_str()).cmp(&(b.stage, b.name.as_str())));
    }

    for ep in ordered_stages {
        let highest = |ios: &[ShaderIo]| {
            ios.iter()
                .map(|io| u64::from(io.location) + 1)
                .max()
                .unwrap_or(0)
        };
        match ep.stage {
            ShaderStage::Vertex => push(
                "maxVertexAttributes",
                Some(ShaderStage::Vertex),
                highest(&ep.vertex_inputs).max(ep.vertex_inputs.len() as u64),
                u64::from(WEBGPU_MAX_VERTEX_ATTRIBUTES),
            ),
            ShaderStage::Fragment => push(
                "maxColorAttachments",
                Some(ShaderStage::Fragment),
                highest(&ep.fragment_outputs),
                u64::from(WEBGPU_MAX_COLOR_ATTACHMENTS),
            ),
            ShaderStage::Compute => {}
        }
    }

    violations
}
