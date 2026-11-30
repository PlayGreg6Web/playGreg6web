use std::collections::BTreeMap;

use super::types::{
    CompatAudit, CompatIssue, CompatIssueKind, CompatSeverity, WebGpuLimits,
};

// ---------------------------------------------------------------------------
// Naga IR WebGPU Baseline Limits Audit
// ---------------------------------------------------------------------------

/// Audit a parsed [`naga::Module`] against WebGPU baseline default limits and feature constraints.
///
/// Checks:
/// - Compute workgroup sizes (`256 x 256 x 64`, `<= 256` total invocations) and override sizes
/// - Compute workgroup storage size (`maxComputeWorkgroupStorageSize = 16384` bytes)
/// - Unsupported shader stages (`Task`, `Mesh`, ray tracing stages)
/// - Bind group index ceiling (`maxBindGroups = 4`, indices `0..4`) and per-group binding counts
/// - Push constants / immediate data (`AddressSpace::Immediate`)
/// - Per-stage storage buffer, uniform buffer, sampled texture, sampler, and storage texture counts
/// - Unsupported IR types (`f64`, `i64`/`u64`, `BindingArray`, `AccelerationStructure`, `RayQuery`)
pub fn audit_naga_module(module: &naga::Module) -> CompatAudit {
    audit_naga_module_with_limits(module, &WebGpuLimits::webgpu_baseline())
}

/// Audit a parsed [`naga::Module`] against explicit [`WebGpuLimits`], producing deterministically
/// ordered compatibility diagnostics.
pub fn audit_naga_module_with_limits(
    module: &naga::Module,
    limits: &WebGpuLimits,
) -> CompatAudit {
    let mut audit = CompatAudit::default();

    // 1. Entry points: stages and compute workgroup limits.
    for ep in &module.entry_points {
        match ep.stage {
            naga::ShaderStage::Compute => {
                if ep.workgroup_size_overrides.is_some() {
                    audit.push_unique(CompatIssue {
                        severity: CompatSeverity::Warning,
                        kind: CompatIssueKind::OverrideWorkgroupSize,
                        message: format!(
                            "compute entry point '{}' uses pipeline-overridable workgroup_size; verify runtime values stay within WebGPU default limits",
                            ep.name
                        ),
                        hint: None,
                    });
                } else {
                    check_workgroup_size_with_limits(
                        ep.workgroup_size,
                        Some(&ep.name),
                        limits,
                        &mut audit,
                    );
                }
            }
            naga::ShaderStage::Task | naga::ShaderStage::Mesh => {
                audit.push_once_per_kind_with(
                    CompatSeverity::Blocker,
                    CompatIssueKind::MeshShader,
                    || CompatIssue {
                        severity: CompatSeverity::Blocker,
                        kind: CompatIssueKind::MeshShader,
                        message: format!(
                            "entry point '{}' uses non-WebGPU stage {:?}",
                            ep.name, ep.stage
                        ),
                        hint: Some(
                            "WebGPU baseline lacks mesh/task stages; lower upstream with --mesh-compute"
                                .to_string(),
                        ),
                    },
                );
            }
            naga::ShaderStage::RayGeneration
            | naga::ShaderStage::Miss
            | naga::ShaderStage::AnyHit
            | naga::ShaderStage::ClosestHit => {
                audit.push_once_per_kind_with(
                    CompatSeverity::Blocker,
                    CompatIssueKind::RayTracing,
                    || CompatIssue {
                        severity: CompatSeverity::Blocker,
                        kind: CompatIssueKind::RayTracing,
                        message: format!(
                            "entry point '{}' uses non-WebGPU ray tracing stage {:?}",
                            ep.name, ep.stage
                        ),
                        hint: Some(
                            "WebGPU baseline does not support hardware ray tracing stages"
                                .to_string(),
                        ),
                    },
                );
            }
            naga::ShaderStage::Vertex | naga::ShaderStage::Fragment => {}
        }

        if ep.task_payload.is_some() {
            audit.push_once_per_kind_with(
                CompatSeverity::Blocker,
                CompatIssueKind::MeshShader,
                || CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::MeshShader,
                    message: format!("entry point '{}' uses a mesh/task payload", ep.name),
                    hint: Some("lower mesh/task shaders upstream with --mesh-compute".to_string()),
                },
            );
        }
        if ep.incoming_ray_payload.is_some() {
            audit.push_once_per_kind_with(
                CompatSeverity::Blocker,
                CompatIssueKind::RayTracing,
                || CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::RayTracing,
                    message: format!("entry point '{}' uses an incoming ray payload", ep.name),
                    hint: Some(
                        "WebGPU baseline does not support hardware ray tracing pipelines"
                            .to_string(),
                    ),
                },
            );
        }
    }

    // 2. Global variables: address spaces, bind groups, per-group binding counts, push constants.
    let mut module_counts = StageResourceCounts::default();
    let mut low_group_counts = [0usize; 4];
    let mut high_group_counts: BTreeMap<u32, usize> = BTreeMap::new();
    let mut has_workgroup_var = false;

    for (_, var) in module.global_variables.iter() {
        match var.space {
            naga::AddressSpace::WorkGroup => {
                has_workgroup_var = true;
            }
            naga::AddressSpace::Immediate => {
                audit.push_once_per_kind_with(
                    CompatSeverity::Blocker,
                    CompatIssueKind::PushConstants,
                    || {
                        let label = var.name.as_deref().unwrap_or("<unnamed>");
                        CompatIssue {
                            severity: CompatSeverity::Blocker,
                            kind: CompatIssueKind::PushConstants,
                            message: format!(
                                "global variable '{label}' uses push constants / immediate data (AddressSpace::Immediate)"
                            ),
                            hint: Some(
                                "WebGPU baseline lacks push constants; lower root constants to a uniform buffer binding"
                                    .to_string(),
                            ),
                        }
                    },
                );
            }
            naga::AddressSpace::TaskPayload => {
                audit.push_once_per_kind_with(
                    CompatSeverity::Blocker,
                    CompatIssueKind::MeshShader,
                    || CompatIssue {
                        severity: CompatSeverity::Blocker,
                        kind: CompatIssueKind::MeshShader,
                        message: "module declares a TaskPayload global variable".to_string(),
                        hint: Some(
                            "lower mesh/task shaders upstream with --mesh-compute".to_string(),
                        ),
                    },
                );
            }
            naga::AddressSpace::RayPayload | naga::AddressSpace::IncomingRayPayload => {
                audit.push_once_per_kind_with(
                    CompatSeverity::Blocker,
                    CompatIssueKind::RayTracing,
                    || CompatIssue {
                        severity: CompatSeverity::Blocker,
                        kind: CompatIssueKind::RayTracing,
                        message: format!("module declares a {:?} global variable", var.space),
                        hint: Some(
                            "WebGPU baseline does not support hardware ray tracing pipelines"
                                .to_string(),
                        ),
                    },
                );
            }
            _ => {}
        }

        tally_global_resource(module, var, &mut module_counts);

        if let Some(binding) = &var.binding {
            if let Some(slot) = low_group_counts.get_mut(binding.group as usize) {
                *slot = slot.saturating_add(1);
            } else {
                let group_count = high_group_counts.entry(binding.group).or_insert(0);
                *group_count = group_count.saturating_add(1);
            }

            if binding.group >= limits.max_bind_groups {
                audit.push_once_per_kind_with(
                    CompatSeverity::Blocker,
                    CompatIssueKind::BindGroupLimitExceeded,
                    || {
                        let label = var.name.as_deref().unwrap_or("<unnamed>");
                        CompatIssue {
                            severity: CompatSeverity::Blocker,
                            kind: CompatIssueKind::BindGroupLimitExceeded,
                            message: format!(
                                "resource '{label}' uses @group({}) @binding({}), exceeding WebGPU maxBindGroups ({}; valid groups 0..{})",
                                binding.group,
                                binding.binding,
                                limits.max_bind_groups,
                                limits.max_bind_groups
                            ),
                            hint: Some(format!(
                                "pack descriptor sets into <= {} bind groups for WebGPU compatibility",
                                limits.max_bind_groups
                            )),
                        }
                    },
                );
            }
        }
    }

    for (group_idx, &count) in low_group_counts.iter().enumerate() {
        if count > limits.max_bindings_per_bind_group {
            let group = group_idx as u32;
            audit.push_once_per_kind_with(
                CompatSeverity::Blocker,
                CompatIssueKind::BindingsPerBindGroupLimitExceeded,
                || CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::BindingsPerBindGroupLimitExceeded,
                    message: format!(
                        "@group({group}) declares {count} bindings, exceeding WebGPU maxBindingsPerBindGroup ({})",
                        limits.max_bindings_per_bind_group
                    ),
                    hint: Some(format!(
                        "reduce bindings in @group({group}) to <= {}",
                        limits.max_bindings_per_bind_group
                    )),
                },
            );
        }
    }
    for (&group, &count) in &high_group_counts {
        if count > limits.max_bindings_per_bind_group {
            audit.push_once_per_kind_with(
                CompatSeverity::Blocker,
                CompatIssueKind::BindingsPerBindGroupLimitExceeded,
                || CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::BindingsPerBindGroupLimitExceeded,
                    message: format!(
                        "@group({group}) declares {count} bindings, exceeding WebGPU maxBindingsPerBindGroup ({})",
                        limits.max_bindings_per_bind_group
                    ),
                    hint: Some(format!(
                        "reduce bindings in @group({group}) to <= {}",
                        limits.max_bindings_per_bind_group
                    )),
                },
            );
        }
    }

    // 2b. Compute workgroup storage budget check (only run `naga::proc::Layouter` when at least
    //     one `var<workgroup>` global exists).
    if has_workgroup_var {
        let workgroup_storage_bytes = compute_workgroup_storage_bytes(module);
        if workgroup_storage_bytes > limits.max_compute_workgroup_storage_size {
            audit.push_once_per_kind_with(
                CompatSeverity::Blocker,
                CompatIssueKind::WorkgroupStorageLimitExceeded,
                || CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::WorkgroupStorageLimitExceeded,
                    message: format!(
                        "module uses {workgroup_storage_bytes} bytes of workgroup storage, exceeding WebGPU maxComputeWorkgroupStorageSize ({})",
                        limits.max_compute_workgroup_storage_size
                    ),
                    hint: Some(format!(
                        "reduce var<workgroup> shared memory usage to <= {} bytes or request a higher device limit",
                        limits.max_compute_workgroup_storage_size
                    )),
                },
            );
        }
    }

    // 3. Per-stage binding counts (falls back to module-wide globals when there are 0 or 1 entry
    //    points: for a single entry point, every referenced global is a subset of module globals,
    //    so `stage_counts.elementwise_max(&module_counts) == module_counts`).
    match module.entry_points.as_slice() {
        [] => {
            check_stage_resource_limits(None, &module_counts, limits, &mut audit);
        }
        [single_ep] => {
            check_stage_resource_limits(Some(&single_ep.name), &module_counts, limits, &mut audit);
        }
        entry_points => {
            for ep in entry_points {
                let referenced = collect_referenced_globals(module, &ep.function);
                let mut stage_counts = StageResourceCounts::default();
                for handle in referenced {
                    tally_global_resource(
                        module,
                        &module.global_variables[handle],
                        &mut stage_counts,
                    );
                }
                check_stage_resource_limits(Some(&ep.name), &stage_counts, limits, &mut audit);
            }
        }
    }

    // 4. Module types: 64-bit scalars, binding arrays, ray-tracing types.
    let mut seen_f64 = false;
    let mut seen_i64 = false;
    let mut seen_binding_array = false;
    let mut seen_ray_tracing =
        audit.has_issue_kind(CompatSeverity::Blocker, CompatIssueKind::RayTracing);

    for (_, ty) in module.types.iter() {
        match &ty.inner {
            naga::TypeInner::Scalar(scalar)
            | naga::TypeInner::Vector { scalar, .. }
            | naga::TypeInner::Matrix { scalar, .. }
            | naga::TypeInner::Atomic(scalar) => {
                if scalar.width == 8 {
                    match scalar.kind {
                        naga::ScalarKind::Float if !seen_f64 => {
                            seen_f64 = true;
                            audit.push_once_per_kind(CompatIssue {
                                severity: CompatSeverity::Blocker,
                                kind: CompatIssueKind::Float64,
                                message: "Naga module contains 64-bit float (f64) types"
                                    .to_string(),
                                hint: Some(
                                    "WebGPU baseline does not support f64; lower double precision to f32"
                                        .to_string(),
                                ),
                            });
                        }
                        naga::ScalarKind::Sint | naga::ScalarKind::Uint if !seen_i64 => {
                            seen_i64 = true;
                            audit.push_once_per_kind(CompatIssue {
                                severity: CompatSeverity::Blocker,
                                kind: CompatIssueKind::Int64,
                                message: "Naga module contains 64-bit integer (i64/u64) types"
                                    .to_string(),
                                hint: Some(
                                    "WebGPU baseline WGSL lacks i64/u64; split 64-bit integers into vec2<u32>"
                                        .to_string(),
                                ),
                            });
                        }
                        _ => {}
                    }
                }
            }
            naga::TypeInner::BindingArray { .. } if !seen_binding_array => {
                seen_binding_array = true;
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::BindlessDescriptorIndexing,
                    message: "Naga module uses a BindingArray (bindless descriptor array)"
                        .to_string(),
                    hint: Some(
                        "WebGPU baseline lacks binding_array; lower to texture arrays or bounded bindings"
                            .to_string(),
                    ),
                });
            }
            naga::TypeInner::AccelerationStructure { .. } | naga::TypeInner::RayQuery { .. }
                if !seen_ray_tracing =>
            {
                seen_ray_tracing = true;
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::RayTracing,
                    message: "Naga module uses ray tracing types (AccelerationStructure / RayQuery)"
                        .to_string(),
                    hint: Some(
                        "WebGPU baseline does not support hardware ray tracing / ray queries"
                            .to_string(),
                    ),
                });
            }
            _ => {}
        }
    }

    audit.sort_deterministic();
    audit
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct StageResourceCounts {
    pub(super) storage_buffers: usize,
    pub(super) uniform_buffers: usize,
    pub(super) sampled_textures: usize,
    pub(super) samplers: usize,
    pub(super) storage_textures: usize,
}

impl StageResourceCounts {
    pub(super) fn elementwise_max(&self, other: &Self) -> Self {
        Self {
            storage_buffers: self.storage_buffers.max(other.storage_buffers),
            uniform_buffers: self.uniform_buffers.max(other.uniform_buffers),
            sampled_textures: self.sampled_textures.max(other.sampled_textures),
            samplers: self.samplers.max(other.samplers),
            storage_textures: self.storage_textures.max(other.storage_textures),
        }
    }
}

pub(super) fn tally_global_resource(
    module: &naga::Module,
    var: &naga::GlobalVariable,
    counts: &mut StageResourceCounts,
) {
    match var.space {
        naga::AddressSpace::Storage { .. } => {
            counts.storage_buffers = counts.storage_buffers.saturating_add(1);
        }
        naga::AddressSpace::Uniform => {
            counts.uniform_buffers = counts.uniform_buffers.saturating_add(1);
        }
        naga::AddressSpace::Handle => match &module.types[var.ty].inner {
            naga::TypeInner::Image { class, .. } => match class {
                naga::ImageClass::Storage { .. } => {
                    counts.storage_textures = counts.storage_textures.saturating_add(1);
                }
                _ => {
                    counts.sampled_textures = counts.sampled_textures.saturating_add(1);
                }
            },
            naga::TypeInner::Sampler { .. } => {
                counts.samplers = counts.samplers.saturating_add(1);
            }
            _ => {}
        },
        _ => {}
    }
}

pub(super) fn compute_workgroup_storage_bytes(module: &naga::Module) -> u32 {
    if !module
        .global_variables
        .iter()
        .any(|(_, var)| var.space == naga::AddressSpace::WorkGroup)
    {
        return 0;
    }
    let mut layouter = naga::proc::Layouter::default();
    if layouter.update(module.to_ctx()).is_err() {
        return 0;
    }
    let mut total: u32 = 0;
    for (_, var) in module.global_variables.iter() {
        if var.space == naga::AddressSpace::WorkGroup {
            let raw_size = layouter[var.ty].size;
            // WebGPU rounds each workgroup variable up to a 16-byte multiple.
            let aligned = raw_size.saturating_add(15) & !15u32;
            total = total.saturating_add(aligned);
        }
    }
    total
}

pub(super) fn check_stage_resource_limits(
    entry_point: Option<&str>,
    counts: &StageResourceCounts,
    limits: &WebGpuLimits,
    audit: &mut CompatAudit,
) {
    let storage_over = counts.storage_buffers > limits.max_storage_buffers_per_shader_stage;
    let uniform_over = counts.uniform_buffers > limits.max_uniform_buffers_per_shader_stage;
    let sampled_over = counts.sampled_textures > limits.max_sampled_textures_per_shader_stage;
    let sampler_over = counts.samplers > limits.max_samplers_per_shader_stage;
    let storage_tex_over = counts.storage_textures > limits.max_storage_textures_per_shader_stage;

    if !(storage_over || uniform_over || sampled_over || sampler_over || storage_tex_over) {
        return;
    }

    let scope = match entry_point {
        Some(name) => format!("entry point '{name}'"),
        None => "module".to_string(),
    };

    if storage_over {
        audit.push_once_per_kind_with(
            CompatSeverity::Warning,
            CompatIssueKind::StorageBufferLimitExceeded,
            || CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::StorageBufferLimitExceeded,
                message: format!(
                    "{scope} uses {} storage buffer bindings, exceeding WebGPU maxStorageBuffersPerShaderStage ({})",
                    counts.storage_buffers, limits.max_storage_buffers_per_shader_stage
                ),
                hint: Some(
                    "request higher maxStorageBuffersPerShaderStage or merge read-only buffers into a combined storage buffer"
                        .to_string(),
                ),
            },
        );
    }

    if uniform_over {
        audit.push_once_per_kind_with(
            CompatSeverity::Warning,
            CompatIssueKind::UniformBufferLimitExceeded,
            || CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::UniformBufferLimitExceeded,
                message: format!(
                    "{scope} uses {} uniform buffer bindings, exceeding WebGPU maxUniformBuffersPerShaderStage ({})",
                    counts.uniform_buffers, limits.max_uniform_buffers_per_shader_stage
                ),
                hint: Some(
                    "pack uniform buffers into fewer bindings or a shared constant buffer"
                        .to_string(),
                ),
            },
        );
    }

    if sampled_over {
        audit.push_once_per_kind_with(
            CompatSeverity::Warning,
            CompatIssueKind::SampledTextureLimitExceeded,
            || CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::SampledTextureLimitExceeded,
                message: format!(
                    "{scope} uses {} sampled texture bindings, exceeding WebGPU maxSampledTexturesPerShaderStage ({})",
                    counts.sampled_textures, limits.max_sampled_textures_per_shader_stage
                ),
                hint: Some(
                    "combine textures into texture_2d_array atlases or request higher maxSampledTexturesPerShaderStage"
                        .to_string(),
                ),
            },
        );
    }

    if sampler_over {
        audit.push_once_per_kind_with(
            CompatSeverity::Warning,
            CompatIssueKind::SamplerLimitExceeded,
            || CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::SamplerLimitExceeded,
                message: format!(
                    "{scope} uses {} sampler bindings, exceeding WebGPU maxSamplersPerShaderStage ({})",
                    counts.samplers, limits.max_samplers_per_shader_stage
                ),
                hint: Some(
                    "deduplicate immutable sampler states to stay within maxSamplersPerShaderStage"
                        .to_string(),
                ),
            },
        );
    }

    if storage_tex_over {
        audit.push_once_per_kind_with(
            CompatSeverity::Warning,
            CompatIssueKind::StorageTextureLimitExceeded,
            || CompatIssue {
                severity: CompatSeverity::Warning,
                kind: CompatIssueKind::StorageTextureLimitExceeded,
                message: format!(
                    "{scope} uses {} storage texture bindings, exceeding WebGPU maxStorageTexturesPerShaderStage ({})",
                    counts.storage_textures, limits.max_storage_textures_per_shader_stage
                ),
                hint: Some(
                    "pack storage outputs or request higher maxStorageTexturesPerShaderStage"
                        .to_string(),
                ),
            },
        );
    }
}

pub(super) fn collect_referenced_globals(
    module: &naga::Module,
    root: &naga::Function,
) -> Vec<naga::Handle<naga::GlobalVariable>> {
    let num_globals = module.global_variables.len();
    if num_globals == 0 {
        return Vec::new();
    }

    let mut seen_globals = vec![false; num_globals];
    let mut found_count = 0usize;

    if module.functions.is_empty() {
        for (_, expr) in root.expressions.iter() {
            if let naga::Expression::GlobalVariable(handle) = *expr {
                let slot = &mut seen_globals[handle.index()];
                if !*slot {
                    *slot = true;
                    found_count += 1;
                }
            }
        }
    } else {
        let mut visited_fns = vec![false; module.functions.len()];
        let mut pending_fns: Vec<naga::Handle<naga::Function>> = Vec::new();
        let mut block_worklist: Vec<&naga::Block> = Vec::with_capacity(16);

        scan_function_globals(
            root,
            &mut seen_globals,
            &mut found_count,
            &mut pending_fns,
            &mut block_worklist,
        );
        while let Some(fn_handle) = pending_fns.pop() {
            let fn_idx = fn_handle.index();
            if !std::mem::replace(&mut visited_fns[fn_idx], true) {
                scan_function_globals(
                    &module.functions[fn_handle],
                    &mut seen_globals,
                    &mut found_count,
                    &mut pending_fns,
                    &mut block_worklist,
                );
            }
        }
    }

    let mut out = Vec::with_capacity(found_count);
    for (handle, _) in module.global_variables.iter() {
        if seen_globals[handle.index()] {
            out.push(handle);
        }
    }
    out
}

fn scan_function_globals<'a>(
    func: &'a naga::Function,
    seen_globals: &mut [bool],
    found_count: &mut usize,
    callees: &mut Vec<naga::Handle<naga::Function>>,
    block_worklist: &mut Vec<&'a naga::Block>,
) {
    for (_, expr) in func.expressions.iter() {
        if let naga::Expression::GlobalVariable(handle) = *expr {
            let slot = &mut seen_globals[handle.index()];
            if !*slot {
                *slot = true;
                *found_count += 1;
            }
        }
    }
    collect_calls_in_block(&func.body, callees, block_worklist);
}

fn collect_calls_in_block<'a>(
    block: &'a naga::Block,
    callees: &mut Vec<naga::Handle<naga::Function>>,
    worklist: &mut Vec<&'a naga::Block>,
) {
    worklist.clear();
    worklist.push(block);
    while let Some(current) = worklist.pop() {
        for stmt in current.iter() {
            match stmt {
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
                naga::Statement::Call { function, .. } => {
                    callees.push(*function);
                }
                _ => {}
            }
        }
    }
}

pub(super) fn check_workgroup_size_with_limits(
    size: [u32; 3],
    entry_point: Option<&str>,
    limits: &WebGpuLimits,
    audit: &mut CompatAudit,
) {
    let [x, y, z] = size;
    // Exact product in u128: (u32::MAX)^3 < 2^96 < 2^128, so this never overflows.
    let total = u128::from(x) * u128::from(y) * u128::from(z);

    let max_x = limits.max_compute_workgroup_size_x;
    let max_y = limits.max_compute_workgroup_size_y;
    let max_z = limits.max_compute_workgroup_size_z;
    let max_inv = limits.max_compute_invocations_per_workgroup;

    let has_zero = x == 0 || y == 0 || z == 0;
    let exceeds_dim = x > max_x || y > max_y || z > max_z;
    let exceeds_total = total > u128::from(max_inv);

    if has_zero || exceeds_dim || exceeds_total {
        audit.push_once_per_kind_with(
            CompatSeverity::Blocker,
            CompatIssueKind::WorkgroupSizeLimitExceeded,
            || {
                let prefix = match entry_point {
                    Some(name) => format!("compute entry point '{name}' "),
                    None => String::new(),
                };
                let message = if has_zero {
                    format!(
                        "{prefix}workgroup_size({x}, {y}, {z}) has a zero dimension; WebGPU requires each workgroup dimension to be >= 1 (limits {max_x}x{max_y}x{max_z}, max {max_inv} invocations)"
                    )
                } else {
                    format!(
                        "{prefix}workgroup_size({x}, {y}, {z}) = {total} invocations exceeds WebGPU limits ({max_x}x{max_y}x{max_z}, max {max_inv} invocations)"
                    )
                };
                CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::WorkgroupSizeLimitExceeded,
                    message,
                    hint: Some(format!(
                        "ensure each workgroup dimension is >= 1 and retile dispatch threads within {max_x}x{max_y}x{max_z} (<= {max_inv} invocations)"
                    )),
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn naga_audit_multi_entry_point_helper_calls_and_workgroup_storage() {
        let wgsl = r#"
@group(0) @binding(0) var<uniform> u0: vec4<f32>;
@group(0) @binding(1) var<uniform> u1: vec4<f32>;
@group(0) @binding(2) var<storage, read_write> s0: array<u32>;
var<workgroup> shared_mem: array<u32, 5000>;

fn helper_read_u1() -> f32 {
    return u1.x;
}

@compute @workgroup_size(64)
fn ep_a(@builtin(local_invocation_id) lid: vec3<u32>) {
    shared_mem[lid.x] = u32(u0.x);
    workgroupBarrier();
    s0[lid.x] = shared_mem[lid.x];
}

@compute @workgroup_size(64)
fn ep_b(@builtin(local_invocation_id) lid: vec3<u32>) {
    s0[lid.x] = u32(u0.x + helper_read_u1());
}
"#;
        let module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL");
        assert_eq!(compute_workgroup_storage_bytes(&module), 20_000);

        // `ep_a` only references `u0`, `s0`, `shared_mem`; `ep_b` transitively references `u1` via
        // `helper_read_u1`.
        let refs_a = collect_referenced_globals(&module, &module.entry_points[0].function);
        let refs_b = collect_referenced_globals(&module, &module.entry_points[1].function);
        assert_eq!(refs_a.len(), 3);
        assert_eq!(refs_b.len(), 3);

        let mut tight_limits = WebGpuLimits::webgpu_baseline();
        tight_limits.max_uniform_buffers_per_shader_stage = 1;
        let audit = audit_naga_module_with_limits(&module, &tight_limits);
        assert!(audit.has_blockers(), "20000B workgroup storage exceeds 16384B");
        assert!(
            audit
                .blockers()
                .any(|i| i.kind == CompatIssueKind::WorkgroupStorageLimitExceeded)
        );
        assert!(
            audit
                .warnings()
                .any(|i| i.kind == CompatIssueKind::UniformBufferLimitExceeded
                    && i.message.contains("ep_b"))
        );
    }

    #[test]
    fn naga_audit_skips_layouter_for_no_workgroup_vars_and_flags_high_bind_groups() {
        let wgsl = r#"
@group(4) @binding(0) var<uniform> overflow_g4: vec4<f32>;
@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(1)
fn main() {
    out_buf[0] = overflow_g4.x;
}
"#;
        let module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL");
        assert_eq!(compute_workgroup_storage_bytes(&module), 0);
        let audit1 = audit_naga_module(&module);
        let audit2 = audit_naga_module(&module);
        assert_eq!(audit1, audit2, "naga audit must be deterministic");
        assert!(
            audit1
                .blockers()
                .any(|i| i.kind == CompatIssueKind::BindGroupLimitExceeded)
        );
    }
}
