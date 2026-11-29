use std::collections::{BTreeMap, BTreeSet};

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
    let mut has_compute_entry_point = false;
    for ep in &module.entry_points {
        match ep.stage {
            naga::ShaderStage::Compute => {
                has_compute_entry_point = true;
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
                audit.push_once_per_kind(CompatIssue {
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
                });
            }
            naga::ShaderStage::RayGeneration
            | naga::ShaderStage::Miss
            | naga::ShaderStage::AnyHit
            | naga::ShaderStage::ClosestHit => {
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::RayTracing,
                    message: format!(
                        "entry point '{}' uses non-WebGPU ray tracing stage {:?}",
                        ep.name, ep.stage
                    ),
                    hint: Some(
                        "WebGPU baseline does not support hardware ray tracing stages".to_string(),
                    ),
                });
            }
            naga::ShaderStage::Vertex | naga::ShaderStage::Fragment => {}
        }

        if ep.task_payload.is_some() {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::MeshShader,
                message: format!("entry point '{}' uses a mesh/task payload", ep.name),
                hint: Some("lower mesh/task shaders upstream with --mesh-compute".to_string()),
            });
        }
        if ep.incoming_ray_payload.is_some() {
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::RayTracing,
                message: format!("entry point '{}' uses an incoming ray payload", ep.name),
                hint: Some(
                    "WebGPU baseline does not support hardware ray tracing pipelines".to_string(),
                ),
            });
        }
    }

    // 2. Global variables: address spaces, bind groups, per-group binding counts, push constants.
    let mut module_counts = StageResourceCounts::default();
    let mut bindings_per_group: BTreeMap<u32, usize> = BTreeMap::new();

    for (_, var) in module.global_variables.iter() {
        match var.space {
            naga::AddressSpace::Immediate => {
                let label = var.name.as_deref().unwrap_or("<unnamed>");
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::PushConstants,
                    message: format!(
                        "global variable '{label}' uses push constants / immediate data (AddressSpace::Immediate)"
                    ),
                    hint: Some(
                        "WebGPU baseline lacks push constants; lower root constants to a uniform buffer binding"
                            .to_string(),
                    ),
                });
            }
            naga::AddressSpace::TaskPayload => {
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::MeshShader,
                    message: "module declares a TaskPayload global variable".to_string(),
                    hint: Some("lower mesh/task shaders upstream with --mesh-compute".to_string()),
                });
            }
            naga::AddressSpace::RayPayload | naga::AddressSpace::IncomingRayPayload => {
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::RayTracing,
                    message: format!("module declares a {:?} global variable", var.space),
                    hint: Some(
                        "WebGPU baseline does not support hardware ray tracing pipelines"
                            .to_string(),
                    ),
                });
            }
            _ => {}
        }

        tally_global_resource(module, var, &mut module_counts);

        if let Some(binding) = &var.binding {
            let group_count = bindings_per_group.entry(binding.group).or_insert(0);
            *group_count = group_count.saturating_add(1);

            if binding.group >= limits.max_bind_groups {
                let label = var.name.as_deref().unwrap_or("<unnamed>");
                audit.push_once_per_kind(CompatIssue {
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
                });
            }
        }
    }

    for (&group, &count) in &bindings_per_group {
        if count > limits.max_bindings_per_bind_group {
            audit.push_once_per_kind(CompatIssue {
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
            });
        }
    }

    // 2b. Compute workgroup storage budget check (only when compute entry point or workgroup vars exist).
    let workgroup_storage_bytes = compute_workgroup_storage_bytes(module);
    if (has_compute_entry_point || workgroup_storage_bytes > 0)
        && workgroup_storage_bytes > limits.max_compute_workgroup_storage_size
    {
        audit.push_once_per_kind(CompatIssue {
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
        });
    }

    // 3. Per-stage binding counts (falls back to module-wide globals when an entry point
    //    doesn't directly reference unused globals or when there are 0 entry points).
    if module.entry_points.is_empty() {
        check_stage_resource_limits(None, &module_counts, limits, &mut audit);
    } else {
        for ep in &module.entry_points {
            let referenced = collect_referenced_globals(module, &ep.function);
            let mut stage_counts = StageResourceCounts::default();
            for handle in referenced {
                tally_global_resource(module, &module.global_variables[handle], &mut stage_counts);
            }
            // If a synthetic module declares global resource bindings without loading them in
            // the stub body, also honor the module-wide count so limit audits still catch them.
            let effective = if module.entry_points.len() == 1 {
                stage_counts.elementwise_max(&module_counts)
            } else {
                stage_counts
            };
            check_stage_resource_limits(Some(&ep.name), &effective, limits, &mut audit);
        }
    }

    // 4. Module types: 64-bit scalars, binding arrays, ray-tracing types.
    for (_, ty) in module.types.iter() {
        match &ty.inner {
            naga::TypeInner::Scalar(scalar)
            | naga::TypeInner::Vector { scalar, .. }
            | naga::TypeInner::Matrix { scalar, .. }
            | naga::TypeInner::Atomic(scalar) => {
                audit_naga_scalar(*scalar, &mut audit);
            }
            naga::TypeInner::BindingArray { .. } => {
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
            naga::TypeInner::AccelerationStructure { .. } | naga::TypeInner::RayQuery { .. } => {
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
    let scope = match entry_point {
        Some(name) => format!("entry point '{name}'"),
        None => "module".to_string(),
    };

    if counts.storage_buffers > limits.max_storage_buffers_per_shader_stage {
        audit.push_once_per_kind(CompatIssue {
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
        });
    }

    if counts.uniform_buffers > limits.max_uniform_buffers_per_shader_stage {
        audit.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Warning,
            kind: CompatIssueKind::UniformBufferLimitExceeded,
            message: format!(
                "{scope} uses {} uniform buffer bindings, exceeding WebGPU maxUniformBuffersPerShaderStage ({})",
                counts.uniform_buffers, limits.max_uniform_buffers_per_shader_stage
            ),
            hint: Some(
                "pack uniform buffers into fewer bindings or a shared constant buffer".to_string(),
            ),
        });
    }

    if counts.sampled_textures > limits.max_sampled_textures_per_shader_stage {
        audit.push_once_per_kind(CompatIssue {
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
        });
    }

    if counts.samplers > limits.max_samplers_per_shader_stage {
        audit.push_once_per_kind(CompatIssue {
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
        });
    }

    if counts.storage_textures > limits.max_storage_textures_per_shader_stage {
        audit.push_once_per_kind(CompatIssue {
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
        });
    }
}

fn audit_naga_scalar(scalar: naga::Scalar, audit: &mut CompatAudit) {
    if scalar.width == 8 {
        match scalar.kind {
            naga::ScalarKind::Float => {
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::Float64,
                    message: "Naga module contains 64-bit float (f64) types".to_string(),
                    hint: Some(
                        "WebGPU baseline does not support f64; lower double precision to f32"
                            .to_string(),
                    ),
                });
            }
            naga::ScalarKind::Sint | naga::ScalarKind::Uint => {
                audit.push_once_per_kind(CompatIssue {
                    severity: CompatSeverity::Blocker,
                    kind: CompatIssueKind::Int64,
                    message: "Naga module contains 64-bit integer (i64/u64) types".to_string(),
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

pub(super) fn collect_referenced_globals(
    module: &naga::Module,
    root: &naga::Function,
) -> Vec<naga::Handle<naga::GlobalVariable>> {
    let mut globals: BTreeMap<usize, naga::Handle<naga::GlobalVariable>> = BTreeMap::new();
    let mut visited_fns: BTreeSet<usize> = BTreeSet::new();
    let mut pending_fns: Vec<naga::Handle<naga::Function>> = Vec::new();

    scan_function_globals(root, &mut globals, &mut pending_fns);
    while let Some(fn_handle) = pending_fns.pop() {
        if visited_fns.insert(fn_handle.index()) {
            scan_function_globals(&module.functions[fn_handle], &mut globals, &mut pending_fns);
        }
    }

    globals.into_values().collect()
}

fn scan_function_globals(
    func: &naga::Function,
    globals: &mut BTreeMap<usize, naga::Handle<naga::GlobalVariable>>,
    callees: &mut Vec<naga::Handle<naga::Function>>,
) {
    for (_, expr) in func.expressions.iter() {
        if let naga::Expression::GlobalVariable(handle) = *expr {
            globals.insert(handle.index(), handle);
        }
    }
    collect_calls_in_block(&func.body, callees);
}

fn collect_calls_in_block(block: &naga::Block, callees: &mut Vec<naga::Handle<naga::Function>>) {
    let mut worklist: Vec<&naga::Block> = vec![block];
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
        audit.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Blocker,
            kind: CompatIssueKind::WorkgroupSizeLimitExceeded,
            message,
            hint: Some(format!(
                "ensure each workgroup dimension is >= 1 and retile dispatch threads within {max_x}x{max_y}x{max_z} (<= {max_inv} invocations)"
            )),
        });
    }
}
