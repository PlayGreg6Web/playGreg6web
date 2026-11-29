use std::collections::{BTreeMap, BTreeSet};

use super::features::WebGpuFeature;
use super::naga_audit::{
    StageResourceCounts, audit_naga_module_with_limits, check_stage_resource_limits,
    check_workgroup_size_with_limits, collect_referenced_globals, compute_workgroup_storage_bytes,
    tally_global_resource,
};
use super::types::{
    CompatAudit, CompatIssue, CompatIssueKind, CompatSeverity, WebGpuLimits,
};

/// Target browser WebGPU adapter/device capability profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebGpuDeviceProfile {
    pub enabled_features: BTreeSet<WebGpuFeature>,
    pub limits: WebGpuLimits,
}

impl WebGpuDeviceProfile {
    /// Strict WebGPU core baseline (no optional features, spec default limits).
    pub fn baseline() -> Self {
        Self {
            enabled_features: BTreeSet::new(),
            limits: WebGpuLimits::webgpu_baseline(),
        }
    }

    /// Standard desktop WebGPU profile targeted by the 3D Main Menu and in-game renderer
    /// (`texture-compression-bc` + `depth32float-stencil8`, spec default limits).
    pub fn main_menu_target() -> Self {
        Self::with_features(
            [
                WebGpuFeature::TextureCompressionBc,
                WebGpuFeature::Depth32FloatStencil8,
            ],
            WebGpuLimits::webgpu_baseline(),
        )
    }

    /// Build a custom device profile with explicit enabled features and limits.
    pub fn with_features<I>(features: I, limits: WebGpuLimits) -> Self
    where
        I: IntoIterator<Item = WebGpuFeature>,
    {
        Self {
            enabled_features: features.into_iter().collect(),
            limits,
        }
    }
}

impl Default for WebGpuDeviceProfile {
    fn default() -> Self {
        Self::baseline()
    }
}

/// Aggregated WebGPU feature and limit requirements for a shader or pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShaderCompatRequirements {
    pub required_features: BTreeSet<WebGpuFeature>,
    pub bind_group_indices: BTreeSet<u32>,
    pub bindings_per_group: BTreeMap<u32, usize>,
    pub dynamic_uniform_buffers: usize,
    pub dynamic_storage_buffers: usize,
    pub storage_buffers_per_stage: usize,
    pub uniform_buffers_per_stage: usize,
    pub sampled_textures_per_stage: usize,
    pub samplers_per_stage: usize,
    pub storage_textures_per_stage: usize,
    pub compute_workgroup_size: Option<[u32; 3]>,
    pub compute_workgroup_storage_bytes: u32,
}

impl ShaderCompatRequirements {
    /// Extract WebGPU feature and resource limit requirements from a [`naga::Module`].
    pub fn from_naga_module(module: &naga::Module) -> Self {
        let mut req = Self {
            required_features: WebGpuFeature::required_for_naga_module(module),
            compute_workgroup_storage_bytes: compute_workgroup_storage_bytes(module),
            ..Self::default()
        };

        let mut module_counts = StageResourceCounts::default();
        for (_, var) in module.global_variables.iter() {
            tally_global_resource(module, var, &mut module_counts);
            if let Some(binding) = &var.binding {
                req.bind_group_indices.insert(binding.group);
                let count = req.bindings_per_group.entry(binding.group).or_insert(0);
                *count = count.saturating_add(1);
            }
        }

        let mut worst_counts = if module.entry_points.is_empty() {
            module_counts
        } else {
            StageResourceCounts::default()
        };

        for ep in &module.entry_points {
            if ep.stage == naga::ShaderStage::Compute && ep.workgroup_size_overrides.is_none() {
                req.compute_workgroup_size =
                    select_worst_workgroup_size(req.compute_workgroup_size, ep.workgroup_size);
            }

            let referenced = collect_referenced_globals(module, &ep.function);
            let mut stage_counts = StageResourceCounts::default();
            for handle in referenced {
                tally_global_resource(module, &module.global_variables[handle], &mut stage_counts);
            }
            let effective = if module.entry_points.len() == 1 {
                stage_counts.elementwise_max(&module_counts)
            } else {
                stage_counts
            };
            worst_counts = worst_counts.elementwise_max(&effective);
        }

        req.storage_buffers_per_stage = worst_counts.storage_buffers;
        req.uniform_buffers_per_stage = worst_counts.uniform_buffers;
        req.sampled_textures_per_stage = worst_counts.sampled_textures;
        req.samplers_per_stage = worst_counts.samplers;
        req.storage_textures_per_stage = worst_counts.storage_textures;

        req
    }

    /// Build requirements from WGSL source and a list of sampled/created WebGPU texture formats.
    pub fn from_wgsl_and_formats(wgsl: &str, texture_formats: &[&str]) -> Self {
        let mut req = Self {
            required_features: WebGpuFeature::required_for_wgsl_source(wgsl),
            ..Self::default()
        };
        req.add_texture_formats(texture_formats.iter().copied());
        req
    }

    /// Record required WebGPU features implied by sampled/created texture formats (e.g. BC1–BC7,
    /// `depth32float-stencil8`, ETC2, ASTC).
    pub fn add_texture_formats<'a, I>(&mut self, formats: I)
    where
        I: IntoIterator<Item = &'a str>,
    {
        for fmt in formats {
            if let Some(feature) = WebGpuFeature::required_for_texture_format(fmt) {
                self.required_features.insert(feature);
            }
        }
    }

    /// Record required WebGPU features implied by storage texture formats (e.g. `bgra8unorm`).
    pub fn add_storage_texture_formats<'a, I>(&mut self, formats: I)
    where
        I: IntoIterator<Item = &'a str>,
    {
        for fmt in formats {
            if let Some(feature) = WebGpuFeature::required_for_storage_texture_format(fmt) {
                self.required_features.insert(feature);
            }
        }
    }

    /// Record required WebGPU features implied by render/depth attachment formats.
    pub fn add_render_attachment_formats<'a, I>(&mut self, formats: I)
    where
        I: IntoIterator<Item = &'a str>,
    {
        for fmt in formats {
            if let Some(feature) = WebGpuFeature::required_for_render_attachment_format(fmt) {
                self.required_features.insert(feature);
            }
        }
    }

    /// Return the minimum `maxBindGroups` value needed (`max_group_index + 1`), or `0` if unused.
    ///
    /// Computed in `u64` so `u32::MAX` never overflows.
    pub fn required_bind_groups(&self) -> u64 {
        self.bind_group_indices
            .last()
            .map_or(0, |&max_group| u64::from(max_group) + 1)
    }

    /// Merge another requirement set into `self` using saturating/max/union operations so merging
    /// across shader stages or pipeline passes never overflows and remains deterministic.
    pub fn merge(&mut self, other: &Self) {
        for &feature in &other.required_features {
            self.required_features.insert(feature);
        }
        for &group in &other.bind_group_indices {
            self.bind_group_indices.insert(group);
        }
        for (&group, &count) in &other.bindings_per_group {
            let entry = self.bindings_per_group.entry(group).or_insert(0);
            *entry = (*entry).max(count);
        }
        self.dynamic_uniform_buffers = self
            .dynamic_uniform_buffers
            .saturating_add(other.dynamic_uniform_buffers);
        self.dynamic_storage_buffers = self
            .dynamic_storage_buffers
            .saturating_add(other.dynamic_storage_buffers);
        self.storage_buffers_per_stage = self
            .storage_buffers_per_stage
            .max(other.storage_buffers_per_stage);
        self.uniform_buffers_per_stage = self
            .uniform_buffers_per_stage
            .max(other.uniform_buffers_per_stage);
        self.sampled_textures_per_stage = self
            .sampled_textures_per_stage
            .max(other.sampled_textures_per_stage);
        self.samplers_per_stage = self.samplers_per_stage.max(other.samplers_per_stage);
        self.storage_textures_per_stage = self
            .storage_textures_per_stage
            .max(other.storage_textures_per_stage);
        if let Some(other_wg) = other.compute_workgroup_size {
            self.compute_workgroup_size =
                select_worst_workgroup_size(self.compute_workgroup_size, other_wg);
        }
        self.compute_workgroup_storage_bytes = self
            .compute_workgroup_storage_bytes
            .max(other.compute_workgroup_storage_bytes);
    }
}

fn select_worst_workgroup_size(current: Option<[u32; 3]>, candidate: [u32; 3]) -> Option<[u32; 3]> {
    let Some(cur) = current else {
        return Some(candidate);
    };
    let rank = |s: [u32; 3]| -> (u8, u128, [u32; 3]) {
        let has_zero = u8::from(s[0] == 0 || s[1] == 0 || s[2] == 0);
        let total = u128::from(s[0]) * u128::from(s[1]) * u128::from(s[2]);
        (has_zero, total, s)
    };
    if rank(candidate) > rank(cur) {
        Some(candidate)
    } else {
        Some(cur)
    }
}

/// Structured WebGPU limit violation recorded during compatibility guard evaluation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LimitViolation {
    pub kind: CompatIssueKind,
    pub limit_name: &'static str,
    pub actual: u128,
    pub limit: u128,
    pub detail: String,
}

/// Deterministic WebGPU feature and limit compatibility guard report.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WebGpuCompatReport {
    /// Required optional WebGPU features in canonical ascending order.
    pub required_features: Vec<WebGpuFeature>,
    /// Required features absent from the target [`WebGpuDeviceProfile`], in canonical order.
    pub missing_features: Vec<WebGpuFeature>,
    /// Limit violations in canonical deterministic order.
    pub limit_violations: Vec<LimitViolation>,
    /// Unified compatibility audit sorted deterministically.
    pub audit: CompatAudit,
}

impl WebGpuCompatReport {
    /// Returns `true` when all required features are enabled, no limits are exceeded, and no
    /// hard compatibility blockers exist.
    pub fn is_compatible(&self) -> bool {
        self.missing_features.is_empty()
            && self.limit_violations.is_empty()
            && !self.audit.has_blockers()
    }

    /// Canonical WebGPU feature names required by the shader/pipeline.
    pub fn required_feature_names(&self) -> Vec<&'static str> {
        self.required_features.iter().map(|f| f.as_str()).collect()
    }

    /// Canonical WebGPU feature names missing from the target device profile.
    pub fn missing_feature_names(&self) -> Vec<&'static str> {
        self.missing_features.iter().map(|f| f.as_str()).collect()
    }
}

/// Evaluate [`ShaderCompatRequirements`] against a [`WebGpuDeviceProfile`].
///
/// Guarantees:
/// - Deterministic canonical ordering of `required_features`, `missing_features`,
///   `limit_violations`, and `audit.issues`.
/// - Overflow-safe arithmetic (`u128` for workgroup products and bind-group counts).
/// - Clean handling of empty/zero inputs (empty requirements pass; zero workgroup dimensions fail).
pub fn evaluate_webgpu_compat(
    req: &ShaderCompatRequirements,
    profile: &WebGpuDeviceProfile,
) -> WebGpuCompatReport {
    let required_features: Vec<WebGpuFeature> = req.required_features.iter().copied().collect();
    let mut missing_features = Vec::new();
    let mut limit_violations = Vec::new();
    let mut audit = CompatAudit::default();

    // 1. Required WebGPU feature guards (canonical BTreeSet order).
    for &feature in &required_features {
        if !profile.enabled_features.contains(&feature) {
            missing_features.push(feature);
            let name = feature.as_str();
            audit.push_unique(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::RequiredFeatureMissing,
                message: format!(
                    "shader/pipeline requires WebGPU feature '{name}', which is not enabled on the target device profile"
                ),
                hint: Some(format!(
                    "request '{name}' in GPUAdapter.requestDevice(requiredFeatures) or enable a fallback path"
                )),
            });
        }
    }

    let limits = &profile.limits;

    // 2. Bind group index ceiling (handles empty sets, max_bind_groups == 0, and group == u32::MAX).
    if let Some(&max_group) = req.bind_group_indices.last()
        && max_group >= limits.max_bind_groups
    {
        let required_groups = u128::from(max_group) + 1;
        let max_groups = u128::from(limits.max_bind_groups);
        let detail = format!(
            "bind group index {max_group} requires {required_groups} bind groups, exceeding maxBindGroups ({max_groups})"
        );
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::BindGroupLimitExceeded,
            limit_name: "maxBindGroups",
            actual: required_groups,
            limit: max_groups,
            detail: detail.clone(),
        });
        audit.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Blocker,
            kind: CompatIssueKind::BindGroupLimitExceeded,
            message: detail,
            hint: Some(format!(
                "pack descriptor sets into <= {} bind groups",
                limits.max_bind_groups
            )),
        });
    }

    // 3. Per-bind-group binding count ceiling (deterministic BTreeMap group order).
    for (&group, &count) in &req.bindings_per_group {
        if count > limits.max_bindings_per_bind_group {
            let detail = format!(
                "@group({group}) uses {count} bindings, exceeding maxBindingsPerBindGroup ({})",
                limits.max_bindings_per_bind_group
            );
            limit_violations.push(LimitViolation {
                kind: CompatIssueKind::BindingsPerBindGroupLimitExceeded,
                limit_name: "maxBindingsPerBindGroup",
                actual: count as u128,
                limit: limits.max_bindings_per_bind_group as u128,
                detail: detail.clone(),
            });
            audit.push_once_per_kind(CompatIssue {
                severity: CompatSeverity::Blocker,
                kind: CompatIssueKind::BindingsPerBindGroupLimitExceeded,
                message: detail,
                hint: Some(format!(
                    "reduce bindings in @group({group}) to <= {}",
                    limits.max_bindings_per_bind_group
                )),
            });
        }
    }

    // 4. Pipeline-layout dynamic buffer limits.
    if req.dynamic_uniform_buffers > limits.max_dynamic_uniform_buffers_per_pipeline_layout {
        let detail = format!(
            "pipeline uses {} dynamic uniform buffers, exceeding maxDynamicUniformBuffersPerPipelineLayout ({})",
            req.dynamic_uniform_buffers, limits.max_dynamic_uniform_buffers_per_pipeline_layout
        );
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::DynamicUniformBufferLimitExceeded,
            limit_name: "maxDynamicUniformBuffersPerPipelineLayout",
            actual: req.dynamic_uniform_buffers as u128,
            limit: limits.max_dynamic_uniform_buffers_per_pipeline_layout as u128,
            detail: detail.clone(),
        });
        audit.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Warning,
            kind: CompatIssueKind::DynamicUniformBufferLimitExceeded,
            message: detail,
            hint: Some(
                "coalesce dynamic uniform rings or request higher maxDynamicUniformBuffersPerPipelineLayout"
                    .to_string(),
            ),
        });
    }

    if req.dynamic_storage_buffers > limits.max_dynamic_storage_buffers_per_pipeline_layout {
        let detail = format!(
            "pipeline uses {} dynamic storage buffers, exceeding maxDynamicStorageBuffersPerPipelineLayout ({})",
            req.dynamic_storage_buffers, limits.max_dynamic_storage_buffers_per_pipeline_layout
        );
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::DynamicStorageBufferLimitExceeded,
            limit_name: "maxDynamicStorageBuffersPerPipelineLayout",
            actual: req.dynamic_storage_buffers as u128,
            limit: limits.max_dynamic_storage_buffers_per_pipeline_layout as u128,
            detail: detail.clone(),
        });
        audit.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Warning,
            kind: CompatIssueKind::DynamicStorageBufferLimitExceeded,
            message: detail,
            hint: Some(
                "reduce dynamic storage buffer bindings or request higher maxDynamicStorageBuffersPerPipelineLayout"
                    .to_string(),
            ),
        });
    }

    // 5. Per-shader-stage resource limits.
    let stage_counts = StageResourceCounts {
        storage_buffers: req.storage_buffers_per_stage,
        uniform_buffers: req.uniform_buffers_per_stage,
        sampled_textures: req.sampled_textures_per_stage,
        samplers: req.samplers_per_stage,
        storage_textures: req.storage_textures_per_stage,
    };
    check_stage_resource_limits(None, &stage_counts, limits, &mut audit);

    if req.storage_buffers_per_stage > limits.max_storage_buffers_per_shader_stage {
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::StorageBufferLimitExceeded,
            limit_name: "maxStorageBuffersPerShaderStage",
            actual: req.storage_buffers_per_stage as u128,
            limit: limits.max_storage_buffers_per_shader_stage as u128,
            detail: format!(
                "stage uses {} storage buffers, exceeding maxStorageBuffersPerShaderStage ({})",
                req.storage_buffers_per_stage, limits.max_storage_buffers_per_shader_stage
            ),
        });
    }
    if req.uniform_buffers_per_stage > limits.max_uniform_buffers_per_shader_stage {
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::UniformBufferLimitExceeded,
            limit_name: "maxUniformBuffersPerShaderStage",
            actual: req.uniform_buffers_per_stage as u128,
            limit: limits.max_uniform_buffers_per_shader_stage as u128,
            detail: format!(
                "stage uses {} uniform buffers, exceeding maxUniformBuffersPerShaderStage ({})",
                req.uniform_buffers_per_stage, limits.max_uniform_buffers_per_shader_stage
            ),
        });
    }
    if req.sampled_textures_per_stage > limits.max_sampled_textures_per_shader_stage {
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::SampledTextureLimitExceeded,
            limit_name: "maxSampledTexturesPerShaderStage",
            actual: req.sampled_textures_per_stage as u128,
            limit: limits.max_sampled_textures_per_shader_stage as u128,
            detail: format!(
                "stage uses {} sampled textures, exceeding maxSampledTexturesPerShaderStage ({})",
                req.sampled_textures_per_stage, limits.max_sampled_textures_per_shader_stage
            ),
        });
    }
    if req.samplers_per_stage > limits.max_samplers_per_shader_stage {
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::SamplerLimitExceeded,
            limit_name: "maxSamplersPerShaderStage",
            actual: req.samplers_per_stage as u128,
            limit: limits.max_samplers_per_shader_stage as u128,
            detail: format!(
                "stage uses {} samplers, exceeding maxSamplersPerShaderStage ({})",
                req.samplers_per_stage, limits.max_samplers_per_shader_stage
            ),
        });
    }
    if req.storage_textures_per_stage > limits.max_storage_textures_per_shader_stage {
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::StorageTextureLimitExceeded,
            limit_name: "maxStorageTexturesPerShaderStage",
            actual: req.storage_textures_per_stage as u128,
            limit: limits.max_storage_textures_per_shader_stage as u128,
            detail: format!(
                "stage uses {} storage textures, exceeding maxStorageTexturesPerShaderStage ({})",
                req.storage_textures_per_stage, limits.max_storage_textures_per_shader_stage
            ),
        });
    }

    // 6. Compute workgroup dimensions & total invocations (overflow-safe u128 math + zero guard).
    if let Some(size @ [x, y, z]) = req.compute_workgroup_size {
        check_workgroup_size_with_limits(size, None, limits, &mut audit);
        let total = u128::from(x) * u128::from(y) * u128::from(z);

        if x == 0 || x > limits.max_compute_workgroup_size_x {
            limit_violations.push(LimitViolation {
                kind: CompatIssueKind::WorkgroupSizeLimitExceeded,
                limit_name: "maxComputeWorkgroupSizeX",
                actual: u128::from(x),
                limit: u128::from(limits.max_compute_workgroup_size_x),
                detail: format!(
                    "workgroup_size.x = {x} violates valid range 1..={}",
                    limits.max_compute_workgroup_size_x
                ),
            });
        }
        if y == 0 || y > limits.max_compute_workgroup_size_y {
            limit_violations.push(LimitViolation {
                kind: CompatIssueKind::WorkgroupSizeLimitExceeded,
                limit_name: "maxComputeWorkgroupSizeY",
                actual: u128::from(y),
                limit: u128::from(limits.max_compute_workgroup_size_y),
                detail: format!(
                    "workgroup_size.y = {y} violates valid range 1..={}",
                    limits.max_compute_workgroup_size_y
                ),
            });
        }
        if z == 0 || z > limits.max_compute_workgroup_size_z {
            limit_violations.push(LimitViolation {
                kind: CompatIssueKind::WorkgroupSizeLimitExceeded,
                limit_name: "maxComputeWorkgroupSizeZ",
                actual: u128::from(z),
                limit: u128::from(limits.max_compute_workgroup_size_z),
                detail: format!(
                    "workgroup_size.z = {z} violates valid range 1..={}",
                    limits.max_compute_workgroup_size_z
                ),
            });
        }
        if total == 0 || total > u128::from(limits.max_compute_invocations_per_workgroup) {
            limit_violations.push(LimitViolation {
                kind: CompatIssueKind::WorkgroupSizeLimitExceeded,
                limit_name: "maxComputeInvocationsPerWorkgroup",
                actual: total,
                limit: u128::from(limits.max_compute_invocations_per_workgroup),
                detail: format!(
                    "workgroup_size({x}, {y}, {z}) = {total} invocations violates valid range 1..={}",
                    limits.max_compute_invocations_per_workgroup
                ),
            });
        }
    }

    // 7. Compute workgroup storage budget.
    if req.compute_workgroup_storage_bytes > limits.max_compute_workgroup_storage_size {
        let detail = format!(
            "workgroup storage uses {} bytes, exceeding maxComputeWorkgroupStorageSize ({})",
            req.compute_workgroup_storage_bytes, limits.max_compute_workgroup_storage_size
        );
        limit_violations.push(LimitViolation {
            kind: CompatIssueKind::WorkgroupStorageLimitExceeded,
            limit_name: "maxComputeWorkgroupStorageSize",
            actual: u128::from(req.compute_workgroup_storage_bytes),
            limit: u128::from(limits.max_compute_workgroup_storage_size),
            detail: detail.clone(),
        });
        audit.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Blocker,
            kind: CompatIssueKind::WorkgroupStorageLimitExceeded,
            message: detail,
            hint: Some(format!(
                "reduce var<workgroup> shared memory usage to <= {} bytes",
                limits.max_compute_workgroup_storage_size
            )),
        });
    }

    limit_violations.sort();
    audit.sort_deterministic();

    WebGpuCompatReport {
        required_features,
        missing_features,
        limit_violations,
        audit,
    }
}

/// Evaluate a parsed [`naga::Module`] and associated texture formats against a
/// [`WebGpuDeviceProfile`], unifying IR structural blockers, feature guards, and limit checks.
pub fn evaluate_naga_module_compat(
    module: &naga::Module,
    texture_formats: &[&str],
    profile: &WebGpuDeviceProfile,
) -> WebGpuCompatReport {
    let mut req = ShaderCompatRequirements::from_naga_module(module);
    req.add_texture_formats(texture_formats.iter().copied());
    let mut report = evaluate_webgpu_compat(&req, profile);
    report
        .audit
        .merge(audit_naga_module_with_limits(module, &profile.limits));
    report
}
