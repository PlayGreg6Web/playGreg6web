//! WebGPU compatibility auditing, SPIR-V sanitization, feature detection, and limit guards.
//!
//! This module decomposes compatibility checking into cohesive single-purpose submodules:
//! - `types` — baseline WebGPU limit constants, [`WebGpuLimits`], [`SanitizeOptions`],
//!   [`CompatAudit`], [`CompatIssue`], [`CompatIssueKind`], [`CompatSeverity`],
//!   [`SanitizedSpirv`], and [`SpirvStreamError`].
//! - `spirv` — bounds-checked SPIR-V word/byte conversion, safe pre-pass sanitization
//!   (stripping `SPV_KHR_float_controls` and `NonSemantic.*`), and binary capability/extension
//!   blocker auditing.
//! - `naga_audit` — post-parse [`naga::Module`] structural blocker and per-stage/workgroup
//!   WebGPU limit auditing.
//! - `features` — optional WebGPU `GPUFeatureName` detection across texture/attachment formats,
//!   WGSL source, SPIR-V word streams, and parsed Naga IR.
//! - `profile` — target [`WebGpuDeviceProfile`], [`ShaderCompatRequirements`], and unified
//!   feature/limit evaluation ([`evaluate_webgpu_compat`], [`evaluate_naga_module_compat`]).
//! - `report` — deterministic Markdown batch audit report rendering
//!   ([`render_compat_audit_report_md`]).
//! - `pipeline_3d` — extended 3D PBR / deferred 8-MRT / bindless / mesh / RT pipeline
//!   compatibility auditing and deterministic JSON reporting.

mod features;
mod naga_audit;
mod pipeline_3d;
mod profile;
mod report;
mod spirv;
mod types;

#[cfg(test)]
mod tests;

pub use self::features::WebGpuFeature;
pub use self::naga_audit::{audit_naga_module, audit_naga_module_with_limits};
pub use self::pipeline_3d::{
    Pipeline3dCompatInput, Pipeline3dCompatReport, Pipeline3dLimitViolation, Pipeline3dLimits,
    Pipeline3dProfile, Pipeline3dStageSpec, evaluate_pipeline_3d_compat,
    render_pipeline_3d_compat_batch_json,
};
pub use self::profile::{
    LimitViolation, ShaderCompatRequirements, WebGpuCompatReport, WebGpuDeviceProfile,
    evaluate_naga_module_compat, evaluate_webgpu_compat,
};
pub use self::report::{ShaderAuditRecord, render_compat_audit_report_md};
pub use self::spirv::{
    sanitize_spirv_bytes, sanitize_spirv_words, spirv_bytes_to_words, spirv_words_to_bytes,
};
pub(crate) use self::spirv::sanitize_spirv_bytes_to_words;
pub use self::types::{
    CompatAudit, CompatIssue, CompatIssueKind, CompatSeverity, SanitizeOptions, SanitizedSpirv,
    SpirvStreamError, WEBGPU_MAX_BIND_GROUPS, WEBGPU_MAX_BINDINGS_PER_BIND_GROUP,
    WEBGPU_MAX_COLOR_ATTACHMENTS, WEBGPU_MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP,
    WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_X, WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_Y,
    WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_Z, WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE,
    WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT,
    WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT,
    WEBGPU_MAX_INTER_STAGE_SHADER_VARIABLES, WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE,
    WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE, WEBGPU_MAX_STORAGE_BUFFER_BINDING_SIZE,
    WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE, WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE,
    WEBGPU_MAX_UNIFORM_BUFFER_BINDING_SIZE, WEBGPU_MAX_UNIFORM_BUFFERS_PER_SHADER_STAGE,
    WEBGPU_MAX_VERTEX_ATTRIBUTES, WebGpuLimits,
};
