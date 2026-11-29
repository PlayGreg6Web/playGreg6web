//! Pure-Rust `DXBC`/`DXIL` `RTS0` (Root Signature) + `ISG1`/`OSG1` (Stage Signature) ->
//! S6 WebGPU `BindGroupLayout` reflection emitter.
//!
//! Directly parses DirectX shader containers without invoking DXC, SPIR-V, or Naga:
//!
//! * Reuses [`crate::dxbc`] container validation and zero-copy chunk slicing to locate
//!   `RTS0`, `ISG1`/`ISGN`, `OSG1`/`OSGN`, `PSV0`, `DXIL`/`SHDR`/`SHEX`, and `HASH` chunks.
//! * Decodes **`RTS0` Root Signature v1.0 and v1.1**: descriptor tables (`SRV`/`UAV`/`CBV`/
//!   `SAMPLER`), 32-bit root constants, root `CBV`/`SRV`/`UAV` descriptors, and static samplers.
//! * Decodes **`ISG1`/`OSG1`** (and legacy `ISGN`/`OSGN`) stage signature elements with strict
//!   bounds checks and bounded NUL-terminated semantic string reads.
//! * Optionally parses **`PSV0`** (Pipeline State Validation) for compute workgroup dimensions
//!   and resource kind refinement (`SRV` buffer vs texture, texture view dimensions).
//! * Deterministically lowers the D3D12 root signature into S6-compatible WebGPU
//!   `GPUBindGroupLayoutDescriptor` entries across `groups[0..4]` (clamping/remapping
//!   `register_space >= 4` into `0..=3` without collisions) matching [`crate::reflect`] and
//!   `web/workers/reflection_loader.js`.
//! * Emits strictly sanitized S6 reflection JSON containing only relative basenames, FNV-1a/
//!   container/shader digests, bind group layouts, and stage inputs/outputs — never host paths
//!   or raw bytecode.

mod fallback;
mod lowering;
mod manifest;
mod parsers;
mod rdef;
mod types;

#[cfg(test)]
pub(crate) mod test_builders;
#[cfg(test)]
mod tests;

pub use self::fallback::{
    CONSOLE_COMPUTE_USER_DATA_BASE, CONSOLE_GRAPHICS_USER_DATA_BASE, CONSOLE_MESH_USER_DATA_BASE,
    CONSOLE_TABLE_SLOT_BYTES, DxilFallbackReflection, DxilFallbackResource, DxilMatchedBinding,
    DxilRootMatchReport, DxilRootParamMatchKind, default_user_data_base,
    extract_dxil_fallback_reflection, match_dxil_bytes_to_external_rts0,
    match_dxil_to_root_signature, reflect_dxil_bytes_with_external_root_signature,
};
pub use self::lowering::{reflect_dxil_bytes, reflect_dxil_bytes_with_options};
pub use self::manifest::{build_dxil_reflection_manifest, sanitize_source_path};
pub use self::parsers::{parse_psv0_chunk, parse_rts0_chunk, parse_signature_elements};
pub use self::rdef::{
    RdefCBufferDesc, RdefInfo, RdefInputType, RdefResourceBinding, RdefResourceDimension, StatInfo,
    parse_rdef_chunk, parse_stat_chunk,
};
pub use self::types::{
    D3dShaderVisibility, DescriptorRange, DescriptorRangeType, DxilBindGroupRemap,
    DxilReflectError, DxilReflectionErrorRecord, DxilReflectionManifest, DxilShaderReflection,
    MAX_EXPANDED_RANGE_DESCRIPTORS, PsvInfo, PsvResourceBinding,
    RTS0_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS, RTS0_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS,
    RTS0_HEADER_BYTES, RootParameter, RootParameterKind, RootSignature, RootSignatureVersion,
    SignatureComponentType, SignatureElement, StageSignature, StaticSamplerDesc,
};
