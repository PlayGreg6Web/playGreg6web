//! Pure-Rust AMD RDNA2 (GFX10.3 / Xbox Series Scarlett) -> WebGPU WGSL shader translator
//! with built-in Naga validation.
//!
//! Decodes RDNA2 machine-code instruction streams via [`crate::rdna2`], lowers the
//! register-machine ISA (`VGPR`, `SGPR`, `VCC`, `SCC`, `SMEM`, `VINTRP`, `MIMG`, `EXP`,
//! `VALU`, `SALU`) into a baseline-WebGPU [`naga::Module`], validates it unconditionally
//! with [`naga::valid::Validator`] (`Capabilities::empty()`), and emits clean WGSL text
//! via [`naga::back::wgsl::write_string`].
//!
//! Guarantees:
//! * Zero `unsafe` code.
//! * Panic-free on empty, misaligned, truncated, or arbitrary fuzz inputs.
//! * Strictly sanitized outputs (no host paths, no raw shader byte dumps).
//! * Graceful fallback for unsupported opcodes: emits sanitized WGSL comments and
//!   increments `unsupported_op_count` while keeping the generated WGSL valid under Naga.

mod alu_helpers_outline;
mod alu_scalar;
mod alu_vector;
mod breakable_lds;
mod compute_tgid;
mod control_flow;
mod cube_array_heap;
mod dpp;
mod exec_dataflow;
mod exec_predication;
mod exp_compr_format;
mod dyn_heap;
mod frag_f16_interp;
mod frag_inputs;
mod frag_quad_rgb9e5;
mod index_chain;
mod ir_helpers;
mod ir_state;
mod isa_helpers;
mod lane_tex_expand;
mod lds_extended;
mod mem_buffer_lds;
mod mem_image_exp;
mod mimg_atomic;
mod mubuf_format_u16;
mod mubuf_format_width;
mod origin_analysis;
mod origin_analysis_cbv2;
mod origin_lattice;
mod plan;
mod rectlist_expand;
mod rodata_pool;
mod rt_address_sources;
mod samp_dispatch;
mod sample_type_infer;
mod sbuf_idxen_stride;
mod scalar_root_constants;
mod sdwa;
mod shadow_split;
mod srv_swizzle;
mod storage_format_infer;
mod subgroup_exec;
mod tex_bank_heap;
mod tex_bank_helpers;
mod tsharp_dims;
mod tsharp_hdr_infer;
mod types;
mod unresolved_reason;
mod wgsl_compact;
mod wgsl_emit;
pub mod wgsl_minify;
mod wgsl_roundtrip;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_alu_helpers_outline;
#[cfg(test)]
mod tests_wgsl_minify;
#[cfg(test)]
mod tests_dpp_legacy;
#[cfg(test)]
mod tests_exec_dataflow;
#[cfg(test)]
mod tests_exec_predication;
#[cfg(test)]
mod tests_lds_append_cas;
#[cfg(test)]
mod tests_mesh_v5;
#[cfg(test)]
mod tests_root_vsharp_mtbuf;
#[cfg(test)]
mod tests_subgroup_exec;
#[cfg(test)]
mod tests_tint_robust;
#[cfg(test)]
mod tests_wgsl_parse_errors;
#[cfg(test)]
mod tests_index_chain;
#[cfg(test)]
mod tests_lane_tex_expand;
#[cfg(test)]
mod tests_dyn_heap;
#[cfg(test)]
mod tests_mip_deriv_pkrtz;
#[cfg(test)]
mod tests_tex_bank_heap;

pub use crate::reflect::{RtAddressSource, RtAddressSourceKind, TexBankKind};
pub use crate::wave_emul::WaveEmulMode;

pub use self::types::{
    CbvDwordSource, CbvIndexedHeapSource, DynHeapBinding, CbvRefSource, CbvRootIndexOffset,
    DEFAULT_COMPUTE_WORKGROUP_SIZE,
    DEFAULT_DYNAMIC_CBV_VEC4_COUNT, DEFAULT_LANE_INDEXED_WINDOW, DEFAULT_MIN_CBV_VEC4_COUNT,
    FssmStageMetadata, FssmVertexInput, LaneIndexedHeapSource, MAX_CBV_VEC4_COUNT,
    MAX_LANE_INDEXED_WINDOW, MAX_MESH_ATTRIBUTES, MAX_MESH_PRIMITIVES, MAX_MESH_VERTICES,
    MESH_COMPUTE_KEY_SALT, MESH_OUTPUT_GROUP, MeshOutputLayout, MrtOutputType, RT_PRELUDE_VERSION,
    Rdna2BindingSummary, Rdna2StageOverride, Rdna2TranslateError, Rdna2TranslateOptions,
    Rdna2WgslOutput, WGPU_STORAGE_FORMAT_RGBA8_UNORM, WgslBindingInfo, WgslBindingSource,
    WgslStageParamInfo, WgslVertexInputInfo, dxgi_format_mrt_output_type, mesh_compute_pack_key,
    parse_fssm_stage_metadata,
};
pub(crate) use self::types::{
    write_mesh_output_json, write_wgsl_bindings_json, write_wgsl_stage_params_json,
    write_wgsl_vertex_inputs_json,
};
pub use self::frag_quad_rgb9e5::TranslateFallbackStats;
pub use self::dyn_heap::{DYN_HEAP_PRELUDE_WGSL, DYN_HEAP_VERSION, StageDynHeap};
pub use self::rectlist_expand::expand_rectlist_vertex_shader;
pub use self::srv_swizzle::{D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, SrvChannel, SrvComponentMapping, SrvSwizzleOverrides};
pub use self::wgsl_compact::compact_wgsl_temp_names;
pub use self::wgsl_emit::{compact_wgsl_whitespace, translate_rdna2_to_wgsl};
pub use self::wgsl_roundtrip::{RoundtripStats, roundtrip_stats};
