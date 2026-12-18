//! Root-signature-to-WebGPU `GPUBindGroupLayout` reflection and the layout cache manifest.
//!
//! Converted shaders are reflected from validated Naga IR (the same IR `convert` lowers to WGSL)
//! into exact WebGPU bind group layout entries, vertex inputs, fragment outputs and compute
//! workgroup sizes, so `wgpu_worker.js` can call `device.createBindGroupLayout` /
//! `createPipelineLayout` without parsing shaders, and identical layouts are shared across
//! pipelines through content-hash ids.
//!
//! # Reflection rules
//!
//! * Only resources **statically used** by an entry point (Naga `FunctionInfo` global uses,
//!   including callees) are reflected; declared-but-unused globals are skipped.
//! * Buffers: `var<uniform>` -> `"uniform"`, `var<storage, read_write>` (or atomics) ->
//!   `"storage"`, `var<storage, read>` -> `"read-only-storage"`. `minBindingSize` is the WGSL
//!   `SizeOf` of the store type with a runtime-sized array tail counted as one element
//!   (fixed part + one stride). `hasDynamicOffset` is always `false`: dynamic offsets are a
//!   root-signature property (root CBV/SRV/UAV descriptors) the runtime decides.
//! * Filterability follows the WebGPU default ("auto") pipeline layout rule: an `f32` sampled
//!   texture is `"float"` if the entry point (or a callee) passes it to a sampling builtin together
//!   with a sampler, otherwise `"unfilterable-float"`; multisampled textures are always
//!   `"unfilterable-float"`. Samplers are `"comparison"` when declared as `sampler_comparison`,
//!   otherwise `"filtering"`. `"non-filtering"` is never emitted: whether a D3D static sampler
//!   pairs with an unfilterable format is a runtime pairing property. When stages are merged,
//!   `"float"` wins over `"unfilterable-float"`.
//! * Depth textures -> `"depth"`, `i32`/`u32` textures -> `"sint"`/`"uint"`; view dimensions
//!   `1d`, `2d`, `2d-array`, `cube`, `cube-array`, `3d`.
//! * Storage textures: access `"write-only"` / `"read-only"` / `"read-write"`, WebGPU texel
//!   format name, view dimension.
//!
//! Anything that has no valid baseline WebGPU layout is **not** emitted as a layout entry; it is
//! listed under `requires_lowering` instead (matching S3's `BindlessDescriptorIndexing` blocker):
//! `binding_array<T, N>` (`BindingArray`, count recorded), unbounded `binding_array<T>`
//! (`UnboundedBindingArray`), remaining push-constant / immediate blocks (`PushConstants`),
//! external textures / acceleration structures (`UnsupportedResource`), 1d-array or multisampled
//! non-2d textures and cube storage textures (`UnsupportedViewDimension`), storage texture formats
//! or `read-write` access outside WebGPU core (`StorageTextureFormat`), vertex attribute types
//! without a `GPUVertexFormat` (`VertexInputFormat`) and pipeline-overridable workgroup sizes
//! (`OverridableWorkgroupSize`).
//!
//! # D3D register join key
//!
//! The runtime (`runtime/gpu/descriptor_heap.*`) flattens root signatures into
//! `(register class, register, space)` slots. Each reflected binding carries that key, inferred
//! with the DXC `-spirv` convention the Xbox -> SPIR-V step is assumed to follow:
//!
//! * `register(<class><N>, space<M>)` -> SPIR-V `DescriptorSet = M`, `Binding = N + shift(class)`,
//!   where `shift` is DXC's `-fvk-{b,t,u,s}-shift` value ([`RegisterConvention`], default `0`).
//! * The register class is recovered from the resource kind: uniform buffer -> `b` (CBV);
//!   sampled/depth texture, read-only storage buffer (`StructuredBuffer`/`ByteAddressBuffer`) ->
//!   `t` (SRV); read-write storage buffer or any storage texture (`RW*`) -> `u` (UAV);
//!   sampler -> `s`.
//! * Bindings that S4's lowering moved out of `group >= 4` report their original
//!   `DescriptorSet`/`Binding` (from [`crate::lower::LoweringReport::bind_group_remaps`]) in `spirv` and the
//!   register derived from it; push-constant blocks that S4 lowered to a uniform buffer are
//!   flagged `root_constants: true` with `register: null` (root constants have no register in
//!   the SPIR-V).
//!
//! The raw `spirv` set/binding is always recorded too, so the runtime can still join if the
//! upstream convention turns out to differ.
//!
//! # Manifest schema (`layout-manifest.json`, `schema_version` 1)
//!
//! Written next to `shader-index.json`; deterministic (sorted keys, canonical entry order) so the
//! same input set in any order yields byte-identical output. Ids are `0x` + 16 hex digit FNV-1a 64
//! content hashes (the same format as shader hashes) and are stable across runs and packs.
//!
//! ```json
//! {
//!   "schema_version": 1,
//!   "register_convention": {"source":"dxc-spirv","shifts":{"b":0,"t":0,"u":0,"s":0}},
//!   "bind_group_layouts": {
//!     "0x<bgl id>": { "entries": [ <GPUBindGroupLayoutEntry>, ... ] }
//!   },
//!   "pipeline_layouts": {
//!     "0x<pipeline layout id>": { "bindGroupLayouts": ["0x<bgl id>", ...] }
//!   },
//!   "shaders": {
//!     "0x<shader hash>": {
//!       "stage": "vertex" | "fragment" | "compute",
//!       "entry_point": "main",
//!       "pipeline_layout": "0x<pipeline layout id>",
//!       "bind_group_layouts": ["0x<bgl id>", ...],
//!       "layout_complete": true,
//!       "workgroup_size": [x, y, z] | null,
//!       "bindings": [ <binding record>, ... ],
//!       "vertex_inputs": [ {"location":0,"type":"vec3<f32>","format":"float32x3"}, ... ],
//!       "fragment_outputs": [ {"location":0,"type":"vec4<f32>"}, ... ],
//!       "requires_lowering": [ {"kind":"BindingArray","group":1,"binding":0,"detail":"..."} ],
//!       "limit_violations": [ {"limit":"maxSampledTexturesPerShaderStage","stage":"fragment","count":17,"max":16} ]
//!     }
//!   },
//!   "pipelines": {
//!     "0x<vs hash>+0x<fs hash>": {
//!       "stages": {"vertex":"0x<vs hash>","fragment":"0x<fs hash>"},
//!       "pipeline_layout": "0x<pipeline layout id>",
//!       "bind_group_layouts": ["0x<bgl id>", ...],
//!       "layout_complete": true,
//!       "limit_violations": []
//!     }
//!   }
//! }
//! ```
//!
//! * `<GPUBindGroupLayoutEntry>` is exactly the WebGPU dictionary: `binding`, `visibility`
//!   (`GPUShaderStage` bits: vertex `1`, fragment `2`, compute `4`) and exactly one of
//!   `buffer {type, hasDynamicOffset, minBindingSize}`, `sampler {type}`,
//!   `texture {sampleType, viewDimension, multisampled}` or
//!   `storageTexture {access, format, viewDimension}`.
//! * `bindGroupLayouts` lists one id per group index `0..n`; unused group indices below the
//!   highest used group reference the empty layout (`entries: []`).
//! * `<binding record>` = `{"group", "binding", "name", "resource"` (`buffer` | `sampler` |
//!   `texture` | `storageTexture` | `externalTexture` | `accelerationStructure`), `"in_layout"`
//!   (false when listed in `requires_lowering`), `"register"` (`{"class","index","space"}` or
//!   `null`), `"spirv"` (`{"set","binding"}` before S4 remapping, or `null`),
//!   `"root_constants"`, `"binding_array"` (`null` or `{"count": N | null}`)`}`.
//! * A shader's `pipeline_layout` covers that stage alone (complete for compute and vertex-only
//!   pipelines). Graphics pipelines listed with `reflect --pipelines` get a merged entry under
//!   `pipelines` (visibility union across stages, keyed by `+`-joined stage-ordered hashes).
//! * `layout_complete: false` means some used binding is only in `requires_lowering`, so the
//!   layout cannot be used for that shader as-is.

mod address_sources;
mod bindless;
mod dynamic_sources;
mod manifest;
mod multistage;
mod naga_ir;
mod pipeline;
mod sbuf_strides;
mod sidecar;
mod tex_bank;
mod types;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_determinism;

pub(crate) use self::address_sources::write_address_sources_json;
pub use self::address_sources::{
    MAX_RT_ADDRESS_SOURCES, RtAddressSource, RtAddressSourceKind, dedup_and_sort_address_sources,
};

pub use self::bindless::{
    BindlessArrayStrideSpec, BindlessHeapKind, BindlessStrideErrorKind, BindlessStrideViolation,
    GFX10_BUFFER_STRIDE_BYTES, GFX10_IMAGE_STRIDE_BYTES, GFX10_MAX_DESCRIPTOR_STRIDE_BYTES,
    GFX10_SAMPLER_STRIDE_BYTES, is_valid_gfx10_descriptor_stride, validate_bindless_array_strides,
    validate_bindless_binding_strides,
};
pub(crate) use self::manifest::{
    write_compact_array_with, write_hash_object, write_id_list, write_io_json,
};
pub use self::manifest::{
    LayoutManifest, PipelineLayoutRecord, ShaderLayoutRecord, build_layout_manifest,
    parse_pipeline_list,
};
pub use self::multistage::{
    BindingCollision, BindingCollisionKind, DEFAULT_SECONDARY_STAGE_BINDING_OFFSET,
    MultiStageMergeOptions, MultiStageMergeReport, StageBindingRemap,
    detect_cross_stage_binding_collisions, merge_multistage_pipeline_with_resolution,
    validate_stage_disjoint_bindings,
};
pub use self::naga_ir::{reflect_entry_point, reflect_module, reflect_spirv_bytes};
pub use self::pipeline::{LimitViolation, check_pipeline_limits, merge_pipeline, stage_layout};
pub use self::sidecar::{
    RO_PACK_BIND_GROUP, RO_PACK_BINDING, RO_PACK_DIRECT_BINDING_BASE, RO_PACK_MAX_DIRECT,
    RoPackEntry, STAGE_REFLECTION_SCHEMA,
    STAGE_REFLECTION_VERSION_V1, STAGE_REFLECTION_VERSION_V2, STAGE_REFLECTION_VERSION_V3,
    ST_SPILL_BIND_GROUP, ST_SPILL_BINDING, SidecarBinding, SidecarBindingKind,
    SidecarBindingLimitAudit, SidecarBindingSource, SidecarBuildOptions, SidecarStageCensus,
    SidecarStageEntry, SidecarStageInput, StSpillEntry, StageReflectionSidecar, StageRoPack,
    StageStSpill,
};
pub use self::sbuf_strides::{
    SBUF_STRIDE_GLOBAL_NAME, SBUF_STRIDE_MAX_SLOTS, SbufStrideEntry, SbufStrideTarget,
    StageSbufStrides,
};
pub use self::tex_bank::TexBankKind;
pub(crate) use self::types::pipeline_layout_hash;
pub use self::types::{
    BindGroupLayoutDesc, BindingArraySize, BindingLayout, BindingSide, BufferBindingType,
    D3dRegister, EntryPointReflection, LAYOUT_MANIFEST_FILE_NAME, LAYOUT_MANIFEST_SCHEMA_VERSION,
    LayoutEntry, LoweringKind, LoweringNeed, PipelineLayoutDesc, ReflectError, ReflectedBinding,
    RegisterClass, RegisterConvention, ResourceKind, SamplerBindingType, ShaderIo,
    ShaderReflection, SpirvBinding, StorageTextureAccess, TextureSampleType, TextureViewDimension,
    VISIBILITY_COMPUTE, VISIBILITY_FRAGMENT, VISIBILITY_VERTEX, WEBGPU_MAX_COLOR_ATTACHMENTS,
    WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT,
    WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT,
    WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE, WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE,
    WEBGPU_MAX_STORAGE_BUFFER_BINDING_SIZE, WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE,
    WEBGPU_MAX_UNIFORM_BUFFER_BINDING_SIZE, WEBGPU_MAX_VERTEX_ATTRIBUTES, stage_visibility,
};
