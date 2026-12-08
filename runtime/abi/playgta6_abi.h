#pragma once

#include <cstddef>
#include <cstdint>

namespace playgta6 {

inline constexpr uint32_t kAbiVersion = 1;

// Shared input snapshot written by web/input/input_bridge.js into a SharedArrayBuffer.
struct InputState {
    uint32_t seq;
    uint32_t buttons;
    int32_t mouse_dx;
    int32_t mouse_dy;
    float left_stick_x;
    float left_stick_y;
    float right_stick_x;
    float right_stick_y;
    float left_trigger;
    float right_trigger;
};
static_assert(sizeof(InputState) == 40, "InputState layout must stay 40 bytes");

// Opcodes encoded into the GPU command buffer (runtime/gpu -> web/workers/wgpu_worker.js).
enum class GpuOpcode : uint16_t {
    Nop = 0,
    BeginFrame = 1,
    ClearColor = 2,
    CreateBuffer = 3,
    WriteBuffer = 4,
    CreateShaderModule = 5,
    Draw = 6,
    Present = 7,
    CreateRenderPipeline = 8,
    SetPipeline = 9,
    SetVertexBuffer = 10,
    DestroyResource = 11,
    CreateTexture = 12,
    WriteTexture = 13,
    CreateSampler = 14,
    CreateBindGroup = 15,
    SetBindGroup = 16,
    SetIndexBuffer = 17,
    DrawIndexed = 18,
    CreateComputePipeline = 19,
    SetComputePipeline = 20,
    DispatchCompute = 21,
    // v2 (docs/gpu_commands.md "Opcodes (v2)"): explicit layouts, pipeline keys, render passes and
    // dynamic state. Additive only; every v1 opcode and payload above keeps its meaning.
    CreateBindGroupLayout = 22,
    CreatePipelineLayout = 23,
    CreateRenderPipeline2 = 24,
    CreateComputePipeline2 = 25,
    BeginRenderPass = 26,
    EndRenderPass = 27,
    SetViewport = 28,
    SetScissorRect = 29,
    SetBlendConstant = 30,
    SetStencilReference = 31,
    CreateBindGroup2 = 32,
    SetBindGroup2 = 33,
    CreateSampler2 = 34,
    // v2 texture creation: full texture format codes, sample count and view formats.
    CreateTexture2 = 35,
    // Indirect work (G66, ExecuteIndirect): the arguments are read by the GPU from a buffer
    // (GpuIndirectPayload), in WebGPU's drawIndirect / drawIndexedIndirect / dispatchWorkgroupsIndirect
    // layouts (16 / 20 / 12 bytes).
    DrawIndirect = 36,
    DrawIndexedIndirect = 37,
    DispatchIndirect = 38,
    // GPU -> CPU read-back (G66): copy a buffer range / texture region into a map-read staging buffer,
    // map it and write the bytes to runtime memory, then add 1 to the completion counter.
    ReadbackBuffer = 39,
    ReadbackTexture = 40,
};

// Native-executor extension opcodes: outside GpuOpcode (the cross-track ABI every consumer mirrors,
// tools/repo_health.py), numbered down from 63 so they never collide with the next shared opcode.
// The producer emits them only when the consumer is the native executor.
//
// Zero every texel of every subresource of a texture on the GPU (GpuClearTexturePayload): a
// recycled texture then reads as a freshly created one (gpu/small_texture_pool.h gpu_texture_clear).
inline constexpr GpuOpcode kGpuOpcodeClearTexture = static_cast<GpuOpcode>(63);
//
// Copy a texture region to another texture on the GPU (GpuCopyTexturePayload): WebGPU's
// copyTextureToTexture, for the D3D12 CopyTextureRegion / CopyResource cases the render-blit and
// compute-storage routes cannot serve (a destination that is neither a render target nor a UAV).
inline constexpr GpuOpcode kGpuOpcodeCopyTexture = static_cast<GpuOpcode>(62);
//
// Guest query heaps (D3D12 BeginQuery / EndQuery / ResolveQueryData) on WebGPU query sets: create a
// heap's query storage (GpuCreateQuerySetPayload), begin / end one query in stream order
// (GpuQueryPayload), and write resolved results into a buffer (GpuResolveQueryPayload).
inline constexpr GpuOpcode kGpuOpcodeCreateQuerySet = static_cast<GpuOpcode>(61);
inline constexpr GpuOpcode kGpuOpcodeQuery = static_cast<GpuOpcode>(60);
inline constexpr GpuOpcode kGpuOpcodeResolveQuery = static_cast<GpuOpcode>(59);
//
// End the executor's span here (no payload): submit what was recorded so far, without presenting,
// before applying the packets that follow. The producer emits it between command lists whose
// root-constant ring writes would otherwise reuse a ring offset inside one span (gpu/ring_span_guard.h).
inline constexpr GpuOpcode kGpuOpcodeSubmitSplit = static_cast<GpuOpcode>(58);
//
// Copy a byte range from one buffer to another on the GPU (GpuCopyBufferPayload): WebGPU's
// copyBufferToBuffer, in stream order with the passes (an open compute pass ends first and the
// consumer reopens it with the same pipeline and bind groups). One packet for each runtime copy
// that was a params WriteBuffer + SetComputePipeline + SetBindGroup2 + DispatchCompute (#2419); the
// producer emits it only when the consumer implements it (gpu::ro_pack::copy_buffer_packet()).
inline constexpr GpuOpcode kGpuOpcodeCopyBuffer = static_cast<GpuOpcode>(57);

// WebGPU-compatible GPUBufferUsage bitmask values for GpuCreateBufferPayload::usage_flags.
namespace GpuBufferUsage {
inline constexpr uint32_t MapRead = 0x0001u;
inline constexpr uint32_t MapWrite = 0x0002u;
inline constexpr uint32_t CopySrc = 0x0004u;
inline constexpr uint32_t CopyDst = 0x0008u;
inline constexpr uint32_t Index = 0x0010u;
inline constexpr uint32_t Vertex = 0x0020u;
inline constexpr uint32_t Uniform = 0x0040u;
inline constexpr uint32_t Storage = 0x0080u;
inline constexpr uint32_t Indirect = 0x0100u;
inline constexpr uint32_t QueryResolve = 0x0200u;
}  // namespace GpuBufferUsage

// WebGPU-compatible GPUTextureUsage bitmask values for GpuCreateTexturePayload::usage_flags.
namespace GpuTextureUsage {
inline constexpr uint32_t CopySrc = 0x0001u;
inline constexpr uint32_t CopyDst = 0x0002u;
inline constexpr uint32_t TextureBinding = 0x0004u;
inline constexpr uint32_t StorageBinding = 0x0008u;
inline constexpr uint32_t RenderAttachment = 0x0010u;
}  // namespace GpuTextureUsage

enum class GpuTextureFormat : uint32_t {
    Rgba8Unorm = 0,
    Bgra8Unorm = 1,
    Rgba16Float = 2,
    Depth24Plus = 3,
    Depth32Float = 4,
    Bc7RgbaUnorm = 5,
};

enum class GpuTextureDimension : uint32_t {
    Dim1D = 0,
    Dim2D = 1,
    Dim3D = 2,
};

enum class GpuAddressMode : uint32_t {
    ClampToEdge = 0,
    Repeat = 1,
    MirrorRepeat = 2,
};

enum class GpuFilterMode : uint32_t {
    Nearest = 0,
    Linear = 1,
};

enum class GpuBindResourceType : uint32_t {
    Buffer = 0,
    TextureView = 1,
    Sampler = 2,
};

enum class GpuIndexFormat : uint32_t {
    Uint16 = 0,
    Uint32 = 1,
};

enum class GpuShaderStage : uint32_t {
    Vertex = 0,
    Fragment = 1,
    Compute = 2,
};

enum class GpuPrimitiveTopology : uint32_t {
    TriangleList = 0,
    TriangleStrip = 1,
    LineList = 2,
    LineStrip = 3,
    PointList = 4,
};

struct GpuPacketHeader {
    uint16_t opcode;
    uint16_t flags;
    uint32_t payload_bytes;
};
static_assert(sizeof(GpuPacketHeader) == 8, "GpuPacketHeader layout must stay 8 bytes");

// GpuPacketHeader::flags bitmask values (0 for all existing packets; consumers that do not
// inspect a flag bit ignore it, preserving full wire compatibility).
// Set on ReadbackBuffer / ReadbackTexture packets whose completion does not park any guest fence
// (e.g. speculative compute-texture or diagnostic counter readbacks), allowing the consumer to
// batch or defer mapAsync without delaying fence-blocking readbacks (#2419).
inline constexpr uint16_t kGpuPacketFlagNonBlockingReadback = 1u << 0;

struct GpuClearColorPayload {
    float r;
    float g;
    float b;
    float a;
};
static_assert(sizeof(GpuClearColorPayload) == 16, "GpuClearColorPayload layout must stay 16 bytes");

struct GpuCreateBufferPayload {
    uint32_t id;
    uint32_t usage_flags;
    uint64_t byte_size;
};
static_assert(sizeof(GpuCreateBufferPayload) == 16, "GpuCreateBufferPayload layout must stay 16 bytes");

// Followed immediately by `data_len` raw bytes in the command stream.
struct GpuWriteBufferPayload {
    uint32_t id;
    uint32_t dst_offset;
    uint32_t data_len;
    uint32_t reserved;
};
static_assert(sizeof(GpuWriteBufferPayload) == 16, "GpuWriteBufferPayload layout must stay 16 bytes");

// Followed immediately by `code_len` UTF-8 WGSL bytes in the command stream.
struct GpuCreateShaderModulePayload {
    uint32_t id;
    uint32_t stage;
    uint32_t code_len;
    uint32_t reserved;
};
static_assert(sizeof(GpuCreateShaderModulePayload) == 16, "GpuCreateShaderModulePayload layout must stay 16 bytes");

struct GpuCreateRenderPipelinePayload {
    uint32_t id;
    uint32_t vs_shader_id;
    uint32_t fs_shader_id;
    uint32_t vertex_stride;
    uint32_t topology;
    uint32_t flags;
};
static_assert(sizeof(GpuCreateRenderPipelinePayload) == 24, "GpuCreateRenderPipelinePayload layout must stay 24 bytes");

struct GpuSetPipelinePayload {
    uint32_t pipeline_id;
};
static_assert(sizeof(GpuSetPipelinePayload) == 4, "GpuSetPipelinePayload layout must stay 4 bytes");

struct GpuSetVertexBufferPayload {
    uint32_t slot;
    uint32_t buffer_id;
    uint64_t offset;
};
static_assert(sizeof(GpuSetVertexBufferPayload) == 16, "GpuSetVertexBufferPayload layout must stay 16 bytes");

struct GpuDrawPayload {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t first_instance;
};
static_assert(sizeof(GpuDrawPayload) == 16, "GpuDrawPayload layout must stay 16 bytes");

struct GpuDestroyResourcePayload {
    uint32_t id;
};
static_assert(sizeof(GpuDestroyResourcePayload) == 4, "GpuDestroyResourcePayload layout must stay 4 bytes");

struct GpuCreateTexturePayload {
    uint32_t id;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;
    uint32_t mip_levels;
    uint32_t format;
    uint32_t usage_flags;
    uint32_t dimension;
};
static_assert(sizeof(GpuCreateTexturePayload) == 32, "GpuCreateTexturePayload layout must stay 32 bytes");

// Followed immediately by `data_len` raw texel bytes in the command stream.
struct GpuWriteTexturePayload {
    uint32_t texture_id;
    uint32_t mip_level;
    uint32_t origin_x;
    uint32_t origin_y;
    uint32_t origin_z;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;
    uint32_t bytes_per_row;
    uint32_t rows_per_image;
    uint32_t data_len;
    uint32_t reserved;
};
static_assert(sizeof(GpuWriteTexturePayload) == 48, "GpuWriteTexturePayload layout must stay 48 bytes");

struct GpuCreateSamplerPayload {
    uint32_t id;
    uint32_t address_u;
    uint32_t address_v;
    uint32_t address_w;
    uint32_t mag_filter;
    uint32_t min_filter;
    uint32_t mipmap_filter;
    uint32_t max_anisotropy;
};
static_assert(sizeof(GpuCreateSamplerPayload) == 32, "GpuCreateSamplerPayload layout must stay 32 bytes");

struct GpuBindGroupEntry {
    uint32_t binding;
    uint32_t resource_type;
    uint32_t resource_id;
    uint32_t reserved;
    uint64_t offset;
    uint64_t size;
};
static_assert(sizeof(GpuBindGroupEntry) == 32, "GpuBindGroupEntry layout must stay 32 bytes");

// Followed immediately by `entry_count` packed GpuBindGroupEntry structs in the command stream.
struct GpuCreateBindGroupPayload {
    uint32_t id;
    uint32_t pipeline_id;
    uint32_t group_index;
    uint32_t entry_count;
};
static_assert(sizeof(GpuCreateBindGroupPayload) == 16, "GpuCreateBindGroupPayload layout must stay 16 bytes");

struct GpuSetBindGroupPayload {
    uint32_t group_index;
    uint32_t bind_group_id;
};
static_assert(sizeof(GpuSetBindGroupPayload) == 8, "GpuSetBindGroupPayload layout must stay 8 bytes");

struct GpuSetIndexBufferPayload {
    uint32_t buffer_id;
    uint32_t index_format;
    uint64_t offset;
};
static_assert(sizeof(GpuSetIndexBufferPayload) == 16, "GpuSetIndexBufferPayload layout must stay 16 bytes");

struct GpuDrawIndexedPayload {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t base_vertex;
    uint32_t first_instance;
};
static_assert(sizeof(GpuDrawIndexedPayload) == 20, "GpuDrawIndexedPayload layout must stay 20 bytes");

struct GpuCreateComputePipelinePayload {
    uint32_t id;
    uint32_t cs_shader_id;
    uint32_t flags;
    uint32_t reserved;
};
static_assert(sizeof(GpuCreateComputePipelinePayload) == 16, "GpuCreateComputePipelinePayload layout must stay 16 bytes");

struct GpuSetComputePipelinePayload {
    uint32_t pipeline_id;
};
static_assert(sizeof(GpuSetComputePipelinePayload) == 4, "GpuSetComputePipelinePayload layout must stay 4 bytes");

struct GpuDispatchComputePayload {
    uint32_t workgroup_x;
    uint32_t workgroup_y;
    uint32_t workgroup_z;
};
static_assert(sizeof(GpuDispatchComputePayload) == 12, "GpuDispatchComputePayload layout must stay 12 bytes");

// DrawIndirect / DrawIndexedIndirect / DispatchIndirect: the argument record at `offset` (a multiple
// of 4) in buffer `buffer_id` (created with GpuBufferUsage::Indirect).
struct GpuIndirectPayload {
    uint32_t buffer_id;
    uint32_t reserved;
    uint64_t offset;
};
static_assert(sizeof(GpuIndirectPayload) == 16, "GpuIndirectPayload layout must stay 16 bytes");

// Guest x86-64 CPU state of recompiled code (recomp/src/lift, `%playgta6.GuestState`).
// 704 bytes, little endian, one per guest thread. Every lifted function is
// `void sub_<VA>(GuestState* state)`; see docs/wasm_abi.md for the calling convention.
// The offsets below are checked against the lifter's STATE_* constants by
// recomp/tests/guest_state_abi.rs. New fields are appended at the end (bump kGuestStateSize);
// existing offsets never change.
struct GuestState {
    uint64_t gpr[16];     // rax rcx rdx rbx rsp rbp rsi rdi r8..r15 (x86 encoding order)
    uint64_t rip;         // reserved for the runtime; lifted code does not maintain it
    uint8_t flags[8];     // CF PF AF ZF SF OF DF pad, one byte each, always 0 or 1
    uint64_t fs_base;     // `fs` segment base
    uint64_t gs_base;     // `gs` segment base (TEB on Win64)
    uint64_t xmm[16][2];     // xmm0..xmm15 (bits 0..127 of ymm0..ymm15), low qword first
    uint64_t ymm_hi[16][2];  // bits 128..255 of ymm0..ymm15, low qword first
    uint32_t mxcsr;          // SSE control/status register; initialise to kGuestMxcsrDefault
    uint32_t reserved;       // zero
    // Runtime-owned Pg6DispatchRing of the thread running this state (or null): the per-site
    // indirect-call caches of lifted code record their hits there. Set by the runtime only.
    void* dispatch_ring;
    // Pending context restore (exception unwind, longjmp; runtime/guest/guest_exceptions.h). While
    // `unwind_pending` is nonzero, the registers above hold the restored context and every lifted
    // activation returns to its caller without touching the state, until the activation that owns
    // the restored `rsp` clears the flag and continues at `resume_rip`.
    uint64_t resume_rip;     // guest address execution continues at
    uint8_t unwind_pending;  // 0 or 1
    uint8_t reserved2[7];    // zero; keeps the size a multiple of 16
};

inline constexpr uint64_t kGuestStateGprOffset = 0;
inline constexpr uint64_t kGuestStateRipOffset = 128;
inline constexpr uint64_t kGuestStateFlagsOffset = 136;
inline constexpr uint64_t kGuestStateFsBaseOffset = 144;
inline constexpr uint64_t kGuestStateGsBaseOffset = 152;
inline constexpr uint64_t kGuestStateXmmOffset = 160;
inline constexpr uint64_t kGuestStateXmmStride = 16;
inline constexpr uint64_t kGuestStateYmmHiOffset = 416;
inline constexpr uint64_t kGuestStateYmmHiStride = 16;
inline constexpr uint64_t kGuestStateMxcsrOffset = 672;
inline constexpr uint64_t kGuestStateDispatchRingOffset = 680;
inline constexpr uint64_t kGuestStateResumeRipOffset = 688;
inline constexpr uint64_t kGuestStateUnwindPendingOffset = 696;
inline constexpr uint64_t kGuestStateSize = 704;
// Power-on / new-thread MXCSR (round to nearest, all exceptions masked, FTZ/DAZ off).
inline constexpr uint32_t kGuestMxcsrDefault = 0x1F80;
// Fifth Win64 argument relative to `rsp` at callee entry: return address + 32-byte shadow space.
inline constexpr uint64_t kGuestStackArgOffset = 40;

static_assert(sizeof(GuestState) == kGuestStateSize, "GuestState layout must stay 704 bytes");
static_assert(alignof(GuestState) == 8, "GuestState must stay 8-byte aligned");
static_assert(offsetof(GuestState, gpr) == kGuestStateGprOffset, "GuestState::gpr offset");
static_assert(offsetof(GuestState, rip) == kGuestStateRipOffset, "GuestState::rip offset");
static_assert(offsetof(GuestState, flags) == kGuestStateFlagsOffset, "GuestState::flags offset");
static_assert(offsetof(GuestState, fs_base) == kGuestStateFsBaseOffset, "GuestState::fs_base offset");
static_assert(offsetof(GuestState, gs_base) == kGuestStateGsBaseOffset, "GuestState::gs_base offset");
static_assert(offsetof(GuestState, xmm) == kGuestStateXmmOffset, "GuestState::xmm offset");
static_assert(sizeof(GuestState::xmm) == 16 * kGuestStateXmmStride, "GuestState::xmm stride");
static_assert(offsetof(GuestState, ymm_hi) == kGuestStateYmmHiOffset, "GuestState::ymm_hi offset");
static_assert(sizeof(GuestState::ymm_hi) == 16 * kGuestStateYmmHiStride, "GuestState::ymm_hi stride");
static_assert(offsetof(GuestState, mxcsr) == kGuestStateMxcsrOffset, "GuestState::mxcsr offset");
static_assert(offsetof(GuestState, dispatch_ring) == kGuestStateDispatchRingOffset,
              "GuestState::dispatch_ring offset");
static_assert(offsetof(GuestState, resume_rip) == kGuestStateResumeRipOffset,
              "GuestState::resume_rip offset");
static_assert(offsetof(GuestState, unwind_pending) == kGuestStateUnwindPendingOffset,
              "GuestState::unwind_pending offset");

// Indices into GuestState::gpr (x86 register encoding).
namespace GuestReg {
inline constexpr uint32_t Rax = 0;
inline constexpr uint32_t Rcx = 1;
inline constexpr uint32_t Rdx = 2;
inline constexpr uint32_t Rbx = 3;
inline constexpr uint32_t Rsp = 4;
inline constexpr uint32_t Rbp = 5;
inline constexpr uint32_t Rsi = 6;
inline constexpr uint32_t Rdi = 7;
inline constexpr uint32_t R8 = 8;
inline constexpr uint32_t R9 = 9;
inline constexpr uint32_t R10 = 10;
inline constexpr uint32_t R11 = 11;
inline constexpr uint32_t R12 = 12;
inline constexpr uint32_t R13 = 13;
inline constexpr uint32_t R14 = 14;
inline constexpr uint32_t R15 = 15;
}  // namespace GuestReg

// Indices into GuestState::flags.
namespace GuestFlag {
inline constexpr uint32_t CF = 0;
inline constexpr uint32_t PF = 1;
inline constexpr uint32_t AF = 2;
inline constexpr uint32_t ZF = 3;
inline constexpr uint32_t SF = 4;
inline constexpr uint32_t OF = 5;
inline constexpr uint32_t DF = 6;
}  // namespace GuestFlag

// A lifted guest function (`sub_<VA>`).
using LiftedFn = void (*)(GuestState* state);

// Guest address space (docs/wasm_abi.md "Guest Address Space"). Guest virtual addresses reach host
// memory through one translation shared by lifted code, the import bridge and the runtime:
//     host address = __playgta6_guest_base + guest VA   (64-bit wrapping add)
// The runtime backs the guest address space with one contiguous host region starting at the guest
// VA below, so guest pointers stay valid across page and allocation boundaries. In the browser
// build the mapping is the identity (__playgta6_guest_base == 0): the guest address space is the
// linear memory from kGuestAddressSpaceBase upwards, the runtime's own memory lies below it.
inline constexpr uint64_t kGuestAddressSpaceBase = 4294967296;  // 0x1'0000'0000

// Translated CPU window (docs/wasm_abi.md "Translated CPU window"): guest VAs
// [kGuestWindowBase, kGuestWindowBase + kGuestWindowSize) translate through
// __playgta6_window_table, one int64 delta per kGuestWindowSlotBytes slot:
//     host address = va + __playgta6_window_table[(va - kGuestWindowBase) >> 16]
// An unmapped slot holds kGuestWindowTrapDelta (the address lands beyond any memory and traps).
inline constexpr uint64_t kGuestWindowBase = 17179869184;       // 0x4'0000'0000 (16 GiB)
inline constexpr uint64_t kGuestWindowSize = 25769803776;       // 0x6'0000'0000 (24 GiB)
inline constexpr uint64_t kGuestWindowSlotBytes = 65536;
inline constexpr uint64_t kGuestWindowTrapDelta = 9223372036854775808ull;  // 2^63

// =====================================================================================================
// Packet ABI v2 (opcodes 22..34). See docs/gpu_commands.md "Opcodes (v2)".
//
// Byte-sized enum fields below that are documented as "WebGPU enum codes" (texture format, vertex
// format, blend factor/operation, compare function, stencil operation, cull mode, front face, index
// format, vertex step mode) use the code tables in docs/gpu_commands.md, which are the numbering of
// the playgta6::gpu::pso::Wgpu* enums in runtime/gpu/pso_cache.h. Primitive topology codes are
// GpuPrimitiveTopology.
// =====================================================================================================

// Texture id that names the canvas texture of the current frame (getCurrentTexture()).
inline constexpr uint32_t kGpuSwapchainTextureId = 0xFFFFFFFFu;

inline constexpr uint32_t kGpuMaxColorAttachments = 8;
inline constexpr uint32_t kGpuMaxVertexBuffers = 8;
inline constexpr uint32_t kGpuMaxVertexAttributes = 16;

enum class GpuLoadOp : uint8_t {
    Undefined = 0,  // only for depth/stencil aspects that are read-only or absent
    Load = 1,
    Clear = 2,
};

enum class GpuStoreOp : uint8_t {
    Undefined = 0,  // only for depth/stencil aspects that are read-only or absent
    Store = 1,
    Discard = 2,
};

enum class GpuTextureAspect : uint8_t {
    All = 0,
    DepthOnly = 1,
    StencilOnly = 2,
};

// GPUTextureViewDimension; Undefined = WebGPU default for the texture.
enum class GpuTextureViewDimension : uint8_t {
    Undefined = 0,
    Dim1D = 1,
    Dim2D = 2,
    Dim2DArray = 3,
    Cube = 4,
    CubeArray = 5,
    Dim3D = 6,
};

// Which GPUBindGroupLayoutEntry member a GpuBindGroupLayoutEntry describes.
enum class GpuBindingLayoutType : uint8_t {
    Buffer = 0,
    Sampler = 1,
    Texture = 2,
    StorageTexture = 3,
};

enum class GpuBufferBindingType : uint8_t {
    Uniform = 0,
    Storage = 1,
    ReadOnlyStorage = 2,
};

enum class GpuSamplerBindingType : uint8_t {
    Filtering = 0,
    NonFiltering = 1,
    Comparison = 2,
};

enum class GpuTextureSampleType : uint8_t {
    Float = 0,
    UnfilterableFloat = 1,
    Depth = 2,
    Sint = 3,
    Uint = 4,
};

enum class GpuStorageTextureAccess : uint8_t {
    WriteOnly = 0,
    ReadOnly = 1,
    ReadWrite = 2,
};

// GPUShaderStage bits for GpuBindGroupLayoutEntry::visibility.
namespace GpuShaderStageBits {
inline constexpr uint32_t Vertex = 0x1u;
inline constexpr uint32_t Fragment = 0x2u;
inline constexpr uint32_t Compute = 0x4u;
}  // namespace GpuShaderStageBits

namespace GpuBindGroupLayoutEntryFlags {
inline constexpr uint8_t HasDynamicOffset = 0x1u;  // buffer entries
inline constexpr uint8_t Multisampled = 0x2u;      // texture entries
}  // namespace GpuBindGroupLayoutEntryFlags

namespace GpuLayoutFlags {
// The object is the one layout-manifest.json lists under `content_id`; the packet carries no entries.
inline constexpr uint32_t ManifestReference = 0x1u;
// CreateBindGroupLayout (G62, #482): some entries are binding arrays (binding_array_size >= 1). Set
// only for a consumer that reported binding-array support; others never see such a layout.
inline constexpr uint32_t BindingArrays = 0x2u;
}  // namespace GpuLayoutFlags

// GpuCreateBindGroup2Payload::flags.
namespace GpuBindGroupFlags {
// The entries hold binding-array runs (GpuBindGroupEntry2::array_index); set exactly when the
// layout has GpuLayoutFlags::BindingArrays.
inline constexpr uint32_t BindingArrays = 0x1u;
}  // namespace GpuBindGroupFlags

// Largest binding array the producer emits (the stage reflection window limit, kMaxLaneIndexedWindow).
inline constexpr uint32_t kGpuMaxBindingArraySize = 256;

// GPUTextureViewDescriptor subset used by render pass attachments and bind group entries.
struct GpuTextureViewDesc {
    uint8_t format;             // WebGPU texture format code; 0 = the texture's format
    uint8_t dimension;          // GpuTextureViewDimension
    uint8_t aspect;             // GpuTextureAspect
    uint8_t reserved;
    uint16_t base_mip_level;
    uint16_t mip_level_count;   // 0 = all remaining mips
    uint32_t base_array_layer;
    uint32_t array_layer_count; // 0 = all remaining layers
};
static_assert(sizeof(GpuTextureViewDesc) == 16, "GpuTextureViewDesc layout must stay 16 bytes");

// One GPUBindGroupLayoutEntry (same shape as an S6 layout-manifest.json entry).
struct GpuBindGroupLayoutEntry {
    uint32_t binding;
    uint32_t visibility;        // GpuShaderStageBits
    uint8_t type;               // GpuBindingLayoutType
    uint8_t binding_type;       // GpuBufferBindingType / GpuSamplerBindingType / GpuTextureSampleType /
                                // GpuStorageTextureAccess, selected by `type`
    uint8_t view_dimension;     // texture / storageTexture: GpuTextureViewDimension (Undefined = "2d")
    uint8_t flags;              // GpuBindGroupLayoutEntryFlags
    uint8_t storage_format;     // storageTexture: WebGPU texture format code
    uint8_t reserved;
    // Binding array (G62, #482; WGSL binding_array<T, N>, GPUBindGroupLayoutEntry.bindingArraySize):
    // N elements of this entry's type; 0 = not an array (the v2 meaning of these bytes, reserved 0).
    // Only in layouts carrying GpuLayoutFlags::BindingArrays.
    uint16_t binding_array_size;
    uint64_t min_binding_size;  // buffer: minBindingSize (0 = none)
};
static_assert(sizeof(GpuBindGroupLayoutEntry) == 24, "GpuBindGroupLayoutEntry layout must stay 24 bytes");
static_assert(offsetof(GpuBindGroupLayoutEntry, binding_array_size) == 14);
static_assert(offsetof(GpuBindGroupLayoutEntry, min_binding_size) == 16);

// Followed immediately by `entry_count` packed GpuBindGroupLayoutEntry structs.
struct GpuCreateBindGroupLayoutPayload {
    uint32_t id;
    uint32_t entry_count;
    uint32_t flags;        // GpuLayoutFlags
    uint32_t reserved;
    uint64_t content_id;   // S6 layout-manifest.json bind group layout id (0 = none)
};
static_assert(sizeof(GpuCreateBindGroupLayoutPayload) == 24, "GpuCreateBindGroupLayoutPayload layout must stay 24 bytes");

// Followed immediately by `bind_group_layout_count` u32 bind group layout ids (group 0..n-1;
// 0 = empty layout).
struct GpuCreatePipelineLayoutPayload {
    uint32_t id;
    uint32_t bind_group_layout_count;
    uint32_t flags;        // GpuLayoutFlags
    uint32_t reserved;
    uint64_t content_id;   // S6 layout-manifest.json pipeline layout id (0 = none)
};
static_assert(sizeof(GpuCreatePipelineLayoutPayload) == 24, "GpuCreatePipelineLayoutPayload layout must stay 24 bytes");

// ---- Render pipeline key: byte-for-byte playgta6::gpu::pso::GraphicsPipelineKey (376 bytes). ----

struct GpuBlendComponentKey {
    uint8_t operation;   // blend operation code
    uint8_t src_factor;  // blend factor code
    uint8_t dst_factor;
    uint8_t reserved;
};
static_assert(sizeof(GpuBlendComponentKey) == 4);

struct GpuColorTargetKey {
    uint8_t format;         // texture format code; 0 = null target (hole), all other fields 0
    uint8_t blend_enabled;  // 0 = GPUColorTargetState.blend omitted
    uint8_t write_mask;     // GPUColorWrite bits
    uint8_t reserved;
    GpuBlendComponentKey color;
    GpuBlendComponentKey alpha;
};
static_assert(sizeof(GpuColorTargetKey) == 12);

struct GpuStencilFaceKey {
    uint8_t compare;        // compare function code
    uint8_t fail_op;        // stencil operation code
    uint8_t depth_fail_op;
    uint8_t pass_op;
};
static_assert(sizeof(GpuStencilFaceKey) == 4);

struct GpuDepthStencilKey {
    uint8_t format;               // texture format code; 0 = no depthStencil state, all other fields 0
    uint8_t depth_write_enabled;
    uint8_t depth_compare;        // compare function code (0 = undefined)
    uint8_t reserved;
    GpuStencilFaceKey stencil_front;
    GpuStencilFaceKey stencil_back;
    uint32_t stencil_read_mask;
    uint32_t stencil_write_mask;
    int32_t depth_bias;
    uint32_t depth_bias_slope_scale_bits;  // IEEE-754 f32 bits
    uint32_t depth_bias_clamp_bits;        // IEEE-754 f32 bits
};
static_assert(sizeof(GpuDepthStencilKey) == 32);

struct GpuPrimitiveKey {
    uint8_t topology;            // GpuPrimitiveTopology
    uint8_t strip_index_format;  // index format code (0 = undefined)
    uint8_t front_face;          // front face code
    uint8_t cull_mode;           // cull mode code
    uint8_t unclipped_depth;
    uint8_t reserved[3];
};
static_assert(sizeof(GpuPrimitiveKey) == 8);

struct GpuMultisampleKey {
    uint32_t count;  // 1 or 4
    uint32_t mask;
    uint8_t alpha_to_coverage_enabled;
    uint8_t reserved[3];
};
static_assert(sizeof(GpuMultisampleKey) == 12);

struct GpuVertexBufferKey {
    uint32_t array_stride;
    uint8_t step_mode;        // vertex step mode code; 0 = unused slot (null buffer layout)
    uint8_t attribute_count;  // attributes of this buffer (consecutive in vertex_attributes)
    uint8_t reserved[2];
};
static_assert(sizeof(GpuVertexBufferKey) == 8);

struct GpuVertexAttributeKey {
    uint32_t offset;
    uint8_t format;           // vertex format code
    uint8_t shader_location;
    uint8_t buffer_index;
    uint8_t reserved;
};
static_assert(sizeof(GpuVertexAttributeKey) == 8);

struct GpuRenderPipelineKey {
    uint64_t vs_shader;           // shader identity (informational; modules travel as ids)
    uint64_t ps_shader;           // 0 = no pixel shader
    uint32_t root_signature_id;   // informational
    uint32_t color_target_count;  // highest non-null target + 1
    GpuColorTargetKey color_targets[kGpuMaxColorAttachments];
    GpuDepthStencilKey depth_stencil;
    GpuPrimitiveKey primitive;
    GpuMultisampleKey multisample;
    uint32_t vertex_buffer_count;     // highest used slot + 1
    uint32_t vertex_attribute_count;  // sorted by (buffer_index, shader_location)
    GpuVertexBufferKey vertex_buffers[kGpuMaxVertexBuffers];
    GpuVertexAttributeKey vertex_attributes[kGpuMaxVertexAttributes];
    uint32_t reserved;
};
static_assert(sizeof(GpuRenderPipelineKey) == 376, "GpuRenderPipelineKey layout must stay 376 bytes");
static_assert(offsetof(GpuRenderPipelineKey, color_targets) == 24);
static_assert(offsetof(GpuRenderPipelineKey, depth_stencil) == 120);
static_assert(offsetof(GpuRenderPipelineKey, primitive) == 152);
static_assert(offsetof(GpuRenderPipelineKey, multisample) == 160);
static_assert(offsetof(GpuRenderPipelineKey, vertex_buffer_count) == 172);
static_assert(offsetof(GpuRenderPipelineKey, vertex_attribute_count) == 176);
static_assert(offsetof(GpuRenderPipelineKey, vertex_buffers) == 180);
static_assert(offsetof(GpuRenderPipelineKey, vertex_attributes) == 244);
static_assert(offsetof(GpuRenderPipelineKey, reserved) == 372);

struct GpuCreateRenderPipeline2Payload {
    uint32_t id;
    uint32_t vs_module_id;        // CreateShaderModule id (entry point vs_main)
    uint32_t fs_module_id;        // CreateShaderModule id (entry point fs_main); 0 = none
    uint32_t pipeline_layout_id;  // CreatePipelineLayout id; 0 = layout "auto"
    GpuRenderPipelineKey key;
};
static_assert(sizeof(GpuCreateRenderPipeline2Payload) == 392, "GpuCreateRenderPipeline2Payload layout must stay 392 bytes");
static_assert(offsetof(GpuCreateRenderPipeline2Payload, key) == 16);

// Byte-for-byte playgta6::gpu::pso::ComputePipelineKey (16 bytes).
struct GpuComputePipelineKey {
    uint64_t cs_shader;           // shader identity (informational)
    uint32_t root_signature_id;   // informational
    uint32_t reserved;
};
static_assert(sizeof(GpuComputePipelineKey) == 16);

struct GpuCreateComputePipeline2Payload {
    uint32_t id;
    uint32_t cs_module_id;        // CreateShaderModule id (entry point cs_main)
    uint32_t pipeline_layout_id;  // 0 = layout "auto"
    uint32_t reserved;
    GpuComputePipelineKey key;
};
static_assert(sizeof(GpuCreateComputePipeline2Payload) == 32, "GpuCreateComputePipeline2Payload layout must stay 32 bytes");

// ---- Render passes ----

struct GpuRenderPassColorAttachment {
    uint32_t texture_id;  // 0 = no attachment at this index; kGpuSwapchainTextureId = canvas
    uint8_t load_op;      // GpuLoadOp (Load or Clear)
    uint8_t store_op;     // GpuStoreOp (Store or Discard)
    uint16_t reserved;
    GpuTextureViewDesc view;
    float clear_value[4];  // RGBA, used when load_op == Clear
};
static_assert(sizeof(GpuRenderPassColorAttachment) == 40, "GpuRenderPassColorAttachment layout must stay 40 bytes");

struct GpuRenderPassDepthStencilAttachment {
    uint32_t texture_id;  // 0 = no depth-stencil attachment
    uint8_t depth_load_op;     // GpuLoadOp; Undefined when depth is read-only or absent
    uint8_t depth_store_op;    // GpuStoreOp; Undefined when depth is read-only or absent
    uint8_t stencil_load_op;   // GpuLoadOp; Undefined when stencil is read-only or absent
    uint8_t stencil_store_op;  // GpuStoreOp; Undefined when stencil is read-only or absent
    GpuTextureViewDesc view;
    float depth_clear_value;
    uint32_t stencil_clear_value;
    uint8_t depth_read_only;
    uint8_t stencil_read_only;
    uint16_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(GpuRenderPassDepthStencilAttachment) == 40, "GpuRenderPassDepthStencilAttachment layout must stay 40 bytes");

struct GpuBeginRenderPassPayload {
    uint32_t color_count;  // 0..kGpuMaxColorAttachments; entries >= color_count are ignored
    uint32_t reserved;
    GpuRenderPassColorAttachment color[kGpuMaxColorAttachments];
    GpuRenderPassDepthStencilAttachment depth_stencil;
};
static_assert(sizeof(GpuBeginRenderPassPayload) == 368, "GpuBeginRenderPassPayload layout must stay 368 bytes");
static_assert(offsetof(GpuBeginRenderPassPayload, depth_stencil) == 328);

// ---- Dynamic render pass state ----

struct GpuSetViewportPayload {
    float x;
    float y;
    float width;
    float height;
    float min_depth;
    float max_depth;
};
static_assert(sizeof(GpuSetViewportPayload) == 24, "GpuSetViewportPayload layout must stay 24 bytes");

struct GpuSetScissorRectPayload {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
};
static_assert(sizeof(GpuSetScissorRectPayload) == 16, "GpuSetScissorRectPayload layout must stay 16 bytes");

struct GpuSetBlendConstantPayload {
    float r;
    float g;
    float b;
    float a;
};
static_assert(sizeof(GpuSetBlendConstantPayload) == 16, "GpuSetBlendConstantPayload layout must stay 16 bytes");

struct GpuSetStencilReferencePayload {
    uint32_t reference;
};
static_assert(sizeof(GpuSetStencilReferencePayload) == 4, "GpuSetStencilReferencePayload layout must stay 4 bytes");

// ---- Bind groups against explicit layouts ----

// GpuBindGroupEntry (v1, first 32 bytes) + a texture view descriptor for TextureView entries.
// A binding array of N elements (layout binding_array_size N) is a run of N consecutive entries with
// the same `binding` and array_index 0..N-1 (element i: GPUBindGroupEntry binding + i in WebGPU's
// binding-array numbering); a null element has resource_id 0. Other entries have array_index 0.
struct GpuBindGroupEntry2 {
    uint32_t binding;
    uint32_t resource_type;  // GpuBindResourceType
    uint32_t resource_id;    // 0 = null binding (the worker binds a zero resource matching the layout)
    uint16_t array_index;    // element of a binding array run (GpuBindGroupFlags::BindingArrays); else 0
    uint16_t swizzle;        // sampled TextureView: GpuViewSwizzle (0 = identity); else 0 (v2: reserved 0)
    uint64_t offset;         // Buffer
    uint64_t size;           // Buffer; 0 = to the end of the buffer
    GpuTextureViewDesc view; // TextureView; all-zero = default view
};
static_assert(sizeof(GpuBindGroupEntry2) == 48, "GpuBindGroupEntry2 layout must stay 48 bytes");
static_assert(offsetof(GpuBindGroupEntry2, swizzle) == 14);

// GpuBindGroupEntry2::swizzle: the view's channel order (a D3D12 SRV Shader4ComponentMapping),
// 0 = identity. Otherwise `Present` is set and bits 0..11 hold one 3-bit selector per output
// channel r, g, b, a (bits 0-2, 3-5, 6-8, 9-11): 0..3 = the view's r, g, b, a, 4 = 0, 5 = 1.
// The consumer applies it as a GPUTextureViewDescriptor swizzle (WebGPU feature
// "texture-component-swizzle") when the device has it.
namespace GpuViewSwizzle {
inline constexpr uint16_t Present = 0x8000u;
inline constexpr uint16_t SelectorMask = 0x0FFFu;
inline constexpr uint16_t Zero = 4u;
inline constexpr uint16_t One = 5u;
}  // namespace GpuViewSwizzle
static_assert(offsetof(GpuBindGroupEntry2, array_index) == 12);
static_assert(offsetof(GpuBindGroupEntry2, view) == 32);

// Followed immediately by `entry_count` packed GpuBindGroupEntry2 structs (binding-array runs count
// one per element).
struct GpuCreateBindGroup2Payload {
    uint32_t id;
    uint32_t layout_id;  // CreateBindGroupLayout id
    uint32_t entry_count;
    uint32_t flags;      // GpuBindGroupFlags (v2: reserved 0)
};
static_assert(sizeof(GpuCreateBindGroup2Payload) == 16, "GpuCreateBindGroup2Payload layout must stay 16 bytes");

// Followed immediately by `dynamic_offset_count` u32 dynamic offsets (layout binding order).
struct GpuSetBindGroup2Payload {
    uint32_t group_index;
    uint32_t bind_group_id;
    uint32_t dynamic_offset_count;
    uint32_t reserved;
};
static_assert(sizeof(GpuSetBindGroup2Payload) == 16, "GpuSetBindGroup2Payload layout must stay 16 bytes");

struct GpuCreateSampler2Payload {
    uint32_t id;
    uint8_t address_u;       // GpuAddressMode
    uint8_t address_v;
    uint8_t address_w;
    uint8_t mag_filter;      // GpuFilterMode
    uint8_t min_filter;
    uint8_t mipmap_filter;
    uint8_t compare;         // compare function code; 0 = not a comparison sampler
    uint8_t reserved0;
    uint16_t max_anisotropy; // >= 1
    uint16_t reserved1;
    float lod_min_clamp;
    float lod_max_clamp;
};
static_assert(sizeof(GpuCreateSampler2Payload) == 24, "GpuCreateSampler2Payload layout must stay 24 bytes");

inline constexpr uint32_t kGpuMaxTextureViewFormats = 8;

// CreateTexture2 (opcode 35): a GPUTextureDescriptor. `format` and `view_formats` use the v2 texture
// format codes ("WebGPU enum codes"), not the v1 GpuTextureFormat of CreateTexture.
struct GpuCreateTexture2Payload {
    uint32_t id;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;    // depth for 3D textures, array layers otherwise
    uint32_t mip_levels;
    uint32_t sample_count;       // 1 or 4
    uint32_t usage_flags;        // GpuTextureUsage
    uint8_t dimension;           // GpuTextureDimension
    uint8_t format;              // v2 texture format code (never 0)
    uint8_t view_format_count;   // <= kGpuMaxTextureViewFormats
    uint8_t reserved;
    uint8_t view_formats[kGpuMaxTextureViewFormats];  // first view_format_count entries used, rest 0
};
static_assert(sizeof(GpuCreateTexture2Payload) == 40, "GpuCreateTexture2Payload layout must stay 40 bytes");

// Read-back (opcodes 39 / 40, G66). The consumer runs the copy in stream order (after every packet
// before it), maps the staging buffer and writes the bytes to `dst_addr`, an address in the
// producer's memory (the browser build: a wasm linear-memory offset). Only then does it atomically
// add 1 to the u32 at `done_addr`, also when the copy failed (nothing written). If the u32 at
// `done_addr + 4` is 0x51534252 ('RBSQ'), `done_addr` is a ReadbackGate::DoneBlock (d3d12_readback.h):
// before adding 1 the consumer stores 1 at `done_addr + 12` and `seq` in the u32 slot
// `done_addr + 16 + (seq % slot_count) * 4` (slot_count at `done_addr + 8`), and the producer matches
// completions per seq (#2419: they finish out of issue order). Otherwise completions are counted.
struct GpuReadbackBufferPayload {
    uint32_t seq;        // 1-based issue number (diagnostics)
    uint32_t buffer_id;  // source buffer
    uint64_t src_offset;
    uint64_t size;       // bytes to read back and write at dst_addr
    uint64_t dst_addr;
    uint64_t done_addr;
};
static_assert(sizeof(GpuReadbackBufferPayload) == 40, "GpuReadbackBufferPayload layout must stay 40 bytes");

// Texture region -> linear rows at dst_addr: `bytes_per_row` apart, `rows_per_image` block rows per
// image (the D3D12 placed footprint); `dst_size` bytes in all. `origin_z` is the array layer of a 2D
// texture or the depth slice of a 3D one.
struct GpuReadbackTexturePayload {
    uint32_t seq;
    uint32_t texture_id;
    uint32_t mip_level;
    uint32_t origin_x;
    uint32_t origin_y;
    uint32_t origin_z;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;
    uint32_t bytes_per_row;
    uint32_t rows_per_image;
    uint32_t reserved;
    uint64_t dst_addr;
    uint64_t done_addr;
    uint64_t dst_size;
};
static_assert(sizeof(GpuReadbackTexturePayload) == 72, "GpuReadbackTexturePayload layout must stay 72 bytes");

// ClearTexture (kGpuOpcodeClearTexture, 63): every mip and layer / slice of `texture_id` becomes zero. Earlier texture
// writes are wiped, later ones land on the zeroed texture; like a write, the clear is not ordered
// against the frame's passes recorded before it, so the producer clears only textures the frame
// being recorded has not used. Color, single-sample, COPY_DST textures only.
struct GpuClearTexturePayload {
    uint32_t texture_id;
    uint32_t reserved;
};
static_assert(sizeof(GpuClearTexturePayload) == 8, "GpuClearTexturePayload layout must stay 8 bytes");

// CopyBuffer (kGpuOpcodeCopyBuffer, 57): copy `size` bytes from `src_offset` of `src_id` to `dst_offset` of
// `dst_id`. Two different buffers; offsets and size are multiples of 4 and inside both buffers.
struct GpuCopyBufferPayload {
    uint32_t dst_id;
    uint32_t src_id;
    uint64_t dst_offset;
    uint64_t src_offset;
    uint64_t size;
};
static_assert(sizeof(GpuCopyBufferPayload) == 32, "GpuCopyBufferPayload layout must stay 32 bytes");

// CopyTexture (kGpuOpcodeCopyTexture, 62): copy `width` x `height` x `depth_or_layers` texels from
// (`src_x`, `src_y`, `src_z`) of mip `src_mip` of `src_id` to (`dst_x`, `dst_y`, `dst_z`) of mip `dst_mip` of
// `dst_id`. `*_z` is the array layer of a 2D texture and the depth slice of a 3D one, and `depth_or_layers` counts
// the same. Both textures have the same dimension and a copy-compatible format (equal up to sRGB-ness), origins
// and extents are block aligned for compressed formats, and a depth/stencil or multisampled texture is copied
// whole. Runs in stream order with the frame's passes (any open pass ends first).
// `reserved` = kCopyTextureTranscode (native executor only): one texture is block-compressed and the other is
// not, with the same bytes per block (D3D12 CopyTextureRegion between e.g. a BC3 and an RGBA32_UINT texture);
// `width` / `height` count texels of the source, origins are in each texture's own texels, and the destination
// extent is derived (a compressed source: width / block_w blocks to as many texels; an uncompressed source:
// width * block_w texels). Only single-sample 2D / array color textures; the executor copies through a buffer.
inline constexpr uint32_t kCopyTextureTranscode = 1;
struct GpuCopyTexturePayload {
    uint32_t dst_id;
    uint32_t src_id;
    uint32_t dst_mip;
    uint32_t src_mip;
    uint32_t dst_x;
    uint32_t dst_y;
    uint32_t dst_z;
    uint32_t src_x;
    uint32_t src_y;
    uint32_t src_z;
    uint32_t width;
    uint32_t height;
    uint32_t depth_or_layers;
    uint32_t reserved;
};
static_assert(sizeof(GpuCopyTexturePayload) == 56, "GpuCopyTexturePayload layout must stay 56 bytes");
static_assert(offsetof(GpuCopyBufferPayload, dst_id) == offsetof(GpuCopyTexturePayload, dst_id) &&
                  offsetof(GpuCopyBufferPayload, src_id) == offsetof(GpuCopyTexturePayload, src_id),
              "CopyBuffer and CopyTexture lead with dst_id, src_id");

// CreateQuerySet (kGpuOpcodeCreateQuerySet, 61): `count` queries of `kind` under resource id `id`
// (DestroyResource releases them). Occlusion results start at zero.
namespace GpuQuerySetKind {
inline constexpr uint32_t Occlusion = 0u;  // D3D12_QUERY_HEAP_TYPE_OCCLUSION: OCCLUSION and BINARY_OCCLUSION
inline constexpr uint32_t Timestamp = 1u;  // D3D12_QUERY_HEAP_TYPE_TIMESTAMP (nanoseconds)
}  // namespace GpuQuerySetKind
struct GpuCreateQuerySetPayload {
    uint32_t id;
    uint32_t kind;
    uint32_t count;
    uint32_t reserved;
};
static_assert(sizeof(GpuCreateQuerySetPayload) == 16, "GpuCreateQuerySetPayload layout must stay 16 bytes");

// Query (kGpuOpcodeQuery, 60): `op` 0 begins, 1 ends query `index` of set `set_id`; `type` is the
// D3D12_QUERY_TYPE (0 OCCLUSION, 1 BINARY_OCCLUSION, 2 TIMESTAMP; a timestamp only ends). An occlusion
// query counts the samples of the draws between its begin and end (BINARY_OCCLUSION: 0 or 1).
struct GpuQueryPayload {
    uint32_t set_id;
    uint32_t index;
    uint32_t op;
    uint32_t type;
};
static_assert(sizeof(GpuQueryPayload) == 16, "GpuQueryPayload layout must stay 16 bytes");

// ResolveQuery (kGpuOpcodeResolveQuery, 59): the results of queries `first` .. `first + count - 1` of
// `set_id` as 64-bit values (D3D12 layout) into buffer `buffer_id` at `dst_offset` (a multiple of 8).
// Runs in stream order with the frame's passes (any open pass ends first).
struct GpuResolveQueryPayload {
    uint32_t set_id;
    uint32_t type;
    uint32_t first;
    uint32_t count;
    uint32_t buffer_id;
    uint32_t reserved;
    uint64_t dst_offset;
};
static_assert(sizeof(GpuResolveQueryPayload) == 32, "GpuResolveQueryPayload layout must stay 32 bytes");

}  // namespace playgta6

// Runtime helpers called by lifted code (implemented by the runtime, not by JS).
extern "C" {
// Guest -> host translation base (see kGuestAddressSpaceBase): host = __playgta6_guest_base + VA.
// Defined by the runtime, set before guest code runs and constant while guest code runs; lifted
// code may load it once per function. 0 means identity (always the case in the browser build).
extern uint64_t __playgta6_guest_base;

// Translated CPU window: the per-slot delta table (kGuestWindowSize / kGuestWindowSlotBytes
// entries; changes at run time) and the slow-path helpers lifted code calls for accesses that may
// straddle two slots and for bulk copies / fills over translated ranges. An unmapped slot raises a
// guest fault in the helpers.
extern int64_t __playgta6_window_table[];
// Write marks of the translated window (O37): one byte per slot plus one spare entry at index
// kGuestWindowSize / kGuestWindowSlotBytes. Lifted code that stores into a window slot sets the
// slot's byte to 1 after the store (an atomic release store of one byte); a branch-free window
// check stores the spare entry for addresses outside the window. Host code that writes window
// memory marks the slots too. Readers that keep a copy of window memory (the GPU bridge's shadows
// of CPU-visible buffers) clear a slot's mark before comparing it, so a write racing with the
// comparison is reported again.
extern uint8_t __playgta6_window_dirty[];
void* __playgta6_guest_read(uint64_t va, uint64_t n);   // n <= 64; returns per-thread scratch
void* __playgta6_guest_scratch();
void __playgta6_guest_write(uint64_t va, uint64_t n);   // scratch -> guest
void __playgta6_guest_memmove(uint64_t dst, uint64_t src, uint64_t n);
void __playgta6_guest_memset(uint64_t dst, uint8_t value, uint64_t n);

// Run the guest code at `target` as if called; the caller already pushed the return address.
// Returns when that code executes its `ret`.
void __playgta6_indirect_call(playgta6::GuestState* state, uint64_t target);
// Per-call-site indirect-call cache (docs/wasm_abi.md "Indirect-call inline cache"): the miss
// path of a lifted call site that owns the 8-byte `site` word. Dispatches like
// __playgta6_indirect_call and, when the target may be cached, points `site` at its table entry.
void __playgta6_indirect_call_ic(playgta6::GuestState* state, uint64_t target, uint64_t* site);
// Called by a cache hit whose recording made the ring's `untold` reach kPg6DispatchTickBatch:
// hands the batch to the dispatch filter's tick. May leave like the dispatch observer.
void __playgta6_ic_tick(playgta6::GuestState* state, uint64_t target);
// Guest trap (int3/ud2/__fastfail/hlt), invalid or unmapped code, or a call that was assumed
// never to return, at guest address `va`.
[[noreturn]] void __playgta6_trap(playgta6::GuestState* state, uint64_t va);
// The instruction at `va` could not be lifted.
[[noreturn]] void __playgta6_unimplemented(playgta6::GuestState* state, uint64_t va);
// x86 divide error (#DE) raised by div/idiv at `va`.
[[noreturn]] void __playgta6_divide_error(playgta6::GuestState* state, uint64_t va);
// CPU identification helpers. Lifted code stores its registers to the state before the call and
// reloads them after it; the helper reads/writes only the state's GPRs (32-bit results are stored
// zero-extended into the 64-bit slots).
// cpuid: in EAX = leaf, ECX = sub-leaf; out EAX EBX ECX EDX.
void __playgta6_cpuid(playgta6::GuestState* state);
// rdtsc: out EDX:EAX = time-stamp counter (monotonic per thread).
void __playgta6_rdtsc(playgta6::GuestState* state);
// rdtscp: as rdtsc, plus ECX = IA32_TSC_AUX (processor id).
void __playgta6_rdtscp(playgta6::GuestState* state);
// xgetbv: in ECX = XCR index; out EDX:EAX = XCR[ECX]. An index without an XCR raises #GP (does
// not return).
void __playgta6_xgetbv(playgta6::GuestState* state);
}  // extern "C"

// Shard-level indirect-call dispatch ABI (docs/wasm_abi.md).
// Each lifted LLVM IR shard exports a single dispatcher (`Pg6ShardDispatchFn`) that switches on
// `local_idx` instead of registering every lifted function individually in the Wasm64 function
// table, shrinking `wasmTable` by ~1,155x for multi-threaded browser execution.
inline constexpr uint32_t kPg6ShardDispatchVersion = 1u;

using Pg6GuestState = playgta6::GuestState;

extern "C" {

typedef void (*Pg6ShardDispatchFn)(uint32_t local_idx, Pg6GuestState* state);

// Recent guest dispatches of one thread (fault records): written by __playgta6_indirect_call while
// a dispatch filter is set, and by lifted call-site cache hits through GuestState::dispatch_ring.
inline constexpr uint32_t kPg6DispatchRingEntries = 64;   // power of two
inline constexpr uint32_t kPg6DispatchTickBatch = 256;    // uncounted lifted dispatches per tick
struct Pg6DispatchEntry {
    uint64_t target;
    uint64_t return_address;  // the guest return address at [rsp]
    uint64_t rcx;
    uint64_t rdx;
};
struct Pg6DispatchRing {
    uint64_t count;    // dispatches written since the last restart; entry = count % entries
    uint32_t untold;   // unobserved lifted dispatches not yet handed to the filter's tick
    uint32_t reserved;
    Pg6DispatchEntry entries[kPg6DispatchRingEntries];
};

// Indirect-call inline cache (docs/wasm_abi.md). Each lifted indirect call site owns one 8-byte
// word `(epoch << 32) | id`; a hit needs `epoch == table->epoch` and `entries[id].va == target`.
// Entries are written once (before any site word names them) and never change while guest code
// runs, so a site word read in one atomic load can never pair a target with another function.
inline constexpr uint32_t kPg6IcEntryLifted = 1;  // fn is a LiftedFn: fn(state)
inline constexpr uint32_t kPg6IcEntryShard = 2;   // fn is a Pg6ShardDispatchFn: fn(local_idx, state)
inline constexpr uint32_t kPg6IcCapacity = 1u << 17;  // entries per table (id 0 is never used)
struct Pg6IcEntry {
    uint64_t va;
    void* fn;
    uint32_t local_idx;
    uint32_t kind;
};
struct Pg6IcTable {
    uint32_t epoch;   // site words of other epochs miss (bumped when the cacheable set changes)
    uint32_t record;  // nonzero: a hit writes GuestState::dispatch_ring like a filtered dispatch
    uint64_t count;   // entries in use
    Pg6IcEntry entries[kPg6IcCapacity];
};
static_assert(sizeof(Pg6IcEntry) == 24 && offsetof(Pg6IcTable, entries) == 16,
              "lifted code indexes the inline-cache table by these offsets");
static_assert(sizeof(Pg6DispatchEntry) == 32 && offsetof(Pg6DispatchRing, entries) == 16,
              "lifted code writes the dispatch ring by these offsets");
// The active table, or null while no call may skip __playgta6_indirect_call (cache disabled, or a
// dispatch observer without a filter needs every call).
extern Pg6IcTable* __playgta6_ic_table;

struct Pg6ShardFunctionEntry {
    uint64_t guest_va;
    uint32_t shard_idx;
    uint32_t local_idx;
};

struct Pg6ShardDispatchTable {
    uint32_t version;      // kPg6ShardDispatchVersion
    uint32_t shard_count;  // number of dispatchers in `shards`
    uint64_t entry_count;  // number of entries in `entries`
    const Pg6ShardDispatchFn* shards;
    const Pg6ShardFunctionEntry* entries;
};

}  // extern "C"

static_assert(sizeof(Pg6ShardFunctionEntry) == 16,
              "Pg6ShardFunctionEntry layout must stay 16 bytes");
static_assert(alignof(Pg6ShardFunctionEntry) == 8,
              "Pg6ShardFunctionEntry must stay 8-byte aligned");
static_assert(offsetof(Pg6ShardFunctionEntry, guest_va) == 0,
              "Pg6ShardFunctionEntry::guest_va offset");
static_assert(offsetof(Pg6ShardFunctionEntry, shard_idx) == 8,
              "Pg6ShardFunctionEntry::shard_idx offset");
static_assert(offsetof(Pg6ShardFunctionEntry, local_idx) == 12,
              "Pg6ShardFunctionEntry::local_idx offset");

static_assert(sizeof(Pg6ShardDispatchTable) == 16 + 2 * sizeof(void*),
              "Pg6ShardDispatchTable layout must stay compact");
static_assert(sizeof(void*) != 8 || sizeof(Pg6ShardDispatchTable) == 32,
              "Pg6ShardDispatchTable layout must stay 32 bytes on 64-bit targets");
static_assert(alignof(Pg6ShardDispatchTable) == 8,
              "Pg6ShardDispatchTable must stay 8-byte aligned");
static_assert(offsetof(Pg6ShardDispatchTable, version) == 0,
              "Pg6ShardDispatchTable::version offset");
static_assert(offsetof(Pg6ShardDispatchTable, shard_count) == 4,
              "Pg6ShardDispatchTable::shard_count offset");
static_assert(offsetof(Pg6ShardDispatchTable, entry_count) == 8,
              "Pg6ShardDispatchTable::entry_count offset");
static_assert(offsetof(Pg6ShardDispatchTable, shards) == 16,
              "Pg6ShardDispatchTable::shards offset");
static_assert(offsetof(Pg6ShardDispatchTable, entries) == 16 + sizeof(void*),
              "Pg6ShardDispatchTable::entries offset");
