// Dawn-backed native executor (milestones 0 and 1). Every handler names the worker function it
// mirrors (web/workers/wgpu_worker.js, render_state_packets.js, texture_packets.js);
// docs/NATIVE_EXECUTOR_DESIGN.md has the coverage table.
#include "gpu/native_exec/native_executor.h"

#include <webgpu/webgpu_cpp.h>

#include <dawn/native/DawnNative.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX  // windows.h (through d3d12.h) must not define min / max over std::min / std::max
#endif
#include <dawn/native/D3D12Backend.h>  // the GPU stall breaker's fence and RemoveDevice (gpu_stall_model.h)
#endif

#include <algorithm>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <fstream>
#include <sstream>
#include <iterator>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <variant>

#include "abi/playgta6_abi.h"
#include "gpu/drop_table.h"
#include "gpu/gpu_heap_probe.h"
#include "gpu/gpu_time.h"
#include "gpu/pipeline_draw_table.h"
#include "gpu/pipeline_pending_table.h"
#include "gpu/present_pacing.h"
#include "gpu/rt_bvh.h"
#include "gpu/native_exec/adapter_model.h"
#include "gpu/native_exec/alias_scratch_model.h"
#include "gpu/native_exec/binding_access_model.h"
#include "gpu/native_exec/blit_model.h"
#include "gpu/native_exec/window_script.h"
#include "gpu/native_exec/blob_cache.h"
#include "gpu/native_exec/compile_cap_model.h"
#include "gpu/native_exec/clear_model.h"
#include "gpu/native_exec/dispatch_watch_model.h"
#include "gpu/native_exec/binding_fit_model.h"
#include "gpu/native_exec/view_alias_model.h"
#include "gpu/native_exec/error_scope_model.h"
#include "gpu/native_exec/fragment_outputs_model.h"
#include "gpu/native_exec/gpu_stall_model.h"
#include "gpu/native_exec/interstage_compat.h"
#include "gpu/native_exec/inflight_model.h"
#include "gpu/native_exec/time_split_model.h"
#include "gpu/native_exec/layout_limit_model.h"
#include "gpu/native_exec/layout_model.h"
#include "gpu/native_exec/m1_model.h"
#include "gpu/native_exec/memory_model.h"
#include "gpu/native_exec/m2_model.h"
#include "gpu/native_exec/native_window.h"
#include "gpu/native_exec/overlay_model.h"
#include "gpu/native_exec/pipe_budget_model.h"
#include "gpu/native_exec/pipeline_join_model.h"
#include "gpu/native_exec/pipeline_replay_dawn.h"
#include "gpu/native_exec/recovery_replay_model.h"
#include "gpu/native_exec/shader_text_model.h"
#include "gpu/native_exec/present_model.h"
#include "gpu/native_exec/reflection_model.h"
#include "gpu/native_exec/reorder_window_model.h"
#include "gpu/native_exec/replay_frames.h"
#include "gpu/native_exec/rt_prelude_model.h"
#include "gpu/native_exec/sample_type_hints_model.h"
#include "gpu/native_exec/screenshot_model.h"
#include "gpu/native_exec/journal_queue_model.h"
#include "gpu/native_exec/shader_module_lru.h"
#include "gpu/native_exec/shader_workers.h"
#include "gpu/native_exec/show_target_model.h"
#include "gpu/native_exec/target_dump_model.h"
#include "gpu/native_exec/stream_model.h"
#include "gpu/native_exec/usage_scope_model.h"
#include "os/host_alloc_tags.h"
#include "os/host_memory.h"
#include "os/process_memory.h"
#include "os/thread_name.h"

namespace playgta6::gpu::native_exec {

namespace {

// The host allocation tag (os/host_alloc_tags.h) of the allocations a packet's handling makes.
playgta6::os::HostAllocTag exec_alloc_tag(uint16_t op) {
    using playgta6::os::HostAllocTag;
    switch (static_cast<GpuOpcode>(op)) {
        case GpuOpcode::CreateShaderModule:
            return HostAllocTag::ExecShader;
        case GpuOpcode::CreateRenderPipeline:
        case GpuOpcode::CreateComputePipeline:
        case GpuOpcode::CreateRenderPipeline2:
        case GpuOpcode::CreateComputePipeline2:
            return HostAllocTag::ExecPipeline;
        case GpuOpcode::CreateBuffer:
        case GpuOpcode::WriteBuffer:
        case GpuOpcode::DestroyResource:
        case GpuOpcode::CreateTexture:
        case GpuOpcode::CreateTexture2:
        case GpuOpcode::WriteTexture:
        case GpuOpcode::CreateSampler:
        case GpuOpcode::CreateSampler2:
            return HostAllocTag::ExecResource;
        default:
            return HostAllocTag::ExecDispatch;
    }
}

// Shader-worker jobs plus async pipeline compiles handed out and not finished (compile_idle()). Signed: a
// late callback of a torn-down executor may land after the count was reset.
std::atomic<int64_t> g_compile_pending{0};

// Synchronous pipeline creations in progress (CreateRenderPipeline / CreateComputePipeline on the executor
// thread). With g_compile_pending they are the "compiles in flight" the host memory attribution measures
// the private-commit footprint of (os/host_memory.h).
// Compiles running now against the cap (compile_cap_model.h): shader jobs a worker has started, async pipelines
// Dawn is compiling (until their callback ran), replay builders and the synchronous creations. This is the number
// the parity guard reads (host_memory.compile.max_in_flight); a queued shader job costs no compile memory and is
// not in it (g_compile_pending, which compile_idle() reads, has them). Process-wide like g_compile_pending: a late
// callback of a torn-down executor must find it alive.
// The gate also tells the allocator's purge-delay governor (PG6_MI_PURGE=burst, os/host_alloc_purge.h) when
// compiles run: their Tint / DXC / Dawn temporaries are freed on threads that then go quiet.
struct PurgeAwareGate : CompileGate {
    void begin() noexcept {
        CompileGate::begin();
        playgta6::os::host_alloc_purge_enter();
    }
    bool try_begin() noexcept {
        if (!CompileGate::try_begin()) return false;
        playgta6::os::host_alloc_purge_enter();
        return true;
    }
    void end() noexcept {
        CompileGate::end();
        playgta6::os::host_alloc_purge_leave();
    }
    void reset() noexcept {
        CompileGate::reset();
        playgta6::os::host_alloc_purge_reset();
    }
    void clear() noexcept {
        CompileGate::clear();
        playgta6::os::host_alloc_purge_reset();
    }
};
PurgeAwareGate g_gate;
std::atomic<bool> g_shader_jobs_stop{false};  // a shader job waiting for a compile slot gives up when set
std::atomic<uint64_t> g_slot_timeouts{0};     // shader jobs that started past the cap (no slot freed in time)
// Slots are freed when the executor thread delivers a pipeline's callback (ProcessEvents).
// Executor waits on shader workers pump ProcessEvents in short slices so finished async pipelines
// release slots promptly; workers wait up to kShaderSlotWaitNs before bursting (bounded to 2x cap
// or 8), and up to kShaderSlotHardWaitNs as an unconditional deadlock backstop.
constexpr uint64_t kShaderSlotWaitNs = 500ull * 1000000ull;
constexpr uint64_t kShaderSlotHardWaitNs = 1000ull * 1000000ull;
// The compile memory budget (compile_cap_model.h, #2708): the estimated Tint peak of the shader-module compiles running
// now, against what is left under the browser's private-RAM ceiling (or PG6_COMPILE_BUDGET_MB). Process-wide like g_gate.
CompileBudget g_budget;
std::atomic<uint64_t> g_budget_fixed_bytes{0};        // PG6_COMPILE_BUDGET_MB: 0 = the headroom rule
std::atomic<uint64_t> g_budget_min_bytes{~uint64_t{0}};  // the smallest budget a compile met
std::atomic<uint64_t> g_budget_waits{0};              // module compiles that had to wait for budget
std::atomic<uint64_t> g_budget_wait_ns{0};
std::atomic<uint64_t> g_budget_timeouts{0};           // ... and gave up waiting (started past the budget)
// A module compile waits this long for budget before it runs anyway: a leak must not stall shaders for good.
constexpr uint64_t kShaderBudgetWaitNs = 60ull * 1000000000ull;
uint64_t compile_budget_now() {
    uint64_t priv = 0;
    playgta6::os::process_memory_bytes(&priv, nullptr, nullptr);
    const uint64_t fixed = g_budget_fixed_bytes.load(std::memory_order_relaxed);
    CompileBudgetPolicy p;
    p.fixed = fixed != 0;
    p.fixed_bytes = fixed;
    const uint64_t b = compile_budget_bytes(p, priv);
    uint64_t m = g_budget_min_bytes.load(std::memory_order_relaxed);
    while (b < m && !g_budget_min_bytes.compare_exchange_weak(m, b, std::memory_order_relaxed)) {
    }
    return b;
}
// Reserves `bytes` of the budget for a shader worker's module compile; false when the executor is going away.
bool acquire_compile_budget(uint64_t bytes) {
    auto now = [] {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
    };
    const uint64_t t0 = now();
    bool waited = false;
    while (!g_budget.try_reserve(bytes, compile_budget_now())) {
        if (g_shader_jobs_stop.load(std::memory_order_relaxed)) return false;
        if (!waited) {
            waited = true;
            g_budget_waits.fetch_add(1, std::memory_order_relaxed);
        }
        if (now() - t0 > kShaderBudgetWaitNs) {
            g_budget.reserve_forced(bytes);
            g_budget_timeouts.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (waited) g_budget_wait_ns.fetch_add(now() - t0, std::memory_order_relaxed);
    return true;
}
uint64_t compiles_in_flight() {
    const int64_t n = g_gate.inflight();
    return n > 0 ? static_cast<uint64_t>(n) : 0;
}
struct SyncCompileScope {
    SyncCompileScope() {
        g_gate.begin();
        playgta6::os::host_memory_compile_observe(compiles_in_flight());
    }
    ~SyncCompileScope() {
        g_gate.end();
        playgta6::os::host_memory_compile_observe(compiles_in_flight());
    }
};

// Set on the shader worker threads: a device error raised there is queued for the executor thread
// instead of touching the stats from a second thread.
thread_local bool tl_shader_worker = false;

uint64_t host_private_mb() {
    uint64_t priv = 0, ws = 0;
    return playgta6::os::process_memory_bytes(&priv, &ws, nullptr) ? priv >> 20 : 0;
}

std::string to_string(wgpu::StringView sv) {
    const std::string_view v = sv;
    return std::string(v);
}

const char* backend_name(wgpu::BackendType b) {
    switch (b) {
        case wgpu::BackendType::D3D12: return "d3d12";
        case wgpu::BackendType::D3D11: return "d3d11";
        case wgpu::BackendType::Vulkan: return "vulkan";
        case wgpu::BackendType::Metal: return "metal";
        case wgpu::BackendType::OpenGL: return "opengl";
        case wgpu::BackendType::OpenGLES: return "opengles";
        case wgpu::BackendType::Null: return "null";
        default: return "other";
    }
}

// Canvas formats (WgpuSwapchain isValidCanvasFormat): the stream may switch the swapchain to them
// directly (#709). Other formats need the worker's intermediate texture + blit (not yet).
// Codes: docs/gpu_commands.md "WebGPU enum codes".
bool canvas_format_for_code(uint8_t code, wgpu::TextureFormat* out) {
    switch (code) {
        case 22: *out = wgpu::TextureFormat::RGBA8Unorm; return true;
        case 27: *out = wgpu::TextureFormat::BGRA8Unorm; return true;
        case 40: *out = wgpu::TextureFormat::RGBA16Float; return true;
        default: return false;
    }
}

const char* format_name(wgpu::TextureFormat f) {
    switch (f) {
        case wgpu::TextureFormat::RGBA8Unorm: return "rgba8unorm";
        case wgpu::TextureFormat::BGRA8Unorm: return "bgra8unorm";
        case wgpu::TextureFormat::RGBA16Float: return "rgba16float";
        default: return "other";
    }
}

uint32_t format_bytes(wgpu::TextureFormat f) { return f == wgpu::TextureFormat::RGBA16Float ? 8 : 4; }

constexpr uint64_t kWaitForever = UINT64_MAX;

// ---- code tables (docs/gpu_commands.md "WebGPU enum codes") ----

wgpu::TextureFormat wgpu_format(uint8_t code) {
    using F = wgpu::TextureFormat;
    static const F kT[kFormatCodeCount] = {
        F::Undefined, F::R8Unorm, F::R8Snorm, F::R8Uint, F::R8Sint, F::R16Unorm, F::R16Snorm, F::R16Uint,
        F::R16Sint, F::R16Float, F::RG8Unorm, F::RG8Snorm, F::RG8Uint, F::RG8Sint, F::R32Uint, F::R32Sint,
        F::R32Float, F::RG16Unorm, F::RG16Snorm, F::RG16Uint, F::RG16Sint, F::RG16Float, F::RGBA8Unorm,
        F::RGBA8UnormSrgb, F::RGBA8Snorm, F::RGBA8Uint, F::RGBA8Sint, F::BGRA8Unorm, F::BGRA8UnormSrgb,
        F::RGB9E5Ufloat, F::RGB10A2Uint, F::RGB10A2Unorm, F::RG11B10Ufloat, F::RG32Uint, F::RG32Sint,
        F::RG32Float, F::RGBA16Unorm, F::RGBA16Snorm, F::RGBA16Uint, F::RGBA16Sint, F::RGBA16Float,
        F::RGBA32Uint, F::RGBA32Sint, F::RGBA32Float, F::Stencil8, F::Depth16Unorm, F::Depth24Plus,
        F::Depth24PlusStencil8, F::Depth32Float, F::Depth32FloatStencil8, F::BC1RGBAUnorm,
        F::BC1RGBAUnormSrgb, F::BC2RGBAUnorm, F::BC2RGBAUnormSrgb, F::BC3RGBAUnorm, F::BC3RGBAUnormSrgb,
        F::BC4RUnorm, F::BC4RSnorm, F::BC5RGUnorm, F::BC5RGSnorm, F::BC6HRGBUfloat, F::BC6HRGBFloat,
        F::BC7RGBAUnorm, F::BC7RGBAUnormSrgb};
    return kT[code < kFormatCodeCount ? code : 0];
}

wgpu::VertexFormat wgpu_vertex_format(uint8_t code, uint32_t* bytes) {
    using V = wgpu::VertexFormat;
    struct E {
        V f;
        uint32_t b;
    };
    static const E kT[42] = {
        {V::Uint8, 0},      {V::Uint8, 1},      {V::Uint8x2, 2},    {V::Uint8x4, 4},    {V::Sint8, 1},
        {V::Sint8x2, 2},    {V::Sint8x4, 4},    {V::Unorm8, 1},     {V::Unorm8x2, 2},   {V::Unorm8x4, 4},
        {V::Snorm8, 1},     {V::Snorm8x2, 2},   {V::Snorm8x4, 4},   {V::Uint16, 2},     {V::Uint16x2, 4},
        {V::Uint16x4, 8},   {V::Sint16, 2},     {V::Sint16x2, 4},   {V::Sint16x4, 8},   {V::Unorm16, 2},
        {V::Unorm16x2, 4},  {V::Unorm16x4, 8},  {V::Snorm16, 2},    {V::Snorm16x2, 4},  {V::Snorm16x4, 8},
        {V::Float16, 2},    {V::Float16x2, 4},  {V::Float16x4, 8},  {V::Float32, 4},    {V::Float32x2, 8},
        {V::Float32x3, 12}, {V::Float32x4, 16}, {V::Uint32, 4},     {V::Uint32x2, 8},   {V::Uint32x3, 12},
        {V::Uint32x4, 16},  {V::Sint32, 4},     {V::Sint32x2, 8},   {V::Sint32x3, 12},  {V::Sint32x4, 16},
        {V::Unorm10_10_10_2, 4}, {V::Unorm8x4BGRA, 4}};
    if (code == 0 || code >= 42) {
        *bytes = 0;
        return V::Uint8;
    }
    *bytes = kT[code].b;
    return kT[code].f;
}

wgpu::BlendFactor wgpu_blend_factor(uint8_t c) {
    using B = wgpu::BlendFactor;
    static const B kT[17] = {B::Zero, B::One, B::Src, B::OneMinusSrc, B::SrcAlpha, B::OneMinusSrcAlpha, B::Dst,
                             B::OneMinusDst, B::DstAlpha, B::OneMinusDstAlpha, B::SrcAlphaSaturated, B::Constant,
                             B::OneMinusConstant, B::Src1, B::OneMinusSrc1, B::Src1Alpha, B::OneMinusSrc1Alpha};
    return c < 17 ? kT[c] : B::One;  // decodeBlendComponent: `|| 'one'`
}
wgpu::BlendFactor wgpu_blend_dst_factor(uint8_t c) { return c < 17 ? wgpu_blend_factor(c) : wgpu::BlendFactor::Zero; }
wgpu::BlendOperation wgpu_blend_op(uint8_t c) {
    using O = wgpu::BlendOperation;
    static const O kT[5] = {O::Add, O::Subtract, O::ReverseSubtract, O::Min, O::Max};
    return c < 5 ? kT[c] : O::Add;
}
// COMPARE_FUNCTION_NAMES; 0 / out of range -> Undefined.
wgpu::CompareFunction wgpu_compare(uint8_t c) {
    using C = wgpu::CompareFunction;
    static const C kT[9] = {C::Undefined, C::Never, C::Less, C::Equal, C::LessEqual, C::Greater, C::NotEqual,
                            C::GreaterEqual, C::Always};
    return c < 9 ? kT[c] : C::Undefined;
}
wgpu::StencilOperation wgpu_stencil_op(uint8_t c) {
    using S = wgpu::StencilOperation;
    static const S kT[8] = {S::Keep, S::Zero, S::Replace, S::Invert, S::IncrementClamp, S::DecrementClamp,
                            S::IncrementWrap, S::DecrementWrap};
    return c < 8 ? kT[c] : S::Keep;
}
wgpu::PrimitiveTopology wgpu_topology(uint8_t c) {
    using T = wgpu::PrimitiveTopology;
    static const T kT[5] = {T::TriangleList, T::TriangleStrip, T::LineList, T::LineStrip, T::PointList};
    return c < 5 ? kT[c] : T::TriangleList;
}
wgpu::TextureViewDimension wgpu_view_dim(uint8_t c) {
    using D = wgpu::TextureViewDimension;
    static const D kT[7] = {D::Undefined, D::e1D, D::e2D, D::e2DArray, D::Cube, D::CubeArray, D::e3D};
    return c < 7 ? kT[c] : D::Undefined;
}
wgpu::AddressMode wgpu_address(uint32_t c) {
    using A = wgpu::AddressMode;
    return c == 1 ? A::Repeat : c == 2 ? A::MirrorRepeat : A::ClampToEdge;
}

// resolveStorageTextureFormat (built-in tables; texture_formats.js is not loaded in the replay page).
struct StorageResolution {
    uint8_t storage_format = 0;  // 0 = none
    bool supported = false;
    bool linear_sibling = false;
};

struct DeviceFeatures {
    bool bc = false, bc_sliced_3d = false, depth32_stencil8 = false, float32_filterable = false,
         float32_blendable = false, bgra8_storage = false, rg11b10_renderable = false, tier1 = false,
         timestamp_query = false, timestamp_inside_passes = false;
};

StorageResolution resolve_storage_format(uint8_t f, const DeviceFeatures& d) {
    StorageResolution r;
    if (!format_valid(f) || format_is_depth_or_stencil(f) || format_is_bc(f)) return r;
    switch (f) {
        case 22: case 24: case 25: case 26: case 38: case 39: case 40: case 14: case 15: case 16: case 33:
        case 34: case 35: case 41: case 42: case 43:
            r.storage_format = f;
            r.supported = true;
            return r;
        case 27:
            if (d.bgra8_storage) { r.storage_format = 27; r.supported = true; }
            return r;
        case 1: case 2: case 3: case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
        case 13: case 17: case 18: case 19: case 20: case 21: case 30: case 31: case 32: case 36: case 37:
            if (d.tier1) { r.storage_format = f; r.supported = true; }
            return r;
        case 23:
            r.storage_format = 22; r.supported = true; r.linear_sibling = true;
            return r;
        case 28:
            if (d.bgra8_storage) { r.storage_format = 27; r.supported = true; r.linear_sibling = true; }
            return r;
        default: return r;
    }
}

bool render_attachment_supported(uint8_t f, const DeviceFeatures& d) {
    if (!format_valid(f) || format_is_bc(f)) return false;
    if (f == 29 || f == 2 || f == 11 || f == 24) return false;  // NON_RENDERABLE_CORE_FORMATS
    if (f == 32) return d.rg11b10_renderable;
    if (f == 5 || f == 6 || f == 17 || f == 18 || f == 36 || f == 37) return d.tier1;
    return true;
}

// isBlendableTextureFormat
bool blendable(uint8_t f, const DeviceFeatures& d) {
    if (!format_valid(f)) return false;
    if (format_is_integer(f) || format_is_depth_or_stencil(f) || format_is_bc(f)) return false;
    switch (f) {
        case 1: case 9: case 10: case 21: case 22: case 23: case 27: case 28: case 31: case 40: return true;
        default: break;
    }
    if (format_is_float32(f)) return d.float32_blendable;
    if (f == 32) return d.rg11b10_renderable;
    if (f == 5 || f == 6 || f == 17 || f == 18 || f == 36 || f == 37) return d.tier1;
    return false;
}

struct LayoutEntry {  // decodeBindGroupLayoutEntry (kind: 0 buffer, 1 sampler, 2 texture, 3 storage texture)
    uint32_t binding = 0, visibility = 0;
    uint8_t kind = 0, subtype = 0, view_dim = 2, storage_format = 0;
    bool dynamic = false, multisampled = false;
    uint64_t min_binding_size = 0;
};

struct BglEntry {
    wgpu::BindGroupLayout layout;
    std::vector<LayoutEntry> entries;
    bool entries_known = true;
    // A manifest layout (entries_known false) still has its buffer entries: their kind and minBindingSize
    // size the buffer ranges its bind groups bind (the layout rejects a smaller binding).
    std::vector<LayoutEntry> manifest_buffers;
    // Over a per-stage limit on its own (an invalid layout): its bind groups are recorded for the remap
    // but not created, and never bound (an invalid bind group in a pass invalidates the command buffer).
    bool over_limits = false;
    bool invalid = false;  // Dawn rejected it (or it is over a limit): a pipeline layout using it is never created
    // Also held by layouts_by_content / manifest_bgls (alive until the device resets, shared by other ids): its
    // pipeline-replay registry entry outlives this id.
    bool cached = false;
};

struct PlEntry {
    wgpu::PipelineLayout layout;
    // A group's layout is invalid: `layout` is null (never created, it would be an error object) and a
    // pipeline that needs it as it is fails without being created. invalid_groups: bit g = group g.
    bool invalid = false;
    uint32_t invalid_groups = 0;
    bool group0_has_entries = false;
    // The worker's `pipelineLayoutMeta.group0Entries`: nullopt for a manifest layout or an empty slot.
    std::optional<std::vector<Group0LayoutEntry>> group0_entries;
    // A v2 explicit layout's groups (empty for a manifest layout): each group's layout, its entries
    // as the WGSL check and the per-stage limit counts read them (fit_pipeline_layout).
    std::vector<wgpu::BindGroupLayout> bgls;
    std::vector<FitExplicitGroup> fit_groups;
    std::vector<std::vector<LayoutEntry>> entry_groups;
};

// Groups of a fitted pipeline layout the stream does not know about (built from the WGSL, or padding):
// bound with dummy resources before a draw / dispatch unless the pass bound that group itself.
struct FitDummies {
    uint8_t mask = 0;
    uint8_t force = 0;  // of `mask`: the title's groups replaced by padding (bound over whatever the pass bound)
    std::array<wgpu::BindGroup, kFitMaxGroups> groups;
};

// What a snapshot of a bound resource copies from (usage_scope_model.h).
struct BgSnapSrc {  // parallel to BgUses::uses
    wgpu::Buffer buffer;
    wgpu::Texture texture;
    wgpu::TextureFormat tex_format = wgpu::TextureFormat::Undefined;
    wgpu::TextureFormat view_format = wgpu::TextureFormat::Undefined;
    bool tex_3d = false;
    uint32_t width = 1, height = 1, depth = 1;  // the texture's mip 0 size (depth: 3D only)
    uint8_t view_dim = 2;  // resolved view dimension code
    bool copyable = true;  // colour, single-sampled, not block-compressed
};
// A bind group's recorded descriptor (`bindGroupDescriptors`): the real (non-dummy) resources with
// the facts the layout:'auto' remap matches on, and the handles to bind.
struct BgHandles {
    wgpu::Buffer buffer;
    wgpu::TextureView view;
    wgpu::Sampler sampler;
    // A storage-capable texture's view: its usage-scope record (subresources; the kind is set by whatever
    // binding the remap puts it in) and snapshot source, so a remapped group is checked like any other.
    std::optional<ResUse> tex_use;
    BgSnapSrc tex_src;
};
struct BgDesc {
    std::vector<RemapResource> model;
    std::vector<BgHandles> handles;  // parallel to `model`
    std::vector<uint32_t> twin_texs;  // textures whose depth twin the group binds (refresh_depth_twins' look-ahead)
    std::vector<uint32_t> read_texs;  // textures the group reads through another view (norm16 twin, stencil plane): no model entry
};

// What a created bind group binds, kept to resolve buffer aliasing at dispatch (a writable storage binding
// may not overlap another binding of the same buffer): the buffer bindings, plus what rebuilds the group
// with one of them swapped for a copy.
struct BgBufInfo {
    uint32_t binding = 0;
    wgpu::Buffer buffer;
    uint64_t offset = 0, size = 0;  // size explicit (kWholeSize resolved against the buffer)
    bool writable = false;
    int dyn_rank = -1;  // index into the dynamic offsets, -1 = static
    size_t entry = 0;   // index into BgInfo::entries
};
// A texture view of a bind group: the subresource range it covers, and whether it is a writable storage
// texture (tex_flag 1) or a read-only one / a sampled view (0 / 2).
struct TexViewMeta {
    wgpu::TextureView view;  // keeps the handle alive: the registry is keyed by it
    wgpu::Texture tex;
    uint32_t base_mip = 0, mip_count = 1, base_layer = 0, layer_count = 1;
    wgpu::TextureViewDimension dim = wgpu::TextureViewDimension::Undefined;
    wgpu::TextureFormat fmt = wgpu::TextureFormat::Undefined;
    wgpu::TextureAspect aspect = wgpu::TextureAspect::All;
};
struct BgTexInfo {
    size_t entry = 0;  // index into BgInfo::entries
    TexViewMeta meta;
    bool writable = false;  // a write-only / read-write storage texture
};
struct BgInfo {
    wgpu::BindGroup group;  // keeps the handle alive: the registry is keyed by it
    wgpu::BindGroupLayout layout;
    std::vector<wgpu::BindGroupEntry> entries;
    std::vector<BgBufInfo> bufs;
    std::vector<BgTexInfo> texs;
    // Entries bound to an executor dummy (--dump-inputs lists them): the binding and the stream's resource id
    // (0: the stream bound nothing there, a null entry).
    std::vector<std::pair<uint32_t, uint32_t>> dummies;
};

// A bind group's storage-capable resources (usage_scope_model.h) and what a snapshot of one needs: the
// group's layout and entries (to build the group again with the snapshot in that entry) and the source.
struct BgUsage {
    BgUses m;
    std::vector<BgSnapSrc> src;
    wgpu::BindGroupLayout layout;
    std::vector<wgpu::BindGroupEntry> entries;
};

// `renderPipelineAutoLayoutMeta` / `computePipelineMeta`: a pipeline whose explicit layout did not
// fit its WGSL gets layout:'auto' and the worker's group 0 bind group remap.
struct AutoLayoutMeta {
    bool remap = false;
    std::vector<WgslBinding> bindings;
    uint64_t gen = 0;  // bumps when the pipeline id is (re)created: invalidates cached remapped groups
    // Group 0 layout built up front from the shader reflection (the pipeline was created with it as an
    // explicit layout): the remap binds against it without the pipeline having finished compiling.
    wgpu::BindGroupLayout reflected_bgl0;
    // A fitted group 0 that keeps the title's binding numbers (its layout was over the per-stage limits):
    // the remap binds each WGSL binding from the same binding of the title's bind group, and a missing
    // one gets a dummy of the title's entry.
    bool by_binding = false;
    std::vector<LayoutEntry> by_binding_entries;
    // The reflection's layout (the WGSL's bindings) is over a per-stage limit: no valid group 0 exists.
    bool reflected_over_limits = false;
    // Per entry of `bindings`: the WGSL binding's minimum size from the stages' reflection (0 = none
    // known). The remap binds a buffer range at least this big: extended within the buffer, else a
    // zero-padded copy of the range (a compacted stage can declare a block past the title's view).
    std::vector<uint64_t> min_sizes;
};

struct RemapCacheEntry {
    wgpu::BindGroup group;  // null: the remap came out empty (or invalid)
    std::shared_ptr<const BgUsage> usage;  // its storage-capable resources (null: none)
    bool invalid = false;   // Dawn rejected the remapped group: never encoded
    const BgDesc* desc = nullptr;
    uint64_t gen = 0;
};

// A shader whose WGSL comes from the pack is materialized (read from the pack, entry point scanned,
// module compiled) on first use by a pipeline: a title creates ~1400 modules of which only a few
// are ever used, and compiling each synchronously (about 50 ms for multi-MB WGSL) stalled the
// executor for over a minute. Fields are mutable: ensure_shader() fills them through const refs.
// Live mode hands the materialization to a shader worker (shader_workers.h): while `queued` and not
// `ready`, the worker owns every mutable field below; the queue thread reads them after `ready`.
struct ShaderEntry {
    uint32_t id = 0;  // executor resource id (for bounded ShaderModuleLru tracking)
    mutable wgpu::ShaderModule module;
    mutable std::string code;
    mutable std::optional<std::string> explicit_ep;
    uint32_t stage = 0;
    uint64_t hash = 0;  // the pack hash of a hash-only payload (0 = inline WGSL): the GPU-time key
    uint64_t reflect_hash = 0;  // the worker's `hashHex`: the pack hash, else FNV-1a 64 of the WGSL text
    // A pack shader requested renumbered (parse_shifted_pack_shader_payload): every read of its pack
    // text raises its @group(0) bindings by this much (shift_wgsl_group0_bindings). 0 = as packed.
    uint32_t group0_binding_shift = 0;
    mutable bool pending = false;  // pack-backed and not yet materialized (nor handed to a worker)
    // Text scans of `code` memoized per shader (a compute WGSL can be 16 MB; every pipeline built
    // from the module rescanned it): resolved entry point per stage, statically referenced @group(0),
    // whether it declares @group(0) at all, the fragment outputs of an entry point.
    mutable std::string ep_cache[3];
    mutable std::optional<std::vector<WgslBinding>> group0_cache;
    mutable std::optional<std::vector<std::vector<WgslBinding>>> groups_cache;  // every @group (layout fit)
    mutable std::optional<bool> declares_group0_cache;
    // Which bindings the module references / can write (binding_access_model.h); null until scanned.
    mutable std::shared_ptr<const ShaderBindingAccess> access_cache;
    mutable bool access_accounted = false;
    mutable std::string frag_mask_ep;
    mutable std::optional<std::optional<uint32_t>> frag_mask_cache;
    // Parsed vertex-output [0] and fragment-input [1] @location/@interpolate/type summaries
    // (interstage_compat.h); computed once on the shader worker before pack WGSL text is dropped,
    // so combined VS+FS modules and dropped-text packs never trigger pack re-reads.
    mutable std::string interstage_io_ep[2];
    mutable std::optional<interstage::StageIoSummary> interstage_io_cache[2];
    // Worker hand-off (queue thread: `queued`, `accounted`; worker: the results, then `ready`).
    mutable bool queued = false;
    mutable bool accounted = false;  // the worker's timings were folded into the executor stats
    mutable std::atomic<bool> ready{false};
    mutable uint64_t worker_ns = 0;       // module compile on the worker
    mutable uint64_t worker_cpu_ns = 0;   // that compile's CPU time on the worker thread (wall - cpu = blocked)
    mutable uint64_t worker_scan_ns = 0;  // text scans on the worker
    mutable uint32_t worker_scans = 0;
    mutable bool worker_miss = false;     // the pack no longer delivered it (compiled as the hash text)
    mutable uint64_t worker_code_bytes = 0;  // size of the WGSL the worker compiled (`code` is dropped afterwards)
    mutable bool code_dropped = false;       // pack-backed text released after its scans + module (code_of() re-reads it)
    mutable uint64_t worker_private_mb = 0;  // host process private bytes right after the compile, MB
};
using ShaderRef = std::shared_ptr<ShaderEntry>;

// Result of an asynchronous pipeline creation (ExecutorOptions::async_pipelines), shared with the
// completion callback. The callback runs on the executor thread (ProcessEvents / WaitAny).
// The pipeline a replay build hands to the title creation that joined it (pipeline_join_model.h).
struct JoinedPipe {
    wgpu::RenderPipeline render;
    wgpu::ComputePipeline compute;
};
using PipeTicket = JoinTicket<JoinedPipe>;

struct PendingPipe {
    bool done = false;
    wgpu::CreatePipelineAsyncStatus status = wgpu::CreatePipelineAsyncStatus::Success;
    std::string message;
    wgpu::RenderPipeline render;
    wgpu::ComputePipeline compute;
    // Joined to a pipeline replay's compile instead of an own Create*PipelineAsync: the replay builder completes
    // `join`, ready() moves its outcome in (executor thread only, like the callback it replaces).
    std::shared_ptr<PipeTicket> join;
    std::function<void()> on_join_success;
    bool ready() {
        if (done) return true;
        if (!join) return false;
        JoinOutcome<JoinedPipe> o;
        if (!join->take(&o)) return false;
        join.reset();
        done = true;
        if (o.ok) {
            status = wgpu::CreatePipelineAsyncStatus::Success;
            render = std::move(o.value.render);
            compute = std::move(o.value.compute);
            if (on_join_success) on_join_success();
        } else {
            status = wgpu::CreatePipelineAsyncStatus::InternalError;
            message = std::move(o.message);
        }
        on_join_success = nullptr;
        return true;
    }
};

// A pipeline whose compile may still be running on a Dawn worker thread: `pipeline` is only valid
// once Impl::resolve() has returned it.
struct AsyncSlot {
    mutable std::shared_ptr<PendingPipe> pending;  // null: created synchronously / already resolved
    mutable wgpu::Future future;
    bool fullscreen = false;  // vertex-buffer-less pipeline: the long wait budget (pipe_budget_model.h)
    mutable bool failed = false;  // the async compile failed: draws / dispatches using it are dropped, never submitted
    uint64_t vs_hash = 0, fs_hash = 0;  // stage shader hashes, for the failure log
    // The stages' group0_binding_shift: a sample-type hint names the binding as the pack numbers it.
    uint32_t vs_g0_shift = 0, fs_g0_shift = 0;
    // Deferred: a shader of it is still being materialized on a shader worker, so the pipeline is not
    // created yet (Impl::deferred_render / deferred_compute hold its packet). `pending` is set and never done.
    mutable bool deferred = false;
    uint32_t deferred_id = 0;
    bool deferred_compute = false;
    // Use by the stream (draws / dispatches / bind groups that asked for it, also those skipped as pending):
    // the present index + 1 of the last one (0 = never) and their number. A device-loss recovery queues the
    // pipelines it rebuilds by it (recovery_replay_model.h).
    mutable uint64_t use_last = 0;
    mutable uint64_t use_count = 0;
};

// Attachment formats (format codes) and sample count of the render pass a draw goes into. A render
// pipeline's attachment state has to equal the pass's: a pipeline whose target formats / depth format /
// sample count differ gets a variant built with the pass's (see Impl::pipeline_variant).
struct PassFormats {
    bool known = false;                 // an explicit BeginRenderPass pass (the implicit swapchain pass is not tracked)
    std::array<uint8_t, kGpuMaxColorAttachments> color{};  // 0 = no attachment in the slot
    uint32_t color_known = 0;           // bit i: slot i's format is known (a swapchain attachment's is not)
    bool depth_known = true;
    uint8_t depth = 0;                  // 0 = no depth/stencil attachment
    bool samples_known = false;
    uint32_t samples = 1;
    uint64_t hash() const {
        uint64_t h = 0xcbf29ce484222325ull;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
        for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i) mix((color_known >> i & 1u) ? 0x100u + color[i] : 0u);
        mix(depth_known ? 0x100u + depth : 0u);
        mix(samples_known ? samples : 0u);
        return h;
    }
};

// What a render pipeline was built from (the CreateRenderPipeline2 packet, its layout and shaders), kept to
// build attachment-state variants of it.
struct PipelineRebuild {
    GpuCreateRenderPipeline2Payload h;
    std::optional<PlEntry> layout;
    std::shared_ptr<ShaderEntry> vs, fs;
};

struct RenderPipelineEntry : AsyncSlot {
    mutable wgpu::RenderPipeline pipeline;
    std::shared_ptr<const PipelineRebuild> rebuild;
    mutable std::unordered_map<uint64_t, std::shared_ptr<RenderPipelineEntry>> variants;  // by PassFormats::hash()
    AutoLayoutMeta auto_meta;
    bool expects_group0 = false;
    uint64_t perf_hash = 0;  // GPU-time key: the fragment shader's hash, else the vertex shader's
    uint64_t quarantined_hash = 0;  // the stage hash that is on the shader quarantine (draws are skipped), else 0
    FitDummies fit;
    std::shared_ptr<const ShaderBindingAccess> access;  // its stages' binding access (null: unknown, all written)
};

struct ComputePipelineEntry : AsyncSlot {
    mutable wgpu::ComputePipeline pipeline;
    FitDummies fit;
    std::shared_ptr<const ShaderBindingAccess> access;
};

struct BufferEntry {
    wgpu::Buffer buffer;
    uint64_t size = 0;  // descriptor size (GPUBuffer.size, also for an invalid buffer)
    uint32_t usage = 0;
};

struct TwinSlot {
    wgpu::Texture tex;
    uint64_t gen = 0;  // depth_gen the twin was last copied at
};

struct TextureEntry {
    wgpu::Texture texture;
    wgpu::TextureView default_view;
    TextureGeometry geom;
    uint32_t usage = 0;
    uint32_t sample_count = 1;
    bool promoted_1d = false;
    bool bc3d_fallback = false;  // 3D BC texture created as rgba8unorm: uploads are skipped
    // Why the texture may hold non-zero texels since it was created or last zeroed (kDirty*): a
    // ClearTexture of a texture with none of these set is a no-op (clear_model.h).
    uint8_t dirty_by = 0;
    std::vector<std::pair<uint64_t, wgpu::TextureView>> views;  // by texture_view key, oldest first (at most 64)
    // Views of the depth / norm16 twins as bind groups bind them (twin_view): by twin slot and descriptor.
    struct TwinView {
        uint32_t slot = 0;  // DepthRead index, or kDepthReadCount for the norm16 twin
        wgpu::TextureViewDescriptor desc;
        wgpu::TextureView view;
    };
    std::vector<TwinView> twin_views;
    // Depth twins (color copies of the depth plane bound where a layout entry cannot take a depth
    // view, see depth_twin below): each refreshed when depth_gen moved past its slot's gen.
    std::array<TwinSlot, kDepthReadCount> twins;  // indexed by DepthRead (Twin* kinds only)
    uint64_t depth_gen = 1;  // bumps on every write to the texture (depth plane, or a norm16 texture's contents)
    // A 16-bit normalized texture (r16unorm & co.) is unfilterable-float to Dawn: a float (filterable) layout
    // entry reads this float copy instead (norm16_twin below), refreshed when depth_gen moved past its gen.
    TwinSlot norm_twin;
    // refresh_depth_twins' look-ahead found no read of the twins in [from, until) of encoder `enc` at depth_gen
    // `gen`: a later pass boundary of that encoder before `until` skips the scan.
    struct TwinLook {
        uint64_t enc = 0, gen = 0;
        size_t until = 0;
    } twin_look;
};

// ---- pass commands (wgpu_worker.js `_passCommands`) ----

struct ColorAtt {
    uint32_t texture_id = 0;
    wgpu::TextureView view;  // resolved at packet time
    uint32_t base_mip = 0, base_layer = 0;  // the attachment view's subresource (--show-target default)
    bool swapchain = false;
    AttachmentSize size;  // texture attachments; a swapchain attachment's size is read at encode time
    uint8_t fmt = 0;      // the view's format code (texture attachments)
    uint32_t samples = 1;
    LoadOp load = LoadOp::Load;
    StoreOp store = StoreOp::Store;
    ClearValue clear;
};
struct BeginPassCmd {
    uint32_t color_count = 0;
    std::array<ColorAtt, kGpuMaxColorAttachments> colors;
    bool has_ds = false;
    wgpu::TextureView ds_view;
    AttachmentSize ds_size;
    uint8_t ds_fmt = 0;
    uint32_t ds_samples = 1;
    GpuRenderPassDepthStencilAttachment ds{};
};
struct EndPassCmd {};
struct SetPipelineCmd {
    uint32_t id;
    wgpu::RenderPipeline at_packet;
};
struct SetVertexBufferCmd {
    uint32_t slot, id;
    uint64_t offset;
};
struct SetIndexBufferCmd {
    uint32_t id, format;
    uint64_t offset;
};
struct DrawCmd {
    uint32_t vertex_count, instance_count, first_vertex, first_instance;
};
struct DrawIndexedCmd {
    uint32_t index_count, instance_count, first_index;
    int32_t base_vertex;
    uint32_t first_instance;
};
struct IndirectCmd {
    uint8_t kind;  // 0 draw, 1 drawIndexed, 2 dispatch
    uint32_t id;
    uint64_t offset;
};
struct SetComputePipelineCmd {
    uint32_t id;
};
struct DispatchCmd {
    uint32_t x, y, z;
};
struct ViewportCmd {
    Viewport vp;
};
struct ScissorCmd {
    uint32_t x, y, w, h;
};
struct BlendConstantCmd {
    float r, g, b, a;
};
struct StencilRefCmd {
    uint32_t ref;
};
struct SetBindGroup2Cmd {
    uint32_t group;
    wgpu::BindGroup bind_group;  // resolved at packet time
    std::vector<uint32_t> offsets;
    uint32_t bind_group_id = 0;
    bool invalid = false;  // Dawn rejected the group at creation: never encoded, its draws / dispatches are skipped
    bool view_dim_dummy = false;  // an entry is its dummy (no view of the texture has the entry's dimension)
    // Entries bound as their dummy for an integer-vs-float sample type (null: none): sample_type_hints.
    std::shared_ptr<const std::vector<SampleTypeDummy>> sample_type_dummies;
    std::shared_ptr<BgDesc> desc;  // the recorded descriptor at packet time (the layout:'auto' remap reads it)
    std::shared_ptr<const BgUsage> usage;  // its storage-capable resources (null: none)
};
// v1 SetBindGroup: the group is resolved by id when the frame is encoded (`this.bindGroups.get(id)`
// with the packet-time handle as fallback), and goes to whichever pass is open.
struct SetBindGroup1Cmd {
    uint32_t group, id;
    wgpu::BindGroup at_packet;
};
// ReadbackBuffer / ReadbackTexture: runs in stream order with the frame's passes.
struct ReadbackCmd {
    ReadbackRequest req;
};
// CopyTexture (kGpuOpcodeCopyTexture): a texture-to-texture copy, in stream order like a read-back.
struct CopyTextureCmd {
    GpuCopyTexturePayload copy;
    // The two textures as they were at packet time: the title may release a copy's source (or
    // destination) right after recording it, and DestroyResource runs at packet time, before the frame
    // is encoded. Views / twins are not carried (a copy needs the texture and its geometry only).
    std::shared_ptr<TextureEntry> dst, src;
};
// A guest query heap (kGpuOpcodeCreateQuerySet). Occlusion: one 64-bit result per query, folded from the
// executor's occlusion pool (an occlusion query set can only count inside one render pass, a D3D12
// query spans whatever draws come between its begin and end). Timestamp: a timestamp query set.
struct GuestQuerySet {
    uint32_t kind = 0;  // GpuQuerySetKind
    uint32_t count = 0;
    wgpu::Buffer results;     // occlusion: count x u64 (Storage | CopySrc)
    wgpu::QuerySet stamps;    // timestamp
    wgpu::Buffer resolve;     // timestamp: count x u64 (QueryResolve | CopySrc)
};
// Query (kGpuOpcodeQuery): begin / end in stream order.
struct QueryCmd {
    std::shared_ptr<GuestQuerySet> set;
    GpuQueryPayload q;
};
// ResolveQuery (kGpuOpcodeResolveQuery): runs outside passes, like a read-back.
struct ResolveQueryCmd {
    std::shared_ptr<GuestQuerySet> set;
    wgpu::Buffer dst;  // resolved at packet time
    uint64_t dst_size = 0;
    GpuResolveQueryPayload r;
};
// A guest occlusion query between its begin and end, or ended and waiting for its fold. D3D12 lets several
// be active at once; a draw counts for every active one, so they share the pass segment's pool slot.
struct GuestOcclusionQuery {
    std::shared_ptr<GuestQuerySet> set;
    uint32_t index = 0;
    bool binary = false;  // BINARY_OCCLUSION: the result is 0 or 1
    bool reset = true;    // the fold starts from zero (begun in this encoder), else it adds to the result
    bool lost = false;    // a segment found the pool full: the result is left as it was
    std::vector<uint32_t> slots;  // its pool slots in this encoder
};
// BeginPassCmd (8 colour attachments, ~0.7 KiB) is kept out of line: a variant is as large as its largest
// alternative, and a frame records thousands of draw / bind entries for a few hundred passes.
using BeginPassBox = std::unique_ptr<const BeginPassCmd>;
using PassCmd = std::variant<BeginPassBox, EndPassCmd, SetPipelineCmd, SetVertexBufferCmd, SetIndexBufferCmd,
                             DrawCmd, DrawIndexedCmd, IndirectCmd, SetComputePipelineCmd, DispatchCmd, ViewportCmd,
                             ScissorCmd, BlendConstantCmd, StencilRefCmd, SetBindGroup2Cmd, SetBindGroup1Cmd,
                             ReadbackCmd, CopyTextureCmd, QueryCmd, ResolveQueryCmd>;
static_assert(sizeof(PassCmd) <= 128, "keep large pass commands out of line (see BeginPassBox)");
static_assert(std::variant_size_v<PassCmd> == kPassCmdKinds, "kPassCmdKinds counts the PassCmd alternatives");
// stats_json's pass_cmd_ns keys, in PassCmd order.
constexpr const char* kPassCmdNames[kPassCmdKinds] = {
    "begin_pass",     "end_pass",    "set_pipeline",    "set_vertex_buffer", "set_index_buffer",
    "draw",           "draw_indexed", "indirect",       "set_compute_pipeline", "dispatch",
    "viewport",       "scissor",     "blend_constant",  "stencil_ref",       "set_bind_group2",
    "set_bind_group1", "readback",   "copy_texture",    "query",             "resolve_query"};

// The occlusion pool: every render pass the stream opens carries it, and each run of an active guest
// occlusion query's draws inside one pass segment takes the next slot. Slots restart at 0 with every
// command encoder; their samples are folded into the guest results before the encoder is submitted.
constexpr uint32_t kOcclusionPoolSlots = 4096;

// One query set per frame in flight (GpuTimeRing slot): pass begin / end timestamps, resolved into a
// buffer and copied to a mappable one at the end of the submit.
constexpr size_t kTimerSlots = 4;
constexpr size_t kTimerMaxPasses = 256;
// --gpu-time-per-dispatch: a pass per dispatch / draw batch (a query set holds at most 4096 queries).
constexpr size_t kTimerMaxPassesPerDispatch = 2048;
struct TimerSlot {
    wgpu::QuerySet queries;
    wgpu::Buffer resolve;
    wgpu::Buffer staging;
};

struct Impl_ReadbackEntry {
    ReadbackRequest req;
    ReadbackLayout layout;
    wgpu::Buffer staging;  // null: the copy was not recorded (the counter still advances)
};

}  // namespace

struct NativeExecutor::Impl {
    ExecutorOptions options;
    bool exiting = false;  // skip_host_teardown(): the destructor leaves the host-side state to the process exit
    BlobCache blob_cache;  // before the device: Dawn may call the hooks until the device is gone
    wgpu::Instance instance;
    std::unique_ptr<dawn::native::Instance> native_instance;  // --adapter warp: enumerates the CPU adapter
    wgpu::Adapter adapter_handle;
    std::optional<AdapterIdentity> run_adapter;  // the first device's adapter: the only one a recovery accepts
    wgpu::Device device;
    wgpu::Queue queue;
    AdapterDescription adapter;
    ExecutorStats stats;
    DeviceFeatures features;
    uint32_t max_workgroups_per_dim = 65535;
    uint64_t storage_offset_align = 256;  // minStorageBufferOffsetAlignment
    StageLimits stage_limits;  // the device's per-stage binding limits (fit_pipeline_layout)
    layout_limits::OverLimitTable layout_over_limit;  // pipelines over a limit, by shader hash (note_layout_fit)
    uint64_t fit_dummy_owner = 0;
    uint64_t frame_count = 0;
    std::atomic<bool> lost{false};  // set by Dawn's device-lost callback (any thread)
    bool blob_cache_opened = false;

    // ---- GPU stall watch (gpu_stall_model.h) ----
    // A fence of our own is signaled on Dawn's D3D12 queue after every tracked submit; a watcher thread
    // reports a stall once the GPU has completed nothing for the threshold, writes the stall record (the
    // oldest unfinished submit, its pipelines, the guest's null-bind counters) and runs the action: Stop
    // (the pump thread is probably blocked inside Dawn waiting for a command allocator, so the host is told
    // through options.on_gpu_stall and the device is removed so the waits return), Recover (remove the device;
    // the device-loss recovery runs) or Report (log and count only).
    std::atomic<uint64_t> gpu_stall_events{0};
    std::atomic<uint64_t> gpu_stall_removals{0};
    std::atomic<uint64_t> gpu_stall_stops{0};
    std::atomic<bool> gpu_stall_stop{false};  // a Stop stall fired: the run ends (ensure_device / poll make it fatal)
    std::atomic<uint64_t> gpu_stall_max_ns{0};
    uint64_t gpu_stall_threshold = 0;         // set by stall_attach (options, PG6_GPU_STALL_MS, default)
    GpuStallAction gpu_stall_action = GpuStallAction::Stop;
    mutable std::mutex stall_record_mu;
    std::string gpu_stall_last;               // the last stall's record (JSON object), under stall_record_mu
    std::mutex inflight_mu;                   // inflight: the watcher thread reads it while the executor thread may be blocked
#ifdef _WIN32
    std::mutex stall_mu;
    std::condition_variable stall_cv;
    std::thread stall_thread;
    bool stall_stop = false;
    bool stall_configured = false;
    GpuStallMonitor stall_mon{0, GpuStallAction::Stop};
    Microsoft::WRL::ComPtr<ID3D12Device> stall_device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> stall_queue;
    Microsoft::WRL::ComPtr<ID3D12Fence> stall_fence;
    uint64_t stall_signaled = 0;
#endif

    // After a device was made: its D3D12 objects and a new fence (D3D12 backend only); starts the watcher.
    void stall_attach() {
#ifdef _WIN32
        if (!stall_configured) {
            gpu_stall_threshold = options.gpu_stall_ms >= 0 ? static_cast<uint64_t>(options.gpu_stall_ms) * 1000000ull
                                                            : gpu_stall_threshold_ns(std::getenv("PG6_GPU_STALL_MS"));
            gpu_stall_action = resolve_gpu_stall_action(options.gpu_stall_action, std::getenv("PG6_GPU_STALL_REMOVE"));
        }
        if (gpu_stall_threshold == 0 || !device || adapter.backend != "d3d12") return;
        Microsoft::WRL::ComPtr<ID3D12Device> d3d = dawn::native::d3d12::GetD3D12Device(device.Get());
        Microsoft::WRL::ComPtr<ID3D12CommandQueue> cq = dawn::native::d3d12::GetD3D12CommandQueue(device.Get());
        Microsoft::WRL::ComPtr<ID3D12Fence> fence;
        if (!d3d || !cq || FAILED(d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return;
        {
            std::lock_guard<std::mutex> lock(stall_mu);
            stall_device = std::move(d3d);
            stall_queue = std::move(cq);
            stall_fence = std::move(fence);
            stall_signaled = 0;
            if (!stall_configured) {
                stall_configured = true;
                stall_mon = GpuStallMonitor(gpu_stall_threshold, gpu_stall_action);
            }
            stall_mon.reset();
        }
        if (!stall_thread.joinable()) stall_thread = std::thread([this] { stall_loop(); });
        journal_host = true;
#endif
    }
    // Before the device goes (recovery release, teardown): the watcher lets go of its D3D12 objects.
    void stall_detach() {
#ifdef _WIN32
        std::lock_guard<std::mutex> lock(stall_mu);
        stall_fence.Reset();
        stall_queue.Reset();
        stall_device.Reset();
        stall_signaled = 0;
        stall_mon.reset();
#endif
    }
    void stall_shutdown() {
#ifdef _WIN32
        {
            std::lock_guard<std::mutex> lock(stall_mu);
            stall_stop = true;
        }
        stall_cv.notify_all();
        if (stall_thread.joinable()) stall_thread.join();
        journal_host = false;
        stall_detach();
#endif
    }
    // Wakes the watcher for queued journal work (journal_publish). The empty lock closes the gap between
    // its predicate check and its wait, so the notify cannot be lost.
    void stall_wake() {
#ifdef _WIN32
        { std::lock_guard<std::mutex> lock(stall_mu); }
        stall_cv.notify_one();
#endif
    }
    // On the executor thread, right after a tracked queue.Submit (Dawn has executed and signaled it).
    void stall_signal() {
#ifdef _WIN32
        std::lock_guard<std::mutex> lock(stall_mu);
        if (stall_queue && stall_fence) stall_queue->Signal(stall_fence.Get(), ++stall_signaled);
#endif
    }
#ifdef _WIN32
    void stall_loop() {
        playgta6::os::name_this_thread(L"pg6-gpu-stall");
        std::unique_lock<std::mutex> lock(stall_mu);
        uint64_t next_step = 0;
        while (!stall_stop) {
            // Also the off-thread journal's drain (journal_queue_model.h): this thread is idle otherwise.
            stall_cv.wait_for(lock, std::chrono::milliseconds(250), [&] { return stall_stop || journal_q.ready(); });
            if (journal_q.ready()) {
                lock.unlock();  // stall_signal must not wait for the copies
                journal_drain();
                lock.lock();
            }
            if (stall_stop || !stall_fence) continue;
            const uint64_t now = now_ns();
            if (now < next_step) continue;  // journal wake-ups: the watch keeps its ~250 ms sample cadence
            next_step = now + 200ull * 1000000ull;
            const uint64_t completed = stall_fence->GetCompletedValue();
            const uint64_t signaled = stall_signaled;
            const GpuStallMonitor::Step st = stall_mon.step(signaled, completed, now);
            if (st.stalled_ns > gpu_stall_max_ns.load()) gpu_stall_max_ns.store(st.stalled_ns);
            if (!st.fired) continue;
            Microsoft::WRL::ComPtr<ID3D12Device5> d5;
            if (st.action != GpuStallAction::Report) stall_device.As(&d5);
            // Without stall_mu: the host's callback and the device removal must not hold back stall_signal.
            lock.unlock();
            stall_fire(st, completed, signaled, d5.Get());
            lock.lock();
        }
    }
    void stall_fire(const GpuStallMonitor::Step& st, uint64_t completed, uint64_t signaled, ID3D12Device5* d5) {
        ++gpu_stall_events;
        const std::string record = stall_build_record(st.action, st.stalled_ns, completed, signaled);
        {
            std::lock_guard<std::mutex> lock(stall_record_mu);
            gpu_stall_last = record;
        }
        std::fprintf(stderr, "[native_exec] GPU stall: nothing completed for %llu ms (fence %llu of %llu): %s\n",
                     static_cast<unsigned long long>(st.stalled_ns / 1000000ull), static_cast<unsigned long long>(completed),
                     static_cast<unsigned long long>(signaled),
                     st.action == GpuStallAction::Stop      ? "stopping the run"
                     : st.action == GpuStallAction::Recover ? "removing the device so the recovery runs"
                                                            : "reported only");
        std::fprintf(stderr, "[native_exec] GPU stall record: %s\n", record.c_str());
        if (st.action == GpuStallAction::Stop) {
            ++gpu_stall_stops;
            gpu_stall_stop.store(true, std::memory_order_release);
            if (options.on_gpu_stall) options.on_gpu_stall(record);
        }
        if (!d5) return;
        ++gpu_stall_removals;
        d5->RemoveDevice();  // Dawn's waits return (a blocked CreateCommandEncoder / Submit)
    }
#endif
    // The stall record: the oldest unfinished submit (its pipelines included) from the in-flight record and
    // the guest-side counters. Thread-safe against the executor thread's inflight updates.
    std::string stall_build_record(GpuStallAction action, uint64_t stalled_ns, uint64_t completed, uint64_t signaled) {
        std::string oldest;
        uint64_t count = 0;
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            count = inflight.kept().size() + inflight.dropped_summary().count;
            if (const InflightSubmit* f = inflight.oldest()) oldest = submit_json(*f, now_ns(), true);
        }
        const std::string guest = options.gpu_stall_guest_context ? options.gpu_stall_guest_context() : std::string();
        return gpu_stall_record_json(action, stalled_ns, gpu_stall_threshold, completed, signaled, count, oldest, guest);
    }
    // The Stop stall ends the run like an unrecoverable loss: faulted(), poll() false, the fault record is the
    // stall record. Always false.
    bool fail_stall() {
        if (fatal) return false;
        fatal = true;
        lost = true;
        stats.faulted = true;
        {
            std::lock_guard<std::mutex> lock(stall_record_mu);
            stats.fault_record = gpu_stall_last.empty() ? std::string("{\"kind\": \"gpu_stall\"}") : gpu_stall_last;
        }
        return false;
    }

    // Swapchain: an offscreen texture headless, a configured surface with a window.
    std::unique_ptr<NativeWindow> window;
    wgpu::Surface surface;
    wgpu::TextureFormat swap_format = wgpu::TextureFormat::BGRA8Unorm;  // Chrome's preferred canvas format on Windows
    uint32_t swap_width = 0, swap_height = 0;  // the canvas (surface / offscreen texture) size
    bool surface_configured = false;
    SurfaceState surface_state;  // reconfigure state machine (window_script.h)
    WindowScriptRunner script;
    uint64_t script_start_ns = 0;
    bool probe_pending = false;
    // Screenshots (F12 / --screenshot-at): the stream image of a present is copied into a read-back buffer
    // inside that frame's submit, mapped asynchronously (delivered by ProcessEvents, never waited for), then
    // converted / PNG-encoded / written on a short-lived worker thread. The pump thread only ever sets the
    // window title.
    std::filesystem::path shot_dir;
    size_t shot_next = 0;  // index into options.screenshot_at
    std::mutex shot_mu;
    std::vector<std::thread> shot_threads;
    std::atomic<uint64_t> shot_saved{0}, shot_failed{0};
    std::atomic<bool> shot_done{false};
    std::string shot_last_path;  // under shot_mu
    std::string last_title;
    uint64_t shot_title_until_ns = 0;
    wgpu::Texture offscreen;
    // The stream's own render target (WgpuSwapchain `_streamFormat` + intermediate texture): used when the
    // stream format is not a canvas format, or the stream size differs from the canvas size. Presenting
    // then blits it into the canvas (blit_model.h). Otherwise the stream renders into the canvas directly.
    wgpu::TextureFormat stream_format = wgpu::TextureFormat::BGRA8Unorm;
    uint32_t stream_w = 0, stream_h = 0;
    wgpu::Texture intermediate;
    wgpu::TextureView intermediate_view;
    wgpu::TextureFormat intermediate_format = wgpu::TextureFormat::Undefined;
    uint32_t intermediate_w = 0, intermediate_h = 0;
    wgpu::ShaderModule blit_module;
    wgpu::Sampler blit_sampler;
    wgpu::RenderPipeline blit_pipeline;
    wgpu::TextureFormat blit_pipeline_format = wgpu::TextureFormat::Undefined;
    wgpu::BindGroup blit_bind_group;

    // Per-frame state (wgpu_worker.js _resetFrameState).
    ClearValue clear_color = kDefaultClearColor;
    std::vector<PassCmd> pass_cmds;
    // flush_readbacks_now's head (the commands up to the last read-back). Both vectors keep their capacity
    // across frames: Dawn handles do not move noexcept, so every regrowth copies the commands (AddRef / Release).
    std::vector<PassCmd> flush_head;

    std::unordered_map<uint32_t, BufferEntry> buffers;
    std::unordered_map<uint32_t, TextureEntry> textures;
    // Bind group creation looks every entry's resource up by id: a direct-mapped cache of the map nodes
    // (stable addresses until erased) skips the hash chain. Every erase / clear of the map drops the id.
    template <class V>
    struct IdCache {
        struct Slot {
            uint32_t id = 0;
            V* entry = nullptr;
        };
        static constexpr uint32_t kSlots = 4096;
        std::array<Slot, kSlots> slots{};
        static uint32_t slot_of(uint32_t id) { return (id * 0x9E3779B1u) >> 20; }
        V* find(std::unordered_map<uint32_t, V>& map, uint32_t id) {
            Slot& s = slots[slot_of(id)];
            if (s.entry && s.id == id) return s.entry;
            auto it = map.find(id);
            if (it == map.end()) return nullptr;
            s.id = id;
            s.entry = &it->second;
            return s.entry;
        }
        void drop(uint32_t id) {
            Slot& s = slots[slot_of(id)];
            if (s.id == id) s = Slot{};
        }
        void clear() { slots.fill(Slot{}); }
    };
    IdCache<BufferEntry> buffer_ids;
    IdCache<TextureEntry> texture_ids;
    // ClearTexture (clear_model.h): textures whose zeroing is encoded at the start of the next
    // encoder that is submitted (or flushed before a write that needs it).
    std::unordered_map<uint32_t, PendingClear> pending_clears;
    wgpu::Buffer zero_buffer;  // CopySrc, never written: Dawn zero-initializes it
    std::unordered_map<uint32_t, wgpu::Sampler> samplers;
    std::unordered_map<uint32_t, ShaderRef> shaders;
    std::unordered_map<uint32_t, BglEntry> bgls;
    std::unordered_map<uint32_t, PlEntry> pipeline_layouts;
    std::unordered_map<uint64_t, wgpu::BindGroupLayout> layouts_by_content;
    std::unordered_map<uint32_t, RenderPipelineEntry> render_pipelines;
    std::unordered_map<uint32_t, ComputePipelineEntry> compute_pipelines;
    std::unordered_map<uint32_t, wgpu::BindGroup> bind_groups;
    // Dummy resources by shape (dummy_resource): a = size / sampler kind / texture shape, owner + binding for
    // the per-(owner, binding) writable ones. Built per bind group entry, so no string keys.
    struct DummyKey {
        uint64_t a = 0, owner = 0;
        uint32_t binding = 0, per_binding = 0;
        bool operator==(const DummyKey& o) const {
            return a == o.a && owner == o.owner && binding == o.binding && per_binding == o.per_binding;
        }
    };
    struct DummyKeyHash {
        size_t operator()(const DummyKey& k) const {
            uint64_t h = k.a * 0x9E3779B97F4A7C15ull;
            h ^= k.owner + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            h ^= (uint64_t{k.binding} << 1 | k.per_binding) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<DummyKey, wgpu::Buffer, DummyKeyHash> dummy_buffers;
    std::unordered_map<DummyKey, wgpu::Sampler, DummyKeyHash> dummy_samplers;
    std::unordered_map<DummyKey, wgpu::TextureView, DummyKeyHash> dummy_views;
    // Buffer aliasing (view_alias_model.h, alias_scratch_model.h): bind group handle -> its buffer bindings;
    // bounded 1/4-step scratch pool with post-submit idle & soft-budget eviction.
    std::unordered_map<const void*, std::shared_ptr<BgInfo>> bg_infos;
    std::unordered_map<const void*, TexViewMeta> view_meta;  // every created texture view -> its subresource range
    AliasScratchPool<wgpu::Buffer> alias_scratch_pool;
    struct AliasTexEntry {
        wgpu::Texture tex;
        uint64_t bytes = 0;
        uint64_t last_used_frame = 0;
    };
    std::unordered_map<std::string, std::vector<AliasTexEntry>> alias_tex_pool;  // twin textures by shape
    std::unordered_map<std::string, size_t> alias_tex_used;
    // Destroyed objects the handle-keyed caches above may still reference (memory_model.h): purged from
    // view_meta / bg_infos once no recorded pass command can need them (purge_retired).
    RetiredSet<wgpu::Texture> retired_tex;
    RetiredSet<wgpu::Buffer> retired_buf;
    RetiredSet<wgpu::BindGroup> retired_bg;
    // GPU / process memory and live object counts over the run (sample_memory).
    MemoryTimeline mem_timeline;
    uint64_t mem_t0_ns = now_ns();
    std::vector<wgpu::Texture> dummy_textures;
    std::set<uint32_t> depth_twin_sources;  // texture ids that own a depth twin
    std::set<uint32_t> norm_twin_sources;   // texture ids that own a norm16 float twin
    std::unordered_map<uint32_t, wgpu::RenderPipeline> norm_copy_pipelines;  // source format * 2 + (f32 target)
    std::unordered_map<uint32_t, wgpu::RenderPipeline> depth_copy_pipelines;  // DepthRead * 256 + source format
    wgpu::BindGroupLayout empty_layout;
    wgpu::ShaderModule empty_fragment;
    struct InterstageFsCacheEntry {
        wgpu::ShaderModule mod;
        interstage::StageIoSummary io;
    };
    static constexpr size_t kMaxInterstageModuleCache = 1024;
    std::unordered_map<std::string, InterstageFsCacheEntry> interstage_fs_cache;
    std::unordered_map<std::string, wgpu::ShaderModule> interstage_vs_cache;
    wgpu::ShaderModule error_vertex_module;
    wgpu::ShaderModule error_compute_module;
    wgpu::RenderPipeline error_render_pipe;    // error_render_placeholder
    wgpu::ComputePipeline error_compute_pipe;  // error_compute_placeholder
    // Bind groups (by id) Dawn rejected at creation: never encoded; the draws / dispatches they were set
    // for are skipped (Encoder::invalid_binds).
    std::unordered_set<uint32_t> invalid_bind_group_ids;
    // Bind groups (by id) with an entry bound as its dummy because no view of the texture has the layout
    // entry's dimension: the draws / dispatches using them are counted per pipeline (view_dim_dummy_pipelines).
    std::unordered_set<uint32_t> view_dim_dummy_bg_ids;
    // Bind groups (by id) with entries bound as their dummy for an integer view on a float entry (or the
    // reverse), and the stage slots the draws / dispatches using them recorded (sample_type_hints_model.h).
    std::unordered_map<uint32_t, std::shared_ptr<const std::vector<SampleTypeDummy>>> sample_type_dummy_bgs;
    SampleTypeHints sample_type_hints;
    std::shared_ptr<WgslPack> pack;  // shared with the shader workers
    // Shader workers (live mode, shader_workers.h) and the pipelines waiting for their shaders: the
    // packet (with the pipeline layout as it was at packet time and the shader entries) is replayed
    // once the shaders are ready, by pump_deferred() between packets or by a draw that needs it.
    ShaderWorkers shader_workers;
    bool use_shader_workers = false;
    struct DeferredPipe {
        uint16_t opcode = 0;
        std::vector<uint8_t> payload;
        std::optional<PlEntry> layout;
        ShaderRef a, b;  // vertex + fragment, or compute
        bool replay = false;  // queued by a device-loss recovery's replay: its build counts as a recompile
        bool gated = false;   // held back by the compile cap (not by its shaders)
    };
    std::unordered_map<uint32_t, DeferredPipe> deferred_render, deferred_compute;
    uint64_t deferred_seen_completed = 0;
    // Compile concurrency cap (compile_cap_model.h, g_gate): what pump_deferred saw of the finished compiles.
    uint64_t deferred_seen_ended = 0;
    uint64_t gate_events_ns = 0;
    // Bounded live pack-backed ShaderModule LRU (shader_module_lru.h) + bounded shader worker backlog.
    static constexpr uint64_t kMaxShaderWorkerBacklog = 16;
    ShaderModuleLru shader_module_lru;
    std::vector<ShaderRef> pending_worker_shaders;
    std::unordered_set<uint32_t> shader_lru_pinned_scratch;
    std::atomic<uint64_t> shader_jobs_inflight{0};
    bool deferred_has_pending_shaders = false;
    uint64_t shader_evictions_since_collect = 0;
    uint64_t shader_evicted_wgsl_since_collect = 0;
    static constexpr uint64_t kShaderCollectWgslBytes = uint64_t{1} << 20;
    // Byte budget of the live pack-backed modules, as their WGSL size (Tint keeps ~65x that per module, so the
    // default 8 MiB is ~0.5 GiB of host heap; 32 multi-MB shaders were GiBs, #2419). PG6_SHADER_LRU_WGSL_MIB=0:
    // the count cap only.
    uint64_t shader_lru_max_wgsl_bytes = [] {
        uint64_t mib = 8;
        if (const char* v = std::getenv("PG6_SHADER_LRU_WGSL_MIB")) mib = std::strtoull(v, nullptr, 10);
        return mib << 20;
    }();
    uint64_t shader_modules_evicted_count = 0;
    // Uncaptured device errors raised on a shader worker thread: drained into the stats by the queue thread.
    std::mutex worker_error_mu;
    std::vector<std::string> worker_errors;  // the first few messages
    uint64_t worker_error_count = 0;
    uint64_t worker_errors_logged = 0;
    // Reflection loader (web/workers/reflection_loader.js ReflectionRegistry) and the layouts a v1
    // pipeline was built with (`_pipelineBindGroupLayouts` / `_pipelineReflectionGroups` and the compute twins).
    reflect::ReflectionRegistry reflection;
    struct ReflectedLayout {
        wgpu::PipelineLayout pipeline_layout;
        std::vector<wgpu::BindGroupLayout> bgls;
        std::vector<std::vector<reflect::LayoutEntryDesc>> groups;
    };
    std::unordered_map<uint32_t, ReflectedLayout> reflected_render, reflected_compute;
    std::unordered_map<std::string, wgpu::BindGroupLayout> manifest_bgls;  // by layout id hex

    // ---- milestone 2 state ----
    GuestMemory guest_mem;
    bool negotiated_limits_applied = false;  // the device was created with the raised limits
    std::vector<Impl_ReadbackEntry> recorded_readbacks;  // recorded into the encoder being built
    bool readback_flush_wanted = false;
    uint64_t pending_maps = 0;  // read-back / timer map callbacks not delivered yet
    bool early_flushed = false;  // a read-back flush already submitted work of this frame
    std::unordered_map<uint32_t, uint64_t> compute_hash;  // GPU-time key of a compute pipeline
    // A compute pipeline built from an inline WGSL module (compute_hash 0): the module's text hash, so the
    // in-flight record tells the runtime's helper shaders apart.
    std::unordered_map<uint32_t, uint64_t> compute_inline_hash;
    void note_compute_hash(uint32_t id, const ShaderEntry& cs) {
        compute_hash[id] = cs.hash;
        if (cs.hash) compute_inline_hash.erase(id);
        else compute_inline_hash[id] = cs.reflect_hash;
    }
    std::unordered_set<uint32_t> compute_bind_groups;     // v1 bind groups made for a compute pipeline
    wgpu::Sampler default_filtering_sampler;  // getOrCreateDefaultSampler('filtering')
    // layout:'auto' bind group remap (_getOrCreateRemappedBindGroup)
    std::unordered_map<uint32_t, std::shared_ptr<BgDesc>> bg_descs;
    std::unordered_map<uint32_t, std::shared_ptr<const BgUsage>> bg_usage;  // groups with storage-capable resources
    // Snapshot copies (flush_binds): scratch buffers / textures reused by every split (the queue runs the
    // copies and the passes reading them in order), indexed by their use within one split.
    std::vector<wgpu::Buffer> snap_buffers;
    std::vector<wgpu::Buffer> snap_free;  // snapshot buffers of finished encoders, reused (queue order keeps it safe)
    // Zero-padded twins of remapped buffer ranges shorter than the WGSL's minimum (min_size_twins), by
    // slot within one remapped group; refilled in encoder order where each group is bound.
    std::vector<wgpu::Buffer> min_twins_render, min_twins_compute;
    uint64_t remap_min_size_logged = 0, remap_invalid_logged = 0;
    // Dummies for unreferenced buffer bindings (flush_binds): one per slot of a draw / dispatch, writable and
    // read-only ones apart (a buffer used both ways in one render pass is a usage-scope conflict of its own).
    std::vector<wgpu::Buffer> unref_dummy_w, unref_dummy_r;
    bool binding_access_on = std::getenv("PG6_NO_BINDING_ACCESS") == nullptr;
    // PG6_ALIAS_SHARE=1 / =0 overrides ExecutorOptions::alias_share_copies (same-binary A/B)
    int alias_share_env = [] {
        const char* v = std::getenv("PG6_ALIAS_SHARE");
        return v && *v ? (*v == '0' ? 0 : 1) : -1;
    }();
    std::unordered_map<std::string, std::vector<wgpu::Texture>> snap_textures;
    size_t snap_texture_count = 0;
    std::unordered_map<uint32_t, AutoLayoutMeta> compute_meta;
    std::unordered_set<uint32_t> comparison_samplers;
    std::unordered_map<std::string, RemapCacheEntry> remap_cache;
    uint64_t pipeline_gen_counter = 0;
    wgpu::Sampler fallback_samplers[3];  // getOrCreateDefaultSampler: filtering, non-filtering, comparison
    struct Group0Src {
        uint32_t id = 0;
        std::shared_ptr<BgDesc> desc;
        std::vector<uint32_t> dyn;
    };
    struct RemapState {  // _preparePassCommandsForFlush's per-flush state
        int mode = 0;    // 0 none, 1 render, 2 compute
        uint32_t render_pipe = 0;
        bool render_auto = false, group0_render = false, has_last_render = false;
        Group0Src last_render;
        uint32_t compute_pipe = 0;
        bool compute_valid = false, compute_auto = false, group0_compute = false, has_last_compute = false;
        Group0Src last_compute;
        bool had_explicit_compute = false;
    } remap;
    d3d12_guest::GpuTimeTable* time_table = nullptr;
    std::unique_ptr<d3d12_guest::GpuTimeRing> time_ring;
    std::vector<TimerSlot> timer_slots;
    // Guest query heaps (kGpuOpcodeCreateQuerySet) and the occlusion pool with its fold pipeline.
    std::unordered_map<uint32_t, std::shared_ptr<GuestQuerySet>> query_sets;
    wgpu::QuerySet occ_pool;
    wgpu::Buffer occ_pool_resolve;  // kOcclusionPoolSlots x u64 (QueryResolve | Storage)
    wgpu::ComputePipeline occ_fold_pipeline;
    std::vector<GuestOcclusionQuery> occ_carry;  // occlusion queries still active when their encoder was submitted

    void snapshot_blob_stats();

    // ---- strict validation (--gpu-validation) ----
    struct ValidationEntry {
        uint64_t count = 0;
        uint64_t first_packet = 0;
        uint16_t first_opcode = 0;
        std::string kind;  // scope-validation / scope-internal / uncaptured / log
        std::map<uint16_t, uint64_t> by_opcode;
    };
    std::mutex validation_mutex;
    std::map<std::string, ValidationEntry> validation_errors;
    uint64_t validation_total = 0;
    uint64_t validation_scoped_packets = 0;
    uint64_t validation_packet_index = 0;
    uint64_t validation_cur_packet = 0;
    uint16_t validation_cur_opcode = 0;

    void record_validation(const char* kind, const std::string& text, uint64_t packet, uint16_t opcode) {
        std::string key = text.size() > 700 ? text.substr(0, 700) : text;
        std::lock_guard<std::mutex> lock(validation_mutex);
        ++validation_total;
        ValidationEntry& e = validation_errors[key];
        if (e.count++ == 0) {
            e.first_packet = packet;
            e.first_opcode = opcode;
            e.kind = kind;
        }
        ++e.by_opcode[opcode];
    }

    // ---- diagnostic error scopes (--gpu-error-scopes, error_scope_model.h) ----
    ErrorScopeLog error_scope_log;
    DeviceErrorKinds device_error_kinds;  // every uncaptured error by kind (always on)
    // The device's buffer binding-size limits (fit_buffer_binding); the WebGPU defaults until the device says.
    uint64_t max_uniform_binding = 65536, max_storage_binding = 134217728;
    uint16_t cur_opcode = 0;              // the packet in flight, for device_error_kinds
    std::atomic<uint64_t> error_scoped_total{0};  // scoped errors recorded (drives the auto mode's cut-off)
    // Device errors nothing attributed (uncaptured on this thread, or caught by a packet scope) and the present
    // of the latest one: they arm the auto scopes for a window (error_scope_active).
    uint64_t unattributed_errors = 0, last_unattributed_present = 0;

    std::string render_pipeline_ctx(uint32_t id) const {
        auto it = render_pipelines.find(id);
        if (it == render_pipelines.end()) return "rp" + std::to_string(id) + "(unknown)";
        return "rp" + std::to_string(id) + "(vs=" + hash_hex(it->second.vs_hash) + " fs=" + hash_hex(it->second.fs_hash) + ")";
    }
    std::string compute_pipeline_ctx(uint32_t id) const {
        auto it = compute_hash.find(id);
        return "cp" + std::to_string(id) + "(cs=" + (it == compute_hash.end() ? std::string("?") : hash_hex(it->second)) + ")";
    }
    // The pipelines and bind groups the frame's recorded passes use (encoded and submitted by the Present).
    std::string frame_scope_context() const {
        std::vector<std::string> items;
        std::set<std::string> seen;
        auto add = [&](std::string v) {
            if (items.size() < 24 && seen.insert(v).second) items.push_back(std::move(v));
        };
        for (const PassCmd& c : pass_cmds) {
            if (const auto* sp = std::get_if<SetPipelineCmd>(&c)) add(render_pipeline_ctx(sp->id));
            else if (const auto* cp = std::get_if<SetComputePipelineCmd>(&c)) add(compute_pipeline_ctx(cp->id));
            else if (const auto* b1 = std::get_if<SetBindGroup1Cmd>(&c)) add("bg" + std::to_string(b1->id));
            else if (const auto* b2 = std::get_if<SetBindGroup2Cmd>(&c)) add("bg" + std::to_string(b2->bind_group_id));
        }
        std::string out;
        for (const std::string& i : items) out += (out.empty() ? "" : " ") + i;
        return out;
    }
    // The resource ids a packet names, read after the packet ran (pipelines then hold their shader hashes).
    std::string packet_scope_context(const Packet& p) const {
        const uint32_t n = p.payload_bytes;
        switch (static_cast<GpuOpcode>(p.opcode)) {
            case GpuOpcode::CreateRenderPipeline2:
                if (n >= sizeof(GpuCreateRenderPipeline2Payload)) {
                    const auto h = read_payload<GpuCreateRenderPipeline2Payload>(p);
                    return render_pipeline_ctx(h.id) + " vs_module=" + std::to_string(h.vs_module_id) +
                           " fs_module=" + std::to_string(h.fs_module_id) + " layout=" + std::to_string(h.pipeline_layout_id);
                }
                break;
            case GpuOpcode::CreateComputePipeline2:
                if (n >= sizeof(GpuCreateComputePipeline2Payload)) {
                    const auto h = read_payload<GpuCreateComputePipeline2Payload>(p);
                    return compute_pipeline_ctx(h.id) + " cs_module=" + std::to_string(h.cs_module_id);
                }
                break;
            case GpuOpcode::CreateRenderPipeline:
                if (n >= sizeof(GpuCreateRenderPipelinePayload)) {
                    const auto h = read_payload<GpuCreateRenderPipelinePayload>(p);
                    return "rp" + std::to_string(h.id) + " vs_module=" + std::to_string(h.vs_shader_id) +
                           " fs_module=" + std::to_string(h.fs_shader_id);
                }
                break;
            case GpuOpcode::CreateComputePipeline:
                if (n >= sizeof(GpuCreateComputePipelinePayload)) {
                    const auto h = read_payload<GpuCreateComputePipelinePayload>(p);
                    return "cp" + std::to_string(h.id) + " cs_module=" + std::to_string(h.cs_shader_id);
                }
                break;
            case GpuOpcode::CreateBindGroup2:
                if (n >= sizeof(GpuCreateBindGroup2Payload)) {
                    const auto h = read_payload<GpuCreateBindGroup2Payload>(p);
                    std::string c = "bg" + std::to_string(h.id) + " layout=" + std::to_string(h.layout_id) + " resources=";
                    const uint64_t cnt = std::min<uint64_t>(h.entry_count, (n - 16) / sizeof(GpuBindGroupEntry2));
                    for (uint64_t i = 0; i < cnt && i < 16; ++i) {
                        GpuBindGroupEntry2 e;
                        std::memcpy(&e, p.payload + 16 + i * sizeof(GpuBindGroupEntry2), sizeof e);
                        c += (i ? "," : "") + std::to_string(e.resource_type) + ":" + std::to_string(e.resource_id);
                    }
                    return c;
                }
                break;
            case GpuOpcode::CreateBindGroup:
                if (n >= sizeof(GpuCreateBindGroupPayload)) {
                    const auto h = read_payload<GpuCreateBindGroupPayload>(p);
                    return "bg" + std::to_string(h.id) + " pipeline=" + std::to_string(h.pipeline_id);
                }
                break;
            case GpuOpcode::CreateShaderModule:
                if (n >= 4) return "shader_module=" + std::to_string(read_payload<uint32_t>(p));
                break;
            case GpuOpcode::SetPipeline:
                if (n >= 4) return render_pipeline_ctx(read_payload<uint32_t>(p));
                break;
            case GpuOpcode::SetComputePipeline:
                if (n >= 4) return compute_pipeline_ctx(read_payload<uint32_t>(p));
                break;
            default:
                break;
        }
        return "";
    }

    // ---- setup ----

    // The adapter's identity (adapter_model.h): backend, vendor / device ids, CPU or not and, on D3D, the LUID.
    static AdapterIdentity identity_of(const wgpu::Adapter& a) {
        wgpu::AdapterInfo info;
        a.GetInfo(&info);
        AdapterIdentity id{backend_name(info.backendType), info.vendorID, info.deviceID,
                           info.adapterType == wgpu::AdapterType::CPU, to_string(info.description)};
        wgpu::AdapterPropertiesD3D d3d{};
        wgpu::AdapterInfo with_d3d;
        with_d3d.nextInChain = &d3d;
        if (a.GetInfo(&with_d3d) == wgpu::Status::Success)
            id.luid = (static_cast<uint64_t>(d3d.adapterLUIDHighPart) << 32) | d3d.adapterLUIDLowPart;
        return id;
    }

    // The WebGPU instance (Dawn's physical devices). A device-loss recovery that finds the adapter removed
    // makes a new one: Dawn's D3D12 physical device keeps the removed ID3D12Device, and D3D12 hands that same
    // (removed) device to every later D3D12CreateDevice on the adapter until all its references are gone.
    bool create_instance(CreateStatus* status, std::string* error) {
        static const wgpu::InstanceFeatureName kFeatures[] = {wgpu::InstanceFeatureName::TimedWaitAny};
        wgpu::InstanceDescriptor idesc{};
        idesc.requiredFeatureCount = 1;
        idesc.requiredFeatures = kFeatures;
        // Strict mode: Dawn backend validation (the D3D12 debug layer where installed); its messages
        // arrive through the logging callback and are counted with the packet being executed.
        dawn::native::DawnInstanceDescriptor dawn_idesc;
        if (options.gpu_validation) {
            dawn_idesc.backendValidationLevel = dawn::native::BackendValidationLevel::Full;
            dawn_idesc.SetLoggingCallback(
                [](wgpu::LoggingType type, wgpu::StringView msg, Impl* self) {
                    if (type != wgpu::LoggingType::Error && type != wgpu::LoggingType::Warning) return;
                    self->record_validation("log", std::string(type == wgpu::LoggingType::Error ? "[error] " : "[warning] ") + to_string(msg),
                                            self->validation_cur_packet, self->validation_cur_opcode);
                },
                this);
            idesc.nextInChain = &dawn_idesc;
        }
        // --adapter warp and every recovery enumerate the instance's whole adapter list themselves.
        if (options.force_fallback_adapter || run_adapter) {
            native_instance = std::make_unique<dawn::native::Instance>(&idesc);
            wgpuInstanceAddRef(native_instance->Get());
            instance = wgpu::Instance::Acquire(native_instance->Get());
        } else {
            instance = wgpu::CreateInstance(&idesc);
        }
        if (!instance) {
            *status = CreateStatus::Failed;
            *error = "wgpuCreateInstance failed";
            return false;
        }
        return true;
    }

    // The window's surface on the current instance (no window: nothing to make).
    bool create_surface(std::string* error) {
        if (!window) return true;
#ifdef _WIN32
        wgpu::SurfaceSourceWindowsHWND src{};
        src.hinstance = window->native_instance();
        src.hwnd = window->native_handle();
        wgpu::SurfaceDescriptor sdesc{};
        sdesc.nextInChain = &src;
        surface = instance.CreateSurface(&sdesc);
#endif
        if (!surface) {
            *error = "CreateSurface failed";
            return false;
        }
        return true;
    }

    bool init(CreateStatus* status, std::string* error) {
        if (!create_instance(status, error)) return false;
        swap_width = options.width ? options.width : 1;
        swap_height = options.height ? options.height : 1;
        stream_w = swap_width;
        stream_h = swap_height;
        if (!options.window && options.present_width && options.present_height) {
            swap_width = options.present_width;  // headless canvas of its own size: the stream is blitted into it
            swap_height = options.present_height;
        }
        if (!options.window_script.empty()) {
            std::vector<TimedWindowAction> actions;
            if (!parse_window_script(options.window_script, &actions, error)) {
                *status = CreateStatus::Failed;
                return false;
            }
            script.set(std::move(actions));
        }
        shot_dir = options.screenshot_dir.empty() ? default_screenshot_dir() : std::filesystem::path(options.screenshot_dir);
        if (options.window) {
            window = NativeWindow::create(options.title, swap_width, swap_height, error);
            if (!window) {
                *status = CreateStatus::Failed;
                return false;
            }
            if (!create_surface(error)) {
                *status = CreateStatus::Failed;
                return false;
            }
        }

        return acquire_device(status, error);
    }

    // Adapter + device (+ offscreen canvas, timers): the first creation and every device-loss recovery.
    bool acquire_device(CreateStatus* status, std::string* error) {
        if (debug_failed_acquires > 0) {  // tests: a device the driver will not create (e.g. out of memory)
            --debug_failed_acquires;
            if (status) *status = CreateStatus::Failed;
            if (error) *error = "simulated device creation failure";
            return false;
        }
        features = DeviceFeatures{};
        timer_slots.clear();
        time_ring.reset();
        wgpu::RequestAdapterOptions aopts{};
        aopts.compatibleSurface = surface;
        // Experimental features (timestamps inside passes) are only exposed by an adapter made with unsafe APIs.
        static const char* const kAdapterUnsafe[] = {"allow_unsafe_apis"};
        wgpu::DawnTogglesDescriptor adapter_toggles{};
        if (options.gpu_time_split) {
            adapter_toggles.enabledToggleCount = 1;
            adapter_toggles.enabledToggles = kAdapterUnsafe;
            aopts.nextInChain = &adapter_toggles;
        }
        struct AdapterResult {
            wgpu::Adapter adapter;
            std::string message;
        } ar;
        if (native_instance && options.force_fallback_adapter) {
            // --adapter warp: Dawn's forceFallbackAdapter finds no D3D12 WARP (it is listed as a CPU adapter by plain
            // enumeration), so pick the CPU adapter from the enumeration of this very instance.
            for (dawn::native::Adapter& cand : native_instance->EnumerateAdapters(&aopts)) {
                wgpu::AdapterInfo ci;
                wgpu::Adapter(cand.Get()).GetInfo(&ci);
                if (ci.adapterType != wgpu::AdapterType::CPU) continue;
                wgpuAdapterAddRef(cand.Get());
                ar.adapter = wgpu::Adapter::Acquire(cand.Get());
                break;
            }
            if (!ar.adapter) ar.message = "no software (CPU) adapter";
        } else if (native_instance && run_adapter) {
            // A recovery (adapter_model.h): the run's GPU out of the list this instance offers, not the one
            // RequestAdapter ranks first (WARP, while the GPU's D3D12 device cannot be created yet).
            std::vector<dawn::native::Adapter> cands = native_instance->EnumerateAdapters(&aopts);
            std::vector<AdapterIdentity> offered;
            for (dawn::native::Adapter& cand : cands) offered.push_back(identity_of(wgpu::Adapter(cand.Get())));
            const int at = pick_recovery_adapter(*run_adapter, offered);
            ar.message = "offered: " + describe_offered_adapters(offered);
            if (at >= 0) {
                wgpuAdapterAddRef(cands[static_cast<size_t>(at)].Get());
                ar.adapter = wgpu::Adapter::Acquire(cands[static_cast<size_t>(at)].Get());
            } else {
                ++stats.recovery_adapter_mismatches;
                *status = CreateStatus::NoAdapter;
                *error = "the instance did not offer the run's adapter (" + run_adapter->description + "); " + ar.message;
                return false;
            }
        } else instance.WaitAny(
            instance.RequestAdapter(
                &aopts, wgpu::CallbackMode::WaitAnyOnly,
                [](wgpu::RequestAdapterStatus s, wgpu::Adapter a, wgpu::StringView msg, AdapterResult* out) {
                    if (s == wgpu::RequestAdapterStatus::Success) out->adapter = std::move(a);
                    else out->message = to_string(msg);
                },
                &ar),
            kWaitForever);
        if (!ar.adapter) {
            *status = CreateStatus::NoAdapter;
            *error = "no WebGPU adapter" + (ar.message.empty() ? std::string() : ": " + ar.message);
            return false;
        }
        adapter_handle = ar.adapter;
        wgpu::AdapterInfo info;
        adapter_handle.GetInfo(&info);
        adapter.backend = backend_name(info.backendType);
        adapter.vendor = to_string(info.vendor);
        adapter.architecture = to_string(info.architecture);
        adapter.device = to_string(info.device);
        adapter.description = to_string(info.description);
        const AdapterIdentity identity = identity_of(adapter_handle);
        if (!run_adapter) {
            run_adapter = identity;
        } else if (!same_adapter(*run_adapter, identity)) {
            // adapter_model.h: the run's adapter is not open yet (the lost device still lives, or the driver
            // is still resetting it); a device on another one (WARP) would run the title in software.
            ++stats.recovery_adapter_mismatches;
            adapter_handle = nullptr;
            *status = CreateStatus::NoAdapter;
            *error = "the instance offered another adapter (" + identity.description + (identity.cpu ? ", CPU" : "") +
                     ") than the run's (" + run_adapter->description + ")";
            return false;
        }

        // The features tools/replay/replay.html requests (those the adapter has), default limits:
        // the replay page is the reference the executor is compared against.
        struct Want {
            wgpu::FeatureName name;
            bool DeviceFeatures::*flag;
        };
        const Want wants[] = {
            {wgpu::FeatureName::TextureCompressionBC, &DeviceFeatures::bc},
            {wgpu::FeatureName::Depth32FloatStencil8, &DeviceFeatures::depth32_stencil8},
            {wgpu::FeatureName::Float32Filterable, &DeviceFeatures::float32_filterable},
            {wgpu::FeatureName::BGRA8UnormStorage, &DeviceFeatures::bgra8_storage},
            {wgpu::FeatureName::RG11B10UfloatRenderable, &DeviceFeatures::rg11b10_renderable},
            {wgpu::FeatureName::TextureFormatsTier1, &DeviceFeatures::tier1},
        };
        std::vector<wgpu::FeatureName> required;
        for (const Want& w : wants) {
            if (w.name == wgpu::FeatureName::Float32Filterable && options.disable_float32_filterable) continue;
            if (adapter_handle.HasFeature(w.name)) {
                required.push_back(w.name);
                features.*(w.flag) = true;
            }
        }
        // Live mode: pack shader modules are compiled on shader workers (shader_workers.h), which needs
        // a device whose API calls may come from several threads.
        bool want_worker_sync = false;
        if (options.async_pipelines && !options.gpu_validation &&
            adapter_handle.HasFeature(wgpu::FeatureName::ImplicitDeviceSynchronization)) {
            required.push_back(wgpu::FeatureName::ImplicitDeviceSynchronization);
            want_worker_sync = true;
        }
        // GPU pass timestamps (gpu_timer.js requests 'timestamp-query' when the adapter has it).
        // Chrome quantizes timestamp queries to 100 us; native Dawn gets exact values (the toggle
        // is turned off), which is what per-pass GPU time needs.
        wgpu::DawnTogglesDescriptor toggles{};
        static const char* const kDisabledToggles[] = {"timestamp_quantization"};
        // Persistent blob cache: Dawn asks for / hands over its compiled shader and pipeline blobs
        // through these hooks; the store lives under <root>/<title>/<Dawn build>-<adapter>.
        // (The C++ wrapper has no callback converters for these raw-pointer hooks: the C struct is
        // filled directly; wgpu::ChainedStruct has the layout of WGPUChainedStruct.)
        WGPUDawnCacheDeviceDescriptor cache_desc = WGPU_DAWN_CACHE_DEVICE_DESCRIPTOR_INIT;
        bool have_cache = false;
        std::string iso_key;
        if (!options.blob_cache_root.empty()) {
#ifdef PG6_DAWN_COMMIT
            const std::string dawn_build = std::string(PG6_DAWN_COMMIT).substr(0, 12);
#else
            const std::string dawn_build = "dawn";
#endif
            const std::string adapter_key = adapter.vendor + "-" + adapter.device + "-" + adapter.backend + "-" +
                                            std::to_string(BlobCache::fnv1a(adapter.description.data(), adapter.description.size()) & 0xffffffffu) +
                                            "-" + std::to_string(info.vendorID) + "-" + std::to_string(info.deviceID);
            const std::string dir = BlobCache::versioned_dir(options.blob_cache_root, options.blob_cache_title, dawn_build, adapter_key);
            if (blob_cache_opened || blob_cache.open(dir, options.blob_cache_max_bytes)) {
                if (!blob_cache_opened) BlobCache::prune_stale_siblings((std::filesystem::path(dir).parent_path()).string(), dir, 30);
                blob_cache_opened = true;
                have_cache = true;
                iso_key = "pg6-" + BlobCache::sanitize(options.blob_cache_title);
                cache_desc.isolationKey = {iso_key.data(), iso_key.size()};  // iso outlives RequestDevice (below)
                cache_desc.dawnLoadCacheDataCallbackInfo.callback = [](size_t key_size, const uint8_t* key, size_t value_size,
                                                                       uint8_t* value, void* c, void*) -> size_t {
                    return static_cast<BlobCache*>(c)->load(key, key_size, value, value_size);
                };
                cache_desc.dawnLoadCacheDataCallbackInfo.userdata1 = &blob_cache;
                cache_desc.dawnStoreCacheDataCallbackInfo.callback = [](size_t key_size, const uint8_t* key, size_t value_size,
                                                                        const uint8_t* value, void* c, void*) {
                    static_cast<BlobCache*>(c)->store(key, key_size, value, value_size);
                };
                cache_desc.dawnStoreCacheDataCallbackInfo.userdata1 = &blob_cache;
            }
        }
        static const char* const kValidationToggles[] = {"enable_immediate_error_handling", "use_user_defined_labels_in_backend"};
        std::vector<const char*> enabled_toggles;
        if (options.gpu_validation) enabled_toggles.assign(std::begin(kValidationToggles), std::end(kValidationToggles));
        const bool want_timing = (options.gpu_timing || options.guest_queries) &&
                                 adapter_handle.HasFeature(wgpu::FeatureName::TimestampQuery);
        if (want_timing) {
            required.push_back(wgpu::FeatureName::TimestampQuery);
            features.timestamp_query = true;
            // gpu_time_split: timestamps inside a pass (an experimental Dawn feature behind allow_unsafe_apis).
            if (options.gpu_time_split &&
                adapter_handle.HasFeature(wgpu::FeatureName::ChromiumExperimentalTimestampQueryInsidePasses)) {
                required.push_back(wgpu::FeatureName::ChromiumExperimentalTimestampQueryInsidePasses);
                features.timestamp_inside_passes = true;
                enabled_toggles.push_back("allow_unsafe_apis");
            }
            toggles.disabledToggleCount = 1;
            toggles.disabledToggles = kDisabledToggles;
        }
        if (!enabled_toggles.empty()) {
            toggles.enabledToggleCount = enabled_toggles.size();
            toggles.enabledToggles = enabled_toggles.data();
        }
        // Limits (requestNegotiatedDevice): each optional limit above the WebGPU default, capped.
        wgpu::Limits adapter_limits{};
        wgpu::Limits required_limits{};
        bool have_limits = false;
        if (adapter_handle.GetLimits(&adapter_limits) == wgpu::Status::Success) {
            const uint64_t supported[kOptionalLimitCount] = {
                adapter_limits.maxSampledTexturesPerShaderStage, adapter_limits.maxSamplersPerShaderStage,
                adapter_limits.maxStorageBuffersPerShaderStage,  adapter_limits.maxUniformBuffersPerShaderStage,
                adapter_limits.maxStorageTexturesPerShaderStage, adapter_limits.maxBindingsPerBindGroup,
                adapter_limits.maxBufferSize,                    adapter_limits.maxStorageBufferBindingSize,
                adapter_limits.maxComputeWorkgroupStorageSize,   adapter_limits.maxTextureDimension1D,
                adapter_limits.maxTextureDimension2D,            adapter_limits.maxTextureDimension3D,
                adapter_limits.maxTextureArrayLayers,            adapter_limits.maxColorAttachments,
                adapter_limits.maxColorAttachmentBytesPerSample, adapter_limits.maxBindGroups,
                adapter_limits.maxInterStageShaderVariables,     adapter_limits.maxVertexBuffers,
                adapter_limits.maxVertexAttributes,              adapter_limits.maxDynamicUniformBuffersPerPipelineLayout,
                adapter_limits.maxComputeInvocationsPerWorkgroup, adapter_limits.maxComputeWorkgroupSizeX,
                adapter_limits.maxComputeWorkgroupSizeY};
            uint64_t want[kOptionalLimitCount];
            for (size_t i = 0; i < kOptionalLimitCount; ++i) {
                const auto v = negotiated_limit(kOptionalLimitSpecs[i], supported[i]);
                want[i] = v ? *v : 0;
                have_limits = have_limits || v.has_value();
            }
            required_limits.maxSampledTexturesPerShaderStage = want[0] ? static_cast<uint32_t>(want[0]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxSamplersPerShaderStage = want[1] ? static_cast<uint32_t>(want[1]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxStorageBuffersPerShaderStage = want[2] ? static_cast<uint32_t>(want[2]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxUniformBuffersPerShaderStage = want[3] ? static_cast<uint32_t>(want[3]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxStorageTexturesPerShaderStage = want[4] ? static_cast<uint32_t>(want[4]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxBindingsPerBindGroup = want[5] ? static_cast<uint32_t>(want[5]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxBufferSize = want[6] ? want[6] : WGPU_LIMIT_U64_UNDEFINED;
            required_limits.maxStorageBufferBindingSize = want[7] ? want[7] : WGPU_LIMIT_U64_UNDEFINED;
            required_limits.maxComputeWorkgroupStorageSize = want[8] ? static_cast<uint32_t>(want[8]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxTextureDimension1D = want[9] ? static_cast<uint32_t>(want[9]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxTextureDimension2D = want[10] ? static_cast<uint32_t>(want[10]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxTextureDimension3D = want[11] ? static_cast<uint32_t>(want[11]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxTextureArrayLayers = want[12] ? static_cast<uint32_t>(want[12]) : WGPU_LIMIT_U32_UNDEFINED;
            // Per-pass limits (wide MRT sets = 40 B/sample over the 32 B default, interpolants, vertex streams).
            required_limits.maxColorAttachments = want[13] ? static_cast<uint32_t>(want[13]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxColorAttachmentBytesPerSample = want[14] ? static_cast<uint32_t>(want[14]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxBindGroups = want[15] ? static_cast<uint32_t>(want[15]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxInterStageShaderVariables = want[16] ? static_cast<uint32_t>(want[16]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxVertexBuffers = want[17] ? static_cast<uint32_t>(want[17]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxVertexAttributes = want[18] ? static_cast<uint32_t>(want[18]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxDynamicUniformBuffersPerPipelineLayout = want[19] ? static_cast<uint32_t>(want[19]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxComputeInvocationsPerWorkgroup = want[20] ? static_cast<uint32_t>(want[20]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxComputeWorkgroupSizeX = want[21] ? static_cast<uint32_t>(want[21]) : WGPU_LIMIT_U32_UNDEFINED;
            required_limits.maxComputeWorkgroupSizeY = want[22] ? static_cast<uint32_t>(want[22]) : WGPU_LIMIT_U32_UNDEFINED;
        }
        // Features + limits, then features only, then a bare device (the worker's order; the
        // timestamp feature rides along with the features and is dropped with them).
        struct DeviceResult {
            wgpu::Device device;
            std::string message;
        } dr;
        enum Attempt { kFeaturesAndLimits, kFeaturesOnly, kBare };
        for (const Attempt attempt : {kFeaturesAndLimits, kFeaturesOnly, kBare}) {
            if (attempt == kFeaturesAndLimits && !have_limits) continue;
            wgpu::DeviceDescriptor ddesc{};
            const bool with_features = attempt != kBare;
            if ((with_features && want_timing) || options.gpu_validation) ddesc.nextInChain = &toggles;
            if (have_cache) {
                cache_desc.chain.next = const_cast<WGPUChainedStruct*>(reinterpret_cast<const WGPUChainedStruct*>(ddesc.nextInChain));
                ddesc.nextInChain = reinterpret_cast<const wgpu::ChainedStruct*>(&cache_desc.chain);
            }
            if (with_features) {
                ddesc.requiredFeatureCount = required.size();
                ddesc.requiredFeatures = required.data();
            }
            if (attempt == kFeaturesAndLimits) ddesc.requiredLimits = &required_limits;
            ddesc.SetUncapturedErrorCallback(
                [](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView msg, Impl* self) {
                    if (tl_shader_worker) {  // drained by the executor thread (drain_worker_errors)
                        std::lock_guard<std::mutex> lock(self->worker_error_mu);
                        ++self->worker_error_count;
                        if (self->worker_errors.size() < 64) self->worker_errors.push_back(to_string(msg));
                        return;
                    }
                    if (self->replayed_error()) return;
                    ++self->stats.device_errors;
                    ++self->unattributed_errors;
                    self->last_unattributed_present = self->stats.present_packets;
                    self->stats.last_device_error = to_string(msg);
                    self->device_error_kinds.record(self->cur_opcode, self->stats.last_device_error);
                    if (self->stats.device_error_log.size() < 20) self->stats.device_error_log.push_back(to_string(msg));
                    if (self->options.gpu_validation)
                        self->record_validation("uncaptured", to_string(msg), self->validation_cur_packet, self->validation_cur_opcode);
                },
                this);
            ddesc.SetDeviceLostCallback(
                wgpu::CallbackMode::AllowSpontaneous,
                [](const wgpu::Device&, wgpu::DeviceLostReason reason, wgpu::StringView msg, Impl* self) {
                    if (reason == wgpu::DeviceLostReason::Destroyed) return;  // our own teardown
                    if (reason == wgpu::DeviceLostReason::FailedCreation) {
                        // A RequestDevice that failed (RequestDevice reports it too): no device was lost, and the
                        // reason of the loss being recovered from (e.g. DXGI_ERROR_DEVICE_HUNG) stays reported.
                        self->stats.last_device_error = to_string(msg);
                        return;
                    }
                    ++self->stats.device_lost;
                    ++self->stats.device_lost_events;
                    self->stats.last_device_error = to_string(msg);
                    self->stats.device_lost_message = to_string(msg);
                    self->stats.device_lost_reason = reason == wgpu::DeviceLostReason::Unknown           ? "unknown"
                                                     : reason == wgpu::DeviceLostReason::FailedCreation  ? "failed_creation"
                                                     : reason == wgpu::DeviceLostReason::CallbackCancelled ? "callback_cancelled"
                                                                                                          : "other";
                    self->lost = true;
                },
                this);
            dr = DeviceResult{};
            instance.WaitAny(
                adapter_handle.RequestDevice(
                    &ddesc, wgpu::CallbackMode::WaitAnyOnly,
                    [](wgpu::RequestDeviceStatus s, wgpu::Device d, wgpu::StringView msg, DeviceResult* out) {
                        if (s == wgpu::RequestDeviceStatus::Success) out->device = std::move(d);
                        else out->message = to_string(msg);
                    },
                    &dr),
                kWaitForever);
            if (dr.device) {
                negotiated_limits_applied = attempt == kFeaturesAndLimits;
                stats.limits_raised = negotiated_limits_applied;
                if (attempt == kBare) {  // the features were dropped with the request
                    features = DeviceFeatures{};
                    required.clear();
                    want_worker_sync = false;
                }
                break;
            }
        }
        if (!dr.device) {
            *status = CreateStatus::Failed;
            *error = "RequestDevice failed: " + dr.message;
            return false;
        }
        device = dr.device;
        stats.blob_cache_on_device = have_cache;
        queue = device.GetQueue();
        if (want_worker_sync && !shader_workers.running()) {
            const unsigned n = shader_worker_count(std::thread::hardware_concurrency(), std::getenv("PG6_SHADER_WORKERS"));
            if (n) shader_workers.start(n);
        }
        // A rebuilt device without the feature keeps the (idle) threads but compiles on this thread again.
        use_shader_workers = want_worker_sync && shader_workers.running();
        stats.shader_workers = use_shader_workers ? shader_workers.size() : 0;
        wgpu::Limits limits{};
        if (device.GetLimits(&limits) == wgpu::Status::Success) {
            if (limits.maxComputeWorkgroupsPerDimension >= 1) max_workgroups_per_dim = limits.maxComputeWorkgroupsPerDimension;
            max_uniform_binding = limits.maxUniformBufferBindingSize;
            max_storage_binding = limits.maxStorageBufferBindingSize;
            if (limits.minStorageBufferOffsetAlignment >= 4) storage_offset_align = limits.minStorageBufferOffsetAlignment;
            stage_limits.uniform_buffers = limits.maxUniformBuffersPerShaderStage;
            stage_limits.storage_buffers = limits.maxStorageBuffersPerShaderStage;
            stage_limits.sampled_textures = limits.maxSampledTexturesPerShaderStage;
            stage_limits.samplers = limits.maxSamplersPerShaderStage;
            stage_limits.storage_textures = limits.maxStorageTexturesPerShaderStage;
            stats.limit_uniform_buffers_per_stage = stage_limits.uniform_buffers;
            stats.limit_storage_buffers_per_stage = stage_limits.storage_buffers;
            stats.limit_sampled_textures_per_stage = stage_limits.sampled_textures;
            stats.limit_samplers_per_stage = stage_limits.samplers;
            stats.limit_storage_textures_per_stage = stage_limits.storage_textures;
            // The adapter's own per-stage maxima (requested above where they exceed the defaults): a
            // layout over these cannot be raised into range, only fitted to the WGSL.
            std::fprintf(stderr,
                         "[native_exec] per-stage limits (adapter / device): uniform buffers %u / %u, storage buffers "
                         "%u / %u, sampled textures %u / %u, samplers %u / %u, storage textures %u / %u\n",
                         adapter_limits.maxUniformBuffersPerShaderStage, limits.maxUniformBuffersPerShaderStage,
                         adapter_limits.maxStorageBuffersPerShaderStage, limits.maxStorageBuffersPerShaderStage,
                         adapter_limits.maxSampledTexturesPerShaderStage, limits.maxSampledTexturesPerShaderStage,
                         adapter_limits.maxSamplersPerShaderStage, limits.maxSamplersPerShaderStage,
                         adapter_limits.maxStorageTexturesPerShaderStage, limits.maxStorageTexturesPerShaderStage);
            std::fprintf(stderr,
                         "[native_exec] texture limits (adapter / device): 1D %u / %u, 2D %u / %u, 3D %u / %u, array layers %u / %u\n",
                         adapter_limits.maxTextureDimension1D, limits.maxTextureDimension1D,
                         adapter_limits.maxTextureDimension2D, limits.maxTextureDimension2D,
                         adapter_limits.maxTextureDimension3D, limits.maxTextureDimension3D,
                         adapter_limits.maxTextureArrayLayers, limits.maxTextureArrayLayers);
            std::fprintf(stderr,
                         "[native_exec] per-pass limits (adapter / device): color attachments %u / %u, color bytes per sample "
                         "%u / %u, bind groups %u / %u, inter-stage variables %u / %u, vertex buffers %u / %u, vertex attributes %u / %u\n",
                         adapter_limits.maxColorAttachments, limits.maxColorAttachments,
                         adapter_limits.maxColorAttachmentBytesPerSample, limits.maxColorAttachmentBytesPerSample,
                         adapter_limits.maxBindGroups, limits.maxBindGroups,
                         adapter_limits.maxInterStageShaderVariables, limits.maxInterStageShaderVariables,
                         adapter_limits.maxVertexBuffers, limits.maxVertexBuffers,
                         adapter_limits.maxVertexAttributes, limits.maxVertexAttributes);
        }
        if (!surface) create_offscreen();
        if (options.gpu_timing) setup_timers(adapter_handle.HasFeature(wgpu::FeatureName::TimestampQuery));
        stall_attach();
        *status = CreateStatus::Ok;
        return true;
    }

    void setup_timers(bool adapter_has_feature) {
        time_table = options.gpu_time ? options.gpu_time : &d3d12_guest::gpu_time_table();
        stats.timer_supported = features.timestamp_query;
        stats.timer_split_supported = features.timestamp_inside_passes;
        if (options.gpu_time_per_dispatch) {
            time_table->set_per_dispatch(true);
            std::fprintf(stderr, "[native] gpu_time_per_dispatch: passes are split around every dispatch / draw batch to time "
                                 "single shaders; this is slow, for diagnosis only\n");
        }
        if (options.gpu_time_split && !features.timestamp_inside_passes)
            std::fprintf(stderr, "[native] gpu_time_split: the adapter lacks timestamp-query-inside-passes; passes are timed whole\n");
        if (!adapter_has_feature) {
            time_table->set_support(d3d12_guest::GpuTimeTable::Support::Unavailable, "adapter lacks timestamp-query");
            return;
        }
        const size_t timer_max_passes = options.gpu_time_per_dispatch ? kTimerMaxPassesPerDispatch : kTimerMaxPasses;
        time_ring = std::make_unique<d3d12_guest::GpuTimeRing>(kTimerSlots, timer_max_passes);
        for (size_t i = 0; i < kTimerSlots; ++i) {
            TimerSlot slot;
            wgpu::QuerySetDescriptor qd{};
            qd.type = wgpu::QueryType::Timestamp;
            qd.count = static_cast<uint32_t>(timer_max_passes * 2);
            slot.queries = device.CreateQuerySet(&qd);
            wgpu::BufferDescriptor rb{};
            rb.size = timer_max_passes * 2 * 8;
            rb.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
            slot.resolve = device.CreateBuffer(&rb);
            wgpu::BufferDescriptor sb{};
            sb.size = rb.size;
            sb.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            slot.staging = device.CreateBuffer(&sb);
            timer_slots.push_back(std::move(slot));
        }
    }

    void create_offscreen() {
        wgpu::TextureDescriptor td{};
        td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc |
                   wgpu::TextureUsage::TextureBinding;
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {swap_width, swap_height, 1};
        td.format = swap_format;
        offscreen = device.CreateTexture(&td);
    }

    // Fifo makes GetCurrentTexture block for the vertical blank (and far longer behind a busy compositor):
    // the guest's frame pacing is its own, so auto prefers Mailbox (no tearing), then Immediate; Fifo is the
    // always-supported fallback. --present-mode forces one (validated against the surface, falls back with a
    // log line). Rendering is unchanged, only when a frame reaches the screen.
    wgpu::PresentMode pick_present_mode() {
        if (!present_mode_known) {
            present_mode_known = true;
            uint8_t mask = 0;
            wgpu::SurfaceCapabilities caps{};
            if (surface.GetCapabilities(adapter_handle, &caps) == wgpu::Status::Success) {
                for (size_t i = 0; i < caps.presentModeCount; ++i) {
                    if (caps.presentModes[i] == wgpu::PresentMode::Fifo) mask |= kModeFifo;
                    if (caps.presentModes[i] == wgpu::PresentMode::Mailbox) mask |= kModeMailbox;
                    if (caps.presentModes[i] == wgpu::PresentMode::Immediate) mask |= kModeImmediate;
                }
            }
            const PresentSelection sel = select_present_mode(options.present_mode, mask);
            if (!sel.note.empty()) std::fprintf(stderr, "[native_exec] %s\n", sel.note.c_str());
            present_mode_name = present_choice_name(sel.actual);
            present_mode = sel.actual == PresentChoice::Mailbox ? wgpu::PresentMode::Mailbox
                         : sel.actual == PresentChoice::Immediate ? wgpu::PresentMode::Immediate
                                                                  : wgpu::PresentMode::Fifo;
            std::fprintf(stderr, "[native_exec] present mode: %s (requested %s)\n", present_mode_name.c_str(),
                         present_choice_name(options.present_mode));
        }
        return present_mode;
    }
    std::string present_mode_name;
    uint64_t cap_anchor_ns = 0;
    // --max-fps: sleep (then yield-spin the last 0.5 ms) until the next present is due.
    void apply_frame_cap() {
        if (options.max_fps == 0) return;
        const uint64_t now = now_ns();
        const uint64_t wait = frame_cap_wait_ns(options.max_fps, cap_anchor_ns, now);
        if (wait > 600000ull) std::this_thread::sleep_for(std::chrono::nanoseconds(wait - 500000ull));
        while (now_ns() < now + wait) std::this_thread::yield();
        cap_anchor_ns = frame_cap_next_anchor(options.max_fps, cap_anchor_ns, now_ns());
    }
    bool present_mode_known = false;
    wgpu::PresentMode present_mode = wgpu::PresentMode::Fifo;

    void configure_surface(uint32_t w, uint32_t h) {
        wgpu::SurfaceConfiguration cfg{};
        cfg.device = device;
        cfg.format = swap_format;
        cfg.usage = wgpu::TextureUsage::RenderAttachment;
        cfg.usage |= wgpu::TextureUsage::CopySrc;  // F12 / --screenshot-at read the stream image back (also the digest / probe)
        cfg.width = w;
        cfg.height = h;
        cfg.alphaMode = wgpu::CompositeAlphaMode::Opaque;  // the worker's DEFAULT_ALPHA_MODE
        cfg.presentMode = pick_present_mode();
        surface.Configure(&cfg);
        swap_width = w;
        swap_height = h;
        if (!options.fixed_stream_size) {
            stream_w = w;
            stream_h = h;
        }
        surface_configured = true;
        surface_state.on_configured(w, h);
        ++stats.surface_configures;
    }

    // Normal play presents straight to the swapchain (no extra full-frame copy). Only while the F3 overlay or the
    // stop banner is active does the frame go through the intermediate texture, so the last frame survives the
    // present and can be redrawn with the overlay / banner after the guest stopped (overlay_needs_intermediate).
    bool blit_active() const {
        return stream_format != swap_format || stream_w != swap_width || stream_h != swap_height ||
               overlay_needs_intermediate(window != nullptr, overlay_on, !ov_banner.empty());
    }

    // ---- stats overlay (overlay_model.h): drawn after every copy of the guest's frame, never read back ----
    bool overlay_on = false;
    bool overlay_dirty = false;
    bool have_last_frame = false;  // the intermediate texture holds the last presented stream image
    OverlayHistory ov_hist;
    uint64_t ov_last_present_ns = 0, ov_last_draws = 0, ov_redraw_ns = 0, ov_gpu_sample_ns = 0, ov_snapshot_ns = 0;
    uint64_t ov_gpu_frames = 0, ov_gpu_total_ns = 0;
    double ov_gpu_ms = -1;
    int64_t ov_underruns = -1;
    std::string ov_fault;
    std::string ov_banner;  // the stop message, drawn even with the stats overlay off
    wgpu::Texture ov_tex;
    wgpu::TextureView ov_view;
    uint32_t ov_tex_w = 0, ov_tex_h = 0;
    wgpu::Sampler ov_sampler;
    wgpu::RenderPipeline ov_pipeline;
    wgpu::TextureFormat ov_pipeline_format = wgpu::TextureFormat::Undefined;
    wgpu::BindGroup ov_bg;

    OverlayStatus overlay_status() {
        OverlayStatus s;
        const uint64_t now = now_ns();
        const size_t n = 30;
        s.frame_ms = ov_hist.avg_ms(n);
        const bool recent = ov_last_present_ns && now - ov_last_present_ns < 500000000ull && s.frame_ms > 0;
        s.fps = recent ? 1000.0 / s.frame_ms : 0.0;
        s.draws_per_frame = ov_hist.avg_draws(n);
        if (time_table && now - ov_gpu_sample_ns >= 250000000ull) {
            ov_gpu_sample_ns = now;
            uint64_t fr = 0, ns = 0;
            time_table->measured_totals(&fr, &ns);
            if (fr > ov_gpu_frames) ov_gpu_ms = static_cast<double>(ns - ov_gpu_total_ns) / static_cast<double>(fr - ov_gpu_frames) / 1e6;
            ov_gpu_frames = fr;
            ov_gpu_total_ns = ns;
        }
        s.gpu_ms = ov_gpu_ms;
        s.audio_underruns = ov_underruns;
        s.present_mode = present_mode_name;
        if (gpu::present_pacer().honor_interval()) s.present_mode += " HONOR";
        s.fault = ov_fault;
        s.banner = ov_banner;
        s.show_stats = overlay_on;
        return s;
    }

    // Draws the box on top of the canvas (load, alpha blend). Nothing here touches the guest's frame.
    void encode_overlay(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view) {
        const OverlayBitmap bm = render_overlay(overlay_status(), ov_hist);
        if (!ov_tex || ov_tex_w != bm.w || ov_tex_h != bm.h) {
            wgpu::TextureDescriptor td{};
            td.label = {"playgta6-overlay", WGPU_STRLEN};
            td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
            td.dimension = wgpu::TextureDimension::e2D;
            td.size = {bm.w, bm.h, 1};
            td.format = wgpu::TextureFormat::RGBA8Unorm;
            ov_tex = device.CreateTexture(&td);
            ov_view = ov_tex.CreateView();
            ov_tex_w = bm.w;
            ov_tex_h = bm.h;
            ov_bg = nullptr;
        }
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = ov_tex;
        wgpu::TexelCopyBufferLayout layout{};
        layout.bytesPerRow = bm.w * 4;
        layout.rowsPerImage = bm.h;
        const wgpu::Extent3D size{bm.w, bm.h, 1};
        queue.WriteTexture(&dst, bm.rgba.data(), bm.rgba.size(), &layout, &size);
        if (!blit_module) {
            wgpu::ShaderSourceWGSL wgsl{};
            wgsl.code = {kBlitWgsl, WGPU_STRLEN};
            wgpu::ShaderModuleDescriptor md{};
            md.nextInChain = &wgsl;
            md.label = {"playgta6-swapchain-blit-wgsl", WGPU_STRLEN};
            blit_module = device.CreateShaderModule(&md);
        }
        if (!ov_sampler) {
            wgpu::SamplerDescriptor sd{};
            sd.magFilter = wgpu::FilterMode::Nearest;
            sd.minFilter = wgpu::FilterMode::Nearest;
            ov_sampler = device.CreateSampler(&sd);
        }
        if (!ov_pipeline || ov_pipeline_format != swap_format) {
            wgpu::BlendState blend{};  // premultiplied source: One / OneMinusSrcAlpha
            blend.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha};
            blend.alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha};
            wgpu::ColorTargetState ct{};
            ct.format = swap_format;
            ct.blend = &blend;
            wgpu::FragmentState fs{};
            fs.module = blit_module;
            fs.entryPoint = {"fs_main", 7};
            fs.targetCount = 1;
            fs.targets = &ct;
            wgpu::RenderPipelineDescriptor rd{};
            rd.label = {"playgta6-overlay-pipeline", WGPU_STRLEN};
            rd.vertex.module = blit_module;
            rd.vertex.entryPoint = {"vs_main", 7};
            rd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
            rd.primitive.cullMode = wgpu::CullMode::None;
            rd.fragment = &fs;
            ov_pipeline = device.CreateRenderPipeline(&rd);
            ov_pipeline_format = swap_format;
            ov_bg = nullptr;
        }
        if (!ov_bg) {
            wgpu::BindGroupEntry e[2]{};
            e[0].binding = 0;
            e[0].textureView = ov_view;
            e[1].binding = 1;
            e[1].sampler = ov_sampler;
            wgpu::BindGroupDescriptor bd{};
            bd.label = {"playgta6-overlay-bg", WGPU_STRLEN};
            bd.layout = ov_pipeline.GetBindGroupLayout(0);
            bd.entryCount = 2;
            bd.entries = e;
            ov_bg = device.CreateBindGroup(&bd);
        }
        const uint32_t scale = overlay_scale(swap_height);
        const uint32_t vw = std::min(bm.w * scale, swap_width), vh = std::min(bm.h * scale, swap_height);
        if (!vw || !vh) return;
        wgpu::RenderPassColorAttachment a{};
        a.view = canvas_view;
        a.loadOp = wgpu::LoadOp::Load;
        a.storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDescriptor rp{};
        rp.label = {"playgta6-overlay-pass", WGPU_STRLEN};
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &a;
        wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
        pass.SetViewport(0.0f, 0.0f, static_cast<float>(bm.w * scale), static_cast<float>(bm.h * scale), 0.0f, 1.0f);
        pass.SetScissorRect(0, 0, vw, vh);
        pass.SetPipeline(ov_pipeline);
        pass.SetBindGroup(0, ov_bg);
        pass.Draw(3);
        pass.End();
        ++stats.overlay_frames;
    }

    // poll(): with the guest not presenting (stopped on a fault, loading) the last frame is redrawn from the
    // intermediate texture when the overlay was toggled, the fault text changed, or every 250 ms for a resize.
    void overlay_idle_redraw() {
        if (!window || !surface || lost || fatal || show_spec || frame_target) return;
        // No frozen frame (the guest stopped after a direct present, banner switched on late): the banner is drawn
        // on a dark canvas instead.
        const bool frozen = have_last_frame && intermediate;
        if (!frozen && ov_banner.empty()) return;
        const uint64_t now = now_ns();
        const bool due = overlay_dirty || ((overlay_on || !ov_banner.empty()) && now - ov_last_present_ns > 250000000ull &&
                                           now - ov_redraw_ns > 250000000ull);
        if (!due) return;
        overlay_dirty = false;
        ov_redraw_ns = now;
        FrameTarget t;
        if (!acquire_canvas(&t)) return;
        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        if (frozen) {
            encode_blit(enc, t.canvas_view);
        } else {
            wgpu::RenderPassColorAttachment a{};
            a.view = t.canvas_view;
            a.loadOp = wgpu::LoadOp::Clear;
            a.storeOp = wgpu::StoreOp::Store;
            a.clearValue = {0.04, 0.04, 0.05, 1.0};
            wgpu::RenderPassDescriptor rp{};
            rp.colorAttachmentCount = 1;
            rp.colorAttachments = &a;
            enc.BeginRenderPass(&rp).End();
        }
        if (overlay_on || !ov_banner.empty()) encode_overlay(enc, t.canvas_view);
        wgpu::CommandBuffer cb = enc.Finish();
        queue.Submit(1, &cb);
        pending_queue_write_bytes = 0;
        surface.Present();
    }

    void ensure_intermediate() {
        if (intermediate && intermediate_format == stream_format && intermediate_w == stream_w &&
            intermediate_h == stream_h)
            return;
        if (intermediate) intermediate.Destroy();  // before the new allocation, like the worker (no VRAM leak)
        have_last_frame = false;
        blit_bind_group = nullptr;
        wgpu::TextureDescriptor td{};
        td.label = {"playgta6-swapchain-intermediate", WGPU_STRLEN};
        td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding |
                   wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {stream_w, stream_h, 1};
        td.format = stream_format;
        intermediate = device.CreateTexture(&td);
        intermediate_view = intermediate.CreateView();
        intermediate_format = stream_format;
        intermediate_w = stream_w;
        intermediate_h = stream_h;
    }

    // WgpuSwapchain._ensureBlitPipeline / _ensureBlitBindGroup / blitToCanvasIfNeeded: a fullscreen
    // triangle sampling the intermediate texture into the canvas, inside the letterbox viewport.
    void encode_blit(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view) {
        if (!blit_module) {
            wgpu::ShaderSourceWGSL wgsl{};
            wgsl.code = {kBlitWgsl, WGPU_STRLEN};
            wgpu::ShaderModuleDescriptor md{};
            md.nextInChain = &wgsl;
            md.label = {"playgta6-swapchain-blit-wgsl", WGPU_STRLEN};
            blit_module = device.CreateShaderModule(&md);
            wgpu::SamplerDescriptor sd{};
            sd.magFilter = wgpu::FilterMode::Linear;
            sd.minFilter = wgpu::FilterMode::Linear;
            sd.addressModeU = wgpu::AddressMode::ClampToEdge;
            sd.addressModeV = wgpu::AddressMode::ClampToEdge;
            blit_sampler = device.CreateSampler(&sd);
        }
        if (!blit_pipeline || blit_pipeline_format != swap_format) {
            wgpu::ColorTargetState ct{};
            ct.format = swap_format;
            wgpu::FragmentState fs{};
            fs.module = blit_module;
            fs.entryPoint = {"fs_main", 7};
            fs.targetCount = 1;
            fs.targets = &ct;
            wgpu::RenderPipelineDescriptor rd{};
            rd.label = {"playgta6-swapchain-blit-pipeline", WGPU_STRLEN};
            rd.vertex.module = blit_module;
            rd.vertex.entryPoint = {"vs_main", 7};
            rd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
            rd.primitive.cullMode = wgpu::CullMode::None;
            rd.fragment = &fs;
            blit_pipeline = device.CreateRenderPipeline(&rd);
            blit_pipeline_format = swap_format;
            blit_bind_group = nullptr;
        }
        if (!blit_bind_group) {
            wgpu::BindGroupEntry e[2]{};
            e[0].binding = 0;
            e[0].textureView = intermediate_view;
            e[1].binding = 1;
            e[1].sampler = blit_sampler;
            wgpu::BindGroupDescriptor bd{};
            bd.label = {"playgta6-swapchain-blit-bg", WGPU_STRLEN};
            bd.layout = blit_pipeline.GetBindGroupLayout(0);
            bd.entryCount = 2;
            bd.entries = e;
            blit_bind_group = device.CreateBindGroup(&bd);
        }
        wgpu::RenderPassColorAttachment a{};
        a.view = canvas_view;
        a.loadOp = wgpu::LoadOp::Clear;
        a.storeOp = wgpu::StoreOp::Store;
        a.clearValue = {0, 0, 0, 1};
        wgpu::RenderPassDescriptor rp{};
        rp.label = {"playgta6-swapchain-blit-pass", WGPU_STRLEN};
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &a;
        wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
        // With a window the rect is the window's own (DPI-aware) present rect, headless the plain letterbox.
        const PresentRect r = window ? window->present_rect(stream_w, stream_h)
                                     : letterbox_rect(stream_w, stream_h, swap_width, swap_height);
        if (r.w && r.h) {
            pass.SetViewport(static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.w),
                             static_cast<float>(r.h), 0.0f, 1.0f);
            pass.SetPipeline(blit_pipeline);
            pass.SetBindGroup(0, blit_bind_group);
            pass.Draw(3);
        }
        pass.End();
        ++stats.blit_frames;
    }

    // ---- --show-target: present any render target / texture instead of the swapchain image ----
    // Read-only: the frame is encoded and the digest copy taken exactly as without it; afterwards one more
    // pass draws the chosen texture over the canvas (letterboxed, black bars). The guest's frame is unchanged.
    std::optional<ShowTargetSpec> show_spec;        // --show-target / set_show_target
    std::vector<PassTarget> frame_passes;           // the render passes encoded for the presented frame
    uint32_t frame_pass_count = 0;
    std::vector<TargetRef> show_candidates;         // the hotkey cycle list (render targets of the last frame)
    bool show_manual = false;                       // a hotkey took over from the selector
    std::optional<TargetRef> show_manual_target;    // nullopt = off (swapchain)
    int64_t show_manual_layer = -1, show_manual_mip = -1;
    std::optional<TargetRef> show_last;             // what the last present showed
    ShowTexture show_last_tex;
    ShowSubresource show_last_sub;
    std::string show_label;                         // title overlay text of the last present ("" = nothing shown)
    wgpu::RenderPipeline show_pipe[2];
    wgpu::BindGroupLayout show_bgl[2];
    wgpu::Buffer show_ub;
    wgpu::TextureFormat show_pipe_format = wgpu::TextureFormat::Undefined;

    bool ensure_show_pipeline(bool ms) {
        if (show_pipe_format != swap_format) {
            show_pipe[0] = show_pipe[1] = nullptr;
            show_bgl[0] = show_bgl[1] = nullptr;
            show_pipe_format = swap_format;
        }
        if (show_pipe[ms]) return true;
        build_show_pipeline(ms, swap_format, &show_pipe[ms], &show_bgl[ms]);
        if (!show_ub) {
            wgpu::BufferDescriptor bd{};
            bd.size = 48;
            bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            show_ub = device.CreateBuffer(&bd);
        }
        return static_cast<bool>(show_pipe[ms]);
    }

    // The display pipeline (show_target_wgsl) for a colour target of format fmt.
    void build_show_pipeline(bool ms, wgpu::TextureFormat fmt, wgpu::RenderPipeline* pipe, wgpu::BindGroupLayout* bgl,
                             bool volume = false) {
        const std::string code = show_target_wgsl(ms, volume);
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {code.data(), code.size()};
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        md.label = {"playgta6-show-target-wgsl", WGPU_STRLEN};
        wgpu::ShaderModule mod = device.CreateShaderModule(&md);
        wgpu::BindGroupLayoutEntry le[2]{};
        le[0].binding = 0;
        le[0].visibility = wgpu::ShaderStage::Fragment;
        le[0].texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
        le[0].texture.viewDimension = volume ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
        le[0].texture.multisampled = ms;
        le[1].binding = 1;
        le[1].visibility = wgpu::ShaderStage::Fragment;
        le[1].buffer.type = wgpu::BufferBindingType::Uniform;
        le[1].buffer.minBindingSize = 48;
        wgpu::BindGroupLayoutDescriptor bgd{};
        bgd.entryCount = 2;
        bgd.entries = le;
        *bgl = device.CreateBindGroupLayout(&bgd);
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = bgl;
        wgpu::ColorTargetState ct{};
        ct.format = fmt;
        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = "fs";
        fs.targetCount = 1;
        fs.targets = &ct;
        wgpu::RenderPipelineDescriptor rd{};
        rd.label = {"playgta6-show-target-pipeline", WGPU_STRLEN};
        rd.layout = device.CreatePipelineLayout(&pld);
        rd.vertex.module = mod;
        rd.vertex.entryPoint = "vs";
        rd.fragment = &fs;
        *pipe = device.CreateRenderPipeline(&rd);
    }

    // The title bar: the host's title + what --show-target shows + the screenshot notice.
    std::string window_title() const {
        std::string t = show_target_title(last_title.empty() ? options.title : last_title, show_label);
        return shot_title_until_ns ? t + " | screenshot saved" : t;
    }

    void set_show_label(const std::string& label) {
        if (label == show_label) return;
        show_label = label;
        if (window) window->set_title(window_title());
    }

    // True when the chosen target was drawn into the canvas.
    bool encode_show_target(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view) {
        show_candidates = playgta6::gpu::native_exec::show_target_candidates(frame_passes);
        ShowTargetSpec spec = *show_spec;
        TargetResolution res;
        if (show_manual) {
            spec.layer = show_manual_layer;
            spec.mip = show_manual_mip;
            if (show_manual_target) res.target = show_manual_target;
            else res.reason = "off";
        } else {
            res = resolve_show_target(spec, frame_passes);
        }
        show_last.reset();
        if (!res.target) {
            const bool quiet = res.reason == "off" || spec.kind == ShowTargetSpec::Kind::Cycle;
            if (!quiet) ++stats.show_target_unavailable;
            set_show_label(quiet ? std::string() : "unavailable: " + res.reason);
            return false;
        }
        const TargetRef ref = *res.target;
        auto fail = [&](const std::string& why) {
            ++stats.show_target_unavailable;
            set_show_label("tex " + std::to_string(ref.id) + (ref.depth ? " depth" : "") + ": " + why);
            return false;
        };
        auto tit = textures.find(ref.id);
        if (tit == textures.end()) return fail("no such texture (not created or destroyed)");
        TextureEntry& t = tit->second;
        ShowTexture st;
        st.format = t.geom.format;
        st.dimension = t.geom.dimension;
        st.usage = t.usage;
        st.sample_count = t.sample_count;
        st.width = t.geom.width;
        st.height = t.geom.height;
        st.layers = t.geom.depth_or_layers;
        st.mips = t.geom.mips;
        if (t.bc3d_fallback) st.dimension = 2;
        const std::string why = show_target_unsupported(st, ref.depth);
        if (!why.empty()) return fail("cannot be shown: " + why);
        const ShowSubresource sub = show_target_subresource(spec, ref, st);
        wgpu::TextureViewDescriptor vd{};
        vd.dimension = wgpu::TextureViewDimension::e2D;
        vd.baseMipLevel = sub.mip;
        vd.mipLevelCount = 1;
        vd.baseArrayLayer = sub.layer;
        vd.arrayLayerCount = 1;
        wgpu::TextureView view;
        if (ref.depth) {
            if (!depth_twin(ref.id, t, DepthRead::TwinF32)) return fail("depth twin could not be created");
            refresh_depth_twins(enc);
            vd.format = wgpu::TextureFormat::R32Float;
            view = t.twins[static_cast<size_t>(DepthRead::TwinF32)].tex.CreateView(&vd);
        } else {
            view = t.texture.CreateView(&vd);
        }
        const bool ms = t.sample_count > 1 && !ref.depth;
        if (!view || !ensure_show_pipeline(ms)) return fail("display pipeline unavailable");
        const uint32_t mw = show_target_mip_extent(st.width, sub.mip), mh = show_target_mip_extent(st.height, sub.mip);
        const PresentRect r = window ? window->present_rect(mw, mh) : letterbox_rect(mw, mh, swap_width, swap_height);
        if (!r.w || !r.h) return false;  // minimized
        const float u[8] = {static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.w),
                            static_cast<float>(r.h), static_cast<float>(mw), static_cast<float>(mh), spec.lo, spec.hi};
        uint32_t ubits[12] = {};
        std::memcpy(ubits, u, sizeof u);
        ubits[8] = ref.depth ? 1u : 0u;
        queue.WriteBuffer(show_ub, 0, ubits, sizeof ubits);
        wgpu::BindGroupEntry be[2]{};
        be[0].binding = 0;
        be[0].textureView = view;
        be[1].binding = 1;
        be[1].buffer = show_ub;
        be[1].size = 48;
        wgpu::BindGroupDescriptor bd{};
        bd.layout = show_bgl[ms];
        bd.entryCount = 2;
        bd.entries = be;
        wgpu::BindGroup group = device.CreateBindGroup(&bd);
        wgpu::RenderPassColorAttachment a{};
        a.view = canvas_view;
        a.loadOp = wgpu::LoadOp::Clear;
        a.storeOp = wgpu::StoreOp::Store;
        a.clearValue = {0, 0, 0, 1};
        wgpu::RenderPassDescriptor rp{};
        rp.label = {"playgta6-show-target-pass", WGPU_STRLEN};
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &a;
        wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
        pass.SetViewport(static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.w),
                         static_cast<float>(r.h), 0.0f, 1.0f);
        pass.SetPipeline(show_pipe[ms]);
        pass.SetBindGroup(0, group);
        pass.Draw(3);
        pass.End();
        ++stats.show_target_frames;
        TargetRef shown = ref;
        shown.mip = sub.mip;
        shown.layer = sub.layer;
        show_last = shown;
        show_last_tex = st;
        show_last_sub = sub;
        set_show_label(playgta6::gpu::native_exec::show_target_label(ref, st, sub, spec));
        return true;
    }

    // F7 / F8 / F9 / F10 (show_target_model.h kHotkey*): the first one takes over from the selector.
    void show_hotkeys(uint32_t bits) {
        if (!show_spec || !bits) return;
        if (!show_manual) {
            show_manual = true;
            show_manual_target = show_last;
            show_manual_layer = show_manual_mip = -1;
        }
        if (bits & (kHotkeyPrev | kHotkeyNext)) {
            show_manual_target = show_target_cycle(show_candidates, show_manual_target, (bits & kHotkeyNext) != 0);
            show_manual_layer = show_manual_mip = -1;
        }
        if (show_last) {
            if (bits & kHotkeyMip) show_manual_mip = show_target_step(show_last_sub.mip, show_last_tex.mips);
            if (bits & kHotkeyLayer) show_manual_layer = show_target_step(show_last_sub.layer, show_last_tex.layers);
        }
    }

    // ---- --dump-targets-at: every render / storage target of a frame as PNG + value stats (target_dump_model.h) ----
    // Read-only like --show-target: after the frame (and the digest / screenshot copies) each target is drawn raw
    // into an rgba16float copy that is read back; the guest's resources and passes are untouched.
    struct DumpCounters {
        uint64_t draws = 0, draws_skipped = 0, dispatches = 0, dispatches_skipped = 0, failed = 0, pending = 0,
                 over_limit = 0, scope = 0;
    };
    DumpCounters dump_counters_now() const {
        DumpCounters c;
        c.draws = stats.draws;
        c.draws_skipped = stats.draws_skipped;
        c.dispatches = stats.dispatches;
        c.dispatches_skipped = stats.dispatches_skipped;
        c.failed = stats.pipeline_failed_skips;
        c.pending = stats.pipeline_pending_skips;
        c.over_limit = stats.over_limit_binds_skipped;
        c.scope = stats.skip_usage_rw_buffer + stats.skip_usage_rw_texture + stats.skip_usage_alias_buffer +
                  stats.skip_usage_alias_texture;
        return c;
    }
    struct DumpPass {
        bool swapchain = false;          // a colour attachment was the swapchain image
        std::vector<TargetRef> colors;   // texture colour attachments, slot order (slot kept in .layer's sibling)
        std::vector<uint32_t> slots;
        std::optional<TargetRef> depth;
        std::string depth_ops;           // the depth-stencil attachment's load / store / clear / read-only state
        DumpCounters at;                 // counters when the pass began
        bool same_targets(const DumpPass& o) const {
            auto same = [](const TargetRef& a, const TargetRef& b) { return a == b && a.mip == b.mip && a.layer == b.layer; };
            if (colors.size() != o.colors.size() || slots != o.slots || depth.has_value() != o.depth.has_value()) return false;
            for (size_t i = 0; i < colors.size(); ++i)
                if (!same(colors[i], o.colors[i])) return false;
            return !depth || same(*depth, *o.depth);
        }
    };
    std::vector<DumpPass> dump_passes;   // the render passes of the frame being dumped
    struct DumpStorage {
        const void* res = nullptr;
        uint32_t mip = 0, layer = 0;
        uint32_t after_pass = 0;  // the number of render passes begun before the first dispatch that wrote it
    };
    std::vector<DumpStorage> dump_storage;  // storage textures written by the frame's dispatches
    // Targets reused later in the frame end up holding the last writer's values, so the end-of-frame copies alone
    // cannot show what an earlier stage produced: each run of passes drawing to the same attachments is also
    // copied when it ends (the next pass draws elsewhere), with the storage textures written since the last run end.
    struct DumpJob;
    struct DumpRunEnd {
        uint32_t pass = 0;  // the run's last pass
        std::string label;
        std::shared_ptr<DumpJob> job;
    };
    std::vector<DumpRunEnd> dump_run_ends;
    std::vector<DumpStorage> dump_run_storage;  // storage written since the last run end
    DumpCounters frame_start_counters;      // the counters when the frame being built began
    wgpu::RenderPipeline dump_pipe[3];  // 2d, multisampled, 3d
    wgpu::BindGroupLayout dump_bgl[3];
    std::atomic<uint64_t> dump_saved{0}, dump_failed{0};

    bool dump_wanted_now() const {
        return !options.dump_targets_at.empty() &&
               std::binary_search(options.dump_targets_at.begin(), options.dump_targets_at.end(), frame_count);
    }

    void dump_note_pass(const BeginPassCmd& b) {
        if (!dump_wanted_now()) return;
        DumpPass d;
        for (uint32_t i = 0; i < b.color_count; ++i) {
            if (b.colors[i].swapchain) d.swapchain = true;
            if (b.colors[i].swapchain || b.colors[i].texture_id == 0) continue;
            d.colors.push_back(TargetRef{b.colors[i].texture_id, false, b.colors[i].base_mip, b.colors[i].base_layer});
            d.slots.push_back(i);
        }
        if (b.has_ds && b.ds.texture_id != 0) {
            d.depth = TargetRef{b.ds.texture_id, true, b.ds.view.base_mip_level, b.ds.view.base_array_layer};
            char buf[160];
            std::snprintf(buf, sizeof buf, "depth load %u store %u clear %g ro %u, stencil load %u store %u clear %u ro %u",
                          b.ds.depth_load_op, b.ds.depth_store_op, static_cast<double>(b.ds.depth_clear_value),
                          b.ds.depth_read_only, b.ds.stencil_load_op, b.ds.stencil_store_op, b.ds.stencil_clear_value,
                          b.ds.stencil_read_only);
            d.depth_ops = buf;
        }
        d.at = dump_counters_now();
        dump_passes.push_back(std::move(d));
    }

    // Called with no pass open once a new pass was noted: when it draws to other attachments than the pass
    // before, that run of passes ended and its targets (and the storage written since the last run end) are
    // copied now, before a later pass can overwrite them.
    void dump_note_run_end(wgpu::CommandEncoder& enc) {
        if (!dump_wanted_now() || dump_passes.size() < 2) return;
        const uint32_t p = static_cast<uint32_t>(dump_passes.size() - 2);
        const DumpPass& d = dump_passes[p];
        if (d.same_targets(dump_passes.back())) return;
        auto add = [&](const TargetRef& ref, const std::string& label, const char* kind, uint32_t slot) {
            if (dump_run_ends.size() >= 512) return;
            auto j = std::make_shared<DumpJob>();
            j->stem = "end-" + target_dump_stem(p, ref.id, kind, slot);
            encode_dump_job(enc, ref, kind, j.get());
            dump_run_ends.push_back(DumpRunEnd{p, label, std::move(j)});
        };
        for (size_t c = 0; c < d.colors.size(); ++c)
            add(d.colors[c], "colour " + std::to_string(d.slots[c]), "", d.slots[c]);
        if (d.depth) add(*d.depth, "depth", "depth", 0);
        for (const DumpStorage& s : dump_run_storage) {
            const uint32_t id = dump_tex_id(s.res);
            if (id) add(TargetRef{id, false, s.mip, s.layer}, "storage", "storage", 0);
        }
        dump_run_storage.clear();
    }

    template <class Enc>
    void dump_note_dispatch(const Enc& e) {
        if (!dump_wanted_now()) return;
        for (uint32_t g = 0; g < Enc::kBindSlots; ++g) {
            if (!(e.want_mask & (1u << g)) || !e.want[g].usage) continue;
            for (const ResUse& u : e.want[g].usage->m.uses) {
                if (!u.texture || u.kind != UseKind::StorageTexWrite) continue;
                bool seen = false;
                for (const DumpStorage& s : dump_storage)
                    seen = seen || (s.res == u.res && s.mip == u.mip_base && s.layer == u.layer_base);
                if (!seen && dump_storage.size() < 256)
                    dump_storage.push_back(DumpStorage{u.res, u.mip_base, u.layer_base,
                                                       static_cast<uint32_t>(dump_passes.size())});
                bool pending = false;
                for (const DumpStorage& s : dump_run_storage)
                    pending = pending || (s.res == u.res && s.mip == u.mip_base && s.layer == u.layer_base);
                if (!pending && dump_run_storage.size() < 64)
                    dump_run_storage.push_back(DumpStorage{u.res, u.mip_base, u.layer_base,
                                                           static_cast<uint32_t>(dump_passes.size())});
            }
        }
    }

    // What each executed draw / dispatch of a dumped frame bound: pipeline hash and the textures of its groups
    // (stream ids, "w" = written as storage). Keyed by the number of render passes begun before it.
    struct DumpWork {
        uint32_t after = 0;
        std::string text;
        uint32_t repeat = 1;
    };
    std::vector<DumpWork> dump_work;
    std::vector<std::pair<TargetRef, uint32_t>> dump_sampled;  // textures the frame's work bound (first use: passes begun)
    std::unordered_map<const void*, uint32_t> dump_tex_ids;  // texture handle -> stream id (rebuilt on a miss)

    uint32_t dump_tex_id(const void* h) {
        auto it = dump_tex_ids.find(h);
        if (it != dump_tex_ids.end()) return it->second;
        dump_tex_ids.clear();
        for (const auto& [id, t] : textures)
            if (t.texture) dump_tex_ids.emplace(t.texture.Get(), id);
        it = dump_tex_ids.find(h);
        return it != dump_tex_ids.end() ? it->second : 0;
    }

    template <class Enc>
    void dump_note_work(const Enc& e, bool dispatch, const std::string& args = {}) {
        if (!dump_wanted_now() || dump_work.size() >= 4000) return;
        uint64_t hash = 0;
        if (dispatch) {
            auto h = e.active_compute ? compute_hash.find(*e.active_compute) : compute_hash.end();
            if (h != compute_hash.end()) hash = h->second;
        } else if (e.active_pipeline) {
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it != render_pipelines.end()) hash = it->second.perf_hash;
        }
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s 0x%016llx", dispatch ? "dispatch" : "draw", static_cast<unsigned long long>(hash));
        std::string s = buf;
        if (!args.empty()) s += " " + args;  // the draw's kind and counts
        for (uint32_t g = 0; g < Enc::kBindSlots; ++g) {
            if (!(e.want_mask & (1u << g))) continue;
            const auto& u = e.want[g].usage;
            s += " g" + std::to_string(g) + "[";
            auto bit = bg_infos.find(e.want[g].group.Get());
            const std::vector<wgpu::BindGroupEntry>* ents =
                bit != bg_infos.end() && bit->second ? &bit->second->entries : u ? &u->entries : nullptr;
            if (!ents) {
                s += "?]";
                continue;
            }
            bool first = true;
            for (const wgpu::BindGroupEntry& be : *ents) {
                std::string item;
                if (be.textureView) {
                    auto mit = view_meta.find(be.textureView.Get());
                    const void* th = mit != view_meta.end() ? mit->second.tex.Get() : nullptr;
                    const uint32_t id = th ? dump_tex_id(th) : 0;
                    item = "b" + std::to_string(be.binding) + "=tex" + (id ? std::to_string(id) : std::string("?"));
                    if (id && mit != view_meta.end()) {
                        const TargetRef r{id, false, mit->second.base_mip, mit->second.base_layer};
                        bool seen = false;
                        for (const auto& [sr, sa] : dump_sampled) seen = seen || (sr.id == r.id && sr.mip == r.mip && sr.layer == r.layer);
                        if (!seen && dump_sampled.size() < 64) dump_sampled.emplace_back(r, static_cast<uint32_t>(dump_passes.size()));
                    }
                    if (u)
                        for (const ResUse& ru : u->m.uses)
                            if (ru.texture && ru.res == th && ru.kind == UseKind::StorageTexWrite) {
                                item += "w";
                                break;
                            }
                } else if (be.buffer) {
                    item = "b" + std::to_string(be.binding) + "=buf";
                } else {
                    continue;
                }
                s += (first ? "" : " ") + item;
                first = false;
            }
            s += "]";
        }
        if (!dispatch && e.active_pipeline) {
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it != render_pipelines.end() && it->second.rebuild) {
                const GpuRenderPipelineKey& k = it->second.rebuild->h.key;
                const uint8_t dfmt = e.pass_fmt.known && e.pass_fmt.depth_known ? e.pass_fmt.depth : k.depth_stencil.format;
                s += draw_state_text(k, dfmt, e.viewport ? e.viewport->data() : nullptr,
                                     e.stencil_ref ? &*e.stencil_ref : nullptr);
            } else {
                s += " | state unknown";
            }
        }
        const uint32_t after = static_cast<uint32_t>(dump_passes.size());
        if (!dump_work.empty() && dump_work.back().after == after && dump_work.back().text == s) {
            ++dump_work.back().repeat;
            return;
        }
        dump_work.push_back(DumpWork{after, std::move(s), 1});
    }

    struct DumpJob {
        std::string stem, desc, error;
        wgpu::Buffer buf;
        uint32_t row = 0, w = 0, h = 0;
        // An integer target copied raw (no display shader): texel layout; channels 0 = a drawn (rgba16float) job.
        uint32_t raw_channels = 0, raw_channel_bytes = 0;
        bool raw_signed = false;
    };
    struct DumpFrame {
        std::filesystem::path dir;
        uint64_t present = 0;
        std::vector<std::string> head;   // header + per-pass lines; "@<job>" marks where a job's line goes
        std::vector<DumpJob> jobs;
        std::vector<std::string> results;  // per job, filled by the writer threads
        std::mutex mu;
        size_t remaining = 0;
    };

    // Encodes the copies of every target of the frame; returns the frame (jobs with buffers to map after submit).
    std::shared_ptr<DumpFrame> encode_target_dump(wgpu::CommandEncoder& enc) {
        auto df = std::make_shared<DumpFrame>();
        df->present = frame_count;
        df->dir = dump_dir_now();
        const DumpCounters end = dump_counters_now();
        std::unordered_map<const void*, uint32_t> by_handle;
        if (!dump_storage.empty())
            for (const auto& [id, t] : textures)
                if (t.texture) by_handle.emplace(t.texture.Get(), id);
        struct Key {
            uint32_t id, mip, layer;
            bool depth;
            bool operator==(const Key& o) const { return id == o.id && mip == o.mip && layer == o.layer && depth == o.depth; }
        };
        std::vector<std::pair<Key, size_t>> done;  // target -> job index
        auto job_for = [&](const TargetRef& ref, const std::string& stem, const char* kind) -> std::string {
            const Key k{ref.id, ref.mip, ref.layer, ref.depth};
            for (const auto& [dk, ji] : done)
                if (dk == k) return "@" + std::to_string(ji);
            if (df->jobs.size() >= 128) return "not dumped (more than 128 targets)";
            const size_t ji = df->jobs.size();
            df->jobs.emplace_back();
            done.emplace_back(k, ji);
            DumpJob& j = df->jobs.back();
            j.stem = stem;
            encode_dump_job(enc, ref, kind, &j);
            return "@" + std::to_string(ji);
        };
        auto delta = [](const DumpCounters& a, const DumpCounters& b) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "draws %llu skipped %llu, dispatches %llu skipped %llu (pipeline failed %llu, pending %llu, "
                          "usage scope %llu; over-limit binds dropped %llu)",
                          (unsigned long long)(b.draws - a.draws), (unsigned long long)(b.draws_skipped - a.draws_skipped),
                          (unsigned long long)(b.dispatches - a.dispatches),
                          (unsigned long long)(b.dispatches_skipped - a.dispatches_skipped),
                          (unsigned long long)(b.failed - a.failed), (unsigned long long)(b.pending - a.pending),
                          (unsigned long long)(b.scope - a.scope), (unsigned long long)(b.over_limit - a.over_limit));
            return std::string(buf);
        };
        df->head.push_back("present " + std::to_string(frame_count) + ": " + std::to_string(dump_passes.size()) +
                           " render passes, " + std::to_string(dump_storage.size()) +
                           " storage textures written by dispatches; stream " + std::to_string(stream_w) + "x" +
                           std::to_string(stream_h));
        if (!dump_passes.empty()) df->head.push_back("before pass 0: " + delta(frame_start_counters, dump_passes[0].at));
        auto work = [&](uint32_t after) {
            for (const DumpWork& w : dump_work)
                if (w.after == after)
                    df->head.push_back("    " + w.text + (w.repeat > 1 ? " x" + std::to_string(w.repeat) : std::string()));
        };
        work(0);
        for (size_t p = 0; p < dump_passes.size(); ++p) {
            const DumpPass& d = dump_passes[p];
            const DumpCounters& next = p + 1 < dump_passes.size() ? dump_passes[p + 1].at : end;
            df->head.push_back("pass " + std::to_string(p) + (d.swapchain ? " (swapchain)" : "") + ": " + delta(d.at, next) +
                               " until the next pass");
            for (size_t c = 0; c < d.colors.size(); ++c)
                df->head.push_back("  colour " + std::to_string(d.slots[c]) + " " +
                                   job_for(d.colors[c], target_dump_stem(static_cast<uint32_t>(p), d.colors[c].id, "", d.slots[c]), ""));
            if (d.depth)
                df->head.push_back("  depth " + job_for(*d.depth, target_dump_stem(static_cast<uint32_t>(p), d.depth->id, "depth", 0), "depth"));
            if (d.depth) df->head.push_back("  " + d.depth_ops);
            for (DumpRunEnd& r : dump_run_ends) {
                if (r.pass != p || !r.job) continue;
                df->head.push_back("  at run end: " + r.label + " @" + std::to_string(df->jobs.size()));
                df->jobs.push_back(std::move(*r.job));
                r.job.reset();
            }
            work(static_cast<uint32_t>(p + 1));
        }
        for (const DumpStorage& s : dump_storage) {
            auto it = by_handle.find(s.res);
            if (it == by_handle.end()) {
                df->head.push_back("storage (after pass " + std::to_string(s.after_pass) + "): texture no longer exists");
                continue;
            }
            df->head.push_back("storage (first written after pass " + std::to_string(s.after_pass) + ") " +
                               job_for(TargetRef{it->second, false, s.mip, s.layer},
                                       target_dump_stem(s.after_pass, it->second, "storage", 0), "storage"));
        }
        for (const auto& [r, after] : dump_sampled) {
            auto tit = textures.find(r.id);
            const bool depth = tit != textures.end() && format_is_depth(tit->second.geom.format);
            TargetRef rr = r;
            rr.depth = depth;
            df->head.push_back("bound (first after pass " + std::to_string(after) + ") " +
                               job_for(rr, target_dump_stem(after, r.id, depth ? "bound-depth" : "bound", 0),
                                       depth ? "bound depth" : "bound"));
        }
        df->results.resize(df->jobs.size());
        return df;
    }

    void encode_dump_job(wgpu::CommandEncoder& enc, const TargetRef& ref, const char* kind, DumpJob* j) {
        auto tit = textures.find(ref.id);
        char desc[200];
        std::snprintf(desc, sizeof desc, "tex %u%s%s", ref.id, *kind ? " " : "", kind);
        j->desc = desc;
        if (tit == textures.end()) {
            j->error = "no such texture (destroyed)";
            return;
        }
        TextureEntry& t = tit->second;
        ShowTexture st;
        st.format = t.geom.format;
        st.dimension = t.bc3d_fallback ? 2 : t.geom.dimension;
        st.usage = t.usage;
        st.sample_count = t.sample_count;
        st.width = t.geom.width;
        st.height = t.geom.height;
        st.layers = t.geom.depth_or_layers;
        st.mips = t.geom.mips;
        ShowTargetSpec spec;
        const ShowSubresource sub = show_target_subresource(spec, ref, st);
        const uint32_t mw = show_target_mip_extent(st.width, sub.mip), mh = show_target_mip_extent(st.height, sub.mip);
        std::snprintf(desc, sizeof desc, "tex %u%s%s %s%s %ux%u mip %u/%u layer %u/%u", ref.id, *kind ? " " : "", kind,
                      format_info(st.format).name, st.sample_count > 1 ? " msaa" : "", mw, mh, sub.mip, st.mips,
                      sub.layer, st.layers);
        j->desc = desc;
        // A 3d texture (a colour LUT): its middle z slice through the texture_3d variant of the display shader.
        const bool volume = st.dimension == 2 && !t.bc3d_fallback && !ref.depth;
        ShowTexture chk = st;
        if (volume) chk.dimension = 1;
        if (!ref.depth && !volume && st.sample_count == 1 && format_valid(st.format) && format_is_integer(st.format)) {
            encode_raw_dump_job(enc, t, st.format, sub, mw, mh, j);
            return;
        }
        const std::string why = show_target_unsupported(chk, ref.depth);
        if (!why.empty()) {
            j->error = "cannot be dumped: " + why;
            return;
        }
        const uint32_t slice = volume ? show_target_mip_extent(st.layers, sub.mip) / 2 : 0;
        if (volume) j->desc += " (3d, slice z=" + std::to_string(slice) + ")";
        wgpu::TextureViewDescriptor vd{};
        vd.dimension = volume ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
        vd.baseMipLevel = sub.mip;
        vd.mipLevelCount = 1;
        vd.baseArrayLayer = volume ? 0 : sub.layer;
        vd.arrayLayerCount = 1;
        wgpu::TextureView view;
        if (ref.depth) {
            if (!depth_twin(ref.id, t, DepthRead::TwinF32)) {
                j->error = "depth twin could not be created";
                return;
            }
            refresh_depth_twins(enc);
            vd.format = wgpu::TextureFormat::R32Float;
            view = t.twins[static_cast<size_t>(DepthRead::TwinF32)].tex.CreateView(&vd);
        } else {
            view = t.texture.CreateView(&vd);
        }
        const bool ms = t.sample_count > 1 && !ref.depth;
        const size_t pk = volume ? 2 : ms ? 1 : 0;
        if (!dump_pipe[pk])
            build_show_pipeline(ms && !volume, wgpu::TextureFormat::RGBA16Float, &dump_pipe[pk], &dump_bgl[pk], volume);
        if (!view || !dump_pipe[pk]) {
            j->error = "display pipeline unavailable";
            return;
        }
        const DumpExtent ext = target_dump_extent(mw, mh, options.dump_targets_max_dim);
        wgpu::TextureDescriptor td{};
        td.size = {ext.w, ext.h, 1};
        td.format = wgpu::TextureFormat::RGBA16Float;
        td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
        wgpu::Texture out = device.CreateTexture(&td);
        const float u[8] = {0.0f, 0.0f, static_cast<float>(ext.w), static_cast<float>(ext.h),
                            static_cast<float>(mw), static_cast<float>(mh), 0.0f, 1.0f};
        uint32_t ubits[12] = {};
        std::memcpy(ubits, u, sizeof u);
        ubits[8] = ref.depth ? 1u : 0u;
        ubits[9] = 1u;  // raw
        ubits[10] = slice;
        wgpu::BufferDescriptor ubd{};
        ubd.size = 48;
        ubd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer ub = device.CreateBuffer(&ubd);
        queue.WriteBuffer(ub, 0, ubits, sizeof ubits);
        wgpu::BindGroupEntry be[2]{};
        be[0].binding = 0;
        be[0].textureView = view;
        be[1].binding = 1;
        be[1].buffer = ub;
        be[1].size = 48;
        wgpu::BindGroupDescriptor bd{};
        bd.layout = dump_bgl[pk];
        bd.entryCount = 2;
        bd.entries = be;
        wgpu::BindGroup group = device.CreateBindGroup(&bd);
        wgpu::RenderPassColorAttachment a{};
        a.view = out.CreateView();
        a.loadOp = wgpu::LoadOp::Clear;
        a.storeOp = wgpu::StoreOp::Store;
        a.clearValue = {0, 0, 0, 0};
        wgpu::RenderPassDescriptor rp{};
        rp.label = {"playgta6-dump-target-pass", WGPU_STRLEN};
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &a;
        wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
        pass.SetPipeline(dump_pipe[pk]);
        pass.SetBindGroup(0, group);
        pass.Draw(3);
        pass.End();
        j->w = ext.w;
        j->h = ext.h;
        j->row = (ext.w * 8u + 255u) & ~255u;
        wgpu::BufferDescriptor rbd{};
        rbd.size = uint64_t{j->row} * ext.h;
        rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        j->buf = device.CreateBuffer(&rbd);
        wgpu::TexelCopyTextureInfo src{};
        src.texture = out;
        wgpu::TexelCopyBufferInfo dst{};
        dst.buffer = j->buf;
        dst.layout.bytesPerRow = j->row;
        dst.layout.rowsPerImage = ext.h;
        const wgpu::Extent3D extent{ext.w, ext.h, 1};
        enc.CopyTextureToBuffer(&src, &dst, &extent);
    }

    // An integer colour / storage target (an rg32uint visibility buffer): copied texel for texel into the
    // read-back buffer, written as <stem>.bin (tight rows) with per-channel stats (uint_dump_stats).
    void encode_raw_dump_job(wgpu::CommandEncoder& enc, const TextureEntry& t, uint8_t fmt, const ShowSubresource& sub,
                             uint32_t mw, uint32_t mh, DumpJob* j) {
        const FormatInfo& fi = format_info(fmt);
        const std::string_view name = fi.name;
        const bool packed = name.find("10") != std::string_view::npos;  // rgb10a2uint: one 32-bit channel
        const uint32_t channels = packed ? 1 : name.rfind("rgba", 0) == 0 || name.rfind("bgra", 0) == 0 ? 4
                                             : name.rfind("rg", 0) == 0                                   ? 2
                                                                                                          : 1;
        if (!(t.texture.GetUsage() & wgpu::TextureUsage::CopySrc)) {
            j->error = "cannot be dumped: integer format without CopySrc usage";
            return;
        }
        j->raw_channels = channels;
        j->raw_channel_bytes = fi.bytes / channels;
        j->raw_signed = name.size() >= 4 && name.substr(name.size() - 4) == "sint";
        j->desc += " (raw)";
        j->w = mw;
        j->h = mh;
        j->row = (mw * fi.bytes + 255u) & ~255u;
        wgpu::BufferDescriptor rbd{};
        rbd.size = uint64_t{j->row} * mh;
        rbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        j->buf = device.CreateBuffer(&rbd);
        wgpu::TexelCopyTextureInfo src{};
        src.texture = t.texture;
        src.mipLevel = sub.mip;
        src.origin = {0, 0, sub.layer};
        wgpu::TexelCopyBufferInfo dst{};
        dst.buffer = j->buf;
        dst.layout.bytesPerRow = j->row;
        dst.layout.rowsPerImage = mh;
        const wgpu::Extent3D extent{mw, mh, 1};
        enc.CopyTextureToBuffer(&src, &dst, &extent);
    }

    // After queue.Submit(): maps every job; a writer thread (shot_threads, joined by wait_idle) turns each into a
    // PNG + stats line; the last one writes index.txt.
    void dump_collect(const std::shared_ptr<DumpFrame>& df) {
        std::error_code ec;
        std::filesystem::create_directories(df->dir, ec);
        df->remaining = df->jobs.size() + 1;  // + this call
        for (size_t i = 0; i < df->jobs.size(); ++i) {
            DumpJob& j = df->jobs[i];
            if (!j.buf) {
                ++dump_failed;
                df->results[i] = j.desc + ": " + j.error;
                dump_finish(df);
                continue;
            }
            struct Pending {
                Impl* self;
                std::shared_ptr<DumpFrame> df;
                size_t i;
            };
            auto* pend = new Pending{this, df, i};
            ++pending_maps;
            j.buf.MapAsync(
                wgpu::MapMode::Read, 0, uint64_t{j.row} * j.h, wgpu::CallbackMode::AllowProcessEvents,
                [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                    Impl& s = *pd->self;
                    DumpJob& jb = pd->df->jobs[pd->i];
                    if (st == wgpu::MapAsyncStatus::Success && jb.raw_channels) {
                        const size_t sz = static_cast<size_t>(uint64_t{jb.row} * jb.h);
                        const auto* mapped = static_cast<const uint8_t*>(jb.buf.GetConstMappedRange(0, sz));
                        std::vector<uint8_t> raw(mapped, mapped + sz);
                        jb.buf.Unmap();
                        jb.buf = nullptr;
                        std::lock_guard<std::mutex> lock(s.shot_mu);
                        s.shot_threads.emplace_back([&s, df = pd->df, i = pd->i, raw = std::move(raw)]() {
                            const DumpJob& j = df->jobs[i];
                            const UintDumpStats us = uint_dump_stats(raw.data(), j.row, j.w, j.h, j.raw_channels,
                                                                     j.raw_channel_bytes, j.raw_signed);
                            const size_t tight = size_t{j.w} * j.raw_channels * j.raw_channel_bytes;
                            const std::filesystem::path p = df->dir / (j.stem + ".bin");
                            std::ofstream f(p, std::ios::binary);
                            for (uint32_t y = 0; y < j.h; ++y)
                                f.write(reinterpret_cast<const char*>(raw.data() + size_t{j.row} * y),
                                        static_cast<std::streamsize>(tight));
                            const bool ok = static_cast<bool>(f);
                            ok ? ++s.dump_saved : ++s.dump_failed;
                            df->results[i] = j.desc + ": " + uint_dump_stats_text(us) + " -> " +
                                             (ok ? p.filename().string() : std::string("(write failed)"));
                            s.dump_finish(df);
                        });
                    } else if (st == wgpu::MapAsyncStatus::Success) {
                        const size_t sz = static_cast<size_t>(uint64_t{jb.row} * jb.h);
                        const auto* mapped = static_cast<const uint8_t*>(jb.buf.GetConstMappedRange(0, sz));
                        std::vector<float> px = dump_rgba16f_to_float(mapped, jb.row, jb.w, jb.h);
                        jb.buf.Unmap();
                        jb.buf = nullptr;
                        std::lock_guard<std::mutex> lock(s.shot_mu);
                        s.shot_threads.emplace_back([&s, df = pd->df, i = pd->i, px = std::move(px)]() {
                            const DumpJob& j = df->jobs[i];
                            const TargetDumpStats ts = target_dump_stats(px.data(), size_t{j.w} * j.h);
                            const std::vector<uint8_t> rgb = target_dump_rgb8(px.data(), size_t{j.w} * j.h, ts.max_rgb);
                            const std::vector<uint8_t> png = png_encode_rgb(rgb.data(), j.w, j.h);
                            const std::filesystem::path p = df->dir / (j.stem + ".png");
                            std::ofstream f(p, std::ios::binary);
                            f.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
                            const bool ok = !png.empty() && static_cast<bool>(f);
                            ok ? ++s.dump_saved : ++s.dump_failed;
                            df->results[i] = j.desc + ": " + target_dump_stats_text(ts) + " -> " +
                                             (ok ? p.filename().string() : std::string("(write failed)"));
                            s.dump_finish(df);
                        });
                    } else {
                        ++s.dump_failed;
                        pd->df->results[pd->i] = jb.desc + ": read-back map failed";
                        s.dump_finish(pd->df);
                    }
                    --s.pending_maps;
                    delete pd;
                },
                pend);
        }
        dump_finish(df);
    }

    void dump_finish(const std::shared_ptr<DumpFrame>& df) {
        {
            std::lock_guard<std::mutex> lock(df->mu);
            if (--df->remaining != 0) return;
        }
        std::string text;
        for (const std::string& line : df->head) {
            const size_t at = line.find('@');
            if (at != std::string::npos && at + 1 < line.size() && line[at + 1] >= '0' && line[at + 1] <= '9') {
                const size_t ji = std::strtoull(line.c_str() + at + 1, nullptr, 10);
                text += line.substr(0, at) + (ji < df->results.size() ? df->results[ji] : std::string("?")) + "\n";
            } else {
                text += line + "\n";
            }
        }
        std::ofstream f(df->dir / "index.txt", std::ios::binary);
        f << text;
        std::fprintf(stderr, "[native_exec] targets of present %llu dumped: %s\n%s",
                     static_cast<unsigned long long>(df->present), (df->dir / "index.txt").string().c_str(), text.c_str());
    }

    // WgpuSwapchain.configureForStreamFormat for canvas formats (#709).
    void set_swapchain_format(uint8_t code) {
        wgpu::TextureFormat f;
        if (!canvas_format_for_code(code, &f)) {
            // Not a canvas format: the canvas keeps its format and the stream renders into an intermediate
            // texture of this one, blitted on present (configureForStreamFormat's blit fallback).
            if (!is_blit_stream_format_code(code)) {
                ++stats.swapchain_format_unsupported;
                return;
            }
            stream_format = wgpu_format(code);
            return;
        }
        stream_format = f;
        if (f == swap_format) return;
        swap_format = f;
        if (surface) {
            surface_configured = false;
            surface_state.invalidate();
        } else {
            create_offscreen();
        }
    }

    // ---- device loss recovery (docs/NATIVE_EXECUTOR_DESIGN.md "Device loss") ----
    //
    // Everything the executor owns on the GPU is built from packets, so the packets that build it are the
    // recoverable state: creations and buffer / texture writes are journaled (a destroyed id's entries are
    // pruned, a rewrite of the same range replaces the old write), and after a loss the journal is
    // re-dispatched onto a fresh adapter / device / surface. Pipelines come back through the blob cache,
    // shader modules from the pack. What the GPU itself produced (render targets, compute / storage
    // output) is re-created empty and counted; the next frame writes it again. A state the journal
    // cannot rebuild (disabled, over budget, device without the old features, no device) ends the run
    // with a fault record instead.
    struct JournalEntry {
        uint16_t opcode = 0;
        uint16_t flags = 0;
        uint32_t id = 0;
        std::vector<uint8_t> payload;
        bool live = true;
        bool content = false;  // a texture write (else a creation)
    };
    // A buffer's CPU-written contents: 64 KiB pages, each from its page start to the last byte written in
    // it (the gap before a first write is zero, as in a fresh buffer). Replayed after the creations.
    static constexpr uint32_t kJournalPageBytes = 64u << 10;
    struct JournalBuffer {
        std::map<uint32_t, std::vector<uint8_t>> pages;
        uint64_t bytes = 0;
        uint16_t flags = 0;
    };
    // Per resource: how its content is written (the eviction heuristic) and its texture writes.
    struct JournalRes {
        uint64_t writes = 0;
        uint64_t frames = 0;           // distinct frames (presents) with a write
        uint64_t last_frame = ~0ull;
        uint64_t content_bytes = 0;    // journaled content (buffer pages / texture writes)
        bool dropped = false;          // content no longer journaled (budget): comes back empty
        std::vector<size_t> tex_writes;
    };
    std::vector<JournalEntry> journal;
    std::unordered_map<uint32_t, std::vector<size_t>> journal_by_id;
    std::unordered_map<uint32_t, JournalBuffer> journal_buffers;
    std::unordered_map<uint32_t, JournalRes> journal_res;
    size_t journal_dead = 0;
    bool journal_overflowed = false;  // creations alone outgrew the budget: a recovery is impossible
    uint64_t journal_budget = 0;
    uint64_t journal_cap = 0;  // options.recovery_journal_cap_mb in bytes (0 = none): the limit content is held to
    // Off-thread journal (options.recovery_journal_offthread, journal_queue_model.h): a batch's journal
    // operations are collected while it runs and posted at its end; the stall watcher thread applies them.
    // What they read of the executor's own state is captured when the packet is seen.
    struct JournalCtx {
        uint64_t size = 0;   // the written buffer's size
        uint64_t frame = 0;  // stats.present_packets
    };
    struct JournalOp {
        Packet p;
        JournalCtx c;
        bool prune = false;
    };
    struct JournalItem {
        std::shared_ptr<const std::vector<uint8_t>> keep;  // the batch the ops' payloads point into
        std::vector<JournalOp> ops;
    };
    static constexpr size_t kJournalMaxQueued = 32;  // queued batches before the executor waits (their bytes are kept)
    JournalQueue<JournalItem> journal_q;
    JournalItem journal_local;                              // the running batch's operations
    std::shared_ptr<const std::vector<uint8_t>> cur_batch;  // execute_retained's batch while it runs
    bool journal_host = false;        // the stall watcher thread runs (it drains journal_q)
    bool journal_async_used = false;  // something was posted: journal reads need the fence from now on
    std::atomic<uint64_t> journal_drain_ns{0};
    std::atomic<uint64_t> journal_bytes_pub{0};  // stats.journal_bytes as of the last applied batch
    bool fatal = false;
    bool drop_next_present = false;
    bool replaying = false;
    int debug_failed_acquires = 0;  // debug_fail_device_creations: the next N acquire_device calls fail
    // PG6_DEBUG_GPU_HANG_AT_FRAME: the frame after whose submit debug_hang_gpu runs (0 = never).
    uint64_t debug_hang_frame = [] {
        const char* v = std::getenv("PG6_DEBUG_GPU_HANG_AT_FRAME");
        return v && *v ? static_cast<uint64_t>(std::strtoull(v, nullptr, 10)) : uint64_t{0};
    }();

    // A dispatch that never ends: two nested loops bounded by 0xffffffff read from a storage buffer (so no
    // compiler can drop or bound them), each invocation's result written out. Its own command buffer.
    void debug_hang_gpu() {
        if (!device || lost) return;
        static const char* const kHangWgsl = R"(
@group(0) @binding(0) var<storage, read_write> b: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    var acc = g.x;
    let n = b[0];
    let m = b[1];
    for (var i = 0u; i < n; i = i + 1u) {
        for (var j = 0u; j < m; j = j + 1u) {
            acc = acc * 1664525u + 1013904223u + j;
        }
        if (acc == 0x9e3779b9u) {
            b[2] = i;
        }
    }
    b[4u + (g.x & 1023u)] = acc;
}
)";
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {kHangWgsl, WGPU_STRLEN};
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        md.label = {"playgta6-debug-hang", WGPU_STRLEN};
        wgpu::ComputePipelineDescriptor cd{};
        cd.compute.module = device.CreateShaderModule(&md);
        cd.compute.entryPoint = {"main", 4};
        wgpu::ComputePipeline pipe = device.CreateComputePipeline(&cd);
        wgpu::BufferDescriptor bd{};
        bd.size = 4096 + 16;
        bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer buf = device.CreateBuffer(&bd);
        const uint32_t bounds[2] = {0xffffffffu, 0xffffffffu};
        queue.WriteBuffer(buf, 0, bounds, sizeof bounds);
        wgpu::BindGroupEntry be{};
        be.binding = 0;
        be.buffer = buf;
        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = pipe.GetBindGroupLayout(0);
        bgd.entryCount = 1;
        bgd.entries = &be;
        wgpu::BindGroup bg = device.CreateBindGroup(&bgd);
        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder cp = enc.BeginComputePass();
        cp.SetPipeline(pipe);
        cp.SetBindGroup(0, bg);
        cp.DispatchWorkgroups(1024);
        cp.End();
        wgpu::CommandBuffer cb = enc.Finish();
        queue.Submit(1, &cb);
        pending_queue_write_bytes = 0;
        ++stats.debug_gpu_hangs;
        std::fprintf(stderr, "[native_exec] debug: submitted a GPU hang (frame %llu)\n",
                     static_cast<unsigned long long>(stats.frames_submitted));
    }

    static bool journaled_opcode(uint16_t op) {
        switch (op) {
            case 3: case 4: case 5: case 8: case 12: case 13: case 14: case 15: case 19:
            case 22: case 23: case 24: case 25: case 32: case 34: case 35: case 61:  // 61: CreateQuerySet
                return true;
            default:
                return false;
        }
    }

    void journal_init_budget() {
        journal_budget = options.recovery_journal_bytes;
        if (options.recovery_journal_auto && journal_budget == ExecutorOptions::kDefaultRecoveryJournalBytes) {
            const uint64_t avail = playgta6::os::available_physical_bytes();
            journal_budget = std::clamp<uint64_t>(avail / 8, journal_budget, uint64_t{2} << 30);
        }
        stats.journal_budget = journal_budget;
        journal_cap = options.recovery_journal_cap_mb << 20;
        stats.journal_cap_bytes = journal_cap;
    }

    // Whether `need` more bytes fit: the cap (when set, never above the budget) for content, and for the
    // creations that make content give way. The budget alone decides whether a creation can be kept at all.
    bool journal_fits(uint64_t need) const {
        const uint64_t limit = journal_cap ? std::min(journal_cap, journal_budget) : journal_budget;
        return stats.journal_bytes + need <= limit;
    }

    void journal_note_peak() { stats.journal_bytes_peak = std::max(stats.journal_bytes_peak, stats.journal_bytes); }

    static bool tex_box_contains(const GpuWriteTexturePayload& o, const GpuWriteTexturePayload& i) {
        return o.mip_level == i.mip_level && o.origin_x <= i.origin_x && o.origin_y <= i.origin_y &&
               o.origin_z <= i.origin_z && uint64_t{o.origin_x} + o.width >= uint64_t{i.origin_x} + i.width &&
               uint64_t{o.origin_y} + o.height >= uint64_t{i.origin_y} + i.height &&
               uint64_t{o.origin_z} + o.depth_or_layers >= uint64_t{i.origin_z} + i.depth_or_layers;
    }

    void journal_kill(size_t idx) {
        JournalEntry& e = journal[idx];
        if (!e.live) return;
        stats.journal_bytes -= e.payload.size();
        if (!e.content) stats.journal_create_bytes -= e.payload.size();
        std::vector<uint8_t>().swap(e.payload);
        e.live = false;
        ++journal_dead;
    }

    // Drops the journaled content of `id` (its buffer pages / texture writes); the resource is re-created
    // empty by a recovery. Later writes to it are not journaled until it is destroyed.
    void journal_drop_content(uint32_t id, JournalRes& r) {
        if (r.dropped) return;
        r.dropped = true;
        ++stats.journal_evicted_resources;
        stats.journal_evicted_bytes += r.content_bytes;
        stats.journal_dropped_bytes += r.content_bytes;
        for (size_t idx : r.tex_writes) journal_kill(idx);
        r.tex_writes.clear();
        if (auto it = journal_buffers.find(id); it != journal_buffers.end()) {
            stats.journal_bytes -= it->second.bytes;
            journal_buffers.erase(it);
        }
        r.content_bytes = 0;
    }

    // Room for `need` more content bytes: first the content of resources rewritten in many frames (the
    // title uploads them again after a recovery anyway), largest first. False: no room.
    bool journal_make_room(uint64_t need, uint32_t keep_id) {
        if (journal_fits(need)) return true;
        std::vector<std::pair<uint64_t, uint32_t>> volatile_res;
        for (auto& [id, r] : journal_res)
            if (id != keep_id && !r.dropped && r.frames >= 4 && r.content_bytes) volatile_res.push_back({r.content_bytes, id});
        std::sort(volatile_res.begin(), volatile_res.end(), std::greater<>());
        for (const auto& v : volatile_res) {
            if (journal_fits(need)) break;
            journal_drop_content(v.second, journal_res[v.second]);
        }
        return journal_fits(need);
    }

    // On the executor thread, before the packet runs: what the journal needs of the executor's state, then
    // the journal write itself, inline or (off-thread journal) queued for the running batch.
    void journal_record(const Packet& p) {
        if (!journaled_opcode(p.opcode) || journal_budget == 0 || p.payload_bytes < 4 || !p.payload) return;
        uint32_t id;
        std::memcpy(&id, p.payload, 4);
        JournalCtx c;
        c.frame = stats.present_packets;
        if (p.opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer)) {
            auto bit = buffers.find(id);
            if (bit == buffers.end()) return;  // a write the executor ignores too
            c.size = bit->second.size;
        } else if (p.opcode == static_cast<uint16_t>(GpuOpcode::WriteTexture)) {
            if (!textures.count(id)) return;
        }
        if (journal_async(p)) {
            journal_local.ops.push_back({p, c, false});
            return;
        }
        journal_fence();
        journal_apply(p, c);
        if (journal_async_used) journal_bytes_pub.store(stats.journal_bytes, std::memory_order_relaxed);
    }

    void journal_prune_packet(const Packet& p) {
        if (journal_async(p)) {
            journal_local.ops.push_back({p, JournalCtx{}, true});
            return;
        }
        journal_fence();
        journal_prune(read_payload<uint32_t>(p));
        if (journal_async_used) journal_bytes_pub.store(stats.journal_bytes, std::memory_order_relaxed);
    }

    // Whether this packet's journal work goes to the watcher thread: the option is on, the watcher runs and
    // the payload lies in the retained batch (a packet the executor made itself is journaled inline).
    bool journal_async(const Packet& p) const {
        if (!options.recovery_journal_offthread || !journal_host || !cur_batch) return false;
        const uint8_t* b = cur_batch->data();
        return p.payload >= b && p.payload + p.payload_bytes <= b + cur_batch->size();
    }

    // End of a batch: its operations go to the watcher thread (woken), the batch bytes with them.
    void journal_publish() {
        if (journal_local.ops.empty()) return;
        journal_local.keep = cur_batch;
        ++stats.journal_offthread_batches;
        stats.journal_offthread_ops += journal_local.ops.size();
        journal_async_used = true;
        const size_t queued = journal_q.post(std::move(journal_local));
        journal_local = JournalItem{};
        stall_wake();
        if (queued > kJournalMaxQueued) journal_fence();
    }

    // The fence: every journal operation seen so far is applied when it returns. Before anything on the
    // executor thread reads the journal (a recovery, a bind group rebuilt from its packet, the stats).
    void journal_fence() {
        if (!journal_async_used) return;
        journal_publish();
        if (!journal_host) {  // the watcher has stopped (teardown): apply what is left here
            journal_drain();
            return;
        }
        if (const uint64_t ns = journal_q.wait_idle()) {
            ++stats.journal_offthread_fences;
            stats.journal_offthread_fence_ns += ns;
        }
    }

    // On the watcher thread (or the executor thread after it stopped): applies everything queued, in order.
    void journal_drain() {
        std::vector<JournalItem> items;
        if (!journal_q.take(items)) return;
        const uint64_t t0 = now_ns();
        if (options.debug_journal_drain_delay_ms)
            std::this_thread::sleep_for(std::chrono::milliseconds(options.debug_journal_drain_delay_ms));
        for (const JournalItem& it : items)
            for (const JournalOp& op : it.ops) {
                if (op.prune)
                    journal_prune(read_payload<uint32_t>(op.p));
                else
                    journal_apply(op.p, op.c);
            }
        journal_bytes_pub.store(stats.journal_bytes, std::memory_order_relaxed);
        items.clear();  // the batches are freed here, off the executor thread
        journal_drain_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        journal_q.finish();
    }

    // stats() / stats_json(): the journal counters with every queued copy applied.
    void journal_stats_sync() {
        if (!journal_async_used) return;
        if (journal_host) {
            if (const uint64_t ns = journal_q.wait_idle()) {
                ++stats.journal_offthread_fences;
                stats.journal_offthread_fence_ns += ns;
            }
        }
        stats.journal_offthread_drain_ns = journal_drain_ns.load(std::memory_order_relaxed);
    }

    uint64_t journal_bytes_now() const {
        return journal_async_used ? journal_bytes_pub.load(std::memory_order_relaxed) : stats.journal_bytes;
    }

    void journal_apply(const Packet& p, const JournalCtx& c) {
        const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecJournal);
        uint32_t id;
        std::memcpy(&id, p.payload, 4);
        const bool buf_write = p.opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer);
        const bool tex_write = p.opcode == static_cast<uint16_t>(GpuOpcode::WriteTexture);
        if (buf_write || tex_write) {
            JournalRes& r = journal_res[id];
            ++r.writes;
            if (r.last_frame != c.frame) {
                r.last_frame = c.frame;
                ++r.frames;
            }
            if (r.dropped) return;
            if (buf_write) {
                if (p.payload_bytes < sizeof(GpuWriteBufferPayload)) return;
                GpuWriteBufferPayload w{};
                std::memcpy(&w, p.payload, sizeof(w));
                const uint64_t len = std::min<uint64_t>(w.data_len, p.payload_bytes - sizeof(w));
                if (len == 0 || uint64_t{w.dst_offset} + len > c.size) return;
                const uint8_t* src = p.payload + sizeof(w);
                JournalBuffer& jb = journal_buffers[id];
                // Growth first (budget), then the copy.
                uint64_t grow = 0;
                for (uint64_t off = w.dst_offset, end = w.dst_offset + len; off < end;) {
                    const uint32_t pi = static_cast<uint32_t>(off / kJournalPageBytes);
                    const uint64_t pstart = uint64_t{pi} * kJournalPageBytes;
                    const uint64_t pend = std::min<uint64_t>(end, pstart + kJournalPageBytes);
                    auto pit = jb.pages.find(pi);
                    const uint64_t have = pit == jb.pages.end() ? 0 : pit->second.size();
                    if (pend - pstart > have) grow += pend - pstart - have;
                    off = pend;
                }
                if (grow && !journal_make_room(grow, id)) {
                    ++stats.journal_overflows;
                    stats.journal_dropped_bytes += grow;
                    journal_drop_content(id, r);
                    return;
                }
                for (uint64_t off = w.dst_offset, end = w.dst_offset + len; off < end;) {
                    const uint32_t pi = static_cast<uint32_t>(off / kJournalPageBytes);
                    const uint64_t pstart = uint64_t{pi} * kJournalPageBytes;
                    const uint64_t pend = std::min<uint64_t>(end, pstart + kJournalPageBytes);
                    std::vector<uint8_t>& pg = jb.pages[pi];
                    if (pg.size() < pend - pstart) pg.resize(static_cast<size_t>(pend - pstart), 0);
                    std::memcpy(pg.data() + (off - pstart), src + (off - w.dst_offset), static_cast<size_t>(pend - off));
                    off = pend;
                }
                jb.bytes += grow;
                jb.flags = p.flags;
                r.content_bytes += grow;
                stats.journal_bytes += grow;
                journal_note_peak();
                return;
            }
            if (p.payload_bytes < sizeof(GpuWriteTexturePayload)) return;
            GpuWriteTexturePayload box{};
            std::memcpy(&box, p.payload, sizeof(box));
            uint64_t freed = 0;
            for (size_t idx : r.tex_writes) {
                const JournalEntry& old = journal[idx];
                if (!old.live) continue;
                GpuWriteTexturePayload ob{};
                std::memcpy(&ob, old.payload.data(), sizeof(ob));
                if (tex_box_contains(box, ob)) freed += old.payload.size();
            }
            if (!journal_fits(p.payload_bytes > freed ? p.payload_bytes - freed : 0) &&
                !journal_make_room(p.payload_bytes > freed ? p.payload_bytes - freed : 0, id)) {
                ++stats.journal_overflows;
                stats.journal_dropped_bytes += p.payload_bytes;
                journal_drop_content(id, r);
                return;
            }
            std::vector<size_t> kept;
            for (size_t idx : r.tex_writes) {
                JournalEntry& old = journal[idx];
                if (!old.live) continue;
                GpuWriteTexturePayload ob{};
                std::memcpy(&ob, old.payload.data(), sizeof(ob));
                if (tex_box_contains(box, ob)) {
                    r.content_bytes -= old.payload.size();
                    journal_kill(idx);
                } else {
                    kept.push_back(idx);
                }
            }
            r.tex_writes = std::move(kept);
            JournalEntry e;
            e.opcode = p.opcode;
            e.flags = p.flags;
            e.id = id;
            e.content = true;
            e.payload.assign(p.payload, p.payload + p.payload_bytes);
            stats.journal_bytes += p.payload_bytes;
            r.content_bytes += p.payload_bytes;
            r.tex_writes.push_back(journal.size());
            journal_by_id[id].push_back(journal.size());
            journal.push_back(std::move(e));
            journal_note_peak();
            if (journal_dead > 4096 && journal_dead * 2 > journal.size()) journal_compact();
            return;
        }
        // A creation: always kept while it fits (content makes room for it).
        if (!journal_make_room(p.payload_bytes, 0)) {
            // Content of the other resources first; creations that alone outgrow the budget end recovery.
            std::vector<uint32_t> ids;
            for (auto& [rid, r] : journal_res)
                if (!r.dropped && r.content_bytes) ids.push_back(rid);
            for (uint32_t rid : ids) {
                if (journal_fits(p.payload_bytes)) break;
                journal_drop_content(rid, journal_res[rid]);
            }
            if (stats.journal_bytes + p.payload_bytes > journal_budget) {
                ++stats.journal_overflows;
                journal_overflowed = true;
                return;
            }
        }
        JournalEntry e;
        e.opcode = p.opcode;
        e.flags = p.flags;
        e.id = id;
        e.payload.assign(p.payload, p.payload + p.payload_bytes);
        stats.journal_bytes += p.payload_bytes;
        stats.journal_create_bytes += p.payload_bytes;
        journal_by_id[id].push_back(journal.size());
        journal.push_back(std::move(e));
        journal_note_peak();
    }

    void journal_prune(uint32_t id) {
        if (auto it = journal_by_id.find(id); it != journal_by_id.end()) {
            for (size_t idx : it->second) journal_kill(idx);
            journal_by_id.erase(it);
        }
        if (auto it = journal_buffers.find(id); it != journal_buffers.end()) {
            stats.journal_bytes -= it->second.bytes;
            journal_buffers.erase(it);
        }
        journal_res.erase(id);
        if (journal_dead > 4096 && journal_dead * 2 > journal.size()) journal_compact();
    }

    void journal_compact() {
        std::vector<JournalEntry> kept;
        kept.reserve(journal.size() - journal_dead);
        journal_by_id.clear();
        for (auto& kv : journal_res) kv.second.tex_writes.clear();
        for (JournalEntry& e : journal) {
            if (!e.live) continue;
            journal_by_id[e.id].push_back(kept.size());
            if (e.content) journal_res[e.id].tex_writes.push_back(kept.size());
            kept.push_back(std::move(e));
        }
        journal = std::move(kept);
        journal_dead = 0;
    }

    // The pipeline-creation counters of the stats (recovery_replay_model.h) and their recompile account.
    PipeCounters pipe_counters() const {
        PipeCounters c;
        c.render = stats.render_pipelines;
        c.compute = stats.compute_pipelines;
        c.v1_render = stats.v1_render_pipelines;
        c.v1_compute = stats.v1_compute_pipelines;
        c.async = stats.async_pipelines;
        c.deferred = stats.pipelines_deferred;
        c.deferred_built = stats.pipelines_deferred_built;
        c.auto_layout = stats.auto_layout_pipelines;
        c.auto_layout_remap = stats.auto_layout_remap_pipelines;
        return c;
    }
    RecoveryPipeAccount recovery_pipes;
    // What a recovery's pipeline creations added to the counters since `before` is a recompile: moved out
    // of the title-made counters into stats.recovery_*.
    void settle_recompiles(const PipeCounters& before) {
        const PipeCounters keep = recovery_pipes.settle(before, pipe_counters());
        stats.render_pipelines = keep.render;
        stats.compute_pipelines = keep.compute;
        stats.v1_render_pipelines = keep.v1_render;
        stats.v1_compute_pipelines = keep.v1_compute;
        stats.async_pipelines = keep.async;
        stats.pipelines_deferred = keep.deferred;
        stats.pipelines_deferred_built = keep.deferred_built;
        stats.auto_layout_pipelines = keep.auto_layout;
        stats.auto_layout_remap_pipelines = keep.auto_layout_remap;
        const PipeCounters& r = recovery_pipes.recompiled;
        stats.recovery_render_pipelines = r.render;
        stats.recovery_compute_pipelines = r.compute;
        stats.recovery_v1_pipelines = r.v1_render + r.v1_compute;
        stats.recovery_async_pipelines = r.async;
        stats.recovery_pipelines_deferred = r.deferred;
    }

    // How the lost device used its pipelines: key = id | compute << 32. Taken before the objects are released.
    std::unordered_map<uint64_t, PipeUseRec> recovery_pipe_use;
    static uint64_t pipe_use_key(uint32_t id, bool compute) { return uint64_t{id} | (compute ? uint64_t{1} << 32 : 0); }
    void capture_pipe_use() {
        recovery_pipe_use.clear();
        for (const auto& [id, e] : render_pipelines)
            if (e.use_last) recovery_pipe_use[pipe_use_key(id, false)] = {e.use_last, e.use_count};
        for (const auto& [id, e] : compute_pipelines)
            if (e.use_last) recovery_pipe_use[pipe_use_key(id, true)] = {e.use_last, e.use_count};
    }
    // The rebuilt pipelines keep their history, so a second loss orders them by it as well.
    void restore_pipe_use() {
        for (auto& [id, e] : render_pipelines)
            if (auto it = recovery_pipe_use.find(pipe_use_key(id, false)); it != recovery_pipe_use.end()) {
                e.use_last = it->second.last_use;
                e.use_count = it->second.uses;
            }
        for (auto& [id, e] : compute_pipelines)
            if (auto it = recovery_pipe_use.find(pipe_use_key(id, true)); it != recovery_pipe_use.end()) {
                e.use_last = it->second.last_use;
                e.use_count = it->second.uses;
            }
    }

    // The pipelines of the last replay that were hot at the loss, in queue order.
    std::vector<std::pair<uint32_t, bool>> replay_hot;
    PipeReplayPlan replay_plan;

    // Re-dispatches the journal onto the new device in three phases (recovery_replay_model.h): the resources
    // (creations and texture writes) in order, every buffer's pages, the pipelines by recent use (hot ones
    // first: the compile queue is first-come, first-served), then the v1 bind groups (they take their layout
    // from their pipeline). Everything a pipeline is built from precedes it, as in the stream. False: the
    // device was lost again.
    bool journal_replay() {
        auto dispatch_entry = [&](const JournalEntry& e) {
            Packet p;
            p.opcode = e.opcode;
            p.flags = e.flags;
            p.payload_bytes = static_cast<uint32_t>(e.payload.size());
            p.payload = e.payload.data();
            dispatch_op(p);
            ++stats.recovery_replayed_packets;
            return !lost;
        };
        std::vector<const JournalEntry*> pipelines, bind_groups;
        std::vector<ReplayPipe> meta;
        replay_plan = PipeReplayPlan{};
        replay_hot.clear();
        for (const JournalEntry& e : journal) {
            if (!e.live) continue;
            // Bind groups come back when the stream binds them (recreate_bind_group, like a group evicted for
            // the bind group budget): a std-pack boot holds ~35k, each a Dawn creation in a validation scope,
            // and the title's watchdog allows ~30 s without a frame.
            if (e.opcode == static_cast<uint16_t>(GpuOpcode::CreateBindGroup2)) {
                if (bg_evicted.insert(e.id).second) ++stats.recovery_bind_groups_deferred;
                continue;
            }
            switch (replay_phase(e.opcode)) {
                case ReplayPhase::Pipelines: {
                    ReplayPipe rp;
                    rp.id = e.id;
                    rp.compute = is_compute_pipeline_opcode(e.opcode);
                    if (auto it = recovery_pipe_use.find(pipe_use_key(rp.id, rp.compute)); it != recovery_pipe_use.end())
                        rp.use = it->second;
                    pipelines.push_back(&e);
                    meta.push_back(rp);
                    break;
                }
                case ReplayPhase::BindGroups:
                    bind_groups.push_back(&e);
                    break;
                case ReplayPhase::Resources:
                    if (!dispatch_entry(e)) return false;
                    break;
            }
        }
        std::vector<uint8_t> pkt;
        for (const auto& [id, jb] : journal_buffers) {
            for (const auto& [pi, pg] : jb.pages) {
                if (pg.empty()) continue;
                GpuWriteBufferPayload w{};
                w.id = id;
                w.dst_offset = pi * kJournalPageBytes;
                w.data_len = static_cast<uint32_t>(pg.size());
                pkt.resize(sizeof(w) + pg.size());
                std::memcpy(pkt.data(), &w, sizeof(w));
                std::memcpy(pkt.data() + sizeof(w), pg.data(), pg.size());
                Packet p;
                p.opcode = static_cast<uint16_t>(GpuOpcode::WriteBuffer);
                p.flags = jb.flags;
                p.payload_bytes = static_cast<uint32_t>(pkt.size());
                p.payload = pkt.data();
                dispatch_op(p);
                ++stats.recovery_replayed_packets;
                if (lost) return false;
            }
        }
        replay_plan = plan_pipeline_replay(meta, stats.present_packets, options.recovery_hot_frames);
        for (size_t i : replay_plan.order) {
            if (pipe_tier(meta[i].use, stats.present_packets, options.recovery_hot_frames) == PipeTier::Hot)
                replay_hot.push_back({meta[i].id, meta[i].compute});
            if (!dispatch_entry(*pipelines[i])) return false;
        }
        for (const JournalEntry* e : bind_groups)
            if (!dispatch_entry(*e)) return false;
        return true;
    }

    // True once the pipeline is built and compiled; false when `timeout_ns` ran out first.
    bool wait_pipe_for(const AsyncSlot& slot, uint64_t timeout_ns) {
        if (slot.deferred && !settle(slot, timeout_ns)) return false;
        if (!slot.pending || slot.pending->ready()) return true;
        instance.ProcessEvents();
        if (slot.pending->ready()) return true;
        if (timeout_ns == 0) return false;
        wait_slot(slot, timeout_ns);
        return slot.pending->ready();
    }

    // Blocks up to `timeout_ns` on the compile of a pending pipeline: its own future, or the replay compile it joined.
    void wait_slot(const AsyncSlot& slot, uint64_t timeout_ns) {
        if (slot.pending->join) slot.pending->join->wait(timeout_ns);
        else instance.WaitAny(slot.future, timeout_ns);
    }

    // The hot pipelines of the replay, in queue order: waits until they all compiled or `budget_ns` is spent.
    // Returns how many were still compiling. The frames after a recovery then draw with them instead of
    // dropping their draws as pipeline_pending while the (much larger) rest of the queue drains.
    uint64_t wait_hot_pipelines(uint64_t budget_ns) {
        std::vector<const AsyncSlot*> slots;
        slots.reserve(replay_hot.size());
        for (const auto& [id, compute] : replay_hot) {
            const AsyncSlot* slot = nullptr;
            if (compute) {
                if (auto it = compute_pipelines.find(id); it != compute_pipelines.end()) slot = &it->second;
            } else if (auto it = render_pipelines.find(id); it != render_pipelines.end()) {
                slot = &it->second;
            }
            if (slot) slots.push_back(slot);
        }
        // All of them are handed to Dawn before the first is waited for (recovery_replay_model.h): its pool
        // compiles them in parallel instead of one after the other.
        return wait_hot_pipelines_parallel(
            slots.size(), budget_ns,
            [&](size_t i, uint64_t left) { return lost || !slots[i]->deferred || settle(*slots[i], left); },
            [&](size_t i, uint64_t left) { return lost || wait_pipe_for(*slots[i], left); }, [] { return now_ns(); });
    }

    // Drops every object of the lost device (the executor's own state; the journal stays).
    void release_device_objects() {
        const uint64_t t0 = now_ns();
        // Queued shader-worker jobs each hold the lost device (adapter_model.h): dropped, running ones waited
        // for. Their entries go with `shaders` below; the new device materializes what it needs again.
        if (shader_workers.running()) {
            const uint64_t dropped = shader_workers.cancel_pending();
            g_compile_pending.fetch_sub(static_cast<int64_t>(dropped), std::memory_order_relaxed);
            stats.recovery_shader_jobs_dropped += dropped;
        }
        shader_jobs_inflight.store(0, std::memory_order_relaxed);
        shader_module_lru.clear();
        pending_worker_shaders.clear();
        shader_lru_pinned_scratch.clear();
        deferred_has_pending_shaders = false;
        shader_evictions_since_collect = 0;
        pass_cmds.clear();
        recorded_readbacks.clear();
        readback_flush_wanted = false;
        frame_target.reset();
        early_flushed = false;
        remap = RemapState{};
        buffers.clear();
        textures.clear();
        buffer_ids.clear();
        texture_ids.clear();
        samplers.clear();
        shaders.clear();
        bgls.clear();
        pipeline_layouts.clear();
        layouts_by_content.clear();
        render_pipelines.clear();
        compute_pipelines.clear();
        deferred_render.clear();
        deferred_compute.clear();
        g_gate.reset();  // the lost device's compiles never call back
        bind_groups.clear();
        dummy_buffers.clear();
        dummy_samplers.clear();
        dummy_views.clear();
        dummy_textures.clear();
        depth_twin_sources.clear();
        depth_copy_pipelines.clear();
        norm_twin_sources.clear();
        norm_copy_pipelines.clear();
        empty_layout = nullptr;
        empty_fragment = nullptr;
        interstage_fs_cache.clear();
        interstage_vs_cache.clear();
        error_vertex_module = nullptr;
        error_compute_module = nullptr;
        error_render_pipe = nullptr;
        error_compute_pipe = nullptr;
        invalid_bind_group_ids.clear();
        view_dim_dummy_bg_ids.clear();
        sample_type_dummy_bgs.clear();
        reflected_render.clear();
        reflected_compute.clear();
        manifest_bgls.clear();
        compute_hash.clear();
        compute_bind_groups.clear();
        bg_descs.clear();
        bg_usage.clear();
        snap_buffers.clear();
        snap_textures.clear();
        snap_texture_count = 0;
        compute_meta.clear();
        comparison_samplers.clear();
        remap_cache.clear();
        default_filtering_sampler = nullptr;
        for (auto& s : fallback_samplers) s = nullptr;
        offscreen = nullptr;
        intermediate = nullptr;
        intermediate_view = nullptr;
        intermediate_format = wgpu::TextureFormat::Undefined;
        intermediate_w = intermediate_h = 0;
        blit_module = nullptr;
        blit_sampler = nullptr;
        blit_pipeline = nullptr;
        blit_pipeline_format = wgpu::TextureFormat::Undefined;
        blit_bind_group = nullptr;
        have_last_frame = false;
        ov_tex = nullptr;
        ov_view = nullptr;
        ov_tex_w = ov_tex_h = 0;
        ov_sampler = nullptr;
        ov_pipeline = nullptr;
        ov_pipeline_format = wgpu::TextureFormat::Undefined;
        ov_bg = nullptr;
        timer_slots.clear();
        time_ring.reset();
        query_sets.clear();
        occ_carry.clear();
        occ_pool = nullptr;
        occ_pool_resolve = nullptr;
        occ_fold_pipeline = nullptr;
        // The handle-keyed caches, pools and helper objects: every one holds a reference that keeps the old
        // device's objects (and through them the old device) alive, and the D3D12 device is one per adapter,
        // so whatever survived counted against the new device (#2199's confirm run: every new device failed
        // in CreateDescriptorHeap with E_OUTOFMEMORY).
        zero_buffer = nullptr;
        bg_infos.clear();
        view_meta.clear();
        alias_scratch_pool.clear([](wgpu::Buffer& b) {
            if (b) b.Destroy();
        });
        alias_merges.clear();
        alias_snaps.clear();
        for (auto& kv : alias_tex_pool) {
            for (AliasTexEntry& entry : kv.second) {
                if (entry.tex) entry.tex.Destroy();
            }
        }
        alias_tex_pool.clear();
        alias_tex_used.clear();
        alias_kernel_groups.clear();
        ak = AliasKernels{};
        snap_free.clear();
        unref_dummy_w.clear();
        unref_dummy_r.clear();
        min_twins_render.clear();
        min_twins_compute.clear();
        att_proxies.clear();
        for (auto& p : show_pipe) p = nullptr;
        for (auto& b : show_bgl) b = nullptr;
        show_ub = nullptr;
        show_pipe_format = wgpu::TextureFormat::Undefined;
        retired_tex.clear();
        retired_buf.clear();
        retired_bg.clear();
        last_slack_check_ms = 0;
        pending_queue_write_bytes = 0;
        created_tex_bytes_since_trim_check = 0;
        retired_bytes_purged = 0;
        slack_trimmer = SlackTrimmer{};
        trim_credit = TrimCredit{};
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            inflight.clear();
        }
        bc_log.clear();
        sub_pipes.clear();
        ++submit_epoch;  // completions of the old device's submits are ignored
        submits_done = submit_seq = 0;
        submit_gpu_times.reset_timeline();
        const uint64_t t1 = now_ns();
        if (surface && surface_configured) surface.Unconfigure();
        surface_configured = false;
        const uint64_t t2 = now_ns();
        stall_detach();
        if (device) device.Destroy();
        const uint64_t t3a = now_ns();
        device = nullptr;
        queue = nullptr;
        adapter_handle = nullptr;
        const uint64_t t3 = now_ns();
        // Deliver what the destroyed device still has queued (map / work-done callbacks drop their references)
        // so it is released before a new one is requested.
        if (instance) instance.ProcessEvents();
        const uint64_t t4 = now_ns();
        release_ns = {t1 - t0, t2 - t1, t3a - t2, t3 - t3a, t4 - t3};
    }
    // The last release_device_objects: objects dropped, surface unconfigured, Device::Destroy, the last
    // device / queue / adapter references dropped, events delivered.
    std::array<uint64_t, 5> release_ns{};

    static std::string json_escape(const std::string& s) {
        std::string o;
        for (char ch : s) {
            if (ch == '"' || ch == '\\') { o += '\\'; o += ch; }
            else if (static_cast<unsigned char>(ch) < 0x20) o += ' ';
            else o += ch;
        }
        return o;
    }

    // The run cannot continue: a clear fault record (stats_json), poll() returns false.
    bool fail_fatal(const std::string& why) {
        journal_fence();
        fatal = true;
        lost = true;
        ++stats.recovery_failures;
        stats.faulted = true;
        note_lost_inflight();
        stats.fault_record = "{\"kind\": \"gpu_device_lost\", \"reason\": \"" + json_escape(why) + "\", \"device_error\": \"" +
                             json_escape(stats.last_device_error) + "\", \"lost_reason\": \"" +
                             json_escape(stats.device_lost_reason) + "\", \"lost_message\": \"" +
                             json_escape(stats.device_lost_message) + "\", \"removed_reason\": \"" +
                             json_escape(stats.device_removed_reason) + "\", \"recovery_attempts\": " +
                             std::to_string(stats.recovery_attempts) + ", \"inflight\": " +
                             (stats.device_lost_inflight.empty() ? std::string("[]") : stats.device_lost_inflight) +
                             ", \"journal_bytes\": " + std::to_string(stats.journal_bytes) +
                             ", \"journal_budget\": " + std::to_string(journal_budget) + ", \"device_lost_events\": " +
                             std::to_string(stats.device_lost_events) + ", \"recoveries\": " + std::to_string(stats.recoveries) +
                             ", \"frames_submitted\": " + std::to_string(stats.frames_submitted) +
                             ", \"packets\": " + std::to_string(stats.packets) + ", \"adapter\": \"" +
                             json_escape(adapter.description) + "\", \"backend\": \"" + json_escape(adapter.backend) + "\"}";
        std::fprintf(stderr, "[native_exec] fatal: GPU device lost and not recoverable: %s (lost: %s: %s; in flight: %s)\n",
                     why.c_str(), stats.device_lost_reason.c_str(), stats.device_lost_message.c_str(),
                     stats.device_lost_inflight.c_str());
        return false;
    }

    static bool features_equal(const DeviceFeatures& a, const DeviceFeatures& b) {
        return a.bc == b.bc && a.depth32_stencil8 == b.depth32_stencil8 && a.float32_filterable == b.float32_filterable &&
               a.bgra8_storage == b.bgra8_storage && a.rg11b10_renderable == b.rg11b10_renderable && a.tier1 == b.tier1 &&
               a.timestamp_query == b.timestamp_query;
    }

    // True: the device is usable (nothing was lost, or the recovery worked); false: fatal, the run is over.
    bool ensure_device() {
        if (fatal) return false;
        if (gpu_stall_stop.load(std::memory_order_acquire)) return fail_stall();  // a GPU stall ended the run: no recovery
        if (!lost) return true;
        return recover();
    }

    // Drops the surface and the instance (after release_device_objects) and makes both again.
    bool reset_instance(std::string* error) {
        surface = nullptr;
        surface_configured = false;
        if (instance) instance.ProcessEvents();
        instance = nullptr;
        native_instance.reset();
        CreateStatus st = CreateStatus::Failed;
        if (!create_instance(&st, error)) return false;
        if (!create_surface(error)) return false;
        ++stats.recovery_instance_resets;
        return true;
    }

    bool recover() {
        journal_fence();  // the replay below reads the journal: the copies still queued go in first
        const uint64_t t0 = now_ns();
        // The replay's builders and registries belong to the lost device; a title creation joined to one of its
        // compiles gets the failure now (its entry is rebuilt by the journal replay).
        replay_end();
        replay_recording = false;
        replay_clear_registries();  // the lost device's handles
        note_lost_inflight();
        if (journal_budget == 0) return fail_fatal("the resource journal is disabled (recovery_journal_bytes = 0)");
        if (journal_overflowed)
            return fail_fatal("the resource creations outgrew the journal budget (" + std::to_string(journal_budget) +
                              " bytes): resources cannot be rebuilt");
        std::fprintf(stderr, "[native_exec] GPU device lost (%s: %s): recovering; in flight: %s\n",
                     stats.device_lost_reason.c_str(), stats.device_lost_message.c_str(),
                     stats.device_lost_inflight.c_str());
        // The frame being built is gone; its read-backs complete as failed so no fence stays held.
        const bool partial_frame = !pass_cmds.empty() || early_flushed;
        fail_dropped_readbacks();
        start_recorded_readbacks(false);
        const DeviceFeatures before = features;
        const ClearValue keep_clear = clear_color;
        const uint64_t replayed_before = stats.recovery_replayed_packets;
        std::string last_error = "no attempt";
        bool ok = false;
        capture_pipe_use();  // before the objects are released
        std::string pipes_json = "null";
        {
            const MemorySample m = memory_sample("device_lost");
            mem_timeline.push(m);
            std::fprintf(stderr,
                         "[native_exec] memory at the loss: gpu local %llu / %llu MB, non-local %llu / %llu MB, private %llu MB, "
                         "system commit %llu / %llu MB; textures %llu (%llu MB), buffers %llu (%llu MB), bind groups %llu, "
                         "dead textures pinned %llu (%llu MB)\n",
                         static_cast<unsigned long long>(m.gpu_local_usage >> 20), static_cast<unsigned long long>(m.gpu_local_budget >> 20),
                         static_cast<unsigned long long>(m.gpu_nonlocal_usage >> 20), static_cast<unsigned long long>(m.gpu_nonlocal_budget >> 20),
                         static_cast<unsigned long long>(m.process_private >> 20), static_cast<unsigned long long>(m.system_commit >> 20),
                         static_cast<unsigned long long>(m.system_commit_limit >> 20), static_cast<unsigned long long>(m.textures),
                         static_cast<unsigned long long>(m.texture_bytes >> 20), static_cast<unsigned long long>(m.buffers),
                         static_cast<unsigned long long>(m.buffer_bytes >> 20), static_cast<unsigned long long>(m.bind_groups),
                         static_cast<unsigned long long>(m.dead_textures_pinned), static_cast<unsigned long long>(m.dead_texture_bytes_pinned >> 20));
        }
        stats.device_removed_reason = device_removed_reason_of(stats.device_lost_message);
        // A hung / removed adapter: the old instance's physical device holds the removed ID3D12Device, so
        // every attempt after the first makes a new instance (and surface) once everything is released.
        // Backoff 0, 250, 500, 1000, 2000, 4000, 6000 ms (adapter_model.h): the driver resets the adapter after a
        // TDR (seconds); the events are pumped while waiting so a late callback lets go of its old-device objects.
        static constexpr int kAttempts = kRecoveryAttempts;
        // A removed adapter (DXGI_ERROR_DEVICE_HUNG / _REMOVED / _RESET): the first attempt makes the new
        // instance as well; a creation on the old one only returns DXGI_ERROR_DEVICE_REMOVED again.
        const bool adapter_removed = !stats.device_removed_reason.empty();
        auto ms_of = [](uint64_t ns) { return static_cast<unsigned long long>(ns / 1000000ull); };
        auto ms_since = [&](uint64_t t) { return ms_of(now_ns() - t); };
        // The recovery's timeline (stats.recovery_timeline, in the boot report): where its time goes.
        std::string timeline = "{\"prepare_ms\": " + std::to_string(ms_since(t0)) + ", \"attempts\": [";
        for (int attempt = 0; attempt < kAttempts && !ok; ++attempt) {
            const uint64_t ta = now_ns();
            release_device_objects();
            if (attempt == 0) sample_memory("released");  // what the old device left behind
            const unsigned long long release_ms = ms_since(ta);
            const uint64_t tb = now_ns();
            // Async pipeline compiles still running on the lost device hold it until their callback is delivered:
            // given up to 2 s before the first instance reset, and again while the backoff waits.
            const int64_t pending_before = g_compile_pending.load(std::memory_order_relaxed);
            const uint64_t wait_ms = attempt ? recovery_backoff_ms(attempt) : (pending_before > 0 ? 2000u : 0u);
            for (uint64_t waited = 0; waited < wait_ms;) {
                if (instance) instance.ProcessEvents();
                if (!attempt && g_compile_pending.load(std::memory_order_relaxed) <= 0) break;
                const uint64_t step = std::min<uint64_t>(10, wait_ms - waited);
                std::this_thread::sleep_for(std::chrono::milliseconds(step));
                waited += step;
            }
            const unsigned long long backoff_ms = ms_since(tb);
            const uint64_t ti = now_ns();
            std::string err;
            bool acquired = false;
            unsigned long long instance_ms = 0, device_ms = 0, replay_ms = 0;
            uint64_t replayed = 0;
            if ((attempt || adapter_removed) && !reset_instance(&err)) {
                if (err.empty()) err = "instance reset failed";
                last_error = err;
            }
            instance_ms = ms_since(ti);
            if (err.empty()) {
                ++stats.recovery_attempts;
                lost = false;
                CreateStatus st = CreateStatus::Failed;
                const uint64_t td = now_ns();
                acquired = acquire_device(&st, &err);
                device_ms = ms_since(td);
                if (!acquired) last_error = err;
            }
            std::fprintf(stderr,
                         "[native_exec] recovery attempt %d: release %llu ms (objects %llu, unconfigure %llu, destroy %llu, "
                         "drop %llu, events %llu), backoff %llu ms (compiles pending %lld -> %lld), instance %llu ms, device %llu ms: %s%s\n",
                         attempt + 1, release_ms, ms_of(release_ns[0]), ms_of(release_ns[1]), ms_of(release_ns[2]),
                         ms_of(release_ns[3]), ms_of(release_ns[4]), backoff_ms, static_cast<long long>(pending_before),
                         static_cast<long long>(g_compile_pending.load(std::memory_order_relaxed)), instance_ms, device_ms,
                         acquired ? "ok on " : last_error.c_str(), acquired ? adapter.description.c_str() : "");
            if (acquired && !features_equal(before, features)) return fail_fatal("the new device lacks features the old one had");
            if (acquired) {
                const uint64_t errors_before = stats.packet_errors;
                const uint64_t replayed0 = stats.recovery_replayed_packets;
                const uint64_t tr = now_ns();
                const PipeCounters counters_before = pipe_counters();
                const BlobCacheStats blob_before = blob_cache.stats();
                if (!options.blob_cache_root.empty() && !stats.blob_cache_on_device)
                    std::fprintf(stderr, "[native_exec] the new device has no blob cache: its pipelines compile from scratch\n");
                replaying = true;
                journal_replay();
                replaying = false;
                replay_ms = ms_since(tr);
                settle_recompiles(counters_before);
                uint64_t hot_unfinished = 0;
                const uint64_t tw = now_ns();
                if (!lost && options.recovery_hot_wait_ms)
                    hot_unfinished = wait_hot_pipelines(options.recovery_hot_wait_ms * 1000000ull);
                const unsigned long long hot_wait_ms = ms_since(tw);
                stats.recovery_hot_wait_ns += now_ns() - tw;
                stats.recovery_hot_unfinished += hot_unfinished;
                stats.recovery_pipelines_hot += replay_plan.hot;
                stats.recovery_pipelines_warm += replay_plan.warm;
                stats.recovery_pipelines_unused += replay_plan.unused;
                const BlobCacheStats blob_after = blob_cache.stats();
                const uint64_t blob_hits = blob_after.hits - blob_before.hits, blob_misses = blob_after.misses - blob_before.misses;
                stats.recovery_blob_hits += blob_hits;
                stats.recovery_blob_misses += blob_misses;
                pipes_json = "{\"hot\": " + std::to_string(replay_plan.hot) + ", \"warm\": " + std::to_string(replay_plan.warm) +
                             ", \"unused\": " + std::to_string(replay_plan.unused) + ", \"hot_wait_ms\": " +
                             std::to_string(hot_wait_ms) + ", \"hot_unfinished\": " + std::to_string(hot_unfinished) +
                             ", \"blob_cache_on_device\": " + (stats.blob_cache_on_device ? "true" : "false") +
                             ", \"blob_hits\": " + std::to_string(blob_hits) + ", \"blob_misses\": " + std::to_string(blob_misses) +
                             "}";
                replayed = stats.recovery_replayed_packets - replayed0;
                stats.recovery_replay_errors += stats.packet_errors - errors_before;
                if (lost) last_error = "the device was lost again while the resources were rebuilt";
                else ok = true;
            }
            if (attempt) timeline += ", ";
            timeline += "{\"release_ms\": " + std::to_string(release_ms) + ", \"objects_ms\": " + std::to_string(ms_of(release_ns[0])) +
                        ", \"unconfigure_ms\": " + std::to_string(ms_of(release_ns[1])) +
                        ", \"destroy_ms\": " + std::to_string(ms_of(release_ns[2])) +
                        ", \"drop_ms\": " + std::to_string(ms_of(release_ns[3])) +
                        ", \"events_ms\": " + std::to_string(ms_of(release_ns[4])) + ", \"backoff_ms\": " + std::to_string(backoff_ms) +
                        ", \"instance_ms\": " + std::to_string(instance_ms) + ", \"device_ms\": " + std::to_string(device_ms) +
                        ", \"replay_ms\": " + std::to_string(replay_ms) + ", \"replayed_packets\": " + std::to_string(replayed) +
                        ", \"ok\": " + (ok ? "true" : "false") +
                        (ok ? std::string() : ", \"error\": \"" + json_escape(last_error) + "\"") + "}";
        }
        timeline += "], \"pipelines\": " + pipes_json + ", \"bind_groups_deferred\": " + std::to_string(stats.recovery_bind_groups_deferred) +
                    ", \"total_ms\": " + std::to_string(ms_since(t0)) + "}";
        stats.recovery_timeline = timeline;
        std::fprintf(stderr, "[native_exec] recovery timeline: %s\n", timeline.c_str());
        if (!ok) {
            sample_memory("recovery_failed");
            return fail_fatal("could not create a new device: " + last_error);
        }
        sample_memory("recovered");
        restore_pipe_use();
        clear_color = keep_clear;
        for (const auto& b : buffers)
            if (b.second.usage & 0x0080u) ++stats.recovery_gpu_resources_reset;  // Storage
        for (const auto& t : textures)
            if (t.second.usage & 0x0018u) ++stats.recovery_gpu_resources_reset;  // StorageBinding | RenderAttachment
        uint64_t contents_lost = 0;
        for (const auto& [id, r] : journal_res)
            if (r.dropped && (buffers.count(id) || textures.count(id))) ++contents_lost;
        stats.recovery_contents_lost += contents_lost;
        if (partial_frame) drop_next_present = true;
        ++stats.recoveries;
        if (journal_cap) ++stats.recoveries_with_cap;
        stats.recovery_ns_total += now_ns() - t0;
        std::fprintf(stderr, "[native_exec] device recovered in %llu ms (%llu packet(s) replayed, %llu resource(s) without their content)\n",
                     static_cast<unsigned long long>((now_ns() - t0) / 1000000ull),
                     static_cast<unsigned long long>(stats.recovery_replayed_packets - replayed_before),
                     static_cast<unsigned long long>(contents_lost));
        return true;
    }

    // A pass is about to be encoded: its estimated GPU time (the measured average of its timing key) is added
    // to the submit being built (submit_budget_ns, and the in-flight record of a lost device).
    void note_pass_estimate(uint64_t hash, d3d12_guest::GpuPassKind kind) {
        ++sub_passes;
        if (!time_table) return;
        d3d12_guest::GpuTimeTable::Stats st;
        if (!time_table->lookup(hash, kind, &st)) return;
        const uint64_t avg = st.total_ns / st.passes;
        sub_est_ns += avg;
        sub_est_max_ns += st.max_ns;
        sub_est_worst_ns += std::max(avg, st.recent_max_ns);
        if (avg > sub_top_ns) {
            sub_top_ns = avg;
            sub_top_max_ns = st.max_ns;
            sub_top_hash = hash;
            sub_top_compute = kind == d3d12_guest::GpuPassKind::Compute;
        }
    }

    // ---- in-flight submits (device loss diagnostics) ----
    //
    // Every frame / read-back submit is summarized (work counts since the previous one) and watched with
    // OnSubmittedWorkDone; completions arrive in order. A device loss reports the submits still running.
    struct InflightSubmit {
        uint64_t seq = 0, t_ns = 0, frame = 0, command_buffers = 0;
        uint64_t draws = 0, dispatches = 0, indirect = 0, snapshot_bytes = 0, max_draw_work = 0, max_groups = 0;
        // Passes, their estimated GPU time and the heaviest one (timing key, average / max measured ns).
        uint64_t passes = 0, est_ns = 0, top_hash = 0, top_ns = 0, top_max_ns = 0, max_groups_hash = 0;
        uint64_t est_max_ns = 0;  // the passes' summed measured maxima: the submit's worst case seen so far
        uint64_t max_groups_inline = 0;  // max_groups_hash 0: the inline module's text hash (SubPipeKey)
        bool top_compute = false;
        std::string pipes;  // JSON: the compute shaders it dispatched (SubPipeTally::json)
        std::vector<uint64_t> inlines;  // the inline modules among them (text hashes; named at a loss)
    };
    // The compute shaders of the submit being built (inflight_model.h).
    SubPipeTally sub_pipes;
    SubPipeKey sub_pipe_key(const std::optional<uint32_t>& active) const {
        SubPipeKey k;
        if (!active) return k;
        k.hash = compute_hash_of(*active);
        if (auto it = compute_inline_hash.find(*active); it != compute_inline_hash.end()) k.inline_hash = it->second;
        return k;
    }
    void note_sub_dispatch(const std::optional<uint32_t>& active, uint64_t groups, bool indirect) {
        const SubPipeKey k = sub_pipe_key(active);
        sub_pipes.note(k, groups, indirect);
        if (options.breadcrumbs) bc_log.note_dispatch(k, indirect);
    }
    // ---- breadcrumbs (options.breadcrumbs, inflight_model.h BreadcrumbLog) ----
    //
    // Every pass is submitted on its own (Encoder::cut), so the oldest incomplete submit of a loss IS the first
    // unfinished pass; this log keeps each submit's pass table (kind, timing key, dispatches in order) to name
    // it. (A GPU-written finished-pass marker cannot be read after a loss: Dawn's map of a lost device fails with
    // "[Device] is lost.", measured in tests/test_native_executor.cpp.)
    BreadcrumbLog bc_log;
    uint64_t bc_draws0 = 0;
    // A pass of the open submit ended (before the encoder is cut): its table entry.
    void breadcrumb_pass_end(bool compute, uint64_t key) {
        if (!options.breadcrumbs) return;
        bc_log.end_pass(compute, key, static_cast<uint32_t>(std::min<uint64_t>(stats.draws - bc_draws0, 0xffffffffu)));
        bc_draws0 = stats.draws;
        ++stats.breadcrumb_passes;
    }
    // At a loss: the oldest incomplete submits' pass tables (stats.device_lost_breadcrumb).
    void breadcrumb_at_loss() {
        if (!options.breadcrumbs || bc_log.submits().empty()) return;
        std::string o = "{\"submits\": [";
        size_t n = 0;
        for (const BreadcrumbSubmit& sub : bc_log.submits()) {
            if (n >= 3) break;  // the oldest incomplete ones: a hang is almost always the first
            if (n++) o += ", ";
            o += BreadcrumbLog::json(sub);
        }
        o += "]}";
        stats.device_lost_breadcrumb = o;
        std::fprintf(stderr, "[native_exec] breadcrumbs at the loss: %s\n", o.c_str());
        bc_log.clear();
    }
    InflightRecord<InflightSubmit> inflight;  // inflight_model.h: oldest incomplete submits kept, newer ones summarised
    uint64_t submit_seq = 0, submits_done = 0, submit_epoch = 0;
    uint64_t sub_draws0 = 0, sub_dispatches0 = 0, sub_snap0 = 0;
    uint64_t sub_indirect = 0, sub_direct = 0, sub_max_draw_work = 0, sub_max_groups = 0;
    SubPipeKey sub_max_groups_key;
    uint64_t sub_est_worst_ns = 0;  // the open submit's summed recent-worst-case pass estimates (submit_worst_budget_ns)
    uint64_t sub_passes = 0, sub_est_ns = 0, sub_est_max_ns = 0, sub_top_hash = 0, sub_top_ns = 0, sub_top_max_ns = 0;
    bool sub_top_compute = false;
    SubmitGpuTimes submit_gpu_times;  // per-submit GPU-busy time (inflight_model.h)
    // Inline compute modules (runtime helpers) by text hash: their one-line signature for the loss record.
    std::unordered_map<uint64_t, std::string> inline_sigs;
    static constexpr size_t kMaxInlineSigs = 4096;

    // A direct draw's vertex (index) x instance count above kMaxDrawWork: the instances are cut so the draw
    // stays within it (a garbage count would keep the GPU busy for seconds: a TDR).
    static constexpr uint64_t kMaxDrawWork = uint64_t{1} << 26;
    uint32_t clamp_draw_instances(uint32_t per_instance, uint32_t instances) {
        const uint64_t work = uint64_t{per_instance} * instances;
        sub_max_draw_work = std::max(sub_max_draw_work, work);
        if (work <= kMaxDrawWork) return instances;
        ++stats.draws_clamped;
        return static_cast<uint32_t>(std::max<uint64_t>(1, kMaxDrawWork / std::max<uint32_t>(per_instance, 1)));
    }

    void track_submit(size_t command_buffers) {
        InflightSubmit f;
        f.seq = submit_seq++;
        f.t_ns = now_ns();
        f.frame = stats.frames_submitted;
        f.command_buffers = command_buffers;
        f.draws = stats.draws - sub_draws0;
        f.dispatches = stats.dispatches - sub_dispatches0;
        f.snapshot_bytes = stats.usage_snapshot_bytes - sub_snap0;
        f.indirect = sub_indirect;
        f.max_draw_work = sub_max_draw_work;
        f.max_groups = sub_max_groups;
        f.max_groups_hash = sub_max_groups_key.hash;
        f.max_groups_inline = sub_max_groups_key.inline_hash;
        sub_max_groups_key = {};
        sub_draws0 = stats.draws;
        sub_dispatches0 = stats.dispatches;
        sub_snap0 = stats.usage_snapshot_bytes;
        f.passes = sub_passes;
        stats.submit_passes_max = std::max(stats.submit_passes_max, sub_passes);
        stats.submit_indirect_max = std::max(stats.submit_indirect_max, sub_indirect);
        stats.submit_dispatches_max = std::max(stats.submit_dispatches_max, sub_direct);
        if (options.breadcrumbs) bc_log.seal(f.seq);
        f.est_ns = sub_est_ns;
        f.est_max_ns = sub_est_max_ns;
        f.top_hash = sub_top_hash;
        f.top_ns = sub_top_ns;
        f.top_max_ns = sub_top_max_ns;
        f.top_compute = sub_top_compute;
        f.pipes = sub_pipes.json();
        f.inlines = sub_pipes.inline_hashes();
        sub_pipes.clear();
        stats.submit_est_max_ns = std::max(stats.submit_est_max_ns, sub_est_ns);
        stats.submit_est_worst_max_ns = std::max(stats.submit_est_worst_max_ns, sub_est_worst_ns);
        sub_est_worst_ns = 0;
        sub_indirect = sub_direct = sub_max_draw_work = sub_max_groups = 0;
        sub_passes = sub_est_ns = sub_est_max_ns = sub_top_hash = sub_top_ns = sub_top_max_ns = 0;
        sub_top_compute = false;
        {
            std::lock_guard<std::mutex> lock(inflight_mu);
            inflight.track(f);
        }
        ++stats.submits_tracked;
        stall_signal();
        struct Done {
            Impl* self;
            uint64_t epoch;
        };
        queue.OnSubmittedWorkDone(
            wgpu::CallbackMode::AllowProcessEvents,
            [](wgpu::QueueWorkDoneStatus st, wgpu::StringView, Done* d) {
                if (st == wgpu::QueueWorkDoneStatus::Success && d->epoch == d->self->submit_epoch) d->self->submit_done();
                delete d;
            },
            new Done{this, submit_epoch});
    }

    void submit_done() {
        // A lost device completes its pending work-done callbacks: those submits did not finish, they stay
        // in flight for note_lost_inflight (the loss record) and their age is not a GPU time.
        if (lost) return;
        const uint64_t seq = submits_done++;
        const uint64_t t = now_ns();
        std::lock_guard<std::mutex> lock(inflight_mu);
        if (const InflightSubmit* f = inflight.oldest(); f && f->seq == seq) {
            const uint64_t dt = t - f->t_ns;
            if (dt > stats.submit_gpu_max_ns) {
                stats.submit_gpu_max_ns = dt;
                stats.submit_gpu_max_frame = f->frame;
            }
            submit_gpu_times.note(f->t_ns, t);
        }
        inflight.complete(seq);
        bc_log.complete(seq);
    }

    // One in-flight submit as JSON (the loss record's entry, the stall record's oldest_submit).
    static std::string submit_json(const InflightSubmit& f, uint64_t t, bool is_oldest) {
        return "{\"seq\": " + std::to_string(f.seq) + ", \"oldest_incomplete\": " +
               (is_oldest ? "true" : "false") + ", \"age_ms\": " + std::to_string((t - f.t_ns) / 1000000ull) + ", \"frame\": " + std::to_string(f.frame) +
               ", \"command_buffers\": " + std::to_string(f.command_buffers) + ", \"draws\": " + std::to_string(f.draws) +
               ", \"dispatches\": " + std::to_string(f.dispatches) + ", \"indirect\": " + std::to_string(f.indirect) +
               ", \"snapshot_bytes\": " + std::to_string(f.snapshot_bytes) +
               ", \"max_draw_work\": " + std::to_string(f.max_draw_work) +
               ", \"max_groups\": " + std::to_string(f.max_groups) + ", \"max_groups_pipeline\": \"" +
               hash_hex(f.max_groups_hash) + "\"" +
               (f.max_groups_inline ? ", \"max_groups_inline\": \"" + hash_hex(f.max_groups_inline) + "\"" : std::string()) +
               ", \"passes\": " + std::to_string(f.passes) +
               ", \"est_gpu_ms\": " + std::to_string(f.est_ns / 1000000ull) +
               ", \"est_gpu_max_ms\": " + std::to_string(f.est_max_ns / 1000000ull) + ", \"top_pass\": {\"hash\": \"" +
               hash_hex(f.top_hash) + "\", \"kind\": \"" + (f.top_compute ? "compute" : "render") +
               "\", \"avg_ms\": " + std::to_string(f.top_ns / 1000000ull) + ", \"max_ms\": " +
               std::to_string(f.top_max_ns / 1000000ull) + "}, \"compute_shaders\": " + f.pipes + "}";
    }

    // The submits the GPU had not finished (JSON, oldest first) into stats.device_lost_inflight; kept when
    // nothing is in flight any more (a second call for the same loss). The first entry is the oldest
    // incomplete submit ("oldest_incomplete": true), the one a DEVICE_HUNG most likely is; submits beyond the
    // record's capacity were newer and are summarised by a trailing {"dropped_newer": ...} entry.
    void note_lost_inflight() {
        breadcrumb_at_loss();
        std::lock_guard<std::mutex> lock(inflight_mu);
        if (inflight.empty()) return;
        const uint64_t t = now_ns();
        std::string o = "[";
        for (const InflightSubmit& f : inflight.kept()) {
            if (o.size() > 1) o += ", ";
            o += submit_json(f, t, &f == inflight.oldest());
        }
        if (const auto d = inflight.dropped_summary(); d.count) {
            if (o.size() > 1) o += ", ";
            o += "{\"dropped_newer\": " + std::to_string(d.count) + ", \"first_seq\": " + std::to_string(d.first_seq) +
                 ", \"last_seq\": " + std::to_string(d.last_seq) + ", \"first_frame\": " + std::to_string(d.first_frame) +
                 ", \"last_frame\": " + std::to_string(d.last_frame) + ", \"draws\": " + std::to_string(d.draws) +
                 ", \"dispatches\": " + std::to_string(d.dispatches) + "}";
        }
        o += "]";
        stats.device_lost_inflight = o;
        // The runtime helpers (inline modules) the record names, so their text hashes can be read.
        std::set<uint64_t> named;
        for (const InflightSubmit& f : inflight.kept())
            for (uint64_t h : f.inlines)
                if (named.insert(h).second)
                    if (auto it = inline_sigs.find(h); it != inline_sigs.end())
                        std::fprintf(stderr, "[native_exec] in-flight inline cs %s: %s\n", hash_hex(h).c_str(), it->second.c_str());
        inflight.clear();
    }

    // ---- --reorder-measure (reorder_window_model.h, #663): how many passes a reordering window would save.
    // Measurement only: the recorded commands are read, never changed. Fed one packet at a time from
    // execute(), so the commands are seen before either encode path (present / early read-back flush) runs.
    struct ReorderBind {
        std::vector<RwAccess> acc;
        std::vector<uint32_t> binding;  // parallel to `acc`: the descriptor's binding number (kNoBinding: not a binding)
        bool known = true;
        bool refinable = false;  // a created group in the pipeline's own numbering: the shader's access can narrow its bindings
    };
    static constexpr uint32_t kNoBinding = UINT32_MAX;
    std::shared_ptr<const ShaderBindingAccess> reorder_sa;  // the active pipeline's binding access (null: unknown / remapped)
    std::vector<ReorderWindow> reorder_models;
    std::vector<ReorderBind> reorder_binds;  // by group index, as set since the pass began
    std::array<std::optional<RwAccess>, kGpuMaxVertexBuffers> reorder_vbs;
    std::optional<RwAccess> reorder_ib;
    enum class ReorderMode : uint8_t { None, Render, Compute } reorder_mode = ReorderMode::None;
    size_t reorder_scanned = 0;  // pass_cmds already fed
    uint64_t reorder_seen_presents = 0, reorder_seen_flushes = 0;
    std::unordered_set<const void*> reorder_dummy_views;
    size_t reorder_dummy_count = SIZE_MAX;
    std::vector<RwAccess> reorder_scratch;
    int reorder_swapchain = 0;  // the swapchain's identity in access sets
    // Why a set binding / draw / dispatch was unknown (stats "reorder_unknown"), per occurrence.
    enum ReorderUnknown : size_t { kRuInvalid, kRuNoDesc, kRuViewUntraced, kRuTwinTexMissing, kRuEntryView, kRuV1Group,
                                   kRuIndirectMissing, kRuCount };
    static constexpr const char* kReorderUnknownNames[kRuCount] = {
        "invalid_group", "no_descriptor", "view_untraced", "twin_texture_missing", "entry_view_untraced", "v1_group",
        "indirect_buffer_missing"};
    std::array<uint64_t, kRuCount> reorder_unknown{};
    // How the access sets were resolved (stats "reorder_resolved"), per occurrence: a group read from its
    // descriptor alone (no Dawn object / no created-group record), and the bindings the pipeline's shader access
    // took out (never named) or turned into reads (declared read_write, never stored through).
    enum ReorderResolved : size_t { kRrDescOnly, kRrNoInfo, kRrUnreferenced, kRrReadOnly, kRrKept, kRrCount };
    static constexpr const char* kReorderResolvedNames[kRrCount] = {
        "group_no_dawn_object", "group_no_record", "binding_unreferenced", "binding_read_only", "binding_kept"};
    std::array<uint64_t, kRrCount> reorder_resolved{};

    template <typename F>
    void reorder_each(F f) {
        for (ReorderWindow& m : reorder_models) f(m);
    }
    void reorder_clear_binds() {
        reorder_binds.clear();
        reorder_sa.reset();
        for (auto& v : reorder_vbs) v.reset();
        reorder_ib.reset();
    }
    // Before a packet: an early read-back flush (end of the previous batch) took the head of pass_cmds; the
    // tail it left was already fed.
    void reorder_sync() {
        if (reorder_models.empty()) {
            reorder_models.emplace_back(0, true);  // upper bound: attachments / load ops only, whole segment
            reorder_models.emplace_back(8);
            reorder_models.emplace_back(64);
            reorder_models.emplace_back(64, false, true);  // W=64 with the descriptor's buffer ranges (an estimate)
        }
        if (stats.early_readback_flushes != reorder_seen_flushes || pass_cmds.size() < reorder_scanned) {
            reorder_seen_flushes = stats.early_readback_flushes;
            reorder_each([](ReorderWindow& m) { m.barrier(); });
            reorder_scanned = pass_cmds.size();
        }
    }
    // After a packet: feeds the commands it recorded; a present ends the frame.
    void reorder_feed() {
        if (stats.present_packets != reorder_seen_presents) {
            reorder_seen_presents = stats.present_packets;
            reorder_each([](ReorderWindow& m) { m.end_frame(); });
            reorder_clear_binds();
            reorder_mode = ReorderMode::None;
            reorder_scanned = pass_cmds.size();
            return;
        }
        if (pass_cmds.size() < reorder_scanned) {  // BeginFrame / a dropped frame
            reorder_each([](ReorderWindow& m) { m.barrier(); });
            reorder_scanned = 0;
        }
        for (; reorder_scanned < pass_cmds.size(); ++reorder_scanned) reorder_cmd(pass_cmds[reorder_scanned]);
    }

    // size: the bound range the descriptor names (0: to the end of the buffer), for the tight-range estimate.
    static RwAccess reorder_buffer(const wgpu::Buffer& b, uint64_t offset, bool write, uint64_t size = 0) {
        RwAccess a;
        a.res = b.Get();
        a.write = write;
        // to the end of the buffer: covers every size fix the executor applies (min-size extension, the remap)
        a.lo = offset;
        a.hi = b.GetSize();
        a.hi_tight = size && size < a.hi - std::min(a.hi, offset) ? offset + size : a.hi;
        return a;
    }
    std::optional<RwAccess> reorder_buffer_id(uint32_t id, uint64_t offset) {
        auto it = buffers.find(id);
        if (it == buffers.end() || !it->second.buffer) return std::nullopt;
        return reorder_buffer(it->second.buffer, offset, false);
    }
    static RwAccess reorder_texture(const void* tex, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers,
                                    uint8_t aspects, bool write, bool attachment) {
        RwAccess a;
        a.res = tex;
        a.texture = true;
        a.write = write;
        a.attachment = attachment;
        a.mip_base = mip;
        a.mip_count = mips;
        a.layer_base = layer;
        a.layer_count = layers;
        a.aspects = aspects;
        return a;
    }
    static uint8_t reorder_aspects(wgpu::TextureAspect a) {
        return a == wgpu::TextureAspect::StencilOnly ? 2 : a == wgpu::TextureAspect::DepthOnly ? 1 : 3;
    }

    // Everything a group set by the stream can reach, from the packet-time descriptor alone: its real resources
    // (the remap binds from them too; a group over a per-stage limit has no Dawn object and is only this), the
    // textures behind its depth / norm16 / stencil views. The access of each binding follows the layout entry
    // (uniform, read-only storage, texture: reads; storage, storage texture: writes) and is narrowed to what the
    // pipeline's shader does with it at the draw / dispatch (reorder_gather). The created group's record
    // (BgInfo) only serves as a cross-check: it is capped and purged, so a group without one is not unknown.
    // A bound view the executor cannot trace to a texture and no twin accounts for makes the group unknown.
    ReorderBind reorder_resolve(const SetBindGroup2Cmd& c) {
        ReorderBind r;
        auto bit = c.bind_group ? bg_infos.find(c.bind_group.Get()) : bg_infos.end();
        const BgInfo* info = bit != bg_infos.end() && bit->second ? bit->second.get() : nullptr;
        if (dummy_views.size() != reorder_dummy_count) {
            reorder_dummy_count = dummy_views.size();
            reorder_dummy_views.clear();
            for (const auto& kv : dummy_views) reorder_dummy_views.insert(kv.second.Get());
        }
        const BgDesc* d = c.desc.get();
        uint32_t untraced = 0;
        if (info)
            for (const wgpu::BindGroupEntry& e : info->entries) {
                if (!e.textureView) continue;
                auto it = view_meta.find(e.textureView.Get());
                if ((it != view_meta.end() && it->second.tex) || reorder_dummy_views.count(e.textureView.Get())) continue;
                ++untraced;
            }
        switch (reorder_group_gap(c.invalid, d != nullptr, info != nullptr, untraced,
                                  d && (!d->twin_texs.empty() || !d->read_texs.empty()))) {
        case ReorderGroupGap::Invalid:
            ++reorder_unknown[kRuInvalid];
            r.known = false;
            return r;
        case ReorderGroupGap::NoDescriptor:
            ++reorder_unknown[kRuNoDesc];
            r.known = false;
            return r;
        case ReorderGroupGap::EntryViewUntraced:
            ++reorder_unknown[kRuEntryView];
            r.known = false;
            break;
        case ReorderGroupGap::None:
            break;
        }
        if (!c.bind_group) ++reorder_resolved[kRrDescOnly];
        else if (!info) ++reorder_resolved[kRrNoInfo];
        r.refinable = static_cast<bool>(c.bind_group);
        for (size_t i = 0; i < d->model.size() && i < d->handles.size(); ++i) {
            const RemapResource& m = d->model[i];
            const BgHandles& h = d->handles[i];
            if (h.buffer) {
                uint64_t off = m.buffer_offset;
                if (m.has_dynamic_offset) {
                    if (m.dynamic_offset_index < c.offsets.size()) off += c.offsets[m.dynamic_offset_index];
                    else off = 0;
                }
                r.acc.push_back(reorder_buffer(h.buffer, off, m.kind == WgslBindingKind::Storage, m.buffer_size));
                r.binding.push_back(m.binding);
            } else if (h.view) {
                auto it = view_meta.find(h.view.Get());
                if (it == view_meta.end() || !it->second.tex) {
                    ++reorder_unknown[kRuViewUntraced];
                    r.known = false;
                    continue;
                }
                const TexViewMeta& vm = it->second;
                r.acc.push_back(reorder_texture(vm.tex.Get(), vm.base_mip, vm.mip_count, vm.base_layer, vm.layer_count,
                                                reorder_aspects(vm.aspect), m.kind == WgslBindingKind::StorageTexture,
                                                false));
                r.binding.push_back(m.binding);
            }
        }
        for (const std::vector<uint32_t>* ids : {&d->twin_texs, &d->read_texs})
            for (uint32_t id : *ids) {
                auto it = textures.find(id);
                if (it == textures.end() || !it->second.texture) {
                    ++reorder_unknown[kRuTwinTexMissing];
                    r.known = false;
                } else {
                    r.acc.push_back(reorder_texture(it->second.texture.Get(), 0, UINT32_MAX, 0, UINT32_MAX, 3, false, false));
                    r.binding.push_back(kNoBinding);
                }
            }
        return r;
    }

    // The accesses of a draw / dispatch with the current bindings, into reorder_scratch; false: unknown.
    bool reorder_gather(std::optional<std::pair<uint32_t, uint64_t>> indirect, bool draw) {
        reorder_scratch.clear();
        bool known = true;
        for (size_t g = 0; g < reorder_binds.size(); ++g) {
            const ReorderBind& b = reorder_binds[g];
            known = known && b.known;
            for (size_t k = 0; k < b.acc.size(); ++k) {
                RwAccess a = b.acc[k];
                if (reorder_sa && b.refinable && b.binding[k] != kNoBinding) {
                    const bool was_write = a.write;
                    if (!rw_refine(a, reorder_sa->of(static_cast<uint32_t>(g), b.binding[k]))) {
                        ++reorder_resolved[kRrUnreferenced];
                        continue;
                    }
                    ++reorder_resolved[was_write && !a.write ? kRrReadOnly : kRrKept];
                }
                reorder_scratch.push_back(a);
            }
        }
        if (draw) {
            for (const auto& v : reorder_vbs)
                if (v) reorder_scratch.push_back(*v);
            if (reorder_ib) reorder_scratch.push_back(*reorder_ib);
        }
        if (indirect) {
            if (auto a = reorder_buffer_id(indirect->first, indirect->second)) reorder_scratch.push_back(*a);
            else {
                ++reorder_unknown[kRuIndirectMissing];
                known = false;
            }
        }
        return known;
    }

    void reorder_begin_pass(const BeginPassCmd& b) {
        uint64_t key = 1469598103934665603ull;
        auto mix = [&](uint64_t v) { key = (key ^ v) * 1099511628211ull; };
        bool loads = true, stores = true;
        std::vector<RwAccess> atts;
        mix(b.color_count);
        for (uint32_t i = 0; i < b.color_count && i < b.colors.size(); ++i) {
            const ColorAtt& a = b.colors[i];
            mix(a.texture_id);
            mix(a.base_mip);
            mix(a.base_layer);
            mix(a.fmt);
            mix(a.samples);
            if (a.texture_id == 0) continue;
            loads = loads && a.load == LoadOp::Load;
            stores = stores && a.store == StoreOp::Store;
            const void* tex = &reorder_swapchain;
            bool vol = false;
            if (!a.swapchain) {
                auto it = textures.find(a.texture_id);
                if (it == textures.end() || !it->second.texture) continue;
                tex = it->second.texture.Get();
                vol = it->second.geom.dimension == 2;
            }
            atts.push_back(reorder_texture(tex, a.base_mip, 1, vol ? 0 : a.base_layer, vol ? UINT32_MAX : 1, 3, true, true));
        }
        mix(b.has_ds);
        if (b.has_ds) {
            const GpuRenderPassDepthStencilAttachment& d = b.ds;
            mix(d.texture_id);
            mix(d.view.base_mip_level);
            mix(d.view.base_array_layer);
            mix(b.ds_fmt);
            mix(d.depth_read_only);
            mix(d.stencil_read_only);
            constexpr auto kLoad = static_cast<uint8_t>(GpuLoadOp::Load);
            constexpr auto kDiscard = static_cast<uint8_t>(GpuStoreOp::Discard);
            loads = loads && (d.depth_read_only || d.depth_load_op == 0 || d.depth_load_op == kLoad) &&
                    (d.stencil_read_only || d.stencil_load_op == 0 || d.stencil_load_op == kLoad);
            stores = stores && d.depth_store_op != kDiscard && d.stencil_store_op != kDiscard;
            auto it = textures.find(d.texture_id);
            if (it != textures.end() && it->second.texture)
                atts.push_back(reorder_texture(it->second.texture.Get(), d.view.base_mip_level, 1, d.view.base_array_layer,
                                               1, 3, !(d.depth_read_only && d.stencil_read_only), true));
        }
        reorder_each([&](ReorderWindow& m) { m.begin_render(key, loads, stores, atts); });
    }

    void reorder_cmd(const PassCmd& c) {
        if (const auto* bp = std::get_if<BeginPassBox>(&c)) {
            reorder_clear_binds();
            reorder_mode = ReorderMode::Render;
            if (*bp) reorder_begin_pass(**bp);
        } else if (std::get_if<EndPassCmd>(&c)) {
            if (reorder_mode == ReorderMode::Render) {
                reorder_each([](ReorderWindow& m) { m.end_render(); });
                reorder_clear_binds();
                reorder_mode = ReorderMode::None;
            }
        } else if (const auto* sp = std::get_if<SetPipelineCmd>(&c)) {
            reorder_sa.reset();  // the remapped group 0 is numbered by the shader, not by the stream
            if (auto it = render_pipelines.find(sp->id); it != render_pipelines.end() && !it->second.auto_meta.remap)
                if (it->second.access && it->second.access->known) reorder_sa = it->second.access;
        } else if (const auto* cp = std::get_if<SetComputePipelineCmd>(&c)) {
            if (reorder_mode != ReorderMode::Compute) {
                reorder_clear_binds();
                reorder_mode = ReorderMode::Compute;
            }
            reorder_sa.reset();
            auto it = compute_pipelines.find(cp->id);
            auto mit = compute_meta.find(cp->id);
            if (it != compute_pipelines.end() && mit != compute_meta.end() && !mit->second.remap && it->second.access &&
                it->second.access->known)
                reorder_sa = it->second.access;
        } else if (const auto* bg = std::get_if<SetBindGroup2Cmd>(&c)) {
            if (bg->group >= 32) return;
            if (reorder_binds.size() <= bg->group) reorder_binds.resize(bg->group + 1);
            reorder_binds[bg->group] = reorder_resolve(*bg);
        } else if (const auto* b1 = std::get_if<SetBindGroup1Cmd>(&c)) {
            if (b1->group >= 32) return;
            if (reorder_binds.size() <= b1->group) reorder_binds.resize(b1->group + 1);
            ++reorder_unknown[kRuV1Group];
            reorder_binds[b1->group] = ReorderBind{};
            reorder_binds[b1->group].known = false;
        } else if (const auto* vb = std::get_if<SetVertexBufferCmd>(&c)) {
            if (vb->slot < reorder_vbs.size()) reorder_vbs[vb->slot] = reorder_buffer_id(vb->id, vb->offset);
        } else if (const auto* ib = std::get_if<SetIndexBufferCmd>(&c)) {
            reorder_ib = reorder_buffer_id(ib->id, ib->offset);
        } else if (std::get_if<DrawCmd>(&c) || std::get_if<DrawIndexedCmd>(&c)) {
            const bool known = reorder_gather(std::nullopt, true);
            reorder_each([&](ReorderWindow& m) { m.draw(reorder_scratch, known); });
        } else if (std::get_if<DispatchCmd>(&c)) {
            const bool known = reorder_gather(std::nullopt, false);
            reorder_each([&](ReorderWindow& m) { m.dispatch(reorder_scratch, known); });
        } else if (const auto* in = std::get_if<IndirectCmd>(&c)) {
            const bool known = reorder_gather(std::make_pair(in->id, in->offset), in->kind != 2);
            if (in->kind == 2) reorder_each([&](ReorderWindow& m) { m.dispatch(reorder_scratch, known); });
            else reorder_each([&](ReorderWindow& m) { m.draw(reorder_scratch, known); });
        } else if (std::get_if<QueryCmd>(&c)) {
            if (reorder_mode == ReorderMode::Render) reorder_each([](ReorderWindow& m) { m.pin(); });
            else reorder_each([](ReorderWindow& m) { m.barrier(); });
        } else if (std::get_if<ReadbackCmd>(&c) || std::get_if<CopyTextureCmd>(&c) || std::get_if<ResolveQueryCmd>(&c)) {
            reorder_each([](ReorderWindow& m) { m.barrier(); });  // the title's bindings survive (end_for_copy)
        }
    }

    // ---- packets ----

    void reset_frame_state() {
        frame_passes.clear();
        frame_pass_count = 0;
        dump_passes.clear();
        dump_storage.clear();
        dump_run_ends.clear();
        dump_run_storage.clear();
        dump_work.clear();
        dump_sampled.clear();
        if (!options.dump_targets_at.empty()) frame_start_counters = dump_counters_now();
        clear_color = kDefaultClearColor;
        pass_cmds.clear();
        remap = RemapState{};
    }

    // The worker's `_packetError` (a rejected v2 / texture packet), counted per opcode.
    void packet_error(uint16_t op, const std::string& message) {
        ++stats.packet_errors;
        if (op < kOpcodeSlots) ++stats.packet_errors_by_opcode[op];
        stats.last_packet_error = message;
        std::string kind = std::to_string(op) + ": " + normalize_device_error(message);
        if (stats.packet_error_kinds.size() < 48 || stats.packet_error_kinds.count(kind)) ++stats.packet_error_kinds[kind];
        else ++stats.packet_error_kinds["(other)"];
    }

    void note_bind_group_validity(uint32_t id, bool valid) {
        if (valid) {
            invalid_bind_group_ids.erase(id);
            return;
        }
        invalid_bind_group_ids.insert(id);
        ++stats.invalid_bind_groups;
    }

    // Runs `create` (a Dawn object creation) inside a validation error scope: false when Dawn rejected it.
    // The error is still counted as the uncaptured callback would (device_errors, its kind), so a tracked
    // invalid object is never hidden from the report; the caller marks the object invalid.
    // Dawn's error scopes are synchronous: the pop's callback runs inside PopErrorScope (AllowSpontaneous), so
    // no WaitAny round trip per created object; WaitAny only when it did not.
    // A creation replayed onto a recovered device (journal_replay) raises the error it raised the first time
    // (a title layout over a per-stage limit, ...): counted apart, not as a new device error.
    bool replayed_error() {
        if (!replaying) return false;
        ++stats.recovery_replay_device_errors;
        device_error_kinds.record_replayed();
        return true;
    }

    template <class F>
    bool created_valid(F&& create) {
        device.PushErrorScope(wgpu::ErrorFilter::Validation);
        create();
        struct ScopeResult {
            bool done = false;
            bool error = false;
            std::string message;
        } sr;
        const wgpu::Future fut = device.PopErrorScope(
            wgpu::CallbackMode::AllowSpontaneous,
            [](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView msg, ScopeResult* out) {
                out->error = type != wgpu::ErrorType::NoError && type != wgpu::ErrorType::Unknown;
                if (out->error) out->message = to_string(msg);
                out->done = true;
            },
            &sr);
        if (!sr.done) {
            ++stats.scope_pop_waits;
            instance.WaitAny(fut, kWaitForever);
        }
        if (!sr.error) return true;
        if (replayed_error()) return false;
        ++stats.device_errors;
        stats.last_device_error = sr.message;
        device_error_kinds.record(cur_opcode, sr.message);
        if (stats.device_error_log.size() < 20) stats.device_error_log.push_back(sr.message);
        if (options.gpu_validation) record_validation("scope-object", sr.message, validation_cur_packet, validation_cur_opcode);
        return false;
    }

    static uint64_t now_ns() {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    // ---- memory timeline (memory_model.h) ----

    static uint32_t texel_bits(wgpu::TextureFormat f) {
        using F = wgpu::TextureFormat;
        switch (f) {
            case F::R8Unorm: case F::R8Snorm: case F::R8Uint: case F::R8Sint: case F::Stencil8:
                return 8;
            case F::R16Uint: case F::R16Sint: case F::R16Float: case F::R16Unorm: case F::R16Snorm: case F::RG8Unorm:
            case F::RG8Snorm: case F::RG8Uint: case F::RG8Sint: case F::Depth16Unorm:
                return 16;
            case F::RG32Float: case F::RG32Uint: case F::RG32Sint: case F::RGBA16Uint: case F::RGBA16Sint:
            case F::RGBA16Float: case F::RGBA16Unorm: case F::RGBA16Snorm: case F::Depth32FloatStencil8:
                return 64;
            case F::RGBA32Float: case F::RGBA32Uint: case F::RGBA32Sint:
                return 128;
            case F::BC1RGBAUnorm: case F::BC1RGBAUnormSrgb: case F::BC4RUnorm: case F::BC4RSnorm:
                return 4;
            case F::BC2RGBAUnorm: case F::BC2RGBAUnormSrgb: case F::BC3RGBAUnorm: case F::BC3RGBAUnormSrgb:
            case F::BC5RGUnorm: case F::BC5RGSnorm: case F::BC6HRGBUfloat: case F::BC6HRGBFloat: case F::BC7RGBAUnorm:
            case F::BC7RGBAUnormSrgb:
                return 8;
            default:
                return 32;
        }
    }
    static uint64_t tex_bytes(const wgpu::Texture& t) {
        if (!t) return 0;
        return texture_storage_bytes(t.GetWidth(), t.GetHeight(), t.GetDepthOrArrayLayers(), t.GetMipLevelCount(),
                                     t.GetSampleCount(), texel_bits(t.GetFormat()),
                                     t.GetDimension() == wgpu::TextureDimension::e3D);
    }

    MemorySample memory_sample(const char* tag) const {
        MemorySample s;
        s.tag = tag;
        s.t_ms = (now_ns() - mem_t0_ns) / 1000000ull;
        s.presents = stats.present_packets;
        playgta6::os::GpuMemoryUsage g;
        if (playgta6::os::gpu_memory_usage(&g)) {
            s.gpu_local_usage = g.local_usage;
            s.gpu_local_budget = g.local_budget;
            s.gpu_nonlocal_usage = g.nonlocal_usage;
            s.gpu_nonlocal_budget = g.nonlocal_budget;
        }
        playgta6::os::process_memory_bytes(&s.process_private, &s.process_working_set, nullptr);
        playgta6::os::system_commit_bytes(&s.system_commit, &s.system_commit_limit);
        std::unordered_set<const void*> live;
        live.reserve(textures.size() * 2);
        s.buffers = buffers.size();
        for (const auto& kv : buffers) {
            s.buffer_bytes += kv.second.size;
            note_top_buffer(s.top_buffers, kv.first, kv.second.usage, kv.second.size);
        }
        for (const auto& kv : textures) {
            const TextureEntry& t = kv.second;
            live.insert(t.texture.Get());
            s.texture_bytes += tex_bytes(t.texture);
            s.texture_views += t.views.size() + (t.default_view ? 1 : 0);
            auto twin = [&](const wgpu::Texture& x) {
                if (!x) return;
                live.insert(x.Get());
                ++s.twin_textures;
                s.twin_bytes += tex_bytes(x);
            };
            for (const TwinSlot& ts : t.twins) twin(ts.tex);
            twin(t.norm_twin.tex);
        }
        s.textures = textures.size();
        for (const auto& kv : alias_tex_pool)
            for (const AliasTexEntry& entry : kv.second) {
                if (!entry.tex) continue;
                live.insert(entry.tex.Get());
                ++s.alias_textures;
                s.alias_texture_bytes += entry.bytes;
            }
        const AliasScratchStats& as = alias_scratch_pool.stats();
        s.alias_buffers = as.live_count;
        s.alias_buffer_bytes = as.live_bytes;
        for (const auto& kv : snap_textures)
            for (const wgpu::Texture& x : kv.second) {
                live.insert(x.Get());
                ++s.snap_textures;
                s.snap_texture_bytes += tex_bytes(x);
            }
        auto snap_buf = [&](const wgpu::Buffer& b) {
            if (!b) return;
            ++s.snap_buffers;
            s.snap_buffer_bytes += b.GetSize();
        };
        for (const wgpu::Buffer& b : snap_buffers) snap_buf(b);
        for (const wgpu::Buffer& b : snap_free) snap_buf(b);
        for (const wgpu::Texture& x : dummy_textures) live.insert(x.Get());
        s.dummy_objects = dummy_buffers.size() + dummy_samplers.size() + dummy_views.size() + dummy_textures.size() +
                          unref_dummy_w.size() + unref_dummy_r.size();
        s.bind_groups = bind_groups.size();
        s.bind_groups_evicted = bg_evicted.size();
        s.bind_group_layouts = bgls.size() + layouts_by_content.size() + manifest_bgls.size();
        s.pipeline_layouts = pipeline_layouts.size();
        s.render_pipelines = render_pipelines.size();
        s.compute_pipelines = compute_pipelines.size();
        s.shader_modules = shaders.size();
        s.samplers = samplers.size();
        s.query_sets = query_sets.size();
        s.bg_infos = bg_infos.size();
        s.bg_descs = bg_descs.size();
        s.view_meta = view_meta.size();
        s.remap_cache = remap_cache.size();
        // Textures a cache still references that no table owns any more (the swapchain / intermediate /
        // overlay textures are never in view_meta).
        std::unordered_set<const void*> dead;
        auto note = [&](const wgpu::Texture& x) {
            if (!x || live.count(x.Get()) || x.Get() == intermediate.Get() || x.Get() == offscreen.Get()) return;
            if (dead.insert(x.Get()).second) s.dead_texture_bytes_pinned += tex_bytes(x);
        };
        for (const auto& kv : view_meta) note(kv.second.tex);
        for (const auto& kv : bg_infos)
            for (const BgTexInfo& t : kv.second->texs) note(t.meta.tex);
        s.dead_textures_pinned = dead.size();
        s.retired_pending = retired_tex.size() + retired_buf.size() + retired_bg.size();
        s.journal_bytes = journal_bytes_now();
        s.pending_maps = pending_maps;
        // Dawn's own view of what the device holds (#663: the part of the process commit that lives and dies
        // with the device and no table of ours names).
        if (device && !lost) {
            const dawn::native::MemoryUsageInfo mu = dawn::native::ComputeEstimatedMemoryUsageInfo(device.Get());
            s.dawn_est_total = mu.totalUsage;
            s.dawn_est_buffers = mu.buffersUsage;
            s.dawn_est_textures = mu.texturesUsage;
            s.dawn_est_depth = mu.depthStencilTexturesUsage;
            s.dawn_est_msaa = mu.msaaTexturesUsage;
            const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
            s.dawn_alloc_used = am.totalUsedMemory;
            s.dawn_alloc_allocated = am.totalAllocatedMemory;
            s.dawn_alloc_lazy_used = am.totalLazyUsedMemory;
            s.dawn_alloc_lazy_allocated = am.totalLazyAllocatedMemory;
            // The dump walks every Dawn object: only when this sample can become the peak (or is tagged).
            if (*tag || s.gpu_local_usage > mem_timeline.peak().gpu_local_usage) {
                struct Collector final : dawn::native::MemoryDump {
                    DawnDumpFold fold;
                    void AddScalar(const char* name, const char* key, const char* units, uint64_t value) override {
                        fold.add(name, key, units, value);
                    }
                    void AddString(const char*, const char*, const std::string&) override {}
                };
                Collector c;
                dawn::native::DumpMemoryStatistics(device.Get(), &c);
                s.dawn_dump = c.fold.json();
            }
        }
        return s;
    }
    // Byte counters of the executor's host-heap holders for the boot report's host_memory owners (os/host_memory.h).
    // WGSL text: only modules no shader worker owns right now (queued and not ready: the worker's fields).
    void note_host_owners() const {
        using playgta6::os::HostOwner;
        uint64_t wgsl = 0;
        for (const auto& kv : shaders) {
            const ShaderEntry& e = *kv.second;
            if (!e.queued || e.ready.load(std::memory_order_acquire)) wgsl += e.code.capacity();
        }
        playgta6::os::host_memory_set_owner_bytes(HostOwner::kShaderWgsl, wgsl);
        uint64_t deferred = 0;
        for (const auto* m : {&deferred_render, &deferred_compute}) {
            for (const auto& kv : *m) deferred += kv.second.payload.capacity();
        }
        playgta6::os::host_memory_set_owner_bytes(HostOwner::kDeferredPipelines, deferred);
        uint64_t replay = replay_rec ? replay_rec->text_bytes() : 0;
        {
            std::lock_guard<std::mutex> lock(replay_reg_mu);
            replay += replay_text_bytes;
        }
        playgta6::os::host_memory_set_owner_bytes(HostOwner::kReplayText, replay);
    }
    // About once a second: Dawn's allocator heaps and the live buffer bytes for the boot report's budget time
    // series (guest/budget_series.h), read from the monitor thread. Reporting only.
    uint64_t probe_next_ms = 0;
    void publish_gpu_heap_probe() {
        const uint64_t t_ms = (now_ns() - mem_t0_ns) / 1000000ull;
        if (t_ms < probe_next_ms || !device || lost) return;
        probe_next_ms = t_ms + 1000;
        const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
        uint64_t buffer_bytes = 0;
        for (const auto& kv : buffers) buffer_bytes += kv.second.size;
        playgta6::gpu::GpuHeapProbe& probe = playgta6::gpu::gpu_heap_probe();
        probe.dawn_allocated.store(am.totalAllocatedMemory, std::memory_order_relaxed);
        probe.dawn_used.store(am.totalUsedMemory, std::memory_order_relaxed);
        probe.buffer_bytes.store(buffer_bytes, std::memory_order_relaxed);
    }
    void sample_memory(const char* tag = "") {
        playgta6::os::host_memory_compile_observe(compiles_in_flight());  // every frame: bursts are short
        if (trim_credit.open() && device && !lost) {  // a trim's heaps leave the counter within a few ticks
            const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
            credit_dawn_trim(am.totalAllocatedMemory, am.totalUsedMemory);
        }
        publish_gpu_heap_probe();
        if (!*tag && !mem_timeline.due((now_ns() - mem_t0_ns) / 1000000ull)) return;
        playgta6::os::host_memory_set_journal_bytes(journal_bytes_now());
        note_host_owners();
        playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kShaderModules, shaders.size());
        playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kRenderPipelines, render_pipelines.size());
        playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kComputePipelines, compute_pipelines.size());
        if (device && !lost) {
            playgta6::os::host_memory_set_counter(playgta6::os::HostCounter::kDawnAllocated,
                                                  dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory);
        }
        playgta6::os::host_memory_sample_periodic();  // peak private commit for the boot report's host_memory
        const MemorySample sample = memory_sample(tag);
        mem_timeline.push(sample);
        trim_dawn_slack(sample);
    }
    // Hands back Dawn's pooled-but-unused allocator heaps when they are a large part of the video memory the
    // device holds (SlackTrimmer, memory_model.h). Runs after a periodic sample, on the executor thread.
    SlackTrimmer slack_trimmer;
    TrimCredit trim_credit;  // the heaps a trim frees leave the allocator counter later (a device tick), see TrimCredit
    // Credits the allocator counter's fall since the last read to the trim that queued the release.
    void credit_dawn_trim(uint64_t allocated, uint64_t used) {
        trim_credit.on_sample((now_ns() - mem_t0_ns) / 1000000ull, allocated, used);
        stats.dawn_trim_freed_mb = trim_credit.freed_bytes() >> 20;
    }
    uint64_t last_slack_check_ms = 0;
    // Advances Dawn's D3D12 command serial and ticks the device until submitted work completes
    // (or `timeout_ns` elapses). Unlike WaitAny(OnSubmittedWorkDone), DeviceTick() drives
    // ResourceAllocatorManager::Tick() so destroyed buffers/textures return to their buddy pools
    // and pooled ID3D12Heaps queued by ReduceMemoryUsage() (Dawn patch 0004) are actually released.
    // Returns true if the device became idle within `timeout_ns`.
    bool drain_dawn_queue_for_trim(uint64_t timeout_ns) {
        if (!device || !queue || lost) return false;
        queue.Submit(0, nullptr);
        pending_queue_write_bytes = 0;
        const uint64_t t0 = now_ns();
        bool idle = false;
        while (true) {
            if (!device || lost || dawn::native::IsDeviceLost(device.Get())) break;
            const bool busy = dawn::native::DeviceTick(device.Get());
            if (!busy) {
                idle = true;
                break;
            }
            const uint64_t elapsed_ns = now_ns() - t0;
            if (elapsed_ns >= timeout_ns) break;
            if (elapsed_ns < 1000000ull) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        instance.ProcessEvents();
        return idle && device && !lost;
    }
    void trim_dawn_slack_values(uint64_t now_ms, uint64_t allocated, uint64_t used,
                                bool force_check = false, bool urgent_eviction = false) {
        created_tex_bytes_since_trim_check = 0;
        if (!device || lost || !options.dawn_trim) return;
        credit_dawn_trim(allocated, used);
        const bool high_pressure_due = should_urgent_trim_dawn_slack(
            now_ms, slack_trimmer.has_run(), slack_trimmer.last_run_ms(), allocated, used);
        if (!urgent_eviction && !high_pressure_due && !slack_trimmer.due(now_ms, allocated, used)) return;
        retired_bytes_purged = 0;

        // Pass 1: move any already-empty pooled 4 MiB D3D12 heaps from PooledResourceMemoryAllocator
        // into HeapAllocator::DeallocateResourceHeap (Dawn patch 0004). On D3D12 ReduceMemoryUsageImpl()
        // always returns false and defers actual ID3D12Heap release until the pending serial completes
        // and DeviceTick() runs, so totalAllocatedMemory does not drop until we submit + tick.
        bool more = dawn::native::ReduceMemoryUsage(device.Get());
        if (!device || lost) return;
        dawn::native::AllocatorMemoryInfo am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
        const uint64_t drain_threshold =
            (force_check || urgent_eviction) ? kForcePressureDrainBytes : kPressureDrainAllocatedBytes;
        bool under_vram_pressure = allocated >= drain_threshold;
        if (!under_vram_pressure) {
            playgta6::os::GpuMemoryUsage g{};
            if (playgta6::os::gpu_memory_usage(&g) && g.local_usage >= drain_threshold) {
                under_vram_pressure = true;
            }
        }
        const uint64_t freed_pass1 =
            am_after.totalAllocatedMemory < allocated ? (allocated - am_after.totalAllocatedMemory) : 0;
        const uint64_t slack_before = allocated > used ? (allocated - used) : 0;
        const uint64_t remaining_slack =
            am_after.totalAllocatedMemory > am_after.totalUsedMemory
                ? (am_after.totalAllocatedMemory - am_after.totalUsedMemory)
                : 0;
        bool drain_idle = true;
        uint64_t credit_alloc_start = allocated;
        uint64_t credit_used_start = used;
        const bool want_drain = should_drain_dawn_trim_queue(
            static_cast<bool>(queue), under_vram_pressure, more, urgent_eviction,
            slack_before, remaining_slack, freed_pass1,
            kPressureDrainMinSlackBytes, kAliasScratchTrimDawnMinFreedBytes);
        if (want_drain) {
            constexpr uint64_t kPressureDrainTimeoutNs = 50ull * 1000000ull;
            const uint64_t drain_t0 = now_ns();
            const uint64_t used_before_drain = am_after.totalUsedMemory;
            const uint64_t slack_before_drain = remaining_slack;

            // Step 1: submit & tick to (a) release pooled heaps queued by Pass 1's ReduceMemoryUsage()
            // and (b) retire any recently-destroyed resources into Dawn's buddy heap pools.
            drain_idle = drain_dawn_queue_for_trim(kPressureDrainTimeoutNs);
            if (!device || lost) return;
            const dawn::native::AllocatorMemoryInfo am_mid = dawn::native::GetAllocatorMemoryInfo(device.Get());
            const uint64_t slack_mid =
                am_mid.totalAllocatedMemory > am_mid.totalUsedMemory
                    ? (am_mid.totalAllocatedMemory - am_mid.totalUsedMemory)
                    : 0;

            // Step 2: empty any buddy pools that Step 1 just populated from newly-retired resources.
            more = dawn::native::ReduceMemoryUsage(device.Get());
            if (!device || lost) return;
            am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
            const uint64_t slack_after_reduce2 =
                am_after.totalAllocatedMemory > am_after.totalUsedMemory
                    ? (am_after.totalAllocatedMemory - am_after.totalUsedMemory)
                    : 0;

            // Step 3: if Step 1 retired destroyed resources (or Dawn reported more), submit & tick
            // again so Step 2's newly-queued heaps release now instead of waiting for a later frame.
            const bool retired_new_resources =
                am_mid.totalUsedMemory < used_before_drain || slack_mid > slack_before_drain;
            if (should_drain_dawn_trim_post_reduce(
                    more, retired_new_resources, slack_after_reduce2, kPressureDrainMinSlackBytes)) {
                // Credit Pass 1's immediate drop separately so Step 2+3's release of newly-retired
                // buddy heaps is measured cleanly from `am_mid` without double-counting.
                trim_credit.on_trim(now_ms, credit_alloc_start, credit_used_start,
                                    am_mid.totalAllocatedMemory, am_mid.totalUsedMemory);
                credit_alloc_start = am_mid.totalAllocatedMemory;
                credit_used_start = am_mid.totalUsedMemory;

                const uint64_t elapsed_ns = now_ns() - drain_t0;
                const uint64_t post_budget_ns =
                    elapsed_ns < kPressureDrainTimeoutNs
                        ? (kPressureDrainTimeoutNs - elapsed_ns)
                        : (5ull * 1000000ull);
                drain_idle = drain_dawn_queue_for_trim(post_budget_ns);
                if (!device || lost) return;
                am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
            }
        } else if (queue && remaining_slack >= kPressureDrainMinSlackBytes) {
            // Below VRAM pressure: submit Pass 1's pending serial and give DeviceTick() a tiny budget
            // (2 ms) so idle/WARP devices reclaim pooled heaps promptly without stalling active frames.
            constexpr uint64_t kNormalTrimTickBudgetNs = 2ull * 1000000ull;
            drain_idle = drain_dawn_queue_for_trim(kNormalTrimTickBudgetNs);
            if (!device || lost) return;
            am_after = dawn::native::GetAllocatorMemoryInfo(device.Get());
        }
        trim_credit.on_trim(now_ms, credit_alloc_start, credit_used_start,
                            am_after.totalAllocatedMemory, am_after.totalUsedMemory);
        stats.dawn_trim_freed_mb = trim_credit.freed_bytes() >> 20;
        slack_trimmer.note_run(now_ms, more || (want_drain && !drain_idle));
        ++stats.dawn_trims;
    }
    void trim_dawn_slack(const MemorySample& s) {
        const uint64_t now_ms = (now_ns() - mem_t0_ns) / 1000000ull;
        last_slack_check_ms = now_ms;
        trim_dawn_slack_values(now_ms, s.dawn_alloc_allocated, s.dawn_alloc_used);
    }
    void maybe_trim_dawn_slack(bool force_check = false, bool urgent_eviction = false) {
        if (!device || lost || !options.dawn_trim) return;
        const uint64_t now_ms = (now_ns() - mem_t0_ns) / 1000000ull;
        if (!force_check && !urgent_eviction &&
            now_ms < last_slack_check_ms + HighPressureSlackPolicy{}.min_interval_ms) return;
        last_slack_check_ms = now_ms;
        const dawn::native::AllocatorMemoryInfo am = dawn::native::GetAllocatorMemoryInfo(device.Get());
        trim_dawn_slack_values(now_ms, am.totalAllocatedMemory, am.totalUsedMemory, force_check, urgent_eviction);
    }
    static constexpr uint64_t kPendingUploadFlushBytes = 64ull << 20;
    static constexpr uint64_t kPressureDrainAllocatedBytes = 2200ull << 20;
    static constexpr uint64_t kForcePressureDrainBytes = 1800ull << 20;
    static constexpr uint64_t kPressureDrainMinSlackBytes = 32ull << 20;
    uint64_t pending_queue_write_bytes = 0;
    uint64_t created_tex_bytes_since_trim_check = 0;
    uint64_t retired_bytes_purged = 0;
    void flush_pending_queue_uploads(bool trim_after = false) {
        if (!device || !queue || lost) return;
        if (pending_queue_write_bytes == 0 && !trim_after) return;
        if (pending_queue_write_bytes > 0) {
            queue.Submit(0, nullptr);
            pending_queue_write_bytes = 0;
        }
        instance.ProcessEvents();
        if (trim_after) maybe_trim_dawn_slack(true);
    }
    static void memory_sample_json(std::string& j, const MemorySample& s) {
        constexpr uint64_t MB = 1ull << 20;
        j += "{";
        if (*s.tag) j += std::string("\"tag\": \"") + s.tag + "\", ";
        auto f = [&](const char* k, uint64_t v, bool last = false) {
            j += "\"";
            j += k;
            j += "\": " + std::to_string(v) + (last ? "" : ", ");
        };
        f("t_ms", s.t_ms);
        f("presents", s.presents);
        f("gpu_local_mb", s.gpu_local_usage / MB);
        f("gpu_local_budget_mb", s.gpu_local_budget / MB);
        f("gpu_nonlocal_mb", s.gpu_nonlocal_usage / MB);
        f("gpu_nonlocal_budget_mb", s.gpu_nonlocal_budget / MB);
        f("private_mb", s.process_private / MB);
        f("working_set_mb", s.process_working_set / MB);
        f("system_commit_mb", s.system_commit / MB);
        f("system_commit_limit_mb", s.system_commit_limit / MB);
        f("buffers", s.buffers);
        f("buffer_mb", s.buffer_bytes / MB);
        f("textures", s.textures);
        f("texture_mb", s.texture_bytes / MB);
        f("texture_views", s.texture_views);
        f("twin_textures", s.twin_textures);
        f("twin_mb", s.twin_bytes / MB);
        f("alias_textures", s.alias_textures);
        f("alias_texture_mb", s.alias_texture_bytes / MB);
        f("alias_buffers", s.alias_buffers);
        f("alias_buffer_mb", s.alias_buffer_bytes / MB);
        f("snap_textures", s.snap_textures);
        f("snap_texture_mb", s.snap_texture_bytes / MB);
        f("snap_buffers", s.snap_buffers);
        f("snap_buffer_mb", s.snap_buffer_bytes / MB);
        f("dummy_objects", s.dummy_objects);
        f("bind_groups", s.bind_groups);
        f("bind_groups_evicted", s.bind_groups_evicted);
        f("bind_group_layouts", s.bind_group_layouts);
        f("pipeline_layouts", s.pipeline_layouts);
        f("render_pipelines", s.render_pipelines);
        f("compute_pipelines", s.compute_pipelines);
        f("shader_modules", s.shader_modules);
        f("samplers", s.samplers);
        f("query_sets", s.query_sets);
        f("bg_infos", s.bg_infos);
        f("bg_descs", s.bg_descs);
        f("view_meta", s.view_meta);
        f("remap_cache", s.remap_cache);
        f("dead_textures_pinned", s.dead_textures_pinned);
        f("dead_texture_mb_pinned", s.dead_texture_bytes_pinned / MB);
        f("retired_pending", s.retired_pending);
        f("journal_mb", s.journal_bytes / MB);
        f("pending_maps", s.pending_maps);
        f("dawn_est_total_mb", s.dawn_est_total / MB);
        f("dawn_est_buffers_mb", s.dawn_est_buffers / MB);
        f("dawn_est_textures_mb", s.dawn_est_textures / MB);
        f("dawn_est_depth_mb", s.dawn_est_depth / MB);
        f("dawn_est_msaa_mb", s.dawn_est_msaa / MB);
        f("dawn_alloc_used_mb", s.dawn_alloc_used / MB);
        f("dawn_alloc_allocated_mb", s.dawn_alloc_allocated / MB);
        f("dawn_alloc_lazy_used_mb", s.dawn_alloc_lazy_used / MB);
        f("dawn_alloc_lazy_allocated_mb", s.dawn_alloc_lazy_allocated / MB);
        j += "\"top_buffers\": [";
        for (size_t i = 0; i < kTopBuffers && s.top_buffers[i].bytes != 0; ++i) {
            j += (i ? ", " : "") + std::string("{\"id\": ") + std::to_string(s.top_buffers[i].id) + ", \"usage\": " +
                 std::to_string(s.top_buffers[i].usage) + ", \"bytes\": " + std::to_string(s.top_buffers[i].bytes) + "}";
        }
        j += "], \"dawn_dump\": " + (s.dawn_dump.empty() ? std::string("null") : s.dawn_dump);
        j += "}";
    }
    std::string memory_timeline_json() const {
        std::string j = "{\"interval_ms\": " + std::to_string(mem_timeline.interval_ms()) + ", \"now\": ";
        memory_sample_json(j, memory_sample("now"));
        j += ", \"peak\": ";
        memory_sample_json(j, mem_timeline.peak());
        j += ", \"events\": [";
        for (size_t i = 0; i < mem_timeline.tagged().size(); ++i) {
            if (i) j += ", ";
            memory_sample_json(j, mem_timeline.tagged()[i]);
        }
        j += "], \"samples\": [";
        for (size_t i = 0; i < mem_timeline.samples().size(); ++i) {
            if (i) j += ", ";
            memory_sample_json(j, mem_timeline.samples()[i]);
        }
        j += "]}";
        return j;
    }

    static constexpr uint64_t kSlowPacketNs = 1000ull * 1000000ull;
    std::string slow_note;  // what the current packet materialized (ensure_shader), for the slow log

    void note_slow_packet(uint16_t opcode, uint64_t ns) {
        ++stats.slow_packets;
        stats.slow_packet_max_ns = std::max(stats.slow_packet_max_ns, ns);
        if (stats.slow_packets <= 32) {
            std::fprintf(stderr, "[native_exec] slow packet: opcode %u took %llu ms%s%s\n", static_cast<unsigned>(opcode),
                         static_cast<unsigned long long>(ns / 1000000), slow_note.empty() ? "" : "; ", slow_note.c_str());
        }
    }

    bool dispatch(const Packet& p) {
        if (lost || fatal || gpu_stall_stop.load(std::memory_order_relaxed)) {
            if (!ensure_device()) {
                ++stats.dropped_while_lost;
                return false;
            }
        }
        journal_record(p);
        if (p.opcode == static_cast<uint16_t>(GpuOpcode::DestroyResource) && p.payload_bytes >= 4) journal_prune_packet(p);
        cur_opcode = kDeviceErrorDeferredOpcode;  // deferred pipelines built ahead of this packet
        pump_deferred();
        const uint64_t t0 = now_ns();
        bool r;
        cur_opcode = p.opcode;
        const bool diag_scopes = error_scope_active(options.gpu_error_scopes, unattributed_errors, last_unattributed_present,
                                                    stats.present_packets, error_scoped_total.load());
        if (options.gpu_validation || diag_scopes) {
            validation_cur_packet = validation_packet_index++;
            validation_cur_opcode = p.opcode;
            ++validation_scoped_packets;
            if (diag_scopes) ++stats.error_scope_packets;
            const bool is_present = p.opcode == static_cast<uint16_t>(GpuOpcode::Present);
            const uint64_t present_index = stats.present_packets;
            // A present encodes, finishes and submits the recorded passes: take their context before it is consumed.
            std::string ctx = diag_scopes && is_present ? frame_scope_context() : std::string();
            device.PushErrorScope(wgpu::ErrorFilter::Internal);
            device.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
            device.PushErrorScope(wgpu::ErrorFilter::Validation);
            r = dispatch_op(p);
            if (diag_scopes) {
                const std::string pc = packet_scope_context(p);
                if (!pc.empty()) ctx += (ctx.empty() ? "" : " ") + pc;
            }
            struct Kind {
                const char* scope_kind;
                const char* diag_kind;
            };
            for (const Kind k : {Kind{"scope-validation", "validation"}, Kind{"scope-oom", "out-of-memory"},
                                 Kind{"scope-internal", "internal"}}) {
                struct Ctx {
                    Impl* self;
                    uint64_t packet;
                    uint16_t opcode;
                    uint64_t present_index;
                    Kind kind;
                    bool validation, diag;
                    std::string context;
                };
                auto* c = new Ctx{this, validation_cur_packet, p.opcode, present_index, k, options.gpu_validation, diag_scopes, ctx};
                device.PopErrorScope(
                    wgpu::CallbackMode::AllowSpontaneous,
                    [](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView msg, Ctx* c) {
                        if (type != wgpu::ErrorType::NoError && type != wgpu::ErrorType::Unknown) {
                            // Counted as the uncaptured callback would have (the scope swallowed it), and it
                            // keeps the auto window open while the error recurs.
                            Impl* self = c->self;
                            ++self->stats.device_errors;
                            ++self->unattributed_errors;
                            self->last_unattributed_present = self->stats.present_packets;
                            self->stats.last_device_error = to_string(msg);
                            self->device_error_kinds.record(c->opcode, self->stats.last_device_error);
                            if (self->stats.device_error_log.size() < 20) self->stats.device_error_log.push_back(self->stats.last_device_error);
                            if (c->validation) c->self->record_validation(c->kind.scope_kind, to_string(msg), c->packet, c->opcode);
                            if (c->diag) {
                                c->self->error_scope_log.record(c->kind.diag_kind, to_string(msg), error_scope_phase(c->opcode),
                                                                c->context, c->present_index, c->packet, c->opcode);
                                ++c->self->error_scoped_total;
                            }
                        }
                        delete c;
                    },
                    c);
            }
        } else {
            r = dispatch_op(p);
        }
        const uint64_t dt = now_ns() - t0;
        if (p.opcode < kOpcodeSlots) stats.opcode_ns[p.opcode] += dt;
        if (dt >= kSlowPacketNs) note_slow_packet(p.opcode, dt);
        slow_note.clear();
        return r;
    }

    bool dispatch_op(const Packet& p) {
        const uint16_t op = p.opcode;
        const playgta6::os::HostAllocTagScope alloc_tag(exec_alloc_tag(op));
        bool handled = true;
        const uint32_t n = p.payload_bytes;
        switch (static_cast<GpuOpcode>(op)) {
            case GpuOpcode::Nop:
                break;
            case GpuOpcode::BeginFrame:
                reset_frame_state();
                break;
            case GpuOpcode::ClearColor:
                if (auto c = decode_clear_color(p)) clear_color = *c;
                else ++stats.op_errors;
                break;
            case GpuOpcode::CreateBuffer:
                if (auto c = decode_create_buffer(p)) create_buffer(*c);
                else ++stats.op_errors;
                break;
            case GpuOpcode::WriteBuffer:
                if (n >= sizeof(GpuWriteBufferPayload)) write_buffer(p);
                else ++stats.op_errors;
                break;
            case GpuOpcode::CreateShaderModule:
                if (n >= 16) create_shader_module(p);
                else ++stats.op_errors;
                break;
            case GpuOpcode::Present:
                ++stats.present_packets;
                present();
                pipe_budget.begin_frame();
                replay_maybe_save();
                break;
            case GpuOpcode::DestroyResource:
                if (n >= 4) destroy_resource(read_payload<uint32_t>(p));
                break;
            case GpuOpcode::CreateTexture:
                if (n >= 32) create_texture_v1(p);
                else ++stats.op_errors;
                break;
            case GpuOpcode::CreateTexture2:
                create_texture_v2(p);
                break;
            case GpuOpcode::WriteTexture:
                if (n >= 48) write_texture(p);
                else ++stats.op_errors;
                break;
            case kGpuOpcodeClearTexture:
                if (n >= sizeof(GpuClearTexturePayload)) clear_texture(read_payload<GpuClearTexturePayload>(p).texture_id);
                else packet_error(op, "ClearTexture: payload too short");
                break;
            case GpuOpcode::CreateSampler:
                if (n >= 32) create_sampler_v1(p);
                else ++stats.op_errors;
                break;
            case GpuOpcode::CreateSampler2:
                if (n >= 24) create_sampler_v2(p);
                else packet_error(op, "CreateSampler2: malformed or truncated v2 packet");
                break;
            case GpuOpcode::SetPipeline:
                if (n >= 4) {
                    const uint32_t id = read_payload<uint32_t>(p);
                    auto it = render_pipelines.find(id);
                    pass_cmds.emplace_back(SetPipelineCmd{id, it != render_pipelines.end() && !it->second.pending
                                                                ? it->second.pipeline
                                                                : wgpu::RenderPipeline()});
                } else {
                    ++stats.op_errors;
                }
                break;
            case GpuOpcode::SetVertexBuffer:
                if (n >= 16) {
                    const auto v = read_payload<GpuSetVertexBufferPayload>(p);
                    pass_cmds.emplace_back(SetVertexBufferCmd{v.slot, v.buffer_id, v.offset});
                } else {
                    ++stats.op_errors;
                }
                break;
            case GpuOpcode::SetIndexBuffer:
                if (n >= 16) {
                    const auto v = read_payload<GpuSetIndexBufferPayload>(p);
                    pass_cmds.emplace_back(SetIndexBufferCmd{v.buffer_id, v.index_format, v.offset});
                } else {
                    ++stats.op_errors;
                }
                break;
            case GpuOpcode::Draw:
                if (n >= 16) {
                    const auto v = read_payload<GpuDrawPayload>(p);
                    pass_cmds.emplace_back(DrawCmd{v.vertex_count, v.instance_count, v.first_vertex, v.first_instance});
                } else {
                    ++stats.op_errors;
                }
                break;
            case GpuOpcode::DrawIndexed:
                if (n >= 20) {
                    const auto v = read_payload<GpuDrawIndexedPayload>(p);
                    pass_cmds.emplace_back(
                        DrawIndexedCmd{v.index_count, v.instance_count, v.first_index, v.base_vertex, v.first_instance});
                } else {
                    ++stats.op_errors;
                }
                break;
            case GpuOpcode::SetComputePipeline:
                if (n >= 4) pass_cmds.emplace_back(SetComputePipelineCmd{read_payload<uint32_t>(p)});
                break;
            case GpuOpcode::DispatchCompute:
                if (n >= 12) {
                    const auto v = read_payload<GpuDispatchComputePayload>(p);
                    pass_cmds.emplace_back(DispatchCmd{v.workgroup_x, v.workgroup_y, v.workgroup_z});
                }
                break;
            case GpuOpcode::DrawIndirect:
            case GpuOpcode::DrawIndexedIndirect:
            case GpuOpcode::DispatchIndirect:
                if (n >= 16) {
                    const auto v = read_payload<GpuIndirectPayload>(p);
                    pass_cmds.emplace_back(IndirectCmd{
                        static_cast<uint8_t>(op == static_cast<uint16_t>(GpuOpcode::DrawIndirect)          ? 0
                                             : op == static_cast<uint16_t>(GpuOpcode::DrawIndexedIndirect) ? 1
                                                                                                           : 2),
                        v.buffer_id, v.offset});
                } else {
                    ++stats.op_errors;
                }
                break;
            // ABI v2 (render_state_packets.js handlePacket). A rejected packet is counted as a
            // packet error and is still "handled" (the worker counts it too).
            case GpuOpcode::CreateBindGroupLayout:
                if (!create_bind_group_layout(p)) packet_error(op, pending_error("malformed bind group layout"));
                break;
            case GpuOpcode::CreatePipelineLayout:
                if (!create_pipeline_layout(p)) packet_error(op, pending_error("malformed pipeline layout"));
                break;
            case GpuOpcode::CreateRenderPipeline2:
                if (!(n >= 16 + sizeof(GpuRenderPipelineKey) && create_render_pipeline2(p)))
                    packet_error(op, pending_error("malformed or truncated v2 packet"));
                break;
            case GpuOpcode::CreateComputePipeline2:
                if (!(n >= 32 && create_compute_pipeline2(p))) packet_error(op, pending_error("malformed or truncated v2 packet"));
                break;
            case GpuOpcode::BeginRenderPass:
                if (!(n >= sizeof(GpuBeginRenderPassPayload) && begin_render_pass(p)))
                    packet_error(op, pending_error("malformed or truncated v2 packet"));
                break;
            case GpuOpcode::EndRenderPass:
                pass_cmds.emplace_back(EndPassCmd{});
                break;
            case GpuOpcode::SetViewport:
                if (n >= 24) {
                    const auto v = read_payload<GpuSetViewportPayload>(p);
                    Viewport vp;
                    vp.x = v.x; vp.y = v.y; vp.width = v.width; vp.height = v.height;
                    vp.min_depth = v.min_depth; vp.max_depth = v.max_depth;
                    pass_cmds.emplace_back(ViewportCmd{vp});
                } else {
                    packet_error(op, "malformed or truncated v2 packet");
                }
                break;
            case GpuOpcode::SetScissorRect:
                if (n >= 16) {
                    const auto v = read_payload<GpuSetScissorRectPayload>(p);
                    pass_cmds.emplace_back(ScissorCmd{v.x, v.y, v.width, v.height});
                } else {
                    packet_error(op, "malformed or truncated v2 packet");
                }
                break;
            case GpuOpcode::SetBlendConstant:
                if (n >= 16) {
                    const auto v = read_payload<GpuSetBlendConstantPayload>(p);
                    pass_cmds.emplace_back(BlendConstantCmd{v.r, v.g, v.b, v.a});
                } else {
                    packet_error(op, "malformed or truncated v2 packet");
                }
                break;
            case GpuOpcode::SetStencilReference:
                if (n >= 4) pass_cmds.emplace_back(StencilRefCmd{read_payload<uint32_t>(p)});
                else packet_error(op, "malformed or truncated v2 packet");
                break;
            case GpuOpcode::CreateBindGroup2: {
                // In a validation scope: a group Dawn rejects (an invalid view, a usage mismatch) is tracked
                // as invalid and never encoded (one invalid group in a pass invalidates the command buffer).
                bool ok = true;
                const bool valid = created_valid([&] { ok = create_bind_group2(p); });
                if (!ok) packet_error(op, pending_error("malformed or truncated v2 packet"));
                if (n >= sizeof(GpuCreateBindGroup2Payload)) note_bind_group_validity(read_payload<GpuCreateBindGroup2Payload>(p).id, valid);
                break;
            }
            case GpuOpcode::SetBindGroup2:
                if (!set_bind_group2(p)) packet_error(op, pending_error("malformed or truncated v2 packet"));
                break;
            // v1 pipelines and bind groups (wgpu_worker.js, no reflection registry loaded).
            case GpuOpcode::CreateRenderPipeline:
                if (n >= sizeof(GpuCreateRenderPipelinePayload)) create_render_pipeline1(p);
                else ++stats.op_errors;
                break;
            case GpuOpcode::CreateComputePipeline:
                if (n >= sizeof(GpuCreateComputePipelinePayload)) create_compute_pipeline1(p);
                else ++stats.op_errors;
                break;
            case GpuOpcode::CreateBindGroup:
                if (n >= sizeof(GpuCreateBindGroupPayload)) {
                    const bool valid = created_valid([&] { create_bind_group1(p); });
                    note_bind_group_validity(read_payload<GpuCreateBindGroupPayload>(p).id, valid);
                } else {
                    ++stats.op_errors;
                }
                break;
            case GpuOpcode::SetBindGroup:
                if (n >= sizeof(GpuSetBindGroupPayload)) {
                    const auto v = read_payload<GpuSetBindGroupPayload>(p);
                    auto it = bind_groups.find(v.bind_group_id);
                    pass_cmds.emplace_back(SetBindGroup1Cmd{v.group_index, v.bind_group_id,
                                                            it != bind_groups.end() ? it->second : wgpu::BindGroup()});
                } else {
                    ++stats.op_errors;
                }
                break;
            case kGpuOpcodeCopyTexture:
                if (n >= sizeof(GpuCopyTexturePayload)) {
                    CopyTextureCmd ct{read_payload<GpuCopyTexturePayload>(p), nullptr, nullptr};
                    auto snap = [&](uint32_t id) -> std::shared_ptr<TextureEntry> {
                        auto it = textures.find(id);
                        if (it == textures.end()) return nullptr;
                        auto e = std::make_shared<TextureEntry>();
                        e->texture = it->second.texture;
                        e->geom = it->second.geom;
                        e->usage = it->second.usage;
                        e->sample_count = it->second.sample_count;
                        e->promoted_1d = it->second.promoted_1d;
                        e->bc3d_fallback = it->second.bc3d_fallback;
                        return e;
                    };
                    ct.dst = snap(ct.copy.dst_id);
                    ct.src = snap(ct.copy.src_id);
                    if (!ct.dst || !ct.src)
                        packet_error(op, std::string("CopyTexture: unknown ") + (ct.dst ? "source" : "destination") +
                                             " texture at packet time");
                    else pass_cmds.emplace_back(std::move(ct));
                } else {
                    packet_error(op, "CopyTexture: payload too short");
                }
                break;
            case kGpuOpcodeCreateQuerySet:
                if (n >= sizeof(GpuCreateQuerySetPayload)) create_query_set(read_payload<GpuCreateQuerySetPayload>(p));
                else packet_error(op, "CreateQuerySet: payload too short");
                break;
            case kGpuOpcodeQuery:
                if (n >= sizeof(GpuQueryPayload)) {
                    const auto q = read_payload<GpuQueryPayload>(p);
                    auto it = query_sets.find(q.set_id);
                    if (it == query_sets.end()) ++stats.query_unsupported;
                    else pass_cmds.emplace_back(QueryCmd{it->second, q});
                } else {
                    packet_error(op, "Query: payload too short");
                }
                break;
            case kGpuOpcodeResolveQuery:
                if (n >= sizeof(GpuResolveQueryPayload)) {
                    const auto r = read_payload<GpuResolveQueryPayload>(p);
                    auto it = query_sets.find(r.set_id);
                    auto bit = buffers.find(r.buffer_id);
                    if (it == query_sets.end() || bit == buffers.end()) ++stats.query_unsupported;
                    else pass_cmds.emplace_back(ResolveQueryCmd{it->second, bit->second.buffer, bit->second.size, r});
                } else {
                    packet_error(op, "ResolveQuery: payload too short");
                }
                break;
            case GpuOpcode::ReadbackBuffer:
            case GpuOpcode::ReadbackTexture:
                if (auto r = decode_readback(p)) {
                    ++stats.readbacks_requested;
                    readback_flush_wanted = true;
                    pass_cmds.emplace_back(ReadbackCmd{*r});
                } else {
                    ++stats.op_errors;
                }
                break;
            default:
                handled = false;
                break;
        }
        if (op >= kOpcodeSlots) ++stats.unknown_opcodes;
        else if (handled) ++stats.handled[op];
        else ++stats.unhandled[op];
        return !fatal;
    }

    std::string packet_error_text;
    bool packet_error_set = false;
    bool fail(const std::string& message) {
        packet_error_text = message;
        packet_error_set = true;
        return false;
    }
    std::string pending_error(const char* fallback) {
        std::string s = packet_error_set ? packet_error_text : std::string(fallback);
        packet_error_set = false;
        return s;
    }

    // ---- buffers (M0) ----

    // _handleCreateBuffer: re-creating an id replaces the buffer.
    void create_buffer(const GpuCreateBufferPayload& c) {
        wgpu::BufferDescriptor bd{};
        bd.size = c.byte_size;
        bd.usage = static_cast<wgpu::BufferUsage>(c.usage_flags);
        // A storage buffer can be copied (an aliasing read-only binding is bound through a copy).
        if (c.usage_flags & 0x80u) bd.usage |= wgpu::BufferUsage::CopySrc;
        // --dump-inputs copies whatever a dumped draw binds (a mappable-for-read buffer may not be a copy source).
        if (!options.dump_inputs.empty() && !(bd.usage & wgpu::BufferUsage::MapRead)) bd.usage |= wgpu::BufferUsage::CopySrc;
        // ... and it can be read as a uniform: D3D12 root CBVs address any buffer, and a bind group layout
        // entry of type uniform over a buffer without the usage is a validation error.
        bd.usage |= static_cast<wgpu::BufferUsage>(buffer_usage_with_uniform(c.usage_flags));
        BufferEntry e;
        e.buffer = device.CreateBuffer(&bd);
        e.size = c.byte_size;
        e.usage = c.usage_flags;  // the title's flags: worker-parity checks read these
        buffers[c.id] = std::move(e);
    }

    // _handleWriteBuffer (+ staging_pool.js stageBufferUpload). Both paths land on the queue before
    // the frame's passes, which are encoded at Present, exactly like the worker's.
    void write_buffer(const Packet& p) {
        const uint32_t id = read_payload<uint32_t>(p);
        auto it = buffers.find(id);
        if (it == buffers.end()) return;
        const WriteBufferPlan plan = plan_write_buffer(p, it->second.size);
        switch (plan.path) {
            case WriteBufferPath::Skip:
                return;
            case WriteBufferPath::Padded: {
                if (plan.copy_size == plan.data_len) {
                    queue.WriteBuffer(it->second.buffer, plan.dst_offset, plan.data, plan.data_len);
                } else {
                    std::vector<uint8_t> padded(plan.copy_size, 0);
                    std::memcpy(padded.data(), plan.data, plan.data_len);
                    queue.WriteBuffer(it->second.buffer, plan.dst_offset, padded.data(), padded.size());
                }
                pending_queue_write_bytes += plan.copy_size;
                if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
                    flush_pending_queue_uploads(/*trim_after=*/true);
                }
                return;
            }
            case WriteBufferPath::Direct: {
                if (plan.data_len > kMaxDirectWriteChunkBytes) {
                    for (uint64_t off = 0; off < plan.data_len; off += kMaxDirectWriteChunkBytes) {
                        const uint64_t n = std::min<uint64_t>(kMaxDirectWriteChunkBytes, plan.data_len - off);
                        queue.WriteBuffer(it->second.buffer, plan.dst_offset + off, plan.data + off, n);
                        pending_queue_write_bytes += n;
                        if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
                            flush_pending_queue_uploads(/*trim_after=*/true);
                        }
                    }
                } else {
                    queue.WriteBuffer(it->second.buffer, plan.dst_offset, plan.data, plan.data_len);
                    pending_queue_write_bytes += plan.data_len;
                    if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
                        flush_pending_queue_uploads(/*trim_after=*/true);
                    }
                }
                return;
            }
        }
    }

    // _handleDestroyResource: the id leaves every table; Dawn keeps the object alive until the GPU
    // is done with it (the worker's deferred destroy). Bind groups and pass commands that already
    // hold a handle keep it (the worker resolves SetBindGroup2 / SetPipeline at packet time too).
    // The handles leave the caches too (retire_* / purge_retired): view_meta and bg_infos used to keep a
    // destroyed texture alive until they wrapped.
    void destroy_resource(uint32_t id) {
        query_sets.erase(id);  // a pending command keeps its set alive until it is encoded
        if (auto it = buffers.find(id); it != buffers.end()) {
            retired_buf.add(it->second.buffer, it->second.buffer ? it->second.buffer.GetSize() : 0);
            ++stats.buffers_destroyed;
            buffers.erase(it);
            buffer_ids.drop(id);
        }
        if (auto it = textures.find(id); it != textures.end()) {
            retire_texture(it->second);
            ++stats.textures_destroyed;
            textures.erase(it);
            texture_ids.drop(id);
        }
        pending_clears.erase(id);
        samplers.erase(id);
        if (auto it = bind_groups.find(id); it != bind_groups.end()) {
            retired_bg.add(it->second);
            ++stats.bind_groups_destroyed;
            bind_groups.erase(it);
        } else if (bg_evicted.erase(id)) {
            ++stats.bind_groups_destroyed;
        }
        bg_track.erase(id);
        replay_forget_id(id);
        shader_module_lru.erase(id);
        shaders.erase(id);
        render_pipelines.erase(id);
        compute_pipelines.erase(id);
        deferred_render.erase(id);
        deferred_compute.erase(id);
        reflected_render.erase(id);
        reflected_compute.erase(id);
        compute_hash.erase(id);
        compute_inline_hash.erase(id);
        compute_bind_groups.erase(id);
        bgls.erase(id);
        pipeline_layouts.erase(id);
        bg_descs.erase(id);
        bg_usage.erase(id);
        compute_meta.erase(id);
        comparison_samplers.erase(id);
        if (pass_cmds.empty()) {
            const size_t objs = retired_tex.size() + retired_buf.size() + retired_bg.size();
            const uint64_t bytes = retired_tex.bytes() + retired_buf.bytes();
            if (bytes >= (64ull << 20) || objs >= 256) purge_retired();
        }
    }

    void retire_texture(const TextureEntry& t) {
        retired_tex.add(t.texture, tex_bytes(t.texture));
        for (const TwinSlot& s : t.twins) retired_tex.add(s.tex, tex_bytes(s.tex));
        retired_tex.add(t.norm_twin.tex, tex_bytes(t.norm_twin.tex));
    }

    // Drops the view_meta / bg_infos entries of destroyed objects. Only between frames (no recorded pass
    // command left that could look one of them up at encode time).
    void purge_retired() {
        if (!pass_cmds.empty() || (retired_tex.empty() && retired_buf.empty() && retired_bg.empty())) return;
        const uint64_t purged_bytes = retired_tex.bytes() + retired_buf.bytes();
        ++stats.cache_purges;
        if (!retired_tex.empty())
            stats.cache_views_purged += purge_cache(view_meta, [&](const auto& kv) {
                return retired_tex.contains(kv.second.tex.Get());
            });
        stats.cache_bg_infos_purged += purge_cache(bg_infos, [&](const auto& kv) {
            if (retired_bg.contains(kv.first)) return true;
            for (const BgTexInfo& t : kv.second->texs)
                if (retired_tex.contains(t.meta.tex.Get())) return true;
            for (const BgBufInfo& b : kv.second->bufs)
                if (retired_buf.contains(b.buffer.Get())) return true;
            return false;
        });
        retired_tex.clear();
        retired_buf.clear();
        retired_bg.clear();
        retired_bytes_purged += purged_bytes;
        bool urgent_trim = false;
        if (device && !lost && options.dawn_trim && retired_bytes_purged >= RetiredTrimPolicy{}.min_purged_bytes) {
            uint64_t pressure_bytes = dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory;
            if (pressure_bytes < RetiredTrimPolicy{}.min_allocated) {
                playgta6::os::GpuMemoryUsage g{};
                if (playgta6::os::gpu_memory_usage(&g) && g.local_usage > pressure_bytes) {
                    pressure_bytes = g.local_usage;
                }
            }
            urgent_trim = should_urgent_trim_after_retired_purge(retired_bytes_purged, pressure_bytes);
            retired_bytes_purged = 0;
        }
        if (urgent_trim) {
            flush_pending_queue_uploads(/*trim_after=*/false);
            maybe_trim_dawn_slack(/*force_check=*/true, /*urgent_eviction=*/true);
        } else if (purged_bytes >= (32ull << 20)) {
            flush_pending_queue_uploads(/*trim_after=*/true);
        }
    }

    void maybe_purge_retired(bool after_present) {
        if (!pass_cmds.empty()) return;
        const size_t objs = retired_tex.size() + retired_buf.size() + retired_bg.size();
        const uint64_t bytes = retired_tex.bytes() + retired_buf.bytes();
        if (should_purge_retired(objs, bytes, after_present)) purge_retired();
    }

    // ---- shaders (wgpu_worker.js _handleCreateShaderModule / _resolveShaderPayload) ----

    bool load_pack(const std::string& path, std::string* error) {
        auto p = std::make_unique<WgslPack>();
        if (!p->load(path, error)) return false;
        replay_end();  // the builders read the old pack
        pack = std::move(p);
        replay_begin();
        // The boot orchestrator's deriveReflectionSidecarUrl: `<pack>.reflect.json`, optional.
        std::error_code ec;
        const std::string sidecar = path + ".reflect.json";
        if (std::filesystem::is_regular_file(sidecar, ec)) {
            std::string rerr;
            if (!load_reflection_file(sidecar, &rerr)) note_reflection_load_error(sidecar, rerr);
        }
        // Optional compact FSSM inter-stage sidecar (`<pack>.interstage.json`, #2085 / #2242).
        ec.clear();
        const std::string interstage = path + ".interstage.json";
        if (std::filesystem::is_regular_file(interstage, ec)) {
            std::string ierr;
            if (!load_reflection_file(interstage, &ierr)) note_reflection_load_error(interstage, ierr);
        }
        return true;
    }

    // A rejected pack sidecar registers nothing, so every pipeline of the pack falls back to layout:'auto':
    // keep the loader's message (the first one in stats_json, the latest in last_reflection_error) and log it.
    void note_reflection_load_error(const std::string& path, const std::string& err) {
        const std::string text = path + ": " + err;
        stats.last_reflection_error = text;
        if (stats.reflection_load_error.empty()) stats.reflection_load_error = text;
        std::fprintf(stderr, "[native_exec] reflection sidecar rejected: %s\n", text.c_str());
    }

    bool load_reflection_text(const std::string& text, std::string* error) {
        const std::string err = reflection.load(text);
        stats.reflection_shaders = reflection.shader_count();
        stats.reflection_interstage_stages = reflection.interstage_stage_count();
        if (!err.empty()) {
            ++stats.reflection_load_errors;
            stats.last_reflection_error = err;
            if (error) *error = err;
            return false;
        }
        ++stats.reflection_documents;
        return true;
    }

    bool load_reflection_file(const std::string& path, std::string* error) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            ++stats.reflection_load_errors;
            if (error) *error = "cannot open the reflection document";
            return false;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        return load_reflection_text(ss.str(), error);
    }

    // _resolveShaderReflection: the registry record of a shader by its hash, then by "<stage>:<entry>".
    // (`registerShaderReflectionKey` has no native producer, so no explicit key.)
    const reflect::StageRecord* resolve_shader_reflection(const ShaderEntry& e, const char* stage_name) {
        if (reflection.shader_count() == 0) return nullptr;
        if (const auto* r = reflection.lookup_hash(e.reflect_hash)) return r;
        if (e.explicit_ep && !e.explicit_ep->empty())
            if (const auto* r = reflection.lookup_name(std::string(stage_name) + ":" + *e.explicit_ep)) return r;
        return nullptr;
    }

    static std::optional<uint8_t> format_code_by_name(const std::string& name) {
        for (uint8_t c = 1; c < kFormatCodeCount; ++c)
            if (name == format_info(c).name) return c;
        return std::nullopt;
    }

    // `pipelineCache.createBindGroupLayoutFromReflection(desc)` / `device.createBindGroupLayout`.
    // false: an entry Dawn cannot take (counted; the worker's createBindGroupLayout would throw).
    bool make_bgl_from_entries(const std::vector<reflect::LayoutEntryDesc>& entries, wgpu::BindGroupLayout* out,
                               const std::string& label = {}) {
        using K = reflect::LayoutEntryDesc::Kind;
        std::vector<wgpu::BindGroupLayoutEntry> wes(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            const reflect::LayoutEntryDesc& le = entries[i];
            wgpu::BindGroupLayoutEntry& w = wes[i];
            w.binding = le.binding;
            w.visibility = static_cast<wgpu::ShaderStage>(le.visibility);
            switch (le.kind) {
                case K::Buffer:
                    w.buffer.type = le.buffer_type == 0   ? wgpu::BufferBindingType::Uniform
                                    : le.buffer_type == 1 ? wgpu::BufferBindingType::Storage
                                                          : wgpu::BufferBindingType::ReadOnlyStorage;
                    w.buffer.hasDynamicOffset = le.has_dynamic_offset;
                    w.buffer.minBindingSize = le.min_binding_size;
                    break;
                case K::Sampler:
                    w.sampler.type = le.sampler_type == 0   ? wgpu::SamplerBindingType::Filtering
                                     : le.sampler_type == 1 ? wgpu::SamplerBindingType::NonFiltering
                                                            : wgpu::SamplerBindingType::Comparison;
                    break;
                case K::Texture: {
                    static const wgpu::TextureSampleType kS[5] = {
                        wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat,
                        wgpu::TextureSampleType::Depth, wgpu::TextureSampleType::Sint, wgpu::TextureSampleType::Uint};
                    w.texture.sampleType = kS[le.sample_type < 5 ? le.sample_type : 0];
                    // 'float' + multisampled is invalid in WebGPU (a Texture2DMS<float4> SRV): non-filterable
                    if (le.multisampled && w.texture.sampleType == wgpu::TextureSampleType::Float)
                        w.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
                    w.texture.viewDimension = wgpu_view_dim(le.view_dim);
                    w.texture.multisampled = le.multisampled;
                    break;
                }
                case K::StorageTexture: {
                    const auto fc = format_code_by_name(le.storage_format);
                    if (!fc) {
                        ++stats.reflection_layout_unsupported;
                        return false;
                    }
                    w.storageTexture.access = le.access == 0   ? wgpu::StorageTextureAccess::WriteOnly
                                              : le.access == 1 ? wgpu::StorageTextureAccess::ReadOnly
                                                               : wgpu::StorageTextureAccess::ReadWrite;
                    w.storageTexture.format = wgpu_format(*fc);
                    w.storageTexture.viewDimension = wgpu_view_dim(le.view_dim);
                    break;
                }
                case K::ExternalTexture:  // the pinned Dawn has no ExternalTextureBindingLayout
                    ++stats.reflection_layout_unsupported;
                    return false;
            }
        }
        wgpu::BindGroupLayoutDescriptor d{};
        if (!label.empty()) d.label = {label.data(), label.size()};
        d.entryCount = wes.size();
        d.entries = wes.data();
        *out = make_bgl(d);
        return true;
    }

    // _buildReflectedPipelineLayout: false + !*error for no reflection record at all (the pipeline
    // stays on layout:'auto'); false + *error when the loader's merge or Dawn rejects it (the
    // worker's op error, the pipeline is not created).
    bool build_reflected_layout(const std::vector<const reflect::StageRecord*>& refls, ReflectedLayout* out, bool* error) {
        *error = false;
        if (refls.empty()) return false;
        reflect::LayoutBuildResult r = reflect::build_bind_group_layout_descriptors(refls);
        if (!r.ok) {
            ++stats.reflection_layout_errors;
            if (r.conflict) ++stats.reflection_binding_conflicts;
            stats.last_reflection_error = r.error;
            ++stats.op_errors;
            *error = true;
            return false;
        }
        ReflectedLayout l;
        for (auto& g : r.groups) {
            wgpu::BindGroupLayout bgl;
            if (!make_bgl_from_entries(g, &bgl)) {
                ++stats.op_errors;
                *error = true;
                return false;
            }
            l.bgls.push_back(std::move(bgl));
        }
        wgpu::PipelineLayoutDescriptor pd{};
        pd.bindGroupLayoutCount = l.bgls.size();
        pd.bindGroupLayouts = l.bgls.data();
        l.pipeline_layout = make_pl(pd);
        l.groups = std::move(r.groups);
        *out = std::move(l);
        return true;
    }

    // The label of a layout the executor builds itself, naming the path that built it: Dawn quotes labels
    // in its validation messages ("bind group layout ... does not match"), and device_error_kinds folds
    // digits, so the group index is a letter (group 0 = "ga").
    static std::string path_label(const char* path, int group) {
        return std::string(path) + "-g" + static_cast<char>('a' + group);
    }

    // A bind group layout of WGSL bindings (a fitted group): buffers without a minimum size (checked
    // at the draw against the shader, like the title's own entries), the rest as the remap synthesizes.
    wgpu::BindGroupLayout wgsl_bgl(const std::vector<FitBinding>& fb, const std::string& label) {
        std::vector<wgpu::BindGroupLayoutEntry> wes(fb.size());
        for (size_t i = 0; i < fb.size(); ++i) {
            const SynthLayoutEntry se = synth_layout_entry(fb[i].b);
            wgpu::BindGroupLayoutEntry& w = wes[i];
            w.binding = se.binding;
            w.visibility = static_cast<wgpu::ShaderStage>(fb[i].visibility);
            if (se.kind == 0) {
                w.buffer.type = se.subtype == 0   ? wgpu::BufferBindingType::Uniform
                                : se.subtype == 1 ? wgpu::BufferBindingType::Storage
                                                  : wgpu::BufferBindingType::ReadOnlyStorage;
            } else if (se.kind == 1) {
                w.sampler.type = se.subtype == 2 ? wgpu::SamplerBindingType::Comparison : wgpu::SamplerBindingType::Filtering;
            } else if (se.kind == 2) {
                static const wgpu::TextureSampleType kS[5] = {
                    wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat,
                    wgpu::TextureSampleType::Depth, wgpu::TextureSampleType::Sint, wgpu::TextureSampleType::Uint};
                w.texture.sampleType = kS[se.subtype < 5 ? se.subtype : 0];
                if (se.multisampled && w.texture.sampleType == wgpu::TextureSampleType::Float)
                    w.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
                w.texture.viewDimension = wgpu_view_dim(se.view_dim);
                w.texture.multisampled = se.multisampled;
            } else {
                const StorageResolution sr = resolve_storage_format(se.storage_format, features);
                const uint8_t f = sr.supported && sr.storage_format ? sr.storage_format : 22;
                w.storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
                w.storageTexture.format = wgpu_format(f);
                w.storageTexture.viewDimension = wgpu_view_dim(se.view_dim == 4 || se.view_dim == 5 ? 3 : se.view_dim);
            }
        }
        wgpu::BindGroupLayoutDescriptor d{};
        d.label = {label.data(), label.size()};
        d.entryCount = wes.size();
        d.entries = wes.data();
        return make_bgl(d);
    }

    // A bind group of dummy resources for a fitted group the stream does not bind.
    wgpu::BindGroup fit_dummy_group(const wgpu::BindGroupLayout& bgl, const std::vector<FitBinding>& fb) {
        const uint64_t owner = (1ull << 63) | ++fit_dummy_owner;  // distinct storage-texture dummies
        std::vector<wgpu::BindGroupEntry> wes(fb.size());
        for (size_t i = 0; i < fb.size(); ++i) {
            const SynthLayoutEntry se = synth_layout_entry(fb[i].b);
            LayoutEntry le;
            le.binding = se.binding;
            le.kind = se.kind;
            le.subtype = se.subtype;
            le.view_dim = se.kind == 3 && (se.view_dim == 4 || se.view_dim == 5) ? 3 : se.view_dim;
            le.storage_format = se.storage_format;
            le.multisampled = se.multisampled;
            le.min_binding_size = 65536;  // the largest uniform binding a WGSL struct can ask for by default
            const Dummy dm = dummy_resource(le, owner);
            wes[i].binding = se.binding;
            wes[i].buffer = dm.buffer;
            wes[i].sampler = dm.sampler;
            wes[i].textureView = dm.view;
            wes[i].size = wgpu::kWholeSize;
        }
        wgpu::BindGroupDescriptor bd{};
        bd.label = {"pg-fit-dummy", WGPU_STRLEN};
        bd.layout = bgl;
        bd.entryCount = wes.size();
        bd.entries = wes.data();
        return device.CreateBindGroup(&bd);
    }

    // Diagnosis only (layout_limit_model.h): Dawn's "exceeds the per-stage limit" errors name no shader, so
    // a pipeline whose title layout, or whose WGSL alone (what layout:'auto' needs), has more bindings in a
    // stage than the device allows is recorded under its shader hashes for the boot report. Nothing here
    // changes what is created.
    void note_layout_fit(bool compute, const ShaderEntry& first, const ShaderEntry* fragment, const PlEntry* pl,
                         const std::vector<FitStage>& stages) {
        auto hash_of = [](const ShaderEntry& e) { return e.hash ? e.hash : e.reflect_hash; };
        const std::array<uint64_t, 2> hashes{hash_of(first), fragment ? hash_of(*fragment) : 0};
        const uint32_t mask = compute ? 4u : fragment ? 3u : 1u;
        size_t over = 0;
        if (pl) {
            layout_limits::StageCounts lc;
            for (const auto& g : pl->entry_groups)
                for (const LayoutEntry& le : g) lc.add({le.visibility, le.kind, le.subtype});
            over += layout_over_limit.note(compute, hashes, mask, lc, stage_limits, layout_limits::OverLimitRow::Source::Layout);
        }
        size_t ng = 0;
        for (const FitStage& st : stages)
            if (st.groups) ng = std::max(ng, st.groups->size());
        layout_limits::StageCounts wc;
        for (size_t g = 0; g < ng; ++g)
            for (const FitBinding& f : merge_fit_group(stages, g)) wc.add(limit_entry_of(f));
        over += layout_over_limit.note(compute, hashes, mask, wc, stage_limits, layout_limits::OverLimitRow::Source::Wgsl);
        if (over) ++stats.layout_over_limit_pipelines;
    }

    // The title's explicit layout fitted to the pipeline's WGSL (layout_model.h): null when the layout
    // serves the WGSL as it is (or is a manifest layout, or would stay over the limits). A group 0 that
    // the remap binds (`meta.remap`, or the title's layout is over a per-stage limit: the remap then
    // binds only what the WGSL references) is built from the WGSL and handed to the remap in
    // `meta.reflected_bgl0`; groups above 0 that the title's layout lacks are built from the WGSL and
    // get dummy bind groups (`dummies`) for passes that do not bind them.
    wgpu::PipelineLayout fit_pipeline_layout(const PlEntry& pl, const std::vector<FitStage>& stages, AutoLayoutMeta& meta,
                                             const std::vector<WgslBinding>& group0, FitDummies* dummies) {
        if (pl.fit_groups.empty()) return {};
        size_t ng = 0;
        for (const FitStage& st : stages)
            if (st.groups) ng = std::max(ng, st.groups->size());
        std::vector<std::vector<FitBinding>> wg(ng);
        for (size_t g = 0; g < ng; ++g) wg[g] = merge_fit_group(stages, g);
        auto limits_of = [](const std::vector<LayoutEntry>& es, std::vector<LimitEntry>* out) {
            for (const LayoutEntry& le : es) out->push_back({le.visibility, le.kind, le.subtype});
        };
        std::vector<LimitEntry> title_entries;
        for (const auto& eg : pl.entry_groups) limits_of(eg, &title_entries);
        const bool over = !stage_limit_excess(title_entries, stage_limits).empty();
        bool upper = false;
        for (size_t g = 1; g < ng; ++g) upper = upper || !wg[g].empty();
        const bool remap0 = meta.remap || over;
        std::vector<FitSource> src = fit_layout_groups(pl.fit_groups, wg, remap0);
        if (!layout_needs_fit(src, pl.fit_groups.size(), over) && !(meta.remap && upper)) return {};
        std::vector<LimitEntry> fitted;
        for (size_t g = 0; g < src.size(); ++g) {
            if (src[g] == FitSource::Explicit) limits_of(pl.entry_groups[g], &fitted);
            else if (src[g] == FitSource::Wgsl)
                for (const FitBinding& f : wg[g]) fitted.push_back(limit_entry_of(f));
        }
        uint8_t force = 0;
        if (!stage_limit_excess(fitted, stage_limits).empty()) {
            std::vector<FitSource> padded = src;
            force = replace_unused_groups(&padded, wg);
            fitted.clear();
            for (size_t g = 0; g < padded.size(); ++g) {
                if (padded[g] == FitSource::Explicit) limits_of(pl.entry_groups[g], &fitted);
                else if (padded[g] == FitSource::Wgsl)
                    for (const FitBinding& f : wg[g]) fitted.push_back(limit_entry_of(f));
            }
            const std::string excess = stage_limit_excess(fitted, stage_limits);
            if (!force || !excess.empty()) {
                if (++stats.layout_fit_still_over <= 8)
                    std::fprintf(stderr, "[native_exec] layout fit: the WGSL alone is over a per-stage limit: %s\n",
                                 excess.c_str());
                return {};
            }
            src = std::move(padded);
            for (uint32_t g = 0; g < kFitMaxGroups; ++g)
                if (force & (1u << g)) ++stats.layout_fit_unused_groups;
        }
        // A title group kept as it is must be a valid layout, else the fitted layout is an error object too.
        for (size_t g = 0; g < src.size() && g < 32; ++g)
            if (src[g] == FitSource::Explicit && (pl.invalid_groups >> g & 1u)) return {};
        std::vector<wgpu::BindGroupLayout> bgls(src.size());
        FitDummies fd;
        // Over the limits with a group 0 that matches the WGSL: the title's own entries for the bindings
        // the WGSL references, visible to the stages that reference them (dynamic offsets fold into the
        // remap's static ones).
        const bool by_binding = remap0 && !meta.remap && !wg.empty() && !wg[0].empty() && !pl.entry_groups.empty();
        std::vector<LayoutEntry> bb;
        if (by_binding) {
            for (const FitBinding& f : wg[0])
                for (const LayoutEntry& le : pl.entry_groups[0])
                    if (le.binding == f.b.binding) {
                        LayoutEntry x = le;
                        x.visibility = f.visibility;
                        x.dynamic = false;
                        // The title's storage entry for a WGSL read-only binding: Dawn wants the WGSL's access.
                        if (x.kind == 0)
                            x.subtype = f.b.kind == WgslBindingKind::Uniform ? 0 : f.b.kind == WgslBindingKind::Storage ? 1 : 2;
                        bb.push_back(x);
                    }
            std::vector<wgpu::BindGroupLayoutEntry> wes(bb.size());
            for (size_t i = 0; i < bb.size(); ++i) to_wgpu_layout_entry(bb[i], &wes[i]);
            wgpu::BindGroupLayoutDescriptor d{};
            d.label = {"pg-fit-bybinding", WGPU_STRLEN};
            d.entryCount = wes.size();
            d.entries = wes.data();
            bgls[0] = make_bgl(d);
        }
        for (size_t g = 0; g < src.size(); ++g) {
            if (src[g] == FitSource::Explicit) {
                bgls[g] = pl.bgls[g];
                continue;
            }
            if (g == 0 && by_binding) continue;
            const std::vector<FitBinding> none;
            const std::vector<FitBinding>& fb = src[g] == FitSource::Wgsl ? wg[g] : none;
            bgls[g] = fb.empty() ? empty_bgl() : wgsl_bgl(fb, path_label("pg-fit-wgsl", static_cast<int>(g)));
            if (g > 0 && src[g] == FitSource::Wgsl) ++stats.layout_fit_wgsl_groups;
            // Group 0 with bindings is the remap's; everything else the stream does not bind gets dummies.
            if (g == 0 && !fb.empty()) continue;
            fd.mask |= static_cast<uint8_t>(1u << g);
            fd.groups[g] = fit_dummy_group(bgls[g], fb);
        }
        wgpu::PipelineLayoutDescriptor pd{};
        pd.label = {"pg-fit", WGPU_STRLEN};
        pd.bindGroupLayoutCount = bgls.size();
        pd.bindGroupLayouts = bgls.data();
        wgpu::PipelineLayout fitted_pl = make_pl(pd);
        if (remap0) {
            if (!meta.remap) {
                meta.remap = true;
                meta.bindings = group0;
                meta.by_binding = by_binding;
                meta.by_binding_entries = std::move(bb);
            }
            meta.reflected_bgl0 = bgls[0];
        }
        if (over) ++stats.layout_fit_over_limits;
        ++stats.layout_fit_pipelines;
        fd.force = force;
        *dummies = std::move(fd);
        return fitted_pl;
    }

    // v2 remap pipelines: an explicit layout from the stages' reflection instead of layout:'auto', so
    // nothing has to wait for the compiled pipeline to get its group 0 layout. Null (stay on 'auto',
    // budgeted wait later) unless every stage has a record and its group 0 binds exactly the WGSL's
    // bindings.
    wgpu::PipelineLayout reflected_remap_layout(AutoLayoutMeta& meta, const std::vector<const reflect::StageRecord*>& refls,
                                                size_t stage_count) {
        if (refls.size() != stage_count) return {};
        reflect::LayoutBuildResult r = reflect::build_bind_group_layout_descriptors(refls);
        if (!r.ok || r.groups.empty()) return {};
        std::vector<uint32_t> nums;
        for (const auto& e : r.groups[0]) nums.push_back(e.binding);
        if (!remap_bindings_match(nums, meta.bindings)) return {};
        // Over a per-stage limit: every bind group built against this group 0 would be an error too. The
        // pipeline stays on 'auto' and the remap marks group 0 invalid (nothing is created against it).
        if (const std::string excess = reflected_limit_excess(r.groups, stage_limits); !excess.empty()) {
            meta.reflected_over_limits = true;
            if (++stats.remap_layouts_over_limits <= 8)
                std::fprintf(stderr, "[native_exec] remap layout from reflection is over a per-stage limit: %s\n",
                             excess.c_str());
            return {};
        }
        for (auto& e : r.groups[0])
            if (e.kind == reflect::LayoutEntryDesc::Kind::Texture)
                e.sample_type = wgsl_texture_sample_code(meta.bindings, e.binding, e.sample_type);
        std::vector<wgpu::BindGroupLayout> bgls;
        for (auto& g : r.groups) {
            wgpu::BindGroupLayout bgl;
            if (!make_bgl_from_entries(g, &bgl, path_label("pg-refl", static_cast<int>(bgls.size())))) return {};
            bgls.push_back(std::move(bgl));
        }
        wgpu::PipelineLayoutDescriptor pd{};
        pd.label = {"pg-refl", WGPU_STRLEN};
        pd.bindGroupLayoutCount = bgls.size();
        pd.bindGroupLayouts = bgls.data();
        wgpu::PipelineLayout pl = make_pl(pd);
        meta.reflected_bgl0 = bgls[0];
        ++stats.remap_reflected_layouts;
        return pl;
    }

    // meta.min_sizes: each remapped WGSL binding's minimum size, the largest any stage's reflection gives
    // that group 0 binding (what Dawn derives from the WGSL for layout:'auto').
    static void fill_remap_min_sizes(AutoLayoutMeta& meta, const std::vector<const reflect::StageRecord*>& refls) {
        meta.min_sizes.assign(meta.bindings.size(), 0);
        for (const reflect::StageRecord* r : refls) {
            if (!r || r->group_layouts.empty()) continue;
            for (const reflect::LayoutEntryDesc& le : r->group_layouts[0]) {
                if (le.kind != reflect::LayoutEntryDesc::Kind::Buffer || !le.min_binding_size) continue;
                for (size_t i = 0; i < meta.bindings.size(); ++i)
                    if (meta.bindings[i].binding == le.binding)
                        meta.min_sizes[i] = std::max(meta.min_sizes[i], le.min_binding_size);
            }
        }
    }

    // A by-binding group 0's layout keeps the title's entries: its buffers' minBindingSize counts too.
    static void fill_by_binding_min_sizes(AutoLayoutMeta& meta) {
        if (!meta.by_binding) return;
        std::vector<std::pair<uint32_t, uint64_t>> mins;
        for (const LayoutEntry& le : meta.by_binding_entries)
            if (le.kind == 0 && le.min_binding_size) mins.emplace_back(le.binding, le.min_binding_size);
        raise_remap_min_sizes(meta.bindings, mins, &meta.min_sizes);
    }

    void create_shader_module(const Packet& p) {
        const auto h = read_payload<GpuCreateShaderModulePayload>(p);
        replay_forget_id(h.id);
        shader_module_lru.erase(h.id);
        if (uint64_t{16} + h.code_len > p.payload_bytes) {
            ++stats.op_errors;  // truncated payload
            return;
        }
        const std::string raw(reinterpret_cast<const char*>(p.payload) + 16, h.code_len);
        const std::string_view trimmed = trim_view(raw);
        std::string code = raw;
        uint64_t shader_hash = 0;
        const uint64_t text_hash = reflect::fnv1a64(raw);
        if (trimmed.empty()) {
            // The worker looks up a synthetic `empty:<stage>:<id>` hash, which no pack holds: the empty
            // text compiles as an (empty) module.
        } else if (auto hash = parse_hash_only_shader_payload(trimmed)) {
            shader_hash = *hash;
            if (pack && pack->has(*hash)) {
                ++stats.shader_pack_hits;
                auto e = std::make_shared<ShaderEntry>();
                e->id = h.id;
                e->stage = h.stage;
                e->hash = shader_hash;
                e->reflect_hash = shader_hash;
                e->pending = true;
                shaders[h.id] = std::move(e);
                ++stats.shader_modules;
                return;
            } else {
                ++stats.shader_pack_misses;  // the hash text itself is compiled (and rejected)
            }
        } else if (auto shifted = parse_shifted_pack_shader_payload(trimmed)) {
            shader_hash = shifted->hash;
            if (pack && pack->has(shifted->hash)) {
                ++stats.shader_pack_hits;
                ++stats.shader_binding_shifted;
                auto e = std::make_shared<ShaderEntry>();
                e->id = h.id;
                e->stage = h.stage;
                e->hash = shader_hash;
                // Not the pack hash: a reflection document for the pack shader numbers its bindings as packed.
                e->reflect_hash = text_hash;
                e->group0_binding_shift = shifted->group0_binding_shift;
                e->pending = true;
                shaders[h.id] = std::move(e);
                ++stats.shader_modules;
                return;
            }
            ++stats.shader_pack_misses;
        }
        const char* stage_name = h.stage == 0 ? "vertex" : h.stage == 1 ? "fragment" : h.stage == 2 ? "compute" : "";
        auto e = std::make_shared<ShaderEntry>();
        e->id = h.id;
        e->stage = h.stage;
        e->hash = shader_hash;
        e->reflect_hash = text_hash;
        if (h.stage == 2 && !shader_hash && !trimmed.empty() && inline_sigs.size() < kMaxInlineSigs)
            inline_sigs.try_emplace(text_hash, inline_wgsl_signature(raw));
        maybe_inject_rt_bvh_prelude(code, playgta6::gpu::rt_bvh::prelude_wgsl(), false, &code);
        e->explicit_ep = extract_wgsl_entry_point(code, stage_name);
        e->module = make_module(code);
        e->code = std::move(code);
        shaders[h.id] = std::move(e);
        ++stats.shader_modules;
    }

    static const char* stage_name_of(uint32_t stage) {
        return stage == 0 ? "vertex" : stage == 1 ? "fragment" : stage == 2 ? "compute" : "";
    }

    // The WGSL a title module is created from (shader_text_model.h, strip_wgsl_indent); PG6_WGSL_KEEP_INDENT=1
    // hands Dawn the text unchanged (A/B).
    static std::string dawn_wgsl(std::string_view text) {
        static const bool keep = [] {
            const char* v = std::getenv("PG6_WGSL_KEEP_INDENT");
            return v != nullptr && *v != '\0' && *v != '0';
        }();
        return keep ? std::string(text) : strip_wgsl_indent(text);
    }

    // Shader worker job (any thread but the executor's): everything ensure_shader() and the pipeline
    // builders would do with the WGSL text, so the executor only picks up the results. Touches only
    // the entry (owned by the worker until `ready`), the pack (locked reads) and the device (thread-safe
    // with ImplicitDeviceSynchronization).
    // A pack shader's WGSL text (renumbered when the entry asks for it, with the RT BVH prelude
    // prepended when required), nullopt when the pack has none.
    static std::optional<std::string> pack_text(const std::shared_ptr<WgslPack>& pk, const ShaderEntry& e) {
        std::optional<std::string> hit = pk ? pk->get(e.hash) : std::nullopt;
        if (hit && !hit->empty()) {
            if (e.group0_binding_shift != 0) {
                *hit = shift_wgsl_group0_bindings(*hit, e.group0_binding_shift);
            }
            maybe_inject_rt_bvh_prelude(*hit, playgta6::gpu::rt_bvh::prelude_wgsl(), false, &*hit);
        }
        return hit;
    }

    static void materialize_on_worker(const wgpu::Device& device, const std::shared_ptr<WgslPack>& pk, ShaderEntry& e) {
        tl_shader_worker = true;
        std::optional<std::string> hit = pack_text(pk, e);
        if (hit && !hit->empty()) {
            e.code = std::move(*hit);
        } else {
            char buf[32];
            std::snprintf(buf, sizeof buf, "hash:%llx", static_cast<unsigned long long>(e.hash));
            e.code = buf;
            e.worker_miss = true;
        }
        const char* stage_name = stage_name_of(e.stage);
        e.explicit_ep = extract_wgsl_entry_point(e.code, stage_name);
        uint64_t t0 = now_ns();
        uint64_t c0 = os::this_thread_cpu_ns();
        {
            const std::string text = dawn_wgsl(e.code);  // Dawn's copy lives as long as the module
            // Tint's peak is ~200x the text (compile_cap_model.h): wait for room under the compile memory budget.
            const uint64_t reserve = tint_peak_estimate(text.size());
            if (!acquire_compile_budget(reserve)) {  // the executor is going away
                tl_shader_worker = false;
                return;
            }
            wgpu::ShaderSourceWGSL wgsl{};
            wgsl.code = {text.data(), text.size()};
            wgpu::ShaderModuleDescriptor desc{};
            desc.nextInChain = &wgsl;
            // Excluded from the worker's own timing: waiting for budget is not compiling.
            t0 = now_ns();
            c0 = os::this_thread_cpu_ns();
            e.module = device.CreateShaderModule(&desc);
            g_budget.release(reserve);
        }
        const uint64_t t1 = now_ns();
        e.worker_ns = t1 - t0;
        const uint64_t c1 = os::this_thread_cpu_ns();
        e.worker_cpu_ns = c1 > c0 ? c1 - c0 : 0;
        e.worker_private_mb = host_private_mb();
        // Keep WGSL-derived entry points and fragment-output decisions tied to the source used
        // to create this module, even if its pack is later replaced or changed in place.
        static const bool keep_text = std::getenv("PG6_KEEP_WGSL") != nullptr;
        const bool drop_text = !keep_text && shader_text_droppable(e.hash, e.worker_miss);
        if (drop_text) {
            auto entries = resolve_all_shader_entry_points(e.code, e.explicit_ep);
            for (size_t i = 0; i < entries.size(); ++i) e.ep_cache[i] = std::move(entries[i]);
            e.worker_scans += 3;
        } else if (*stage_name) {
            e.ep_cache[stage_slot(stage_name)] = resolve_shader_entry_point(e.code, e.explicit_ep, stage_name);
            ++e.worker_scans;
        }
        e.group0_cache = parse_wgsl_group0_bindings(e.code);
        e.groups_cache = parse_wgsl_group_bindings(e.code);
        e.declares_group0_cache = wgsl_declares_group0(e.code);
        e.access_cache = std::make_shared<const ShaderBindingAccess>(scan_binding_access(e.code));
        e.worker_scans += 4;
        if (drop_text || e.stage == 1) {
            e.frag_mask_ep = e.ep_cache[1];
            // The outer optional records that a nullopt result was computed, too.
            e.frag_mask_cache.emplace(wgsl_fragment_output_mask(e.code, e.frag_mask_ep));
            ++e.worker_scans;
        }
        if (drop_text || e.stage == 0) {
            e.interstage_io_ep[0] = e.ep_cache[0];
            e.interstage_io_cache[0] = interstage::extract_stage_io_summary(e.code, true, e.interstage_io_ep[0]);
        }
        if (drop_text || e.stage == 1) {
            e.interstage_io_ep[1] = e.ep_cache[1];
            e.interstage_io_cache[1] = interstage::extract_stage_io_summary(e.code, false, e.interstage_io_ep[1]);
        }
        e.worker_scan_ns = now_ns() - t1;
        e.worker_code_bytes = e.code.size();
        if (drop_text) {
            std::string().swap(e.code);
            e.code_dropped = true;
        }
        tl_shader_worker = false;
        e.ready.store(true, std::memory_order_release);
    }

    // Live mode: true while `e` is (or has just been handed over to be) materialized on a shader
    // worker, i.e. a pipeline built from it has to wait. False: usable on this thread now (inline
    // WGSL, already materialized, or no workers: ensure_shader() compiles it here as before).
    bool shader_on_worker(const ShaderRef& e) {
        if (!e || !use_shader_workers) return false;
        if (e->pending) {
            e->pending = false;
            e->queued = true;
            pending_worker_shaders.push_back(e);
            ++stats.shader_async_queued;
            g_compile_pending.fetch_add(1, std::memory_order_relaxed);
            shader_jobs_inflight.fetch_add(1, std::memory_order_relaxed);
            shader_workers.submit([dev = device, pk = pack, e, inflight = &shader_jobs_inflight] {
                struct InflightGuard {
                    std::atomic<uint64_t>* inflight;
                    ~InflightGuard() {
                        g_compile_pending.fetch_sub(1, std::memory_order_relaxed);
                        inflight->fetch_sub(1, std::memory_order_relaxed);
                    }
                } guard{inflight};
                const uint64_t t0 = now_ns();
                while (!g_gate.try_begin()) {  // a compile slot (compile_cap_model.h)
                    if (g_shader_jobs_stop.load(std::memory_order_relaxed)) {  // the executor is going away
                        return;
                    }
                    const uint64_t elapsed = now_ns() - t0;
                    const int64_t cap = static_cast<int64_t>(g_gate.cap());
                    const int64_t soft_burst_limit = std::max<int64_t>(cap * 2, 8);
                    if (elapsed > kShaderSlotHardWaitNs ||
                        (elapsed > kShaderSlotWaitNs && g_gate.inflight() < soft_burst_limit)) {
                        g_gate.begin();
                        g_slot_timeouts.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                materialize_on_worker(dev, pk, *e);
                g_gate.end();
                // Reclaim freed thread-local mimalloc commit (Tint AST / WGSL parse temporaries)
                // before the worker sleeps or takes the next shader.
                playgta6::os::host_alloc_collect(true);
            });
            return true;
        }
        if (!e->queued) return false;
        if (!e->ready.load(std::memory_order_acquire)) return true;
        account_worker_shader(*e);
        return false;
    }

    // Waits on `shader_workers` while pumping Dawn `ProcessEvents()` in short slices so finished
    // async pipeline callbacks release their `g_gate` compile slots instead of starving workers.
    template <class Pred>
    bool wait_shader_workers_pumping(Pred ready, uint64_t timeout_ns) {
        if (ready()) return true;
        constexpr uint64_t kSliceNs = 2ull * 1000000ull;  // 2 ms
        const uint64_t t0 = timeout_ns == kPipeWaitUnlimited ? 0 : now_ns();
        for (;;) {
            if (instance) instance.ProcessEvents();
            if (ready()) return true;
            uint64_t slice = kSliceNs;
            if (timeout_ns != kPipeWaitUnlimited) {
                const uint64_t elapsed = now_ns() - t0;
                if (elapsed >= timeout_ns) return ready();
                slice = std::min(slice, timeout_ns - elapsed);
            }
            if (shader_workers.wait(ready, slice)) return true;
            if (!shader_workers.running()) return ready();
        }
    }

    // v1 pipelines are created synchronously: a shader a v2 pipeline already handed to a worker is
    // waited for (unbudgeted, like the sync compile it replaces).
    void shader_here_now(const ShaderRef& e) {
        if (!e || !e->queued) return;
        if (!shader_ready(e)) {
            const uint64_t t0 = now_ns();
            ++stats.shader_async_waits;
            wait_shader_workers_pumping([&] { return shader_ready(e); }, kPipeWaitUnlimited);
            stats.shader_async_wait_ns += now_ns() - t0;
        }
        account_worker_shader(*e);
    }

    static bool shader_ready(const ShaderRef& e) { return !e || !e->queued || e->ready.load(std::memory_order_acquire); }

    // Folds a worker's results into the stats (once, on this thread).
    static constexpr uint64_t kSlowShaderLogNs = 1000ull * 1000000ull;
    uint64_t slow_shader_logs = 0;
    void account_worker_shader(const ShaderEntry& e) {
        if (e.accounted || !e.queued) return;
        e.accounted = true;
        if (!e.worker_miss) replay_note_pack_module(e);
        note_shader_module_live(e);
        ++stats.shader_materialized;
        ++stats.shader_async;
        stats.shader_async_ns += e.worker_ns;
        if (e.worker_ns > stats.shader_async_max_ns) {
            stats.shader_async_max_ns = e.worker_ns;
            stats.shader_async_max_hash = e.hash;
            stats.shader_async_max_bytes = e.worker_code_bytes;
            stats.shader_async_max_cpu_ns = e.worker_cpu_ns;
        }
        if (e.worker_ns >= kSlowShaderLogNs) {
            ++stats.shader_async_slow;
            // Mostly off the CPU: the compile waited (disk, paging, a lock), it did not compute.
            if (e.worker_cpu_ns * 4 < e.worker_ns) ++stats.shader_async_slow_blocked;
        }
        stats.shader_async_private_mb_max = std::max(stats.shader_async_private_mb_max, e.worker_private_mb);
        stats.shader_scans += e.worker_scans;
        stats.shader_scan_ns += e.worker_scan_ns;
        if (e.worker_miss) ++stats.shader_pack_misses;
        if (e.worker_ns >= kSlowShaderLogNs && slow_shader_logs < 32) {
            ++slow_shader_logs;
            std::fprintf(stderr,
                         "[native_exec] shader worker: 0x%016llx, %llu WGSL bytes, module %llu ms (cpu %llu ms%s), host private %llu MB\n",
                         static_cast<unsigned long long>(e.hash), static_cast<unsigned long long>(e.worker_code_bytes),
                         static_cast<unsigned long long>(e.worker_ns / 1000000),
                         static_cast<unsigned long long>(e.worker_cpu_ns / 1000000),
                         e.worker_cpu_ns * 4 < e.worker_ns ? ", blocked: disk / paging / a lock, not compiling" : "",
                         static_cast<unsigned long long>(e.worker_private_mb));
        }
    }

    // Accounts any worker-materialized shaders that finished even if no pipeline polled them yet,
    // enrolling them into shader_module_lru so cold modules are never leaked outside the LRU cap.
    size_t drain_completed_worker_shaders() {
        if (pending_worker_shaders.empty()) return 0;
        size_t accounted_now = 0;
        for (size_t i = 0; i < pending_worker_shaders.size();) {
            const ShaderRef& e = pending_worker_shaders[i];
            if (!e || !e->queued || e->accounted) {
                if (i + 1 < pending_worker_shaders.size())
                    pending_worker_shaders[i] = std::move(pending_worker_shaders.back());
                pending_worker_shaders.pop_back();
                continue;
            }
            if (!e->ready.load(std::memory_order_acquire)) {
                ++i;
                continue;
            }
            account_worker_shader(*e);
            ++accounted_now;
            if (i + 1 < pending_worker_shaders.size())
                pending_worker_shaders[i] = std::move(pending_worker_shaders.back());
            pending_worker_shaders.pop_back();
        }
        return accounted_now;
    }

    // Device errors raised on a worker thread (the uncaptured-error callback queued them).
    void drain_worker_errors() {
        std::vector<std::string> errs;
        uint64_t count = 0;
        {
            std::lock_guard<std::mutex> lock(worker_error_mu);
            if (!worker_error_count) return;
            count = worker_error_count;
            worker_error_count = 0;
            errs.swap(worker_errors);
        }
        stats.device_errors += count;
        for (size_t i = 0; i < errs.size(); ++i)  // the queued messages; any past the cap count with the last one
            device_error_kinds.record(kDeviceErrorWorkerOpcode, errs[i], i + 1 == errs.size() ? count - (errs.size() - 1) : 1);
        for (std::string& m : errs) {
            if (worker_errors_logged++ < 8) std::fprintf(stderr, "[native_exec] shader worker error: %s\n", m.substr(0, 400).c_str());
            stats.last_device_error = m;
            if (stats.device_error_log.size() < 20) stats.device_error_log.push_back(m);
        }
    }

    bool is_evictable_pack_shader(const ShaderEntry& e) const {
        return e.module && e.hash != 0 && !e.worker_miss && e.code_dropped && pack && pack->has(e.hash) &&
               (!e.queued || e.ready.load(std::memory_order_acquire));
    }

    void note_shader_module_live(const ShaderEntry& e) {
        if (e.id == 0 || !is_evictable_pack_shader(e)) return;
        auto it = shaders.find(e.id);
        if (it == shaders.end() || it->second.get() != &e) return;
        shader_module_lru.touch(e.id, e.worker_code_bytes);
    }

    void evict_cold_shader_modules() {
        drain_completed_worker_shaders();
        if (shader_module_lru.size() <= kMaxLivePackShaderModules &&
            (shader_lru_max_wgsl_bytes == 0 || shader_module_lru.total_weight() <= shader_lru_max_wgsl_bytes))
            return;
        shader_lru_pinned_scratch.clear();
        for (const auto& [pid, d] : deferred_render) {
            if (d.a && d.a->id != 0) shader_lru_pinned_scratch.insert(d.a->id);
            if (d.b && d.b->id != 0) shader_lru_pinned_scratch.insert(d.b->id);
        }
        for (const auto& [pid, d] : deferred_compute) {
            if (d.a && d.a->id != 0) shader_lru_pinned_scratch.insert(d.a->id);
        }
        auto can_evict = [&](uint32_t id) -> bool {
            if (shader_lru_pinned_scratch.count(id) != 0) return false;
            auto it = shaders.find(id);
            if (it == shaders.end() || !it->second) return true;
            return is_evictable_pack_shader(*it->second);
        };
        auto on_evict = [&](uint32_t id) {
            auto it = shaders.find(id);
            if (it == shaders.end() || !it->second) return;
            ShaderEntry& e = *it->second;
            if (replay_recording && e.module) {
                const WGPUShaderModule mod = e.module.Get();
                std::lock_guard<std::mutex> lock(replay_reg_mu);
                if (auto rit = replay_modules.find(mod); rit != replay_modules.end()) {
                    if (rit->second->kind == kReplayModuleText)
                        replay_text_bytes -= std::min(replay_text_bytes, rit->second->text.size());
                    replay_modules.erase(rit);
                }
            }
            e.module = nullptr;
            shader_evicted_wgsl_since_collect += e.worker_code_bytes;
            e.pending = true;
            e.queued = false;
            e.accounted = false;
            e.worker_scans = 0;
            e.ready.store(false, std::memory_order_release);
            ++shader_modules_evicted_count;
            ++stats.shader_modules_evicted;
        };
        const size_t evicted = shader_module_lru.evict_oldest(kMaxLivePackShaderModules, can_evict, on_evict, shader_lru_max_wgsl_bytes);
        stats.shader_modules_live = shader_module_lru.size();
        stats.shader_live_wgsl_bytes = shader_module_lru.total_weight();
        if (evicted > 0) {
            shader_evictions_since_collect += evicted;
            // A few big modules free as much as many small ones: collect on their bytes too.
            if (shader_evictions_since_collect >= 4 || shader_evicted_wgsl_since_collect >= kShaderCollectWgslBytes) {
                shader_evictions_since_collect = 0;
                shader_evicted_wgsl_since_collect = 0;
                playgta6::os::host_alloc_collect(true);
            }
        }
    }

    bool shader_ready_for_deferred(const ShaderRef& e) const {
        if (!e) return true;
        if (e->pending) return !use_shader_workers;
        return !e->queued || e->ready.load(std::memory_order_acquire);
    }

    void kick_deferred_shaders() {
        if (!use_shader_workers || !deferred_has_pending_shaders) return;
        size_t budgeted = static_cast<size_t>(shader_jobs_inflight.load(std::memory_order_relaxed));
        for (int pass = 0; pass < 2; ++pass) {
            const auto& m = pass == 0 ? deferred_render : deferred_compute;
            for (const auto& [id, d] : m) {
                if (d.a && d.a->queued && d.a->ready.load(std::memory_order_acquire)) ++budgeted;
                if (d.b && d.b->queued && d.b->ready.load(std::memory_order_acquire)) ++budgeted;
            }
        }
        bool any_pending_left = false;
        for (int pass = 0; pass < 2; ++pass) {
            const auto& m = pass == 0 ? deferred_render : deferred_compute;
            for (const auto& [id, d] : m) {
                const bool a_pend = d.a && d.a->pending;
                const bool b_pend = d.b && d.b->pending;
                if (!a_pend && !b_pend) continue;
                const bool half_kicked = (a_pend != b_pend) && d.a && d.b;
                if (!half_kicked && budgeted >= kMaxShaderWorkerBacklog) {
                    any_pending_left = true;
                    continue;
                }
                if (a_pend) {
                    shader_on_worker(d.a);
                    ++budgeted;
                }
                if (b_pend) {
                    shader_on_worker(d.b);
                    ++budgeted;
                }
            }
        }
        if (!any_pending_left) deferred_has_pending_shaders = false;
    }

    // Materializes a pack-backed shader (see ShaderEntry). An entry the pack cannot deliver any more
    // falls back to the hash text, which compiles (and is rejected) like a pack miss.
    void ensure_shader(const ShaderEntry& e) {
        if (e.queued) {
            if (!e.ready.load(std::memory_order_acquire)) {
                const uint64_t t0 = now_ns();
                ++stats.shader_async_waits;
                wait_shader_workers_pumping([&] { return e.ready.load(std::memory_order_acquire); }, kPipeWaitUnlimited);
                stats.shader_async_wait_ns += now_ns() - t0;
            }
            account_worker_shader(e);
        }
        if (!e.pending) {
            note_shader_module_live(e);
            return;
        }
        e.pending = false;
        const bool had_dropped_code = e.code_dropped;
        std::optional<std::string> hit = pack_text(pack, e);
        std::string tmp_code;
        if (hit && !hit->empty()) {
            if (had_dropped_code) tmp_code = std::move(*hit);
            else e.code = std::move(*hit);
        } else {
            char buf[32];
            std::snprintf(buf, sizeof buf, "hash:%llx", static_cast<unsigned long long>(e.hash));
            e.code = buf;
            e.code_dropped = false;
            e.worker_miss = true;
            ++stats.shader_pack_misses;
        }
        const std::string& src = (had_dropped_code && !e.worker_miss) ? tmp_code : e.code;
        const char* stage_name = e.stage == 0 ? "vertex" : e.stage == 1 ? "fragment" : e.stage == 2 ? "compute" : "";
        if (!had_dropped_code || !e.explicit_ep.has_value()) {
            e.explicit_ep = extract_wgsl_entry_point(src, stage_name);
        }
        const uint64_t t0 = now_ns();
        const bool pack_hit = src.rfind("hash:", 0) != 0;
        e.module = make_module(src, !pack_hit);  // WGSL parse + resolve in Dawn/tint, on this thread
        if (pack_hit) replay_note_pack_module(e);
        note_shader_module_live(e);
        const uint64_t dt = now_ns() - t0;
        ++stats.shader_materialized;
        stats.shader_materialize_ns += dt;
        if (dt > stats.shader_materialize_max_ns) {
            stats.shader_materialize_max_ns = dt;
            stats.shader_materialize_max_hash = e.hash;
            stats.shader_materialize_max_bytes = src.size();
        }
        char note[128];
        std::snprintf(note, sizeof note, "shader 0x%016llx, %zu WGSL bytes, module %llu ms, host private %llu MB",
                      static_cast<unsigned long long>(e.hash), src.size(),
                      static_cast<unsigned long long>(dt / 1000000),
                      static_cast<unsigned long long>(dt >= kSlowPacketNs ? host_private_mb() : 0));
        slow_note = note;
    }

    // The shader's WGSL text. A pack-backed shader's text is dropped once its module and scans exist
    // (materialize_on_worker); a later rescan re-reads it from the pack into one reusable scratch string.
    std::string code_scratch;
    const std::string& code_of(const ShaderEntry& e) {
        if (!e.code_dropped) return e.code;
        std::optional<std::string> hit = pack_text(pack, e);
        if (hit && !hit->empty()) {
            code_scratch = std::move(*hit);
        } else {
            char buf[32];
            std::snprintf(buf, sizeof buf, "hash:%llx", static_cast<unsigned long long>(e.hash));
            code_scratch = buf;
        }
        ++stats.shader_code_rereads;
        return code_scratch;
    }

    static int stage_slot(std::string_view stage) { return stage == "vertex" ? 0 : stage == "fragment" ? 1 : 2; }

    const std::string& entry_point_of(const ShaderEntry& e, std::string_view stage) {
        std::string& c = e.ep_cache[stage_slot(stage)];
        if (c.empty()) {
            const uint64_t t0 = now_ns();
            c = resolve_shader_entry_point(code_of(e), e.explicit_ep, stage);
            note_scan(now_ns() - t0);
        }
        return c;
    }

    const std::vector<WgslBinding>& group0_of(const ShaderEntry& e) {
        if (!e.group0_cache) {
            const uint64_t t0 = now_ns();
            e.group0_cache = parse_wgsl_group0_bindings(code_of(e));
            note_scan(now_ns() - t0);
        }
        return *e.group0_cache;
    }

    // `counted` false: the layout-limit diagnosis (note_layout_fit) parses an auto-layout pipeline's WGSL,
    // which nothing else needs there; the time is kept, the scan count (a measure of the pipeline path) is not.
    const std::vector<std::vector<WgslBinding>>& groups_of(const ShaderEntry& e, bool counted = true) {
        if (!e.groups_cache) {
            const uint64_t t0 = now_ns();
            e.groups_cache = parse_wgsl_group_bindings(code_of(e));
            if (counted) note_scan(now_ns() - t0);
            else stats.shader_scan_ns += now_ns() - t0;
        }
        return *e.groups_cache;
    }

    const ShaderBindingAccess& access_of(const ShaderEntry& e) {
        if (!e.access_cache) {
            const uint64_t t0 = now_ns();
            e.access_cache = std::make_shared<const ShaderBindingAccess>(scan_binding_access(code_of(e)));
            note_scan(now_ns() - t0);
        }
        return *e.access_cache;
    }

    // The binding access of a pipeline's stages (accounted once per module in the stats).
    std::shared_ptr<const ShaderBindingAccess> pipeline_access(const ShaderEntry& a, const ShaderEntry* b) {
        if (!binding_access_on) return nullptr;
        auto account = [&](const ShaderEntry& e) {
            const ShaderBindingAccess& acc = access_of(e);
            if (!e.access_accounted) {
                e.access_accounted = true;
                ++stats.shader_access_scans;
                if (!acc.known) ++stats.shader_access_unknown;
                stats.shader_rw_never_written += acc.writable_never_written();
            }
            return &acc;
        };
        const ShaderBindingAccess* x = account(a);
        if (!b) return a.access_cache;
        const ShaderBindingAccess* y = account(*b);
        return std::make_shared<const ShaderBindingAccess>(merge_binding_access(*x, y));
    }

    bool declares_group0_of(const ShaderEntry& e) {
        if (!e.declares_group0_cache) {
            const uint64_t t0 = now_ns();
            e.declares_group0_cache = wgsl_declares_group0(code_of(e));
            note_scan(now_ns() - t0);
        }
        return *e.declares_group0_cache;
    }

    std::optional<uint32_t> fragment_outputs_of(const ShaderEntry& e, const std::string& ep) {
        if (!e.frag_mask_cache || e.frag_mask_ep != ep) {
            const uint64_t t0 = now_ns();
            e.frag_mask_ep = ep;
            e.frag_mask_cache = wgsl_fragment_output_mask(code_of(e), ep);
            note_scan(now_ns() - t0);
        }
        return *e.frag_mask_cache;
    }

    void note_scan(uint64_t ns) {
        ++stats.shader_scans;
        stats.shader_scan_ns += ns;
    }

    // `replay_text`: the pipeline replay records the module by its text (false: the caller records it).
    wgpu::ShaderModule make_module(const std::string& code, bool replay_text = true) {
        std::string patched;
        const std::string& src =
            maybe_inject_rt_bvh_prelude(code, playgta6::gpu::rt_bvh::prelude_wgsl(), false, &patched) ? patched : code;
        const std::string text = dawn_wgsl(src);
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {text.data(), text.size()};
        wgpu::ShaderModuleDescriptor desc{};
        desc.nextInChain = &wgsl;
        // This thread cannot wait (a draw needs the module), but its Tint run counts against the shader workers' budget.
        const uint64_t reserve = tint_peak_estimate(text.size());
        g_budget.reserve_forced(reserve);
        wgpu::ShaderModule m = device.CreateShaderModule(&desc);
        g_budget.release(reserve);
        if (replay_text && replay_recording) {
            ReplayModule rm;
            rm.kind = kReplayModuleText;
            rm.key = replay_text_module_key(text);
            rm.text = text;
            replay_note_module(m, std::move(rm));
        }
        return m;
    }

    const interstage::StageIoSummary& interstage_io_of(const ShaderEntry& e, bool is_vertex, const std::string& ep) {
        const size_t slot = is_vertex ? 0u : 1u;
        if (!e.interstage_io_cache[slot] || e.interstage_io_ep[slot] != ep) {
            e.interstage_io_ep[slot] = ep;
            e.interstage_io_cache[slot] = interstage::extract_stage_io_summary(code_of(e), is_vertex, ep);
        }
        return *e.interstage_io_cache[slot];
    }

    struct ResolvedFragmentStage {
        wgpu::ShaderModule mod;
        const interstage::StageIoSummary* io_ptr = nullptr;
        std::optional<interstage::StageIoSummary> remapped_io;

        const interstage::StageIoSummary* effective_io() const noexcept {
            return remapped_io ? &*remapped_io : io_ptr;
        }
    };

    // Rewrites fragment input `@location(N)` attributes when VS `vs_outputs` and PS `ps_inputs`
    // disagree on location numbering for matching `semantic_reg` (SPI_PS_INPUT_CNTL, #2085 / #2265).
    // Caches compiled modules (and their post-remap IO summary) by `(fs_hash, binding_shift, entry_point, remaps)`
    // and falls back to `fs.module` cleanly on any rewrite/compile failure.
    ResolvedFragmentStage resolve_interstage_fragment_module(const ShaderEntry& vs, const ShaderEntry& fs,
                                                             const std::string& fep,
                                                             const reflect::StageRecord* vs_refl = nullptr,
                                                             const reflect::StageRecord* fs_refl = nullptr) {
        ResolvedFragmentStage res;
        res.mod = fs.module;
        res.io_ptr = &interstage_io_of(fs, false, fep);
        if (reflection.shader_count() == 0) return res;
        if (!vs_refl) vs_refl = resolve_shader_reflection(vs, "vertex");
        if (!fs_refl) fs_refl = resolve_shader_reflection(fs, "fragment");
        if (!vs_refl && vs.hash != 0 && vs.hash != vs.reflect_hash) vs_refl = reflection.by_hash(vs.hash);
        if (!fs_refl && fs.hash != 0 && fs.hash != fs.reflect_hash) fs_refl = reflection.by_hash(fs.hash);
        if (!vs_refl || !fs_refl) return res;

        const std::vector<reflect::InterstageLocationRemap> remaps =
            reflect::compute_interstage_location_remaps(*vs_refl, *fs_refl);
        if (remaps.empty()) return res;

        std::string cache_key = reflect::format_hash(fs.reflect_hash);
        cache_key.push_back(':');
        cache_key += std::to_string(fs.group0_binding_shift);
        cache_key.push_back(':');
        cache_key += fep;
        cache_key.push_back('|');
        for (size_t i = 0; i < remaps.size(); ++i) {
            if (i > 0) cache_key.push_back(',');
            cache_key += std::to_string(remaps[i].ps_location);
            cache_key += "->";
            cache_key += std::to_string(remaps[i].vs_location);
        }

        if (auto it = interstage_fs_cache.find(cache_key); it != interstage_fs_cache.end()) {
            ++stats.interstage_remap_cache_hits;
            res.mod = it->second.mod;
            res.remapped_io = it->second.io;
            return res;
        }

        const std::string fs_code = code_of(fs);
        const std::optional<std::string> patched =
            reflect::remap_wgsl_fragment_input_locations(fs_code, fep, remaps);
        if (!patched) return res;

        wgpu::ShaderModule remapped;
        if (!created_valid([&] { remapped = make_module(*patched); }) || !remapped) {
            return res;
        }
        interstage::StageIoSummary remapped_io = interstage::extract_stage_io_summary(*patched, false, fep);
        if (interstage_fs_cache.size() >= kMaxInterstageModuleCache) {
            interstage_fs_cache.clear();
        }
        interstage_fs_cache.emplace(std::move(cache_key), InterstageFsCacheEntry{remapped, remapped_io});
        ++stats.interstage_location_remaps;
        res.mod = std::move(remapped);
        res.remapped_io = std::move(remapped_io);
        return res;
    }

    // Ensures vertex outputs satisfy the paired fragment shader's `@location(N)` / `@interpolate` / type
    // requirements (#2405), including inline `mesh_draw_vertex_wgsl` (`vs.hash == 0`) whose mesh output
    // attribute count is smaller than the PS's declared inputs. Fast-paths in O(N + M) with zero pack
    // re-reads when the pair already matches.
    wgpu::ShaderModule resolve_interstage_vertex_module(const ShaderEntry& vs, const std::string& vep,
                                                        const interstage::StageIoSummary* ps_io) {
        if (!ps_io || !ps_io->valid || ps_io->locations.empty()) return vs.module;
        const interstage::StageIoSummary& vs_io = interstage_io_of(vs, true, vep);
        const interstage::InterstageAnalysis analysis = interstage::analyze_interstage_mismatch(vs_io, *ps_io);
        if (!analysis.needs_patch()) return vs.module;

        std::string cache_key = reflect::format_hash(vs.reflect_hash);
        cache_key.push_back(':');
        cache_key += std::to_string(vs.group0_binding_shift);
        cache_key.push_back(':');
        cache_key += vep;
        cache_key.push_back('|');
        cache_key += analysis.patch_signature;

        if (auto it = interstage_vs_cache.find(cache_key); it != interstage_vs_cache.end()) {
            ++stats.interstage_vs_compat_cache_hits;
            return it->second;
        }

        const std::string vs_code = code_of(vs);
        const std::optional<std::string> patched =
            interstage::patch_vertex_wgsl_for_interstage(vs_code, vep, *ps_io, analysis);
        if (!patched) return vs.module;

        wgpu::ShaderModule patched_mod;
        if (!created_valid([&] { patched_mod = make_module(*patched); }) || !patched_mod) {
            return vs.module;
        }
        if (interstage_vs_cache.size() >= kMaxInterstageModuleCache) {
            interstage_vs_cache.clear();
        }
        interstage_vs_cache.emplace(std::move(cache_key), patched_mod);
        ++stats.interstage_vs_compat_patches;
        stats.interstage_vs_missing_locations += analysis.missing_locations.size();
        stats.interstage_vs_interpolate_fixes += analysis.interpolate_mismatches.size();
        stats.interstage_vs_type_fixes += analysis.type_mismatches.size();
        return patched_mod;
    }

    // ---- textures (texture_packets.js TexturePackets._create / handleWriteTexture) ----

    void create_texture_v1(const Packet& p) {
        const auto c = read_payload<GpuCreateTexturePayload>(p);
        const uint8_t dimension = c.dimension <= 2 ? static_cast<uint8_t>(c.dimension) : 1;
        const uint32_t w = std::max<uint32_t>(1, c.width);
        const uint32_t h = dimension == 0 ? 1 : std::max<uint32_t>(1, c.height);
        const uint32_t d = dimension == 0 ? 1 : std::max<uint32_t>(1, c.depth_or_layers);
        const uint8_t fmt = v1_format_code(c.format);
        std::vector<uint8_t> views;
        if (uint8_t sib = srgb_sibling(fmt)) views.push_back(sib);
        create_texture(static_cast<uint16_t>(GpuOpcode::CreateTexture), c.id, w, h, d,
                       clamp_mip_levels(c.mip_levels, w, h, d, dimension), 1, c.usage_flags, dimension, fmt, views);
    }

    void create_texture_v2(const Packet& p) {
        const uint16_t op = static_cast<uint16_t>(GpuOpcode::CreateTexture2);
        if (p.payload_bytes < sizeof(GpuCreateTexture2Payload)) {
            packet_error(op, "CreateTexture2: payload too short");
            return;
        }
        const auto c = read_payload<GpuCreateTexture2Payload>(p);
        if (!format_valid(c.format)) {
            packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": invalid texture format code");
            return;
        }
        if (c.dimension > 2) {
            packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": invalid dimension");
            return;
        }
        if (c.view_format_count > kGpuMaxTextureViewFormats) {
            packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": view_format_count too large");
            return;
        }
        std::vector<uint8_t> views;
        for (uint32_t i = 0; i < c.view_format_count; ++i) {
            if (!format_valid(c.view_formats[i])) {
                packet_error(op, "CreateTexture2 " + std::to_string(c.id) + ": invalid view format code");
                return;
            }
            views.push_back(c.view_formats[i]);
        }
        const uint32_t w = std::max<uint32_t>(1, c.width);
        const uint32_t h = c.dimension == 0 ? 1 : std::max<uint32_t>(1, c.height);
        const uint32_t d = c.dimension == 0 ? 1 : std::max<uint32_t>(1, c.depth_or_layers);
        const uint32_t mips = clamp_mip_levels(c.mip_levels, w, h, d, c.dimension);
        const uint32_t samples = clamp_sample_count(c.sample_count, mips, c.dimension, d);
        create_texture(op, c.id, w, h, d, mips, samples, c.usage_flags, c.dimension, c.format, views);
    }

    // TexturePackets._create: sRGB sibling view formats, 3D-BC fallback, 1D -> 2D promotion.
    void create_texture(uint16_t op, uint32_t id, uint32_t w, uint32_t h, uint32_t d, uint32_t mips,
                        uint32_t samples, uint32_t usage, uint8_t dimension, uint8_t format,
                        const std::vector<uint8_t>& requested_views) {
        textures.erase(id);
        texture_ids.drop(id);
        pending_clears.erase(id);  // a new texture is zero already
        std::vector<uint8_t> view_formats;
        uint8_t eff_format = format;
        bool bc3d = false;
        if (dimension == 2 && format_is_bc(format) && !features.bc_sliced_3d) {
            bc3d = true;
            eff_format = 22;
            for (uint8_t v : requested_views)
                if (!format_is_bc(v)) view_formats.push_back(v);
        } else {
            view_formats = resolve_compatible_view_formats(format, requested_views);
        }
        bool promoted = false;
        uint32_t eff_h = h, eff_d = d, eff_mips = mips, eff_samples = samples;
        uint8_t eff_dim = dimension;
        if (dimension == 0) {  // promote1DTo2D (default on)
            eff_dim = 1;
            eff_h = 1;
            eff_d = 1;
            eff_mips = 1;
            eff_samples = 1;
            promoted = true;
        }
        wgpu::TextureDescriptor td{};
        // Every texture can be a CopyTexture source (D3D12 copies between any two textures).
        td.usage = static_cast<wgpu::TextureUsage>(usage) | wgpu::TextureUsage::CopySrc;
        td.dimension = eff_dim == 0 ? wgpu::TextureDimension::e1D
                       : eff_dim == 2 ? wgpu::TextureDimension::e3D
                                      : wgpu::TextureDimension::e2D;
        td.size = {w, eff_h, eff_d};
        td.format = wgpu_format(eff_format);
        td.mipLevelCount = eff_mips;
        td.sampleCount = eff_samples;
        std::vector<wgpu::TextureFormat> vf;
        for (uint8_t v : view_formats) vf.push_back(wgpu_format(v));
        td.viewFormatCount = vf.size();
        td.viewFormats = vf.data();
        TextureEntry e;
        // In its own scope (created_valid): a rejected texture (e.g. over maxTextureDimension2D) is counted with
        // this opcode instead of reaching the uncaptured callback as an unattributed error, which would arm the
        // per-packet diagnostic scopes (error_scope_active) for the next kErrorScopeAutoPresents presents.
        // The error texture is kept, as before (the worker keeps its invalid GPUTexture too).
        const uint64_t create_t0 = now_ns();
        const bool valid = created_valid([&] {
            e.texture = device.CreateTexture(&td);
            if (e.texture) e.default_view = e.texture.CreateView();
        });
        const uint64_t create_ns = now_ns() - create_t0;
        stats.texture_create.note(create_ns);
        if (!e.texture) {
            packet_error(op, "CreateTexture " + std::to_string(id) + ": createTexture failed");
            return;
        }
        if (!valid) ++stats.invalid_textures;
        record_view_meta(e.default_view, e.texture, nullptr);
        e.geom.width = w;
        e.geom.height = eff_h;
        e.geom.depth_or_layers = eff_d;
        e.geom.mips = eff_mips;
        e.geom.dimension = eff_dim;
        e.geom.requested_1d = dimension == 0;
        e.geom.format = eff_format;
        e.usage = usage;
        e.sample_count = eff_samples;
        e.promoted_1d = promoted;
        e.bc3d_fallback = bc3d;
        const uint64_t created_bytes = tex_bytes(e.texture);
        textures[id] = std::move(e);
        ++stats.textures_created;
        if (device && !lost && options.dawn_trim) {
            created_tex_bytes_since_trim_check += created_bytes;
            if (created_tex_bytes_since_trim_check >= kPendingUploadFlushBytes) {
                created_tex_bytes_since_trim_check = 0;
                maybe_trim_dawn_slack(true);
            }
        }
    }

    // WriteTexture (opcode 13): the effective upload of TexturePackets.handleWriteTexture.
    void write_texture(const Packet& p) {
        const auto w = read_payload<GpuWriteTexturePayload>(p);
        if (uint64_t{48} + w.data_len > p.payload_bytes) return;
        auto it = textures.find(w.texture_id);
        if (it == textures.end()) return;
        TextureEntry& t = it->second;
        if (t.bc3d_fallback) return;
        WriteTextureArgs a;
        a.mip = w.mip_level; a.ox = w.origin_x; a.oy = w.origin_y; a.oz = w.origin_z;
        a.width = w.width; a.height = w.height; a.depth = w.depth_or_layers;
        a.bytes_per_row = w.bytes_per_row; a.rows_per_image = w.rows_per_image; a.data_len = w.data_len;
        const WriteTexturePlan plan = plan_write_texture(a, t.geom);
        if (plan.status == WriteTexturePlan::Status::BadMip) {
            packet_error(static_cast<uint16_t>(GpuOpcode::WriteTexture), "WriteTexture: mipLevel out of bounds");
            return;
        }
        if (plan.status == WriteTexturePlan::Status::BadRowBytes) {
            packet_error(static_cast<uint16_t>(GpuOpcode::WriteTexture), "WriteTexture: compressed bytesPerRow too small");
            return;
        }
        if (plan.status != WriteTexturePlan::Status::Write || w.data_len == 0) return;
        {
            // WebGPU requires bytesPerRow >= the row's bytes for a multi-row / multi-slice copy; Dawn
            // rejects such a write whole (nothing is written). Reject it here, counted, instead of
            // handing Dawn an invalid call (found by --gpu-validation: 128-wide writes with a
            // 32-texel pitch on a 128x128 mip chain).
            const FormatInfo& fi = format_info(t.geom.format);
            if (!fi.compressed && fi.bytes > 0 && plan.bytes_per_row > 0 && (plan.height > 1 || plan.depth > 1) &&
                plan.bytes_per_row < uint64_t{plan.width} * fi.bytes) {
                packet_error(static_cast<uint16_t>(GpuOpcode::WriteTexture), "WriteTexture: bytesPerRow smaller than the row");
                return;
            }
        }
        if (!pending_clears.empty()) {
            // The write lands on the queue before the encoder the pending clear goes into.
            const auto pc = pending_clears.find(w.texture_id);
            if (pc != pending_clears.end() &&
                !pc->second.note_write(plan.mip, plan.ox, plan.oy, plan.oz, plan.width, plan.height, plan.depth)) {
                flush_pending_clears();
            }
        }
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = t.texture;
        dst.mipLevel = plan.mip;
        dst.origin = {plan.ox, plan.oy, plan.oz};
        dst.aspect = wgpu::TextureAspect::All;
        wgpu::TexelCopyBufferLayout layout{};
        layout.offset = 0;
        layout.bytesPerRow = plan.bytes_per_row ? plan.bytes_per_row : wgpu::kCopyStrideUndefined;
        layout.rowsPerImage = plan.rows_per_image ? plan.rows_per_image : wgpu::kCopyStrideUndefined;
        const wgpu::Extent3D size{plan.width, plan.height, plan.depth};
        t.dirty_by |= kDirtyWrite;
        queue.WriteTexture(&dst, p.payload + 48, w.data_len, &layout, &size);
        ++t.depth_gen;
        ++stats.texture_uploads;
        stats.texture_upload_bytes += w.data_len;
        pending_queue_write_bytes += w.data_len;
        if (pending_queue_write_bytes >= kPendingUploadFlushBytes) {
            flush_pending_queue_uploads(/*trim_after=*/true);
        }
    }

    // ---- ClearTexture (opcode 63, clear_model.h) ----

    static constexpr uint64_t kZeroBufferBytes = 4ull << 20;
    static constexpr uint8_t kDirtyWrite = 1;  // a WriteTexture landed
    static constexpr uint8_t kDirtyCopy = 2;   // a CopyTexture (or its transcode) wrote it

    // Records the texture as pending: its zero copies go into the next submitted encoder.
    void clear_texture(uint32_t id) {
        const uint16_t op = static_cast<uint16_t>(kGpuOpcodeClearTexture);
        const auto it = textures.find(id);
        if (it == textures.end()) {
            ++stats.clears_missing;  // never created here (a lazy create): it is created zero later
            return;
        }
        TextureEntry& t = it->second;
        const FormatInfo& fi = format_info(t.geom.format);
        if (format_is_depth_or_stencil(t.geom.format) || t.sample_count > 1 || fi.bytes == 0 ||
            (t.usage & GpuTextureUsage::CopyDst) == 0) {
            packet_error(op, "ClearTexture " + std::to_string(id) + ": not a single-sample color COPY_DST texture");
            return;
        }
        // A texture only the GPU copy / write paths can fill, and none did since it was created or zeroed,
        // reads zero already (Dawn zero-initializes a new texture): nothing to clear. Textures a pass or a
        // dispatch can write (storage / render attachment) are never provably clean.
        const bool gpu_writable = (t.usage & (GpuTextureUsage::StorageBinding | GpuTextureUsage::RenderAttachment)) != 0;
        ClearGeometry g;
        g.width = t.geom.width;
        g.height = t.geom.height;
        g.depth_or_layers = t.geom.depth_or_layers;
        g.mips = t.geom.mips;
        g.dimension = t.geom.dimension == 2 ? 2 : 1;
        g.block_w = fi.compressed ? fi.block_w : 1;
        g.block_h = fi.compressed ? fi.block_h : 1;
        g.block_bytes = fi.bytes;
        PendingClear pc;
        pc.reset(g);
        const uint32_t reason = gpu_writable ? 2u : (t.dirty_by & kDirtyWrite) ? 0u : 1u;
        if (!gpu_writable && t.dirty_by == 0) {
            ++stats.clears_skipped_clean;
            stats.clear_bytes_skipped += pc.total_bytes();
            return;
        }
        ++stats.clear_reason_count[reason];
        stats.clear_reason_bytes[reason] += pc.total_bytes();
        const uint64_t tb = pc.total_bytes();
        ++stats.clear_size_count[tb < (64u << 10) ? 0 : tb < (1u << 20) ? 1 : tb < (4u << 20) ? 2 : tb < (16u << 20) ? 3 : 4];
        t.dirty_by = 0;
        pending_clears[id] = std::move(pc);
        ++stats.textures_cleared;
    }

    // Copies from the zero buffer over every still-pending part (into an encoder with no open pass).
    void encode_pending_clears(wgpu::CommandEncoder& enc) {
        if (pending_clears.empty()) return;
        if (!zero_buffer) {
            wgpu::BufferDescriptor bd{};
            bd.size = kZeroBufferBytes;
            bd.usage = wgpu::BufferUsage::CopySrc;
            zero_buffer = device.CreateBuffer(&bd);
        }
        std::vector<ZeroCopy> copies;
        for (const auto& [id, pc] : pending_clears) {
            const auto it = textures.find(id);
            if (it == textures.end()) continue;
            if (!pc.pending()) {
                ++stats.clears_covered;  // every texel was written since the clear
                continue;
            }
            copies.clear();
            pc.zero_copies(kZeroBufferBytes, &copies);
            for (const ZeroCopy& c : copies) {
                wgpu::TexelCopyBufferInfo src{};
                src.buffer = zero_buffer;
                src.layout.offset = 0;
                src.layout.bytesPerRow = c.bytes_per_row;
                src.layout.rowsPerImage = c.rows_per_image;
                wgpu::TexelCopyTextureInfo dst{};
                dst.texture = it->second.texture;
                dst.mipLevel = c.mip;
                dst.origin = {0, c.y, c.z};
                dst.aspect = wgpu::TextureAspect::All;
                const wgpu::Extent3D extent{c.width, c.height, c.depth};
                enc.CopyBufferToTexture(&src, &dst, &extent);
                ++stats.clear_copies;
                stats.clear_bytes += c.bytes;
            }
            ++it->second.depth_gen;
        }
        pending_clears.clear();
    }

    // A write needs a pending clear done first: submit the pending clears on their own.
    void flush_pending_clears() {
        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        encode_pending_clears(enc);
        wgpu::CommandBuffer cb = enc.Finish();
        queue.Submit(1, &cb);
        pending_queue_write_bytes = 0;
        ++stats.clear_flushes;
    }

    // ---- depth twins ----
    //
    // A depth texture bound where the layout entry's sample type cannot take a depth view is served by
    // a twin: a same-extent color texture refreshed from the depth plane by a fullscreen pass (depth
    // textures cannot be copied to color formats). Kinds (layout_model.h DepthRead):
    //   F32 r32float, F16 r16float (device without float32-filterable: the only filterable float
    //   format), U32 r32uint / S32 r32sint (the raw stored value, see depth_twin_wgsl).

    static wgpu::TextureFormat twin_format(DepthRead k) {
        switch (k) {
            case DepthRead::TwinF16: return wgpu::TextureFormat::R16Float;
            case DepthRead::TwinU32: return wgpu::TextureFormat::R32Uint;
            case DepthRead::TwinS32: return wgpu::TextureFormat::R32Sint;
            default: return wgpu::TextureFormat::R32Float;
        }
    }

    // The twin of kind `k` of a depth texture (created on first need): same extent/mips/layers.
    wgpu::Texture depth_twin(uint32_t id, TextureEntry& t, DepthRead k) {
        TwinSlot& slot = t.twins[static_cast<size_t>(k)];
        if (slot.tex) return slot.tex;
        wgpu::TextureDescriptor td{};
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
        td.format = twin_format(k);
        td.mipLevelCount = t.geom.mips;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment;
        slot.tex = device.CreateTexture(&td);
        if (slot.tex) {
            depth_twin_sources.insert(id);
            slot.gen = 0;
            ++stats.depth_twins_created;
            if (k == DepthRead::TwinU32 || k == DepthRead::TwinS32) ++stats.depth_int_twins_created;
            if (k == DepthRead::TwinF16) ++stats.depth_half_twins_created;
        }
        return slot.tex;
    }

    // The range of view `d` cut to texture `t` (fit_view_range, view_alias_model.h); twins have the texture's
    // extent, mips and layers. Counted; the first cases are logged with the texture and the title's range.
    void fit_range_to_texture(const TextureEntry& t, uint8_t view_dim, uint32_t& base_mip, uint32_t& mip_count,
                              uint32_t& base_layer, uint32_t& layer_count, const char* what) {
        const ViewRangeFit f = fit_view_range(t.geom.dimension, t.geom.depth_or_layers, t.geom.mips, view_dim, base_mip,
                                              mip_count, base_layer, layer_count);
        if (f.fit == RangeFit::Same) return;
        if (f.fit == RangeFit::Unfixable) ++stats.view_range_unfixable;
        if (f.mips_clamped) ++stats.view_mips_clamped;
        if (f.layers_clamped) ++stats.view_layers_clamped;
        const uint64_t nth = f.fit == RangeFit::Unfixable ? stats.view_range_unfixable
                             : f.layers_clamped           ? stats.view_layers_clamped
                                                          : stats.view_mips_clamped;
        if (nth <= 8)  // the first of each kind (mip cuts are common and would hide the layer cases)
            std::fprintf(stderr,
                         "[native-exec] %s range %s: tex dim=%u %ux%u layers=%u mips=%u fmt=%u; view dim=%u mips %u+%u "
                         "layers %u+%u\n",
                         what, f.fit == RangeFit::Unfixable ? "past the texture (left)" : "cut to the texture",
                         (unsigned)t.geom.dimension, t.geom.width, t.geom.height, t.geom.depth_or_layers, t.geom.mips,
                         (unsigned)t.geom.format, (unsigned)view_dim, base_mip, mip_count, base_layer, layer_count);
        base_mip = f.base_mip;
        mip_count = f.mip_count;
        base_layer = f.base_layer;
        layer_count = f.layer_count;
    }

    // A twin view's descriptor from the title's view `d` (twin_format / norm_twin_format): dimension and range as
    // texture_view would make them, so a twin never takes a range the texture itself could not.
    wgpu::TextureViewDescriptor twin_view_desc(const TextureEntry& t, wgpu::TextureFormat format,
                                               const GpuTextureViewDesc& d, const char* what) {
        uint32_t base_mip = d.base_mip_level, mip_count = d.mip_level_count;
        uint32_t base_layer = d.base_array_layer, layer_count = d.array_layer_count;
        fit_range_to_texture(t, d.dimension, base_mip, mip_count, base_layer, layer_count, what);
        wgpu::TextureViewDescriptor vd{};
        vd.format = format;
        if (d.dimension) vd.dimension = wgpu_view_dim(d.dimension);
        vd.baseMipLevel = base_mip;
        if (mip_count) vd.mipLevelCount = mip_count;
        vd.baseArrayLayer = base_layer;
        if (layer_count) vd.arrayLayerCount = layer_count;
        return vd;
    }

    wgpu::TextureView depth_twin_view(TextureEntry& t, DepthRead k, const GpuTextureViewDesc& d) {
        const wgpu::TextureViewDescriptor vd = twin_view_desc(t, twin_format(k), d, "depth twin view");
        return twin_view(t, static_cast<uint32_t>(k), t.twins[static_cast<size_t>(k)].tex, vd);
    }

    // A twin's view for a bind group: made once per (twin, descriptor); a twin texture lives as long as its
    // texture entry. No label (twin_view_desc sets none) and no chained structs, so the fields are the view.
    wgpu::TextureView twin_view(TextureEntry& t, uint32_t slot, const wgpu::Texture& twin,
                                const wgpu::TextureViewDescriptor& vd) {
        auto same = [&](const wgpu::TextureViewDescriptor& a) {
            return a.format == vd.format && a.dimension == vd.dimension && a.baseMipLevel == vd.baseMipLevel &&
                   a.mipLevelCount == vd.mipLevelCount && a.baseArrayLayer == vd.baseArrayLayer &&
                   a.arrayLayerCount == vd.arrayLayerCount && a.aspect == vd.aspect && a.usage == vd.usage;
        };
        for (const TextureEntry::TwinView& tv : t.twin_views)
            if (tv.slot == slot && same(tv.desc)) return tv.view;
        wgpu::TextureView v = twin.CreateView(&vd);
        if (!v) return v;
        if (t.twin_views.size() >= 64) t.twin_views.erase(t.twin_views.begin());
        t.twin_views.push_back(TextureEntry::TwinView{slot, vd, v});
        return v;
    }

    wgpu::RenderPipeline depth_copy_pipeline_for(DepthRead k, uint8_t src_format) {
        const uint32_t key = static_cast<uint32_t>(k) * 256u + src_format;
        auto it = depth_copy_pipelines.find(key);
        if (it != depth_copy_pipelines.end()) return it->second;
        const std::string code = depth_twin_wgsl(k, src_format);
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = code.c_str();
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        wgpu::ShaderModule mod = device.CreateShaderModule(&md);
        wgpu::ColorTargetState ct{};
        ct.format = twin_format(k);
        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = "fs";
        fs.targetCount = 1;
        fs.targets = &ct;
        wgpu::RenderPipelineDescriptor pd{};
        pd.vertex.module = mod;
        pd.vertex.entryPoint = "vs";
        pd.fragment = &fs;
        wgpu::RenderPipeline p = device.CreateRenderPipeline(&pd);
        depth_copy_pipelines[key] = p;
        return p;
    }

    struct Encoder;
    uint64_t encoder_serial = 0;  // Encoders made so far (Encoder::serial)
    // Whether the pass beginning at e.idx, or a later one before the next pass that writes texture `id`'s depth,
    // can read one of its twins: a bind group set in that span that binds a twin of it (or whose descriptor is
    // unknown, or a v1 group), or the layout:'auto' remap's last group 0 (re-applied without a command ahead).
    bool twin_read_ahead(const Encoder& e, uint32_t id, TextureEntry& t) {
        auto binds_twin = [id](const std::shared_ptr<BgDesc>& d) {
            return !d || std::find(d->twin_texs.begin(), d->twin_texs.end(), id) != d->twin_texs.end();
        };
        if ((remap.has_last_render && binds_twin(remap.last_render.desc)) ||
            (remap.has_last_compute && binds_twin(remap.last_compute.desc))) {
            return true;
        }
        TextureEntry::TwinLook& lk = t.twin_look;
        if (lk.enc == e.serial && lk.gen == t.depth_gen && e.idx < lk.until) return false;
        const std::vector<PassCmd>& cmds = *e.cmds;
        auto writes = [id](const PassCmd& c) {
            const auto* bp = std::get_if<BeginPassBox>(&c);
            const BeginPassCmd* b = bp ? bp->get() : nullptr;
            return b && b->has_ds && b->ds.texture_id == id && !b->ds.depth_read_only && b->ds.depth_load_op != 0;
        };
        // A pass that writes the depth itself: only its own reads see the depth before it.
        const bool writer_here = writes(cmds[e.idx]);
        size_t j = e.idx;
        for (; j < cmds.size(); ++j) {
            const PassCmd& c = cmds[j];
            if (const auto* bg = std::get_if<SetBindGroup2Cmd>(&c)) {
                if (binds_twin(bg->desc)) return true;
            } else if (std::get_if<SetBindGroup1Cmd>(&c)) {
                return true;
            } else if (writer_here ? std::holds_alternative<EndPassCmd>(c) : j > e.idx && writes(c)) {
                break;  // the depth changes here before any read: a later boundary decides
            }
        }
        lk = {e.serial, t.depth_gen, j};
        return false;
    }

    // Before a pass begins (no pass open): re-copy the depth plane of each stale twin, one fullscreen pass
    // per mip/layer, so the pass about to run reads the depth written so far. With the encoder (`e`, its
    // command list known), a twin no pass reads before its texture's next depth write stays stale: it is
    // copied at the boundary of a pass that reads it (the depth unchanged since), not after every write.
    void refresh_depth_twins(wgpu::CommandEncoder& enc, const Encoder* e = nullptr, Encoder* timer = nullptr) {
        const bool look = e && e->cmds && e->idx < e->cmds->size();
        for (auto sit = depth_twin_sources.begin(); sit != depth_twin_sources.end();) {
            const uint32_t id = *sit;
            auto tit = textures.find(id);
            if (tit == textures.end()) { sit = depth_twin_sources.erase(sit); continue; }
            ++sit;
            TextureEntry& t = tit->second;
            bool stale = false;
            for (const TwinSlot& slot : t.twins) stale = stale || (slot.tex && slot.gen != t.depth_gen);
            if (!stale) continue;
            if (look && !twin_read_ahead(*e, id, t)) {
                ++stats.depth_twin_refreshes_deferred;
                continue;
            }
            for (size_t ki = 0; ki < t.twins.size(); ++ki) {
                TwinSlot& slot = t.twins[ki];
                if (!slot.tex || slot.gen == t.depth_gen) continue;
                const DepthRead k = static_cast<DepthRead>(ki);
                wgpu::RenderPipeline pipe = depth_copy_pipeline_for(k, t.geom.format);
                if (!pipe) continue;
                const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
                for (uint32_t m = 0; m < t.geom.mips; ++m) {
                    for (uint32_t l = 0; l < t.geom.depth_or_layers; ++l) {
                        wgpu::TextureViewDescriptor sv{};
                        sv.dimension = wgpu::TextureViewDimension::e2D;
                        sv.aspect = wgpu::TextureAspect::DepthOnly;
                        sv.baseMipLevel = m; sv.mipLevelCount = 1;
                        sv.baseArrayLayer = l; sv.arrayLayerCount = 1;
                        wgpu::TextureViewDescriptor dv = sv;
                        dv.format = twin_format(k);
                        dv.aspect = wgpu::TextureAspect::All;
                        wgpu::BindGroupEntry be{};
                        be.binding = 0;
                        be.textureView = t.texture.CreateView(&sv);
                        wgpu::BindGroupDescriptor bd{};
                        bd.layout = bgl;
                        bd.entryCount = 1;
                        bd.entries = &be;
                        wgpu::RenderPassColorAttachment ca{};
                        ca.view = slot.tex.CreateView(&dv);
                        ca.loadOp = wgpu::LoadOp::Clear;
                        ca.storeOp = wgpu::StoreOp::Store;
                        wgpu::RenderPassDescriptor rp{};
                        rp.colorAttachmentCount = 1;
                        rp.colorAttachments = &ca;
                        wgpu::PassTimestampWrites tw{};
                        if (helper_pass(timer, d3d12_guest::GpuHelper::DepthTwin, d3d12_guest::GpuPassKind::Render, &tw))
                            rp.timestampWrites = &tw;
                        wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                        pass.SetPipeline(pipe);
                        pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                        pass.Draw(3);
                        pass.End();
                    }
                }
                slot.gen = t.depth_gen;
                ++stats.depth_float_copies;
            }
        }
        refresh_norm_twins(enc, timer);
    }

    // ---- norm16 twins ----
    //
    // r16/rg16/rgba16 unorm/snorm textures are unfilterable-float to Dawn (no device feature changes that:
    // texture-formats-tier1 only makes them usable), but the title pairs them with filtering samplers
    // (float entries). The twin is a same-extent r32float/rg32float/rgba32float copy (exact; the r16float
    // family without float32-filterable: half precision) refreshed by a fullscreen textureLoad pass
    // before each pass that follows a write; the float entry then reads real data.

    wgpu::TextureFormat norm_twin_format(uint32_t comps) const {
        using F = wgpu::TextureFormat;
        if (features.float32_filterable) return comps == 4 ? F::RGBA32Float : comps == 2 ? F::RG32Float : F::R32Float;
        return comps == 4 ? F::RGBA16Float : comps == 2 ? F::RG16Float : F::R16Float;
    }

    // The twin of norm16 texture `id` (created on first need); null when the texture cannot have one.
    wgpu::Texture norm16_twin(uint32_t id, TextureEntry& t) {
        if (t.norm_twin.tex) return t.norm_twin.tex;
        const uint32_t comps = norm16_components(t.geom.format);
        if (comps == 0 || t.sample_count != 1 || t.geom.dimension == 0 || t.promoted_1d) return nullptr;
        wgpu::TextureDescriptor td{};
        td.dimension = t.geom.dimension == 2 ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
        td.size = {t.geom.width, t.geom.height, t.geom.depth_or_layers};
        td.format = norm_twin_format(comps);
        td.mipLevelCount = t.geom.mips;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment;
        t.norm_twin.tex = device.CreateTexture(&td);
        if (t.norm_twin.tex) {
            norm_twin_sources.insert(id);
            t.norm_twin.gen = 0;
            ++stats.norm16_twins_created;
        }
        return t.norm_twin.tex;
    }

    wgpu::RenderPipeline norm_copy_pipeline_for(uint8_t src_format, uint32_t comps, bool vol) {
        const uint32_t key = src_format * 4u + (features.float32_filterable ? 1u : 0u) + (vol ? 2u : 0u);
        auto it = norm_copy_pipelines.find(key);
        if (it != norm_copy_pipelines.end()) return it->second;
        // a volume: the slice rides in the instance index (firstInstance), one pass per depth slice
        static const char* const kCode3d =
            "struct VO { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) slice: u32 };\n"
            "@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) s: u32) -> VO {\n"
            "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
            "  var o: VO; o.pos = vec4f(p[i], 0.0, 1.0); o.slice = s; return o;\n}\n"
            "@group(0) @binding(0) var src: texture_3d<f32>;\n"
            "@fragment fn fs(v: VO) -> @location(0) vec4f {\n"
            "  return textureLoad(src, vec3i(vec2i(v.pos.xy), i32(v.slice)), 0);\n}\n";
        static const char* const kCode2d =
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {\n"
            "  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));\n"
            "  return vec4f(p[i], 0.0, 1.0);\n}\n"
            "@group(0) @binding(0) var src: texture_2d<f32>;\n"
            "@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {\n"
            "  return textureLoad(src, vec2i(pos.xy), 0);\n}\n";
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = vol ? kCode3d : kCode2d;
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        wgpu::ShaderModule mod = device.CreateShaderModule(&md);
        wgpu::BindGroupLayoutEntry le{};
        le.binding = 0;
        le.visibility = wgpu::ShaderStage::Fragment;
        le.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
        le.texture.viewDimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 1;
        bgld.entries = &le;
        wgpu::BindGroupLayout bgl = make_bgl(bgld);
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &bgl;
        wgpu::ColorTargetState ct{};
        ct.format = norm_twin_format(comps);
        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = "fs";
        fs.targetCount = 1;
        fs.targets = &ct;
        wgpu::RenderPipelineDescriptor pd{};
        pd.layout = make_pl(pld);
        pd.vertex.module = mod;
        pd.vertex.entryPoint = "vs";
        pd.fragment = &fs;
        wgpu::RenderPipeline p = device.CreateRenderPipeline(&pd);
        norm_copy_pipelines[key] = p;
        return p;
    }

    // Before every pass begins (no pass open): re-copy each stale norm16 twin, one pass per mip/layer.
    void refresh_norm_twins(wgpu::CommandEncoder& enc, Encoder* timer = nullptr) {
        for (auto sit = norm_twin_sources.begin(); sit != norm_twin_sources.end();) {
            auto tit = textures.find(*sit);
            if (tit == textures.end()) { sit = norm_twin_sources.erase(sit); continue; }
            ++sit;
            TextureEntry& t = tit->second;
            if (!t.norm_twin.tex || t.norm_twin.gen == t.depth_gen) continue;
            const uint32_t comps = norm16_components(t.geom.format);
            wgpu::RenderPipeline pipe = norm_copy_pipeline_for(t.geom.format, comps, t.geom.dimension == 2);
            if (!pipe) continue;
            const wgpu::BindGroupLayout bgl = pipe.GetBindGroupLayout(0);
            const bool vol = t.geom.dimension == 2;
            for (uint32_t m = 0; m < t.geom.mips; ++m) {
                const uint32_t slices = vol ? std::max(1u, t.geom.depth_or_layers >> m) : t.geom.depth_or_layers;
                for (uint32_t l = 0; l < slices; ++l) {
                    wgpu::TextureViewDescriptor sv{};
                    sv.dimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
                    sv.baseMipLevel = m; sv.mipLevelCount = 1;
                    if (!vol) { sv.baseArrayLayer = l; sv.arrayLayerCount = 1; }
                    wgpu::TextureViewDescriptor dv = sv;
                    dv.dimension = vol ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
                    dv.format = norm_twin_format(comps);
                    wgpu::BindGroupEntry be{};
                    be.binding = 0;
                    be.textureView = t.texture.CreateView(&sv);
                    wgpu::BindGroupDescriptor bd{};
                    bd.layout = bgl;
                    bd.entryCount = 1;
                    bd.entries = &be;
                    wgpu::RenderPassColorAttachment ca{};
                    ca.view = t.norm_twin.tex.CreateView(&dv);
                    ca.loadOp = wgpu::LoadOp::Clear;
                    ca.storeOp = wgpu::StoreOp::Store;
                    if (vol) ca.depthSlice = l;
                    wgpu::RenderPassDescriptor rp{};
                    rp.colorAttachmentCount = 1;
                    rp.colorAttachments = &ca;
                    wgpu::PassTimestampWrites tw{};
                    if (helper_pass(timer, d3d12_guest::GpuHelper::NormTwin, d3d12_guest::GpuPassKind::Render, &tw))
                        rp.timestampWrites = &tw;
                    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
                    pass.SetPipeline(pipe);
                    pass.SetBindGroup(0, device.CreateBindGroup(&bd));
                    pass.Draw(3, 1, 0, vol ? l : 0);
                    pass.End();
                }
            }
            t.norm_twin.gen = t.depth_gen;
            ++stats.norm16_twin_copies;
        }
    }

    // TexturePackets / RenderStatePackets.getOrCreateTextureView (W347 1D promotion, 3D-BC fallback).
    // Remembers the subresource range a view covers (storage-texture aliasing needs it at dispatch time).
    void record_view_meta(const wgpu::TextureView& v, const wgpu::Texture& t, const wgpu::TextureViewDescriptor* vd) {
        if (!v || !t) return;
        if (view_meta.size() >= 8192) view_meta.clear();  // only costs a missed fix for views still live
        TexViewMeta m;
        m.view = v;
        m.tex = t;
        const uint32_t mips = t.GetMipLevelCount();
        const bool tex3d = t.GetDimension() == wgpu::TextureDimension::e3D;
        const uint32_t layers = tex3d ? 1 : t.GetDepthOrArrayLayers();
        wgpu::TextureViewDimension dim = vd ? vd->dimension : wgpu::TextureViewDimension::Undefined;
        m.dim = dim;
        m.fmt = vd && vd->format != wgpu::TextureFormat::Undefined ? vd->format : t.GetFormat();
        m.aspect = vd ? vd->aspect : wgpu::TextureAspect::All;
        m.base_mip = vd ? vd->baseMipLevel : 0;
        m.mip_count = vd && vd->mipLevelCount != WGPU_MIP_LEVEL_COUNT_UNDEFINED
                          ? vd->mipLevelCount
                          : (mips > m.base_mip ? mips - m.base_mip : 1);
        m.base_layer = tex3d ? 0 : (vd ? vd->baseArrayLayer : 0);
        if (vd && vd->arrayLayerCount != WGPU_ARRAY_LAYER_COUNT_UNDEFINED) m.layer_count = vd->arrayLayerCount;
        else if (dim == wgpu::TextureViewDimension::Cube) m.layer_count = 6;
        else if (dim == wgpu::TextureViewDimension::e1D || dim == wgpu::TextureViewDimension::e2D ||
                 dim == wgpu::TextureViewDimension::e3D)
            m.layer_count = 1;
        else m.layer_count = layers > m.base_layer ? layers - m.base_layer : 1;
        view_meta[v.Get()] = std::move(m);
    }

    wgpu::TextureView texture_view(TextureEntry& t, const GpuTextureViewDesc* d) {
        uint8_t fmt = d ? d->format : 0, dim = d ? d->dimension : 0, aspect = d ? d->aspect : 0;
        uint32_t base_mip = d ? d->base_mip_level : 0, mip_count = d ? d->mip_level_count : 0;
        uint32_t base_layer = d ? d->base_array_layer : 0, layer_count = d ? d->array_layer_count : 0;
        if (fmt && t.bc3d_fallback && format_is_bc(fmt)) fmt = t.geom.format;
        if (dim == 1 && (t.geom.dimension == 1 || t.promoted_1d)) {  // explicit 1d view of a 2d / promoted texture
            dim = 2;
            base_layer = 0;
            layer_count = 1;
            if (t.promoted_1d || t.geom.mips == 1) {
                base_mip = 0;
                mip_count = 1;
            }
        }
        // A mip / layer range past the host texture (its mip chain was created shorter, an array T# runs past
        // the resource): the subresources that exist, not an invalid view (which invalidates every bind group
        // using it).
        fit_range_to_texture(t, dim, base_mip, mip_count, base_layer, layer_count, "view");
        if (!fmt && !dim && !aspect && !base_mip && !mip_count && !base_layer && !layer_count) return t.default_view;
        const uint64_t key = uint64_t{fmt} | (uint64_t{dim} << 8) | (uint64_t{aspect} << 16) |
                             (uint64_t{base_mip & 0xffff} << 24) | (uint64_t{mip_count & 0xffff} << 40) |
                             (uint64_t{base_layer & 0xff} << 56);
        const uint64_t key2 = key ^ (uint64_t{layer_count} * 0x9E3779B97F4A7C15ull) ^
                              (uint64_t{base_layer >> 8} * 0xC2B2AE3D27D4EB4Full);
        for (const auto& [k, v] : t.views)
            if (k == key2) return v;
        wgpu::TextureViewDescriptor vd{};
        if (fmt) vd.format = wgpu_format(fmt);
        if (dim) vd.dimension = wgpu_view_dim(dim);
        vd.aspect = aspect == 1 ? wgpu::TextureAspect::DepthOnly
                    : aspect == 2 ? wgpu::TextureAspect::StencilOnly
                                  : wgpu::TextureAspect::Undefined;
        vd.baseMipLevel = base_mip;
        if (mip_count) vd.mipLevelCount = mip_count;
        vd.baseArrayLayer = base_layer;
        if (layer_count) vd.arrayLayerCount = layer_count;
        // An aspect view's format must be that aspect's own format (WebGPU "Texture view format
        // compatibility"): depth-only of a depth+stencil texture is its depth format, stencil-only is stencil8.
        if (vd.aspect == wgpu::TextureAspect::DepthOnly) {
            if (vd.format == wgpu::TextureFormat::Depth32FloatStencil8) vd.format = wgpu::TextureFormat::Depth32Float;
            else if (vd.format == wgpu::TextureFormat::Depth24PlusStencil8) vd.format = wgpu::TextureFormat::Depth24Plus;
        } else if (vd.aspect == wgpu::TextureAspect::StencilOnly) {
            if (vd.format == wgpu::TextureFormat::Depth32FloatStencil8 || vd.format == wgpu::TextureFormat::Depth24PlusStencil8)
                vd.format = wgpu::TextureFormat::Stencil8;
        }
        // An sRGB view of a storage-capable texture: the view inherits StorageBinding, which no sRGB format
        // allows ("usage ... includes StorageBinding, which is incompatible with the format"). Such a view is
        // only ever sampled / rendered, so it drops the storage usage.
        if ((t.usage & 0x8u) && vd.format != wgpu::TextureFormat::Undefined && fmt && format_is_srgb(fmt))
            vd.usage = static_cast<wgpu::TextureUsage>(t.usage & ~0x8u) | wgpu::TextureUsage::CopySrc;
        wgpu::TextureView v = t.texture.CreateView(&vd);
        record_view_meta(v, t.texture, &vd);
        if (t.views.size() >= 64) t.views.erase(t.views.begin());
        t.views.emplace_back(key2, v);
        return v;
    }

    // ---- samplers ----

    void create_sampler_v1(const Packet& p) {  // _handleCreateSampler
        const auto c = read_payload<GpuCreateSamplerPayload>(p);
        wgpu::SamplerDescriptor sd{};
        sd.addressModeU = wgpu_address(c.address_u);
        sd.addressModeV = wgpu_address(c.address_v);
        sd.addressModeW = wgpu_address(c.address_w);
        sd.magFilter = c.mag_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        sd.minFilter = c.min_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        sd.mipmapFilter = c.mipmap_filter == 1 ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
        sd.maxAnisotropy = static_cast<uint16_t>(std::min<uint32_t>(std::max<uint32_t>(1, c.max_anisotropy), 65535));
        samplers[c.id] = device.CreateSampler(&sd);
        comparison_samplers.erase(c.id);
        ++stats.samplers_created;
    }

    void create_sampler_v2(const Packet& p) {  // RenderStatePackets._createSampler / decodeSampler2Packet
        const auto c = read_payload<GpuCreateSampler2Payload>(p);
        wgpu::SamplerDescriptor sd{};
        sd.addressModeU = wgpu_address(c.address_u);
        sd.addressModeV = wgpu_address(c.address_v);
        sd.addressModeW = wgpu_address(c.address_w);
        sd.magFilter = c.mag_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        sd.minFilter = c.min_filter == 1 ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        sd.mipmapFilter = c.mipmap_filter == 1 ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
        sd.lodMinClamp = c.lod_min_clamp;
        sd.lodMaxClamp = c.lod_max_clamp;
        sd.maxAnisotropy = std::max<uint16_t>(1, c.max_anisotropy);
        if (c.compare != 0) sd.compare = wgpu_compare(c.compare);
        samplers[c.id] = device.CreateSampler(&sd);
        if (c.compare != 0) comparison_samplers.insert(c.id);
        else comparison_samplers.erase(c.id);
        ++stats.samplers_created;
    }

    // ---- layouts (RenderStatePackets._createBindGroupLayout / _createPipelineLayout) ----

    wgpu::BindGroupLayout empty_bgl() {
        if (!empty_layout) {
            wgpu::BindGroupLayoutDescriptor d{};
            d.label = {"pg-empty", WGPU_STRLEN};
            empty_layout = make_bgl(d);
        }
        return empty_layout;
    }

    // The layout object a manifest id resolves to (one per id, shared by every reference).
    bool manifest_bgl(const std::string& hex, const std::vector<reflect::LayoutEntryDesc>& entries, wgpu::BindGroupLayout* out) {
        auto it = manifest_bgls.find(hex);
        if (it != manifest_bgls.end()) {
            *out = it->second;
            return true;
        }
        if (!make_bgl_from_entries(entries, out)) return false;
        manifest_bgls[hex] = *out;
        return true;
    }

    // decodeBindGroupLayoutEntry -> the WebGPU entry (create_bind_group_layout, fitted group 0).
    static void to_wgpu_layout_entry(const LayoutEntry& le, wgpu::BindGroupLayoutEntry* out) {
        wgpu::BindGroupLayoutEntry& w = *out;
        w.binding = le.binding;
        w.visibility = static_cast<wgpu::ShaderStage>(le.visibility);
        if (le.kind == 0) {
            w.buffer.type = le.subtype == 0   ? wgpu::BufferBindingType::Uniform
                            : le.subtype == 1 ? wgpu::BufferBindingType::Storage
                                              : wgpu::BufferBindingType::ReadOnlyStorage;
            w.buffer.hasDynamicOffset = le.dynamic;
            w.buffer.minBindingSize = le.min_binding_size;
        } else if (le.kind == 1) {
            w.sampler.type = le.subtype == 0   ? wgpu::SamplerBindingType::Filtering
                             : le.subtype == 1 ? wgpu::SamplerBindingType::NonFiltering
                                               : wgpu::SamplerBindingType::Comparison;
        } else if (le.kind == 2) {
            static const wgpu::TextureSampleType kS[5] = {
                wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat,
                wgpu::TextureSampleType::Depth, wgpu::TextureSampleType::Sint, wgpu::TextureSampleType::Uint};
            w.texture.sampleType = kS[le.subtype];
            // 'float' + multisampled is invalid in WebGPU (a Texture2DMS<float4> SRV): non-filterable
            if (le.multisampled && w.texture.sampleType == wgpu::TextureSampleType::Float)
                w.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
            w.texture.viewDimension = wgpu_view_dim(le.view_dim);
            w.texture.multisampled = le.multisampled;
        } else {
            w.storageTexture.access = le.subtype == 0   ? wgpu::StorageTextureAccess::WriteOnly
                                      : le.subtype == 1 ? wgpu::StorageTextureAccess::ReadOnly
                                                        : wgpu::StorageTextureAccess::ReadWrite;
            w.storageTexture.format = wgpu_format(le.storage_format);
            w.storageTexture.viewDimension = wgpu_view_dim(le.view_dim);
        }
    }

    bool create_bind_group_layout(const Packet& p) {
        if (p.payload_bytes < sizeof(GpuCreateBindGroupLayoutPayload)) return false;
        const auto h = read_payload<GpuCreateBindGroupLayoutPayload>(p);
        replay_forget_id(h.id);  // re-creating an id replaces its object
        if (h.flags & GpuLayoutFlags::ManifestReference) {
            // `resolveManifestLayout('bindGroupLayout', contentId)`: the loaded layout-manifest.json's
            // bind_group_layouts[contentId] (nothing loaded: unavailable, as in the replay page).
            const auto* entries = reflection.manifest_bind_group_layout(h.content_id);
            if (!entries) {
                ++stats.manifest_layouts_unavailable;
                return fail("manifest bind group layout unavailable");
            }
            wgpu::BindGroupLayout layout;
            if (!manifest_bgl(reflect::format_hash(h.content_id), *entries, &layout))
                return fail("manifest bind group layout unavailable");
            BglEntry b;
            b.layout = layout;
            b.entries_known = false;  // `entries: null`
            b.cached = true;
            for (const reflect::LayoutEntryDesc& d : *entries) {
                if (d.kind != reflect::LayoutEntryDesc::Kind::Buffer) continue;
                LayoutEntry me;
                me.binding = d.binding;
                me.kind = 0;
                me.subtype = d.buffer_type;
                me.dynamic = d.has_dynamic_offset;
                me.min_binding_size = d.min_binding_size;
                b.manifest_buffers.push_back(me);
            }
            bgls[h.id] = std::move(b);
            ++stats.bind_group_layouts;
            ++stats.manifest_layouts_resolved;
            return true;
        }
        if (uint64_t{24} + uint64_t{h.entry_count} * 24 > p.payload_bytes) return false;
        std::vector<LayoutEntry> entries;
        std::vector<bool> seen_dummy;
        for (uint32_t i = 0; i < h.entry_count; ++i) {
            const auto e = read_payload<GpuBindGroupLayoutEntry>(p, 24 + size_t{i} * 24);
            LayoutEntry le;
            le.binding = e.binding;
            le.visibility = e.visibility & 0x7;
            le.kind = e.type;
            le.subtype = e.binding_type;
            le.dynamic = (e.flags & 0x1) != 0;
            le.multisampled = (e.flags & 0x2) != 0;
            le.view_dim = e.view_dimension != 0 ? e.view_dimension : 2;
            le.storage_format = e.storage_format;
            le.min_binding_size = e.min_binding_size;
            if (le.kind == 0) {
                if (le.subtype > 2) return false;
                if (le.subtype == 1 && (le.visibility & 0x1)) le.visibility &= ~0x1u;
            } else if (le.kind == 1) {
                if (le.subtype > 2) return false;
            } else if (le.kind == 2) {
                if (le.subtype > 4 || le.view_dim > 6) return false;
            } else if (le.kind == 3) {
                if (le.subtype > 2 || !format_valid(le.storage_format) || le.view_dim > 6) return false;
                if ((le.subtype == 0 || le.subtype == 2) && (le.visibility & 0x1)) le.visibility &= ~0x1u;
            } else {
                return false;
            }
            for (const LayoutEntry& prev : entries)
                if (prev.binding == le.binding) return fail("bind group layout: duplicate binding");
            if (le.kind == 3) {
                const StorageResolution sr = resolve_storage_format(le.storage_format, features);
                le.storage_format = sr.supported && sr.storage_format ? sr.storage_format : 22;
                if (le.view_dim == 4 || le.view_dim == 5) le.view_dim = 3;
            }
            entries.push_back(le);
        }
        bool over_limits = false;
        {
            std::vector<LimitEntry> le;
            le.reserve(entries.size());
            for (const LayoutEntry& x : entries) le.push_back({x.visibility, x.kind, x.subtype});
            over_limits = !stage_limit_excess(le, stage_limits).empty();
        }
        wgpu::BindGroupLayout layout;
        bool layout_valid = true;
        const uint64_t content = h.content_id;
        if (over_limits) {
            layout_valid = false;
            layout = nullptr;
            ++stats.over_limit_bind_group_layouts;
        } else {
            auto cit = content ? layouts_by_content.find(content) : layouts_by_content.end();
            if (cit != layouts_by_content.end()) {
                layout = cit->second;
            } else {
                std::vector<wgpu::BindGroupLayoutEntry> wes(entries.size());
                for (size_t i = 0; i < entries.size(); ++i) to_wgpu_layout_entry(entries[i], &wes[i]);
                wgpu::BindGroupLayoutDescriptor d{};
                d.label = {"t-bgl", WGPU_STRLEN};  // the title's (path_label names the executor's own)
                d.entryCount = wes.size();
                d.entries = wes.data();
                layout_valid = created_valid([&] { layout = make_bgl(d); });
                if (content && layout_valid) layouts_by_content[content] = layout;  // an invalid one is never reused
            }
        }
        BglEntry b;
        b.layout = layout;
        b.over_limits = over_limits;
        b.invalid = !layout_valid || b.over_limits;
        b.cached = content && layout_valid;
        if (b.invalid) ++stats.invalid_bind_group_layouts;
        b.entries = std::move(entries);
        bgls[h.id] = std::move(b);
        ++stats.bind_group_layouts;
        return true;
    }

    bool create_pipeline_layout(const Packet& p) {
        if (p.payload_bytes < sizeof(GpuCreatePipelineLayoutPayload)) return false;
        const auto h = read_payload<GpuCreatePipelineLayoutPayload>(p);
        replay_forget_id(h.id);
        if (h.flags & GpuLayoutFlags::ManifestReference) {
            // `resolveManifestLayout('pipelineLayout', contentId)`: pipeline_layouts[contentId] of the
            // loaded manifest; its meta is the worker's default (no group 0 entries).
            const auto* ids = reflection.manifest_pipeline_layout(h.content_id);
            if (!ids) {
                ++stats.manifest_layouts_unavailable;
                return fail("manifest pipeline layout unavailable");
            }
            std::vector<wgpu::BindGroupLayout> layouts;
            for (const std::string& hex : *ids) {
                wgpu::BindGroupLayout l;
                const auto* entries = reflection.manifest_bind_group_layout_hex(hex);
                if (!entries || !manifest_bgl(hex, *entries, &l)) return fail("manifest pipeline layout unavailable");
                layouts.push_back(l);
            }
            wgpu::PipelineLayoutDescriptor d{};
            d.bindGroupLayoutCount = layouts.size();
            d.bindGroupLayouts = layouts.data();
            PlEntry e;
            e.layout = make_pl(d);
            pipeline_layouts[h.id] = std::move(e);
            ++stats.pipeline_layouts;
            ++stats.manifest_layouts_resolved;
            return true;
        }
        if (uint64_t{24} + uint64_t{h.bind_group_layout_count} * 4 > p.payload_bytes) return false;
        std::vector<wgpu::BindGroupLayout> layouts;
        std::vector<FitExplicitGroup> fit_groups;
        std::vector<std::vector<LayoutEntry>> entry_groups;
        const BglEntry* group0 = nullptr;
        uint32_t invalid_groups = 0;
        for (uint32_t g = 0; g < h.bind_group_layout_count; ++g) {
            const uint32_t bgl_id = read_payload<uint32_t>(p, 24 + size_t{g} * 4);
            const BglEntry* rec = nullptr;
            if (bgl_id != 0) {
                auto it = bgls.find(bgl_id);
                if (it == bgls.end()) return fail("pipeline layout: unknown bind group layout " + std::to_string(bgl_id));
                rec = &it->second;
            }
            if (rec && rec->invalid && g < 32) invalid_groups |= 1u << g;
            if (g == 0) group0 = rec;
            layouts.push_back(rec ? rec->layout : empty_bgl());
            FitExplicitGroup fg;
            std::vector<LayoutEntry> eg;
            if (!rec || rec->entries_known) {
                fg.entries.emplace();
                if (rec) {
                    for (const LayoutEntry& le : rec->entries) fg.entries->push_back({le.binding, le.kind, le.subtype});
                    eg = rec->entries;
                }
            }
            fit_groups.push_back(std::move(fg));
            entry_groups.push_back(std::move(eg));
        }
        bool combined_over_limits = false;
        if (!invalid_groups) {
            std::vector<LimitEntry> all_le;
            for (const auto& eg : entry_groups) {
                for (const LayoutEntry& x : eg) all_le.push_back({x.visibility, x.kind, x.subtype});
            }
            combined_over_limits = !stage_limit_excess(all_le, stage_limits).empty();
        }
        wgpu::PipelineLayoutDescriptor d{};
        d.label = {"t-pl", WGPU_STRLEN};
        d.bindGroupLayoutCount = layouts.size();
        d.bindGroupLayouts = layouts.data();
        PlEntry e;
        // An invalid group layout (or combined groups over per-stage limits) makes the pipeline layout
        // invalid: it is not created (the fit may still build a valid layout from the WGSL for a
        // pipeline, fit_pipeline_layout).
        e.invalid_groups = invalid_groups;
        if (invalid_groups || combined_over_limits || !created_valid([&] { e.layout = make_pl(d); })) {
            e.invalid = true;
            e.layout = nullptr;
            ++stats.invalid_pipeline_layouts;
        }
        e.bgls = layouts;
        e.fit_groups = std::move(fit_groups);
        e.entry_groups = std::move(entry_groups);
        e.group0_has_entries = group0 && (!group0->entries_known || !group0->entries.empty());
        if (group0 && group0->entries_known) {
            std::vector<Group0LayoutEntry> g0;
            for (const LayoutEntry& le : group0->entries) g0.push_back({le.binding, le.kind, le.subtype});
            e.group0_entries = std::move(g0);
        }
        pipeline_layouts[h.id] = std::move(e);
        ++stats.pipeline_layouts;
        return true;
    }

    // ---- pipelines ----

    bool create_render_pipeline2(const Packet& p) {
        const auto h = read_payload<GpuCreateRenderPipeline2Payload>(p);
        const PlEntry* pl = nullptr;
        if (h.pipeline_layout_id != 0) {
            auto lit = pipeline_layouts.find(h.pipeline_layout_id);
            if (lit == pipeline_layouts.end()) return fail("unknown pipeline layout " + std::to_string(h.pipeline_layout_id));
            pl = &lit->second;
        }
        auto vit = shaders.find(h.vs_module_id);
        if (vit == shaders.end()) return fail("unknown vertex shader module " + std::to_string(h.vs_module_id));
        ShaderRef vs = vit->second, fs;
        if (h.fs_module_id != 0) {
            auto fit = shaders.find(h.fs_module_id);
            if (fit == shaders.end()) return fail("unknown fragment shader module " + std::to_string(h.fs_module_id));
            fs = fit->second;
        }
        deferred_render.erase(h.id);
        const bool vs_pending = use_shader_workers && vs && vs->pending;
        const bool fs_pending = use_shader_workers && fs && fs->pending;
        const bool vs_inflight = use_shader_workers && vs && vs->queued && !vs->ready.load(std::memory_order_acquire);
        const bool fs_inflight = use_shader_workers && fs && fs->queued && !fs->ready.load(std::memory_order_acquire);
        const bool backlog_full =
            (vs_pending || fs_pending) &&
            shader_jobs_inflight.load(std::memory_order_relaxed) >= kMaxShaderWorkerBacklog;
        const bool gated = !vs_inflight && !fs_inflight && compile_gated();
        bool vs_away = vs_inflight;
        bool fs_away = fs_inflight;
        if (!gated && !backlog_full) {
            vs_away = shader_on_worker(vs);
            fs_away = shader_on_worker(fs);
        } else {
            if (!vs_pending && !vs_inflight) shader_on_worker(vs);
            if (!fs_pending && !fs_inflight) shader_on_worker(fs);
        }
        if (vs_away || fs_away || gated || backlog_full) {
            // Built once both shaders are ready and a compile slot is free (pump_deferred / a draw that needs it
            // within budget).
            RenderPipelineEntry e;
            e.pending = std::make_shared<PendingPipe>();
            e.deferred = true;
            e.deferred_id = h.id;
            e.fullscreen = std::min<uint32_t>(h.key.vertex_buffer_count, 8) == 0;
            e.vs_hash = vs->hash;
            e.fs_hash = fs ? fs->hash : 0;
            e.auto_meta.gen = ++pipeline_gen_counter;
            e.perf_hash = fs && fs->hash ? fs->hash : vs->hash;
            e.quarantined_hash = quarantined_stage(fs ? fs->hash : 0, vs->hash);
            render_pipelines[h.id] = std::move(e);
            defer_pipeline(deferred_render, h.id, p, pl, std::move(vs), std::move(fs), gated);
            return true;
        }
        if (!build_render_pipeline2(h, pl, *vs, fs.get())) return false;
        keep_rebuild(h.id, h, pl, vs, fs);
        return true;
    }

    // True when a pipeline created now would start a compile past the cap: it waits for a free slot instead.
    bool compile_gated() {
        if (!options.async_pipelines || replaying || !g_gate.full()) return false;
        ++stats.compile_gated;
        return true;
    }

    void defer_pipeline(std::unordered_map<uint32_t, DeferredPipe>& m, uint32_t id, const Packet& p, const PlEntry* pl,
                        ShaderRef a, ShaderRef b, bool gated = false) {
        DeferredPipe d;
        d.opcode = p.opcode;
        d.payload.assign(p.payload, p.payload + p.payload_bytes);
        if (pl) d.layout = *pl;
        d.a = std::move(a);
        d.b = std::move(b);
        d.replay = replaying;
        d.gated = gated;
        if ((d.a && d.a->pending) || (d.b && d.b->pending)) deferred_has_pending_shaders = true;
        m[id] = std::move(d);
        ++stats.pipelines_deferred;
        stats.pipelines_deferred_max = std::max<uint64_t>(stats.pipelines_deferred_max, deferred_render.size() + deferred_compute.size());
    }

    // `ov` (variant build): the pass's attachment state overrides the key's target formats, depth format and
    // sample count; the result goes to *out instead of the pipeline table.
    bool build_render_pipeline2(const GpuCreateRenderPipeline2Payload& h, const PlEntry* pl, const ShaderEntry& vs,
                                const ShaderEntry* fs, const PassFormats* ov = nullptr, RenderPipelineEntry* out = nullptr) {
        const GpuRenderPipelineKey& key = h.key;
        wgpu::PipelineLayout layout;
        bool auto_layout = pl == nullptr;
        bool group0_has_entries = false;
        const std::optional<std::vector<Group0LayoutEntry>>* group0_entries = nullptr;
        if (!auto_layout) {
            layout = pl->layout;
            group0_has_entries = pl->group0_has_entries;
            group0_entries = &pl->group0_entries;
        } else if (!ov) {
            ++stats.auto_layout_pipelines;
        }
        ensure_shader(vs);

        // decodeRenderPipelineKey + validateVertexBufferLayouts
        const uint32_t key_target_count = std::min<uint32_t>(key.color_target_count, 8);
        uint8_t tcode[kGpuMaxColorAttachments] = {};
        uint32_t target_count = key_target_count;
        for (uint32_t i = 0; i < key_target_count; ++i) tcode[i] = key.color_targets[i].format;
        if (ov) {
            for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i)
                if (ov->color_known >> i & 1u) tcode[i] = ov->color[i];
            for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i)
                if (tcode[i] != 0) target_count = std::max<uint32_t>(target_count, i + 1);
        }
        const uint32_t buffer_count = std::min<uint32_t>(key.vertex_buffer_count, 8);
        const uint32_t attr_count = std::min<uint32_t>(key.vertex_attribute_count, 16);
        std::vector<wgpu::VertexAttribute> attrs[8];
        bool used_location[16] = {};
        uint32_t attached = 0;
        for (uint32_t i = 0; i < attr_count; ++i) {
            const GpuVertexAttributeKey& a = key.vertex_attributes[i];
            if (a.buffer_index >= buffer_count) continue;
            if (key.vertex_buffers[a.buffer_index].step_mode == 0) continue;
            uint32_t bytes = 0;
            wgpu::VertexAttribute va{};
            va.format = wgpu_vertex_format(a.format, &bytes);
            if (!bytes) return fail("render pipeline vertex layout invalid: bad vertex format");
            if (a.shader_location >= 16) return fail("render pipeline vertex layout invalid: shaderLocation");
            if (used_location[a.shader_location])
                return fail("render pipeline vertex layout invalid: duplicate shaderLocation");
            used_location[a.shader_location] = true;
            const uint32_t stride = key.vertex_buffers[a.buffer_index].array_stride;
            if (stride > 0 && a.offset + bytes > stride)
                return fail("render pipeline vertex layout invalid: attribute exceeds arrayStride");
            va.offset = a.offset;
            va.shaderLocation = a.shader_location;
            attrs[a.buffer_index].push_back(va);
            ++attached;
        }
        std::vector<wgpu::VertexBufferLayout> vbs(buffer_count);
        for (uint32_t i = 0; i < buffer_count; ++i) {
            const GpuVertexBufferKey& b = key.vertex_buffers[i];
            if (b.step_mode == 0) continue;  // null slot
            if (b.step_mode > 2) return fail("render pipeline vertex layout invalid: stepMode");
            if (b.array_stride % 4 != 0) return fail("render pipeline vertex layout invalid: arrayStride");
            vbs[i].stepMode = b.step_mode == 1 ? wgpu::VertexStepMode::Vertex : wgpu::VertexStepMode::Instance;
            vbs[i].arrayStride = b.array_stride;
            vbs[i].attributeCount = attrs[i].size();
            vbs[i].attributes = attrs[i].data();
        }
        if (attached != attr_count) return fail("render pipeline vertex layout dropped attributes");

        std::vector<wgpu::ColorTargetState> targets(target_count);
        std::vector<wgpu::BlendState> blends(target_count);
        for (uint32_t i = 0; i < target_count; ++i) {
            const GpuColorTargetKey& t = key.color_targets[i];
            if (tcode[i] == 0) continue;  // null target
            if (!format_valid(tcode[i])) return fail("render pipeline target: invalid texture format");
            targets[i].format = wgpu_format(tcode[i]);
            targets[i].writeMask =
                static_cast<wgpu::ColorWriteMask>((i < key_target_count && t.format != 0 ? t.write_mask : 0x0f) & 0x0f);
        }

        wgpu::RenderPipelineDescriptor rd{};
        wgpu::FragmentState fragment{};
        ResolvedFragmentStage fs_resolved;
        if (fs) {
            ensure_shader(*fs);
            for (uint32_t i = 0; i < target_count; ++i) {
                const GpuColorTargetKey& t = key.color_targets[i];
                if (tcode[i] == 0 || i >= key_target_count || t.format == 0 || !t.blend_enabled) continue;
                if (!blendable(tcode[i], features)) continue;  // sanitizeColorTargetBlendState strips the blend
                blends[i].color.operation = wgpu_blend_op(t.color.operation);
                blends[i].color.srcFactor = wgpu_blend_factor(t.color.src_factor);
                blends[i].color.dstFactor = wgpu_blend_dst_factor(t.color.dst_factor);
                blends[i].alpha.operation = wgpu_blend_op(t.alpha.operation);
                blends[i].alpha.srcFactor = wgpu_blend_factor(t.alpha.src_factor);
                blends[i].alpha.dstFactor = wgpu_blend_dst_factor(t.alpha.dst_factor);
                targets[i].blend = &blends[i];
            }
            const std::string& ep = entry_point_of(*fs, "fragment");
            fs_resolved = resolve_interstage_fragment_module(vs, *fs, ep);
            fragment.module = fs_resolved.mod;
            // A target the fragment stage never writes must have writeMask 0 (Dawn validation).
            if (const auto outs = fragment_outputs_of(*fs, ep)) {
                for (uint32_t i = 0; i < target_count && i < 32; ++i) {
                    if (targets[i].format == wgpu::TextureFormat::Undefined || (*outs >> i & 1u)) continue;
                    if (targets[i].writeMask != wgpu::ColorWriteMask::None) ++stats.write_masks_cleared;
                    targets[i].writeMask = wgpu::ColorWriteMask::None;
                }
            }
            fragment.entryPoint = {ep.data(), ep.size()};
            fragment.targetCount = targets.size();
            fragment.targets = targets.data();
            rd.fragment = &fragment;
            fragment_ep_storage = ep;
            fragment.entryPoint = {fragment_ep_storage.data(), fragment_ep_storage.size()};
        } else if (target_count > 0) {
            if (!empty_fragment) empty_fragment = make_module("@fragment fn fs_main() {}\n");
            for (uint32_t i = 0; i < target_count; ++i) targets[i].writeMask = wgpu::ColorWriteMask::None;
            fragment.module = empty_fragment;
            fragment_ep_storage = "fs_main";
            fragment.entryPoint = {fragment_ep_storage.data(), fragment_ep_storage.size()};
            fragment.targetCount = targets.size();
            fragment.targets = targets.data();
            rd.fragment = &fragment;
        }

        wgpu::DepthStencilState ds{};
        const GpuDepthStencilKey& dk = key.depth_stencil;
        const uint8_t dcode = ov && ov->depth_known ? ov->depth : dk.format;
        if (dcode != 0 && format_valid(dcode)) {
            const bool has_depth = format_is_depth(dcode);
            ds.format = wgpu_format(dcode);
            ds.depthWriteEnabled = has_depth && dk.depth_write_enabled ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
            auto face = [](const GpuStencilFaceKey& f) {
                wgpu::StencilFaceState s{};
                s.compare = f.compare != 0 && f.compare < 9 ? wgpu_compare(f.compare) : wgpu::CompareFunction::Always;
                s.failOp = wgpu_stencil_op(f.fail_op);
                s.depthFailOp = wgpu_stencil_op(f.depth_fail_op);
                s.passOp = wgpu_stencil_op(f.pass_op);
                return s;
            };
            ds.stencilFront = face(dk.stencil_front);
            ds.stencilBack = face(dk.stencil_back);
            ds.stencilReadMask = dk.stencil_read_mask;
            ds.stencilWriteMask = dk.stencil_write_mask;
            ds.depthBias = dk.depth_bias;
            float slope, clamp;
            std::memcpy(&slope, &dk.depth_bias_slope_scale_bits, 4);
            std::memcpy(&clamp, &dk.depth_bias_clamp_bits, 4);
            ds.depthBiasSlopeScale = std::isfinite(slope) ? slope : 0.f;
            ds.depthBiasClamp = std::isfinite(clamp) ? clamp : 0.f;
            const wgpu::CompareFunction cmp = wgpu_compare(dk.depth_compare);
            if (has_depth) ds.depthCompare = cmp != wgpu::CompareFunction::Undefined ? cmp : wgpu::CompareFunction::Always;
            else if (cmp == wgpu::CompareFunction::Always) ds.depthCompare = wgpu::CompareFunction::Always;
            rd.depthStencil = &ds;
        }

        const GpuPrimitiveKey& pk = key.primitive;
        rd.primitive.topology = wgpu_topology(pk.topology);
        rd.primitive.frontFace = pk.front_face == 1 ? wgpu::FrontFace::CW : wgpu::FrontFace::CCW;
        rd.primitive.cullMode = pk.cull_mode == 1 ? wgpu::CullMode::Front : pk.cull_mode == 2 ? wgpu::CullMode::Back
                                                                                               : wgpu::CullMode::None;
        if (pk.strip_index_format != 0 && (pk.topology == 1 || pk.topology == 3))
            rd.primitive.stripIndexFormat = pk.strip_index_format == 1   ? wgpu::IndexFormat::Uint16
                                            : pk.strip_index_format == 2 ? wgpu::IndexFormat::Uint32
                                                                         : wgpu::IndexFormat::Undefined;
        // GPUPrimitiveState.unclippedDepth needs the depth-clip-control feature, which the replay
        // page does not request: the worker's pipeline fails validation, and so does Dawn's.
        if (pk.unclipped_depth) rd.primitive.unclippedDepth = true;
        rd.multisample.count = key.multisample.count ? key.multisample.count : 1;
        rd.multisample.mask = key.multisample.mask;
        rd.multisample.alphaToCoverageEnabled = key.multisample.alpha_to_coverage_enabled != 0;
        if (ov && ov->samples_known && ov->samples != rd.multisample.count) {
            rd.multisample.count = ov->samples;
            if (ov->samples == 1) rd.multisample.alphaToCoverageEnabled = false;
        }

        // An explicit layout that does not satisfy the statically referenced @group(0) bindings of the
        // WGSL becomes layout:'auto' with the worker's bind group remap (isExplicitLayoutCompatibleWithWgsl).
        AutoLayoutMeta auto_meta;
        if (!auto_layout && group0_entries) {
            std::vector<WgslBinding> wb =
                merge_wgsl_group0_bindings(group0_of(vs), fs ? group0_of(*fs) : std::vector<WgslBinding>{});
            if (!explicit_layout_compatible(group0_entries->has_value() ? &**group0_entries : nullptr, wb)) {
                auto_meta.remap = true;
                auto_meta.bindings = std::move(wb);
                ++stats.auto_layout_remap_pipelines;
            }
        }
        auto_meta.gen = ++pipeline_gen_counter;
        FitDummies fit;
        wgpu::PipelineLayout fitted_pl;
        note_layout_fit(false, vs, fs, pl,
                        {{kFitVertex, &groups_of(vs, !auto_layout)}, {kFitFragment, fs ? &groups_of(*fs, !auto_layout) : nullptr}});
        if (!auto_layout) {
            const std::vector<FitStage> st = {{kFitVertex, &groups_of(vs)}, {kFitFragment, fs ? &groups_of(*fs) : nullptr}};
            fitted_pl = fit_pipeline_layout(
                *pl, st, auto_meta, merge_wgsl_group0_bindings(group0_of(vs), fs ? group0_of(*fs) : std::vector<WgslBinding>{}),
                &fit);
        }
        wgpu::PipelineLayout reflected_pl;
        if (!fitted_pl && auto_meta.remap && reflection.shader_count() != 0) {
            std::vector<const reflect::StageRecord*> rf;
            if (const auto* r = resolve_shader_reflection(vs, "vertex")) rf.push_back(r);
            if (fs) if (const auto* r = resolve_shader_reflection(*fs, "fragment")) rf.push_back(r);
            reflected_pl = reflected_remap_layout(auto_meta, rf, fs ? 2 : 1);
        }
        if (auto_meta.remap && reflection.shader_count() != 0) {
            std::vector<const reflect::StageRecord*> rf;
            if (const auto* r = resolve_shader_reflection(vs, "vertex")) rf.push_back(r);
            if (fs) if (const auto* r = resolve_shader_reflection(*fs, "fragment")) rf.push_back(r);
            fill_remap_min_sizes(auto_meta, rf);
        }
        fill_by_binding_min_sizes(auto_meta);
        if (auto_meta.remap) raise_remap_min_sizes_from_wgsl(auto_meta.bindings, &auto_meta.min_sizes);
        rd.layout = fitted_pl ? fitted_pl : reflected_pl ? reflected_pl : auto_layout || auto_meta.remap ? nullptr : layout;
        // The title's own layout is invalid and nothing replaced it: the pipeline would be an error object.
        const bool layout_invalid = !fitted_pl && !reflected_pl && !auto_layout && !auto_meta.remap && pl->invalid;
        const std::string& vep = entry_point_of(vs, "vertex");
        wgpu::ShaderModule vs_mod =
            fs ? resolve_interstage_vertex_module(vs, vep, fs_resolved.effective_io()) : vs.module;
        rd.vertex.module = vs_mod;
        rd.vertex.entryPoint = {vep.data(), vep.size()};
        rd.vertex.bufferCount = vbs.size();
        rd.vertex.buffers = vbs.data();

        RenderPipelineEntry e;
        e.fullscreen = vbs.empty();
        e.vs_hash = vs.hash;
        e.fs_hash = fs ? fs->hash : 0;
        e.vs_g0_shift = vs.group0_binding_shift;
        e.fs_g0_shift = fs ? fs->group0_binding_shift : 0;
        if (layout_invalid) {
            e.failed = true;  // never created; draws using it are skipped (pipeline_failed_skips)
            e.pipeline = error_render_placeholder();
            ++stats.invalid_pipelines;
        } else if (options.async_pipelines) {
            create_render_async(rd, &e);
        } else if (!created_valid([&] {
                       SyncCompileScope compiling;
                       e.pipeline = device.CreateRenderPipeline(&rd);
                   })) {
            e.failed = true;
            e.pipeline = error_render_placeholder();
            ++stats.invalid_pipelines;
        }
        bool expects = declares_group0_of(vs) || (fs && declares_group0_of(*fs));
        if (!expects && !auto_layout && group0_has_entries) expects = true;
        e.expects_group0 = expects;
        e.auto_meta = std::move(auto_meta);
        e.fit = std::move(fit);
        e.access = pipeline_access(vs, fs);
        e.perf_hash = fs && fs->hash ? fs->hash : vs.hash;
        e.quarantined_hash = quarantined_stage(fs ? fs->hash : 0, vs.hash);
        if (out) {
            *out = std::move(e);
            evict_cold_shader_modules();
            return true;
        }
        render_pipelines[h.id] = std::move(e);
        ++stats.render_pipelines;
        evict_cold_shader_modules();
        return true;
    }
    std::string fragment_ep_storage;

    void keep_rebuild(uint32_t id, const GpuCreateRenderPipeline2Payload& h, const PlEntry* pl, const ShaderRef& vs,
                      const ShaderRef& fs) {
        auto it = render_pipelines.find(id);
        if (it == render_pipelines.end()) return;
        auto rb = std::make_shared<PipelineRebuild>();
        rb->h = h;
        if (pl) rb->layout = *pl;
        rb->vs = vs;
        rb->fs = fs;
        it->second.rebuild = std::move(rb);
    }

    // ---- async pipeline creation (live mode) ----

    void create_render_async(const wgpu::RenderPipelineDescriptor& rd, RenderPipelineEntry* e) {
        auto state = std::make_shared<PendingPipe>();
        std::shared_ptr<ReplayCapture> cap = replay_capture(&rd, nullptr);
        if (join_replay(cap, state)) {
            e->pending = std::move(state);
            ++stats.async_pipelines;
            return;
        }
        g_compile_pending.fetch_add(1, std::memory_order_relaxed);
        g_gate.begin();
        e->future = device.CreateRenderPipelineAsync(
            &rd, wgpu::CallbackMode::AllowProcessEvents,
            [state, rec = replay_rec, cap](
                wgpu::CreatePipelineAsyncStatus s, wgpu::RenderPipeline pl, wgpu::StringView msg) {
                g_compile_pending.fetch_sub(1, std::memory_order_relaxed);
                g_gate.end();  // the compile's slot (ProcessEvents delivers this)
                state->done = true;
                state->status = s;
                if (s == wgpu::CreatePipelineAsyncStatus::Success) state->render = std::move(pl);
                else state->message = to_string(msg);
                if (s == wgpu::CreatePipelineAsyncStatus::Success && cap) replay_commit(*rec, *cap);
            });
        e->pending = std::move(state);
        ++stats.async_pipelines;
    }

    void create_compute_async(const wgpu::ComputePipelineDescriptor& cd, ComputePipelineEntry* e) {
        auto state = std::make_shared<PendingPipe>();
        std::shared_ptr<ReplayCapture> cap = replay_capture(nullptr, &cd);
        if (join_replay(cap, state)) {
            e->pending = std::move(state);
            ++stats.async_pipelines;
            return;
        }
        g_compile_pending.fetch_add(1, std::memory_order_relaxed);
        g_gate.begin();
        e->future = device.CreateComputePipelineAsync(
            &cd, wgpu::CallbackMode::AllowProcessEvents,
            [state, rec = replay_rec, cap](
                wgpu::CreatePipelineAsyncStatus s, wgpu::ComputePipeline pl, wgpu::StringView msg) {
                g_compile_pending.fetch_sub(1, std::memory_order_relaxed);
                g_gate.end();  // the compile's slot (ProcessEvents delivers this)
                state->done = true;
                state->status = s;
                if (s == wgpu::CreatePipelineAsyncStatus::Success) state->compute = std::move(pl);
                else state->message = to_string(msg);
                if (s == wgpu::CreatePipelineAsyncStatus::Success && cap) replay_commit(*rec, *cap);
            });
        e->pending = std::move(state);
        ++stats.async_pipelines;
    }


    // ---- pipeline descriptor replay (pipeline_replay_model.h, pipeline_replay_dawn.h) ----
    //
    // Recording: every shader module / bind group layout / pipeline layout a title pipeline can use is
    // registered with what recreates it (pack shader + shift, or the WGSL text; the layout entries), and
    // each async pipeline the title creates successfully is captured as a ReplayPipeline. Replay: the
    // loaded file's pipelines are created on background threads at boot (before the title asks), and kept
    // alive, so the title's identical descriptors are served from Dawn's in-memory pipeline cache.

    using ReplayCapture = std::pair<ReplayPipeline, std::vector<std::shared_ptr<const ReplayModule>>>;
    struct ReplayRun {  // shared by the replay builders and their callbacks
        std::atomic<bool> stop{false};
        std::atomic<size_t> next{0};
        std::atomic<uint32_t> active{0};
        std::atomic<uint64_t> built{0}, failed{0}, skipped{0}, skipped_title{0}, build_ns{0}, finished_ns{0};
        uint64_t start_ns = 0;
        std::mutex mu;
        std::unordered_map<uint64_t, wgpu::ShaderModule> modules;
        std::unordered_map<uint64_t, wgpu::PipelineLayout> layouts;
        std::vector<wgpu::RenderPipeline> render;  // held so the title's creations hit Dawn's cache
        std::vector<wgpu::ComputePipeline> compute;
        std::shared_ptr<WgslPack> pack;
    };
    bool replay_recording = false;
    std::shared_ptr<ReplayRecorder> replay_rec;
    std::string replay_path;
    std::string replay_status = "off";
    uint64_t replay_pack_id = 0;
    uint64_t replay_loaded = 0;
    uint64_t replay_unrecordable = 0;
    uint64_t replay_saves = 0;
    uint64_t replay_last_save_ns = 0;
    mutable std::mutex replay_reg_mu;  // the registries below
    std::unordered_map<WGPUShaderModule, std::shared_ptr<const ReplayModule>> replay_modules;
    std::unordered_map<WGPUBindGroupLayout, std::vector<ReplayBglEntry>> replay_bgls;
    std::unordered_map<WGPUPipelineLayout, ReplayLayout> replay_pls;
    size_t replay_text_bytes = 0;
    std::shared_ptr<ReplayRun> replay_run;
    std::vector<std::thread> replay_workers;
    // Who compiles which descriptor (pipeline_join_model.h): a title creation whose descriptor a replay build is
    // still compiling waits for that build instead of starting a second compile; the replay skips what the
    // title already asked for. Claims are only made while a replay builder is running.
    JoinTable<JoinedPipe> join_table;
    static std::string replay_key(const ReplayPipeline& p) {
        const std::vector<uint8_t> enc = encode_replay_pipeline(p);
        return std::string(enc.begin(), enc.end());
    }
    // True: `state` waits on a replay compile of the title descriptor (its own creation is not made).
    bool join_replay(const std::shared_ptr<ReplayCapture>& cap, const std::shared_ptr<PendingPipe>& pending) {
        PendingPipe& state = *pending;
        if (!cap || !replay_run || replay_run->active.load() == 0) return false;
        std::shared_ptr<PipeTicket> ticket;
        if (join_table.claim_title(replay_key(cap->first), &ticket) != JoinTable<JoinedPipe>::TitleClaim::Joined) return false;
        state.join = std::move(ticket);
        state.on_join_success = [rec = replay_rec, cap] { replay_commit(*rec, *cap); };
        joined_unsettled.push_back(pending);
        return true;
    }
    // A joined pipeline is recorded when its outcome is taken (PendingPipe::ready); one the title never uses
    // would wait for that forever, so poll() takes the finished ones.
    std::vector<std::shared_ptr<PendingPipe>> joined_unsettled;
    void settle_joined() {
        joined_unsettled.erase(std::remove_if(joined_unsettled.begin(), joined_unsettled.end(),
                                              [](const std::shared_ptr<PendingPipe>& p) { return p->ready(); }),
                               joined_unsettled.end());
    }
    std::thread replay_save_thread;

    void replay_note_module(const wgpu::ShaderModule& m, ReplayModule src) {
        if (!replay_recording || !m) return;
        const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        if (src.kind == kReplayModuleText) {
            if (replay_text_bytes + src.text.size() > kReplayMaxTextBytes) {
                replay_modules.erase(m.Get());
                return;
            }
            replay_text_bytes += src.text.size();
        }
        replay_modules[m.Get()] = std::make_shared<const ReplayModule>(std::move(src));
    }
    // The registries are keyed by the raw handle: an entry must not outlive the object (a new object at the freed
    // address would be described by the dead one's descriptor). The executor's ids drop theirs here when the title
    // destroys or re-creates the id; a layout cached by content / manifest id lives (and stays registered) until the
    // device resets. A lookup that finds nothing only makes a pipeline unrecordable, so over-erasing is safe.
    void replay_forget_id(uint32_t id) {
        if (!replay_recording) return;
        WGPUShaderModule module = nullptr;
        WGPUBindGroupLayout bgl = nullptr;
        WGPUPipelineLayout pl = nullptr;
        if (auto it = shaders.find(id); it != shaders.end() && it->second && shader_ready(it->second)) module = it->second->module.Get();  // a worker still owns the module until ready
        if (auto it = bgls.find(id); it != bgls.end() && !it->second.cached) bgl = it->second.layout.Get();
        if (auto it = pipeline_layouts.find(id); it != pipeline_layouts.end()) pl = it->second.layout.Get();
        if (!module && !bgl && !pl) return;
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        if (module) {
            if (auto it = replay_modules.find(module); it != replay_modules.end()) {
                if (it->second->kind == kReplayModuleText) replay_text_bytes -= std::min(replay_text_bytes, it->second->text.size());
                replay_modules.erase(it);
            }
        }
        if (bgl) replay_bgls.erase(bgl);
        if (pl) replay_pls.erase(pl);
    }
    void replay_clear_registries() {
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        replay_modules.clear();
        replay_bgls.clear();
        replay_pls.clear();
        replay_text_bytes = 0;
    }
    void replay_note_pack_module(const ShaderEntry& e) {
        const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
        if (!replay_recording || !e.hash) return;
        ReplayModule rm;
        rm.kind = kReplayModulePack;
        rm.pack_hash = e.hash;
        rm.shift = e.group0_binding_shift;
        rm.key = replay_pack_module_key(e.hash, e.group0_binding_shift);
        replay_note_module(e.module, std::move(rm));
    }

    wgpu::BindGroupLayout make_bgl(const wgpu::BindGroupLayoutDescriptor& d) {
        wgpu::BindGroupLayout l = device.CreateBindGroupLayout(&d);
        if (replay_recording && l) {
            std::vector<ReplayBglEntry> entries;
            const bool ok = capture_bgl_entries(d, &entries);
            std::lock_guard<std::mutex> lock(replay_reg_mu);
            if (ok) replay_bgls[l.Get()] = std::move(entries);
            else replay_bgls.erase(l.Get());
        }
        return l;
    }
    wgpu::PipelineLayout make_pl(const wgpu::PipelineLayoutDescriptor& d) {
        wgpu::PipelineLayout l = device.CreatePipelineLayout(&d);
        if (replay_recording && l) {
            std::lock_guard<std::mutex> lock(replay_reg_mu);
            ReplayLayout rl;
            rl.immediate_size = d.immediateSize;
            bool ok = d.nextInChain == nullptr;
            for (size_t i = 0; ok && i < d.bindGroupLayoutCount; ++i) {
                const WGPUBindGroupLayout b = d.bindGroupLayouts[i].Get();
                if (!b) {
                    rl.groups.emplace_back();
                    continue;
                }
                auto it = replay_bgls.find(b);
                if (it == replay_bgls.end()) ok = false;
                else rl.groups.emplace_back(it->second);
            }
            if (ok) replay_pls[l.Get()] = std::move(rl);
            else replay_pls.erase(l.Get());
        }
        return l;
    }

    // The descriptor of a title pipeline being created (null: not recording, or not describable).
    std::shared_ptr<ReplayCapture> replay_capture(const wgpu::RenderPipelineDescriptor* rd,
                                                  const wgpu::ComputePipelineDescriptor* cd) {
        if (!replay_recording) return nullptr;
        const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
        auto c = std::make_shared<ReplayCapture>();
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        const ReplayModuleLookup modules = [&](WGPUShaderModule m, uint64_t* key) {
            auto it = replay_modules.find(m);
            if (it == replay_modules.end()) return false;
            *key = it->second->key;
            c->second.push_back(it->second);
            return true;
        };
        const ReplayLayoutLookup layouts = [&](WGPUPipelineLayout l, ReplayLayout* out) {
            auto it = replay_pls.find(l);
            if (it == replay_pls.end()) return false;
            *out = it->second;
            return true;
        };
        const bool ok = rd ? capture_render_pipeline(*rd, modules, layouts, &c->first)
                           : capture_compute_pipeline(*cd, modules, layouts, &c->first);
        if (!ok) {
            ++replay_unrecordable;
            return nullptr;
        }
        return c;
    }
    static void replay_commit(ReplayRecorder& rec, const ReplayCapture& cap) {
        std::vector<ReplayModule> mods;
        mods.reserve(cap.second.size());
        for (const auto& m : cap.second) mods.push_back(*m);
        rec.note(cap.first, mods);
    }

    // After the pack is loaded: the file for this pack is read and its pipelines are rebuilt in the background.
    void replay_begin() {
        replay_end();
        replay_recording = false;
        replay_clear_registries();
        if (!pack || options.pipeline_replay == "off" || !device) return;
        replay_pack_id = pack->identity();
        replay_path = options.pipeline_replay;
        if (replay_path.empty()) {
            if (options.blob_cache_root.empty()) return;
            char name[48];
            std::snprintf(name, sizeof name, "pipeline-replay-%016llx.pg6r", static_cast<unsigned long long>(replay_pack_id));
            replay_path = (std::filesystem::path(options.blob_cache_root) / BlobCache::sanitize(options.blob_cache_title) / name).string();
        }
        replay_rec = std::make_shared<ReplayRecorder>();
        replay_recording = !options.pipeline_replay_only;
        std::vector<uint8_t> bytes;
        ReplayFile file;
        std::string err;
        if (!read_replay_file(replay_path, &bytes)) {
            replay_status = "no file yet";
        } else if (!decode_replay_file(bytes.data(), bytes.size(), replay_pack_id, &file, &err)) {
            replay_status = "ignored: " + err;  // replaced by this run's save
        } else {
            replay_loaded = file.records.size();
            replay_rec->load(std::move(file));
            replay_status = "loaded";
        }
        std::fprintf(stderr, "[native_exec] pipeline replay: %s (%llu pipelines), %s\n", replay_status.c_str(),
                     static_cast<unsigned long long>(replay_loaded), replay_path.c_str());
        if (replay_loaded == 0 || options.pipeline_replay_threads == 0) return;
        auto run = std::make_shared<ReplayRun>();
        run->start_ns = now_ns();
        run->pack = pack;
        replay_run = run;
        for (uint32_t i = 0; i < options.pipeline_replay_threads; ++i) {
            run->active.fetch_add(1);
            replay_workers.emplace_back([this, run] {
                os::name_this_thread(L"pg6-pipe-replay");
                replay_worker(*run);
                if (run->active.fetch_sub(1) == 1) {  // the last builder: the pipelines keep their modules alive
                    std::lock_guard<std::mutex> lock(run->mu);
                    run->modules.clear();
                    run->layouts.clear();
                }
            });
        }
    }

    void replay_worker(ReplayRun& run) {
        ReplayPipeline p;
        std::vector<ReplayModule> mods;
        const size_t total = replay_rec->loaded_count();
        while (!run.stop.load()) {
            const size_t i = run.next.fetch_add(1);
            if (i >= total) break;
            if (!replay_rec->loaded_record(i, &p, &mods)) {
                ++run.skipped;
                replay_rec->mark_loaded(i, 3);
                continue;
            }
            replay_rec->mark_loaded(i, 1);
            while (!run.stop.load() && !g_gate.try_begin()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            if (run.stop.load()) break;
            const uint64_t t0 = now_ns();
            const int r = replay_build(run, p, mods);  // 1 built, 0 failed, 2 the title created it first, -1 stopped
            g_gate.end();
            if (r < 0) break;
            run.build_ns += now_ns() - t0;
            replay_rec->mark_loaded(i, r ? 2 : 3);
            if (r == 2) {  // the title own creation of it is the record; nothing was built here
                run.finished_ns = now_ns() - run.start_ns;
                continue;
            }
            ++(r ? run.built : run.failed);
            run.finished_ns = now_ns() - run.start_ns;
        }
    }

    wgpu::ShaderModule replay_module(ReplayRun& run, const ReplayModule& m) {
        {
            std::lock_guard<std::mutex> lock(run.mu);
            if (auto it = run.modules.find(m.key); it != run.modules.end()) return it->second;
        }
        std::string text;
        if (m.kind == kReplayModulePack) {
            ShaderEntry e;
            e.hash = m.pack_hash;
            e.group0_binding_shift = m.shift;
            std::optional<std::string> t = pack_text(run.pack, e);  // what ensure_shader / the shader workers compile
            if (!t || t->empty()) return nullptr;
            text = std::move(*t);
        } else {
            text = m.text;
        }
        text = dawn_wgsl(text);  // as the title's creations hand it to Dawn: the same module in Dawn's cache
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {text.data(), text.size()};
        wgpu::ShaderModuleDescriptor desc{};
        desc.nextInChain = &wgsl;
        wgpu::ShaderModule sm = device.CreateShaderModule(&desc);
        if (!sm) return nullptr;
        std::lock_guard<std::mutex> lock(run.mu);
        return run.modules.try_emplace(m.key, sm).first->second;
    }

    wgpu::PipelineLayout replay_layout(ReplayRun& run, const ReplayLayout& layout) {
        ReplayPipeline probe;  // the layout's encoding is its cache key
        probe.kind = kReplayCompute;
        probe.has_layout = 1;
        probe.layout = layout;
        const std::vector<uint8_t> enc = encode_replay_pipeline(probe);
        const uint64_t key = replay_fnv1a64(enc.data(), enc.size());
        {
            std::lock_guard<std::mutex> lock(run.mu);
            if (auto it = run.layouts.find(key); it != run.layouts.end()) return it->second;
        }
        std::vector<wgpu::BindGroupLayout> bgls(layout.groups.size());
        for (size_t g = 0; g < layout.groups.size(); ++g) {
            if (!layout.groups[g]) continue;
            const std::vector<wgpu::BindGroupLayoutEntry> entries = rebuild_bgl_entries(*layout.groups[g]);
            wgpu::BindGroupLayoutDescriptor d{};
            d.entryCount = entries.size();
            d.entries = entries.data();
            bgls[g] = device.CreateBindGroupLayout(&d);
        }
        wgpu::PipelineLayoutDescriptor pd{};
        pd.bindGroupLayoutCount = bgls.size();
        pd.bindGroupLayouts = bgls.data();
        pd.immediateSize = layout.immediate_size;
        wgpu::PipelineLayout pl = device.CreatePipelineLayout(&pd);
        std::lock_guard<std::mutex> lock(run.mu);
        return run.layouts.try_emplace(key, pl).first->second;
    }

    // One recorded pipeline, created like the title would (async, so Dawn's worker threads compile it).
    int replay_build(ReplayRun& run, const ReplayPipeline& p, const std::vector<ReplayModule>& mods) {
        std::unordered_map<uint64_t, wgpu::ShaderModule> local;
        for (const ReplayModule& m : mods) {
            wgpu::ShaderModule sm = replay_module(run, m);
            if (!sm) return 0;
            local.emplace(m.key, std::move(sm));
        }
        wgpu::PipelineLayout layout;
        if (p.has_layout && !(layout = replay_layout(run, p.layout))) return 0;
        ReplayDescriptor d;
        auto module_of = [&](uint64_t k) {
            auto it = local.find(k);
            return it == local.end() ? wgpu::ShaderModule() : it->second;
        };
        if (!d.build(p, module_of, layout)) return 0;
        const std::string key = replay_key(p);
        if (join_table.claim_replay(key) != JoinTable<JoinedPipe>::ReplayClaim::Build) {
            ++run.skipped_title;  // the title asked for it first: it compiles it, nothing to replay
            return 2;
        }
        auto state = std::make_shared<PendingPipe>();
        wgpu::Future f;
        if (p.kind == kReplayCompute) {
            f = device.CreateComputePipelineAsync(
                &d.compute, wgpu::CallbackMode::WaitAnyOnly,
                [state](wgpu::CreatePipelineAsyncStatus s, wgpu::ComputePipeline pl, wgpu::StringView msg) {
                    state->status = s;
                    state->compute = std::move(pl);
                    if (s != wgpu::CreatePipelineAsyncStatus::Success) state->message = to_string(msg);
                    state->done = true;
                });
        } else {
            f = device.CreateRenderPipelineAsync(
                &d.render, wgpu::CallbackMode::WaitAnyOnly,
                [state](wgpu::CreatePipelineAsyncStatus s, wgpu::RenderPipeline pl, wgpu::StringView msg) {
                    state->status = s;
                    state->render = std::move(pl);
                    if (s != wgpu::CreatePipelineAsyncStatus::Success) state->message = to_string(msg);
                    state->done = true;
                });
        }
        // A stop abandons the compile unless a title joined it: that one is waited for (bounded: a lost device
        // may never complete it) and answered.
        uint32_t stopped_waits = 0;
        while (instance.WaitAny(f, 50ull * 1000000ull) != wgpu::WaitStatus::Success) {
            if (!run.stop.load()) continue;
            if (join_table.abandon(key)) return -1;
            if (++stopped_waits > 40) {
                JoinOutcome<JoinedPipe> o;
                o.message = "the pipeline replay stopped before the compile finished";
                join_table.finish(key, o);
                return -1;
            }
        }
        JoinOutcome<JoinedPipe> o;
        o.ok = state->status == wgpu::CreatePipelineAsyncStatus::Success && (state->render || state->compute);
        if (o.ok) {
            o.value.render = state->render;
            o.value.compute = state->compute;
        } else {
            o.message = state->message.empty() ? "the pipeline replay build failed" : state->message;
        }
        join_table.finish(key, o);
        if (!o.ok) return 0;
        std::lock_guard<std::mutex> lock(run.mu);
        if (state->render) run.render.push_back(std::move(state->render));
        if (state->compute) run.compute.push_back(std::move(state->compute));
        return 1;
    }

    void replay_wait() {
        for (std::thread& t : replay_workers)
            if (t.joinable()) t.join();
        replay_workers.clear();
    }

    void replay_save(bool background) {
        if (!replay_recording || !replay_rec || replay_path.empty() || !replay_rec->take_dirty()) return;
        if (replay_save_thread.joinable()) replay_save_thread.join();
        ++replay_saves;
        auto job = [rec = replay_rec, path = replay_path, id = replay_pack_id, background] {
            if (background) os::name_this_thread(L"pg6-native-replay-save");
            const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
            if (!write_replay_file(path, encode_replay_file(rec->snapshot(id))))
                std::fprintf(stderr, "[native_exec] pipeline replay: cannot write %s\n", path.c_str());
        };
        if (background) replay_save_thread = std::thread(job);
        else job();
    }
    // Every 60 s while recording (a run cut short by the harness still leaves its file).
    void replay_maybe_save() {
        if (!replay_recording) return;
        const uint64_t t = now_ns();
        if (t - replay_last_save_ns < 60ull * 1000000000ull) return;
        replay_last_save_ns = t;
        replay_save(true);
    }

    void replay_end() {
        if (replay_run) replay_run->stop = true;
        replay_wait();
        join_table.clear("the pipeline replay ended");
        if (replay_save_thread.joinable()) replay_save_thread.join();
        replay_save(false);
    }

    std::string replay_json() const {
        const ReplayRecorder::Counts c = replay_rec ? replay_rec->counts() : ReplayRecorder::Counts{};
        auto esc = [](const std::string& in) {
            std::string o;
            for (char ch : in) {
                if (ch == '"' || ch == '\\') o += '\\';
                if (static_cast<unsigned char>(ch) >= 0x20) o += ch;
            }
            return o;
        };
        const ReplayRun* r = replay_run.get();
        const JoinCounts jc = join_table.counts();
        uint64_t reg_modules, reg_bgls, reg_pls;
        {
            std::lock_guard<std::mutex> lock(replay_reg_mu);
            reg_modules = replay_modules.size();
            reg_bgls = replay_bgls.size();
            reg_pls = replay_pls.size();
        }
        char buf[1152];
        std::snprintf(buf, sizeof buf,
                      "{\"status\": \"%s\", \"loaded\": %llu, \"built\": %llu, \"failed\": %llu, \"skipped\": %llu, "
                      "\"build_ms\": %llu, \"finished_ms\": %llu, \"threads\": %u, \"recorded\": %llu, \"hits\": %llu, "
                      "\"ready_hits\": %llu, \"unrecordable\": %llu, \"saves\": %llu, \"skipped_title\": %llu, \"joined\": %llu, "
                      "\"joined_failed\": %llu, \"title_after_replay\": %llu, \"title_own\": %llu, \"inflight\": %llu, "
                      "\"registry_modules\": %llu, \"registry_layouts\": %llu, \"registry_pipeline_layouts\": %llu, \"path\": \"",
                      esc(replay_status).c_str(), static_cast<unsigned long long>(replay_loaded),
                      static_cast<unsigned long long>(r ? r->built.load() : 0), static_cast<unsigned long long>(r ? r->failed.load() : 0),
                      static_cast<unsigned long long>(r ? r->skipped.load() : 0),
                      static_cast<unsigned long long>(r ? r->build_ns.load() / 1000000 : 0),
                      static_cast<unsigned long long>(r ? r->finished_ns.load() / 1000000 : 0), options.pipeline_replay_threads,
                      static_cast<unsigned long long>(c.recorded), static_cast<unsigned long long>(c.hits),
                      static_cast<unsigned long long>(c.ready_hits), static_cast<unsigned long long>(replay_unrecordable),
                      static_cast<unsigned long long>(replay_saves),
                      static_cast<unsigned long long>(r ? r->skipped_title.load() : 0), static_cast<unsigned long long>(jc.joined),
                      static_cast<unsigned long long>(jc.joined_failed), static_cast<unsigned long long>(jc.title_after_replay),
                      static_cast<unsigned long long>(jc.title_own), static_cast<unsigned long long>(jc.inflight),
                      static_cast<unsigned long long>(reg_modules), static_cast<unsigned long long>(reg_bgls),
                      static_cast<unsigned long long>(reg_pls));
        return std::string(buf) + esc(replay_path) + "\"}";
    }

    PipeWaitBudget pipe_budget;

    // ---- pipelines deferred on their shaders (shader workers, live mode) ----

    // Waits up to `timeout_ns` (kPipeWaitUnlimited = no limit) for the shaders of a deferred pipeline,
    // then builds it (Create*PipelineAsync: the compile itself is then Dawn's). True once it is no
    // longer deferred. `slot` is the map entry itself and is rewritten in place by the build.
    bool settle(const AsyncSlot& slot, uint64_t timeout_ns) {
        if (!slot.deferred) return true;
        const bool compute = slot.deferred_compute;
        auto& m = compute ? deferred_compute : deferred_render;
        auto it = m.find(slot.deferred_id);
        if (it == m.end()) {  // cannot happen (erased together with the entry); never leave it hanging
            slot.deferred = false;
            slot.pending.reset();
            slot.failed = true;
            return true;
        }
        const ShaderRef a = it->second.a, b = it->second.b;
        if (use_shader_workers) {
            if (a && a->pending) shader_on_worker(a);
            if (b && b->pending) shader_on_worker(b);
        }
        auto ready = [&] { return shader_ready_for_deferred(a) && shader_ready_for_deferred(b); };
        if (!ready()) {
            if (timeout_ns == 0) return false;
            const uint64_t t0 = now_ns();
            ++stats.shader_async_waits;
            const bool ok = wait_shader_workers_pumping(ready, timeout_ns);
            stats.shader_async_wait_ns += now_ns() - t0;
            if (!ok) return false;
        }
        build_deferred(compute, slot.deferred_id, true);
        return true;
    }

    // Budgeted (the frame's pipeline wait budget, as for a still-compiling pipeline): false = the
    // shaders are not ready in time; the caller drops the draw / dispatch and counts it.
    bool settle_budgeted(const AsyncSlot& slot) {
        if (!slot.deferred) return true;
        const uint64_t allow = pipe_budget.allowance(slot.fullscreen);
        if (allow == 0 && g_gate.cap() && g_gate.full()) {
            if (instance) instance.ProcessEvents();
            if (g_gate.full()) return false;
        }
        const uint64_t t0 = now_ns();
        const bool built = settle(slot, allow);
        pipe_budget.charge(slot.fullscreen, now_ns() - t0);
        return built;
    }

    // Replays a deferred pipeline packet with its captured layout and shaders. A failure (the
    // packet's own validation) leaves a failed entry: draws / dispatches with it are dropped and counted.
    // `forced`: a draw / dispatch needs it now, so it starts past the compile cap.
    void build_deferred(bool compute, uint32_t id, bool forced = false) {
        auto& m = compute ? deferred_compute : deferred_render;
        auto it = m.find(id);
        if (it == m.end()) return;
        DeferredPipe d = std::move(it->second);
        m.erase(it);
        if (forced && d.gated && g_gate.full()) ++stats.compile_gated_forced;
        // A recovery's pipeline built after its replay (its shader was on a worker): a recompile too.
        struct RecompileScope {
            Impl* self;
            bool on;
            PipeCounters before;
            ~RecompileScope() { if (on) self->settle_recompiles(before); }
        } recompile_scope{this, d.replay && !replaying, pipe_counters()};
        account_worker_shader(*d.a);
        if (d.b) account_worker_shader(*d.b);
        const PlEntry* pl = d.layout ? &*d.layout : nullptr;
        bool ok;
        if (compute) {
            GpuCreateComputePipeline2Payload h;
            std::memcpy(&h, d.payload.data(), std::min(sizeof h, d.payload.size()));
            ok = build_compute_pipeline2(h, pl, *d.a);
        } else {
            GpuCreateRenderPipeline2Payload h;
            std::memcpy(&h, d.payload.data(), std::min(sizeof h, d.payload.size()));
            ok = build_render_pipeline2(h, pl, *d.a, d.b.get());
            if (ok) keep_rebuild(id, h, pl, d.a, d.b);
        }
        ++stats.pipelines_deferred_built;
        if (ok) return;
        packet_error(d.opcode, pending_error("deferred pipeline build failed"));
        if (compute) {
            auto e = compute_pipelines.find(id);
            if (e == compute_pipelines.end()) return;
            e->second.deferred = false;
            e->second.pending.reset();
            e->second.failed = true;
            e->second.pipeline = make_error_compute_pipeline();
        } else {
            auto e = render_pipelines.find(id);
            if (e == render_pipelines.end()) return;
            e->second.deferred = false;
            e->second.pending.reset();
            e->second.failed = true;
            e->second.pipeline = make_error_render_pipeline();
        }
    }

    // Between packets: builds the deferred pipelines whose shaders finished while a compile slot is free
    // (compile_cap_model.h), so Dawn starts compiling them ahead of first use. Cheap when no worker and no
    // compile finished anything since the last call.
    void pump_deferred() {
        const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecPipeline);
        drain_worker_errors();
        if (drain_completed_worker_shaders() > 0) evict_cold_shader_modules();
        if (deferred_render.empty() && deferred_compute.empty()) return;
        if (g_gate.cap() && g_gate.full()) {  // the finished compiles' callbacks arrive on ProcessEvents
            const uint64_t t = now_ns();
            if (t - gate_events_ns >= 2000000ull) {
                gate_events_ns = t;
                instance.ProcessEvents();
            }
        }
        const uint64_t done = shader_workers.completed();
        const uint64_t ended = g_gate.ended();
        if (done == deferred_seen_completed && ended == deferred_seen_ended) {
            if (use_shader_workers && deferred_has_pending_shaders && !g_gate.full() &&
                shader_jobs_inflight.load(std::memory_order_relaxed) < kMaxShaderWorkerBacklog) {
                kick_deferred_shaders();
            }
            return;
        }
        deferred_seen_completed = done;
        deferred_seen_ended = ended;
        std::vector<uint32_t> ids;
        for (int pass = 0; pass < 2; ++pass) {
            const bool compute = pass == 1;
            ids.clear();
            for (const auto& [id, d] : compute ? deferred_compute : deferred_render)
                if (shader_ready_for_deferred(d.a) && shader_ready_for_deferred(d.b)) ids.push_back(id);
            for (uint32_t id : ids) {
                if (g_gate.full()) break;  // the rest is retried when a compile ends
                build_deferred(compute, id);
            }
            if (g_gate.full()) break;
        }
        kick_deferred_shaders();
        evict_cold_shader_modules();
    }

    // Waits for the entry's compile within the frame's wait budget (pipe_budget_model.h); true once it
    // finished. A pipeline built ahead of use is already done and costs nothing here. False: still
    // compiling past the budget, the caller skips the draw / dispatch (the compile keeps running).
    bool await_pipe(const AsyncSlot& slot) {
        if (slot.deferred) {
            if (!settle_budgeted(slot)) return false;
            if (!slot.pending) return true;  // its build failed: resolve() hands out nothing
        }
        if (slot.pending->ready()) return true;
        instance.ProcessEvents();
        if (slot.pending->ready()) return true;
        const uint64_t allow = pipe_budget.allowance(slot.fullscreen);
        if (allow == 0) return false;
        ++stats.async_pipeline_waits;
        const uint64_t t0 = now_ns();
        wait_slot(slot, allow);
        const uint64_t dt = now_ns() - t0;
        stats.async_pipeline_wait_ns += dt;
        pipe_budget.charge(slot.fullscreen, dt);
        return slot.pending->ready();
    }

    // Blocks without a budget (bind group layout / remap paths that need the pipeline's layout now).
    void await_pipe_forever(const AsyncSlot& slot) {
        if (slot.deferred) {
            settle(slot, kPipeWaitUnlimited);
            if (!slot.pending) return;
        }
        if (slot.pending->ready()) return;
        ++stats.async_pipeline_waits;
        const uint64_t t0 = now_ns();
        wait_slot(slot, kWaitForever);
        stats.async_pipeline_wait_ns += now_ns() - t0;
    }

    // Still compiling (no wait): the draw / dispatch using it is dropped.
    bool pipe_still_pending(const AsyncSlot& slot) {
        if (!slot.pending) return false;
        if (slot.deferred) return true;  // not even created: only SetPipeline / a binding settles it (budgeted)
        if (slot.pending->ready()) return false;
        instance.ProcessEvents();
        return !slot.pending->ready();
    }

    // The quarantined hash among a render pipeline's stages (fragment first, as perf_hash), else 0.
    uint64_t quarantined_stage(uint64_t fs_hash, uint64_t vs_hash) const {
        if (options.quarantine.empty()) return 0;
        if (options.quarantine.contains(fs_hash)) return fs_hash;
        if (options.quarantine.contains(vs_hash)) return vs_hash;
        return 0;
    }

    // A draw / dispatch skipped by the shader quarantine: counted per phase in the drop table, never silent.
    void note_quarantined(uint64_t hash, bool dispatch) {
        ++stats.quarantine_skips;
        d3d12_guest::drop_table().record(hash, d3d12_guest::DropTable::Reason::Quarantined, dispatch);
    }

    uint64_t compute_hash_of(uint32_t id) const {
        auto it = compute_hash.find(id);
        return it != compute_hash.end() ? it->second : 0;
    }

    void note_pipeline_pending(uint64_t hash, bool dispatch) {
        ++stats.pipeline_pending_skips;
        pipeline_pending_table().record(hash, dispatch, stats.present_packets);
        d3d12_guest::drop_table().record(hash, d3d12_guest::DropTable::Reason::PipelinePending, dispatch);
    }

    static std::string hash_hex(uint64_t h) {
        char b[24];
        std::snprintf(b, sizeof b, "0x%016llx", static_cast<unsigned long long>(h));
        return b;
    }

    // A draw / dispatch skipped because its async pipeline failed to compile: counted per hash, never submitted
    // (an invalid pipeline in the pass would invalidate the whole command buffer).
    void note_pipeline_failed(uint64_t hash, bool dispatch) {
        ++stats.pipeline_failed_skips;
        if (hash != 0 && std::find(stats.failed_pipeline_hashes.begin(), stats.failed_pipeline_hashes.end(), hash) ==
                             stats.failed_pipeline_hashes.end())
            stats.failed_pipeline_hashes.push_back(hash);
        d3d12_guest::drop_table().record(hash, d3d12_guest::DropTable::Reason::PipelineFailed, dispatch);
    }

    void pipe_failed(const PendingPipe& st, const char* what, const AsyncSlot& slot) {
        slot.failed = true;
        const std::string kind = classify_pipeline_failure(st.message);
        const std::string group = failure_group_key(kind, slot.vs_hash, slot.fs_hash);
        if (replayed_pipeline_failure(stats.async_failure_groups, group, replaying || stats.recoveries != 0)) {
            ++stats.recovery_replay_pipeline_failures;
            return;
        }
        ++stats.async_pipeline_failures;
        const std::string msg = std::string("async ") + what + " pipeline [vs=" + hash_hex(slot.vs_hash) +
                                " fs=" + hash_hex(slot.fs_hash) + "]: " + st.message;
        stats.last_device_error = msg;
        ++stats.async_failure_kinds[kind];
        if (++stats.async_failure_groups[group] == 1) stats.async_failure_samples[group] = failure_sample(st.message);
        if (stats.device_error_log.size() < 20) stats.device_error_log.push_back(msg);
        if (stats.async_pipeline_failures <= 16) std::fprintf(stderr, "[native_exec] %s\n", msg.substr(0, 600).c_str());
    }

    // The stand-in handle of a failed pipeline (entry.failed is set, so no draw / dispatch ever uses it):
    // one small VALID pipeline shared by all of them. An error object here (the old placeholder) cost a
    // device error per failure and invalidated any command buffer a path forgot to guard. The
    // descriptors carry a real module: Dawn dereferences a null module while validating
    // (ObjectBase::GetDevice on null: a host access violation that killed live runs).
    wgpu::RenderPipeline error_render_placeholder() {
        if (error_render_pipe) return error_render_pipe;
        if (!error_vertex_module)
            error_vertex_module = make_module(
                "@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(); }\n"
                "@fragment fn fs_main() -> @location(0) vec4f { return vec4f(); }\n");
        wgpu::ColorTargetState ct{};
        ct.format = wgpu::TextureFormat::RGBA8Unorm;
        ct.writeMask = wgpu::ColorWriteMask::None;
        wgpu::FragmentState fsd{};
        fsd.module = error_vertex_module;
        fsd.entryPoint = {"fs_main", WGPU_STRLEN};
        fsd.targetCount = 1;
        fsd.targets = &ct;
        wgpu::RenderPipelineDescriptor d{};
        d.vertex.module = error_vertex_module;
        d.vertex.entryPoint = {"vs_main", WGPU_STRLEN};
        d.fragment = &fsd;
        error_render_pipe = device.CreateRenderPipeline(&d);
        return error_render_pipe;
    }
    wgpu::RenderPipeline make_error_render_pipeline() { return error_render_placeholder(); }

    wgpu::ComputePipeline error_compute_placeholder() {
        if (error_compute_pipe) return error_compute_pipe;
        if (!error_compute_module) error_compute_module = make_module("@compute @workgroup_size(1) fn cs_main() {}\n");
        wgpu::ComputePipelineDescriptor d{};
        d.compute.module = error_compute_module;
        d.compute.entryPoint = {"cs_main", WGPU_STRLEN};
        error_compute_pipe = device.CreateComputePipeline(&d);
        return error_compute_pipe;
    }
    wgpu::ComputePipeline make_error_compute_pipeline() { return error_compute_placeholder(); }

    const wgpu::RenderPipeline& resolve(const RenderPipelineEntry& e) {
        if (e.pending) {
            await_pipe_forever(e);
            if (!e.pending) return e.pipeline;  // a deferred build that failed
            if (e.pending->render) {
                e.pipeline = e.pending->render;
            } else {
                pipe_failed(*e.pending, "render", e);
                // What sync creation yields for an invalid descriptor: an error pipeline (the draw
                // that uses it is then dropped by validation), not a null handle.
                e.pipeline = make_error_render_pipeline();
            }
            e.pending.reset();
        }
        return e.pipeline;
    }

    // Budgeted: null while the compile is still running past the frame's wait budget.
    void note_pipe_use(const AsyncSlot& e) {
        e.use_last = stats.present_packets + 1;
        ++e.use_count;
    }
    const wgpu::RenderPipeline* resolve_budgeted(const RenderPipelineEntry& e) {
        note_pipe_use(e);
        if (e.pending && !await_pipe(e)) return nullptr;
        const wgpu::RenderPipeline& p = resolve(e);
        return e.failed ? nullptr : &p;  // a failed compile is never handed to an encoder
    }
    const wgpu::ComputePipeline* resolve_budgeted(const ComputePipelineEntry& e) {
        note_pipe_use(e);
        if (e.pending && !await_pipe(e)) return nullptr;
        const wgpu::ComputePipeline& p = resolve(e);
        return e.failed ? nullptr : &p;
    }

    const wgpu::ComputePipeline& resolve(const ComputePipelineEntry& e) {
        if (e.pending) {
            await_pipe_forever(e);
            if (!e.pending) return e.pipeline;
            if (e.pending->compute) {
                e.pipeline = e.pending->compute;
            } else {
                pipe_failed(*e.pending, "compute", e);
                e.pipeline = make_error_compute_pipeline();
            }
            e.pending.reset();
        }
        return e.pipeline;
    }

    bool create_compute_pipeline2(const Packet& p) {
        const auto h = read_payload<GpuCreateComputePipeline2Payload>(p);
        const PlEntry* pl = nullptr;
        if (h.pipeline_layout_id != 0) {
            auto lit = pipeline_layouts.find(h.pipeline_layout_id);
            if (lit == pipeline_layouts.end()) return fail("unknown pipeline layout " + std::to_string(h.pipeline_layout_id));
            pl = &lit->second;
        }
        auto cit = shaders.find(h.cs_module_id);
        if (cit == shaders.end()) return fail("unknown compute shader module " + std::to_string(h.cs_module_id));
        ShaderRef cs = cit->second;
        deferred_compute.erase(h.id);
        const bool cs_pending = use_shader_workers && cs && cs->pending;
        const bool cs_inflight = use_shader_workers && cs && cs->queued && !cs->ready.load(std::memory_order_acquire);
        const bool backlog_full =
            cs_pending && shader_jobs_inflight.load(std::memory_order_relaxed) >= kMaxShaderWorkerBacklog;
        const bool gated = !cs_inflight && compile_gated();
        bool cs_away = cs_inflight;
        if (!gated && !backlog_full) {
            cs_away = shader_on_worker(cs);
        } else if (!cs_pending && !cs_inflight) {
            shader_on_worker(cs);
        }
        if (cs_away || gated || backlog_full) {
            ComputePipelineEntry ce;
            ce.pending = std::make_shared<PendingPipe>();
            ce.deferred = true;
            ce.deferred_id = h.id;
            ce.deferred_compute = true;
            ce.vs_hash = cs->hash;
            compute_pipelines[h.id] = std::move(ce);
            compute_meta.erase(h.id);  // known once built (the remap needs the WGSL's group 0 bindings)
            note_compute_hash(h.id, *cs);
            defer_pipeline(deferred_compute, h.id, p, pl, std::move(cs), nullptr, gated);
            return true;
        }
        return build_compute_pipeline2(h, pl, *cs);
    }

    bool build_compute_pipeline2(const GpuCreateComputePipeline2Payload& h, const PlEntry* pl, const ShaderEntry& cs) {
        wgpu::PipelineLayout layout;
        const bool auto_layout = pl == nullptr;
        const std::optional<std::vector<Group0LayoutEntry>>* group0_entries = nullptr;
        if (!auto_layout) {
            layout = pl->layout;
            group0_entries = &pl->group0_entries;
        } else {
            ++stats.auto_layout_pipelines;
        }
        ensure_shader(cs);
        const std::string& ep = entry_point_of(cs, "compute");
        AutoLayoutMeta auto_meta;
        if (!auto_layout && group0_entries) {
            std::vector<WgslBinding> wb = group0_of(cs);
            if (!explicit_layout_compatible(group0_entries->has_value() ? &**group0_entries : nullptr, wb)) {
                auto_meta.remap = true;
                auto_meta.bindings = std::move(wb);
                ++stats.auto_layout_remap_pipelines;
            }
        }
        auto_meta.gen = ++pipeline_gen_counter;
        wgpu::ComputePipelineDescriptor cd{};
        FitDummies fit;
        wgpu::PipelineLayout fitted_pl;
        note_layout_fit(true, cs, nullptr, pl, {{kFitCompute, &groups_of(cs, !auto_layout)}});
        if (!auto_layout) fitted_pl = fit_pipeline_layout(*pl, {{kFitCompute, &groups_of(cs)}}, auto_meta, group0_of(cs), &fit);
        wgpu::PipelineLayout reflected_pl;
        if (!fitted_pl && auto_meta.remap && reflection.shader_count() != 0) {
            std::vector<const reflect::StageRecord*> rf;
            if (const auto* r = resolve_shader_reflection(cs, "compute")) rf.push_back(r);
            reflected_pl = reflected_remap_layout(auto_meta, rf, 1);
        }
        if (auto_meta.remap && reflection.shader_count() != 0) {
            std::vector<const reflect::StageRecord*> rf;
            if (const auto* r = resolve_shader_reflection(cs, "compute")) rf.push_back(r);
            fill_remap_min_sizes(auto_meta, rf);
        }
        fill_by_binding_min_sizes(auto_meta);
        if (auto_meta.remap) raise_remap_min_sizes_from_wgsl(auto_meta.bindings, &auto_meta.min_sizes);
        cd.layout = fitted_pl ? fitted_pl : reflected_pl ? reflected_pl : auto_layout || auto_meta.remap ? nullptr : layout;
        const bool layout_invalid = !fitted_pl && !reflected_pl && !auto_layout && !auto_meta.remap && pl->invalid;
        cd.compute.module = cs.module;
        cd.compute.entryPoint = {ep.data(), ep.size()};
        ComputePipelineEntry ce;
        ce.vs_hash = cs.hash;  // the compute stage's hash (the failure summary groups by it)
        ce.vs_g0_shift = cs.group0_binding_shift;
        ce.fit = std::move(fit);
        ce.access = pipeline_access(cs, nullptr);
        if (layout_invalid) {
            ce.failed = true;  // never created; dispatches using it are skipped
            ce.pipeline = error_compute_placeholder();
            ++stats.invalid_pipelines;
        } else if (options.async_pipelines) {
            create_compute_async(cd, &ce);
        } else if (!created_valid([&] {
                       SyncCompileScope compiling;
                       ce.pipeline = device.CreateComputePipeline(&cd);
                   })) {
            ce.failed = true;
            ce.pipeline = error_compute_placeholder();
            ++stats.invalid_pipelines;
        }
        compute_pipelines[h.id] = std::move(ce);
        compute_meta[h.id] = std::move(auto_meta);
        note_compute_hash(h.id, cs);
        ++stats.compute_pipelines;
        evict_cold_shader_modules();
        return true;
    }

    // ---- v1 pipelines and bind groups (wgpu_worker.js _handleCreateRenderPipeline / ...ComputePipeline /
    // _handleCreateBindGroup) ----
    //
    // The worker consults its reflection registry for an explicit layout, the entry points and the
    // vertex attributes. The registry (reflection_model.h) is filled by `load_reflection` / a
    // `<pack>.reflect.json` next to the pack; a shader it has no record of takes the path of an empty
    // registry (`_resolveShaderReflection` returns null): layout 'auto', `vs_main` / `fs_main` /
    // `cs_main`, one float vertex attribute (counted as `reflection_unavailable`). The G34 fallback
    // shader profiles belong to the worker's shader router, which has no native counterpart.

    void create_render_pipeline1(const Packet& p) {
        const auto h = read_payload<GpuCreateRenderPipelinePayload>(p);
        auto vit = shaders.find(h.vs_shader_id);
        if (vit == shaders.end()) {
            ++stats.op_errors;  // unknown vertex shader module
            return;
        }
        const ShaderEntry& vs = *vit->second;
        shader_here_now(vit->second);
        ensure_shader(vs);
        const ShaderEntry* fs = nullptr;
        if (h.fs_shader_id != 0) {
            auto fit = shaders.find(h.fs_shader_id);
            if (fit == shaders.end()) {
                ++stats.op_errors;  // unknown fragment shader module
                return;
            }
            fs = fit->second.get();
            shader_here_now(fit->second);
            ensure_shader(*fs);
        }
        const reflect::StageRecord* vs_refl = resolve_shader_reflection(vs, "vertex");
        const reflect::StageRecord* fs_refl = fs ? resolve_shader_reflection(*fs, "fragment") : nullptr;
        std::vector<const reflect::StageRecord*> matched;
        if (vs_refl) matched.push_back(vs_refl);
        if (fs_refl) matched.push_back(fs_refl);
        ReflectedLayout reflected;
        bool layout_error = false;
        const bool has_reflected = build_reflected_layout(matched, &reflected, &layout_error);
        if (layout_error) return;  // the worker's exception: op error, no pipeline
        if (has_reflected) {
            ++stats.reflected_render_pipelines;
        } else {
            ++stats.reflection_unavailable;
        }

        const V1VertexLayout vl = plan_v1_vertex_layout(h.vertex_stride);
        wgpu::VertexAttribute attr{};
        attr.shaderLocation = 0;
        attr.offset = 0;
        attr.format = vl.components == 3   ? wgpu::VertexFormat::Float32x3
                      : vl.components == 2 ? wgpu::VertexFormat::Float32x2
                                           : wgpu::VertexFormat::Float32;
        wgpu::VertexBufferLayout vb{};
        vb.arrayStride = vl.stride;
        vb.stepMode = wgpu::VertexStepMode::Vertex;
        vb.attributeCount = 1;
        vb.attributes = &attr;
        bool has_buffer = vl.has_buffer;

        // buildVertexBufferLayouts(vsRefl, vertexStride): a rejected layout keeps the default.
        std::vector<wgpu::VertexAttribute> reflected_attrs;
        if (vs_refl && h.vertex_stride > 0 && !vs_refl->vertex_inputs.empty()) {
            std::vector<reflect::VertexBufferLayoutDesc> vbl;
            std::string verr;
            if (reflect::build_vertex_buffer_layouts(*vs_refl, h.vertex_stride, &vbl, &verr) && !vbl.empty()) {
                for (const auto& a : vbl[0].attributes) {
                    uint32_t bytes = 0;
                    wgpu::VertexAttribute va{};
                    va.format = wgpu_vertex_format(a.format, &bytes);
                    va.offset = a.offset;
                    va.shaderLocation = a.location;
                    reflected_attrs.push_back(va);
                }
                vb.arrayStride = vbl[0].array_stride;
                vb.attributeCount = reflected_attrs.size();
                vb.attributes = reflected_attrs.data();
                has_buffer = true;
                ++stats.reflected_vertex_layouts;
            } else {
                ++stats.reflection_vertex_fallbacks;
            }
        }
        const std::string vs_ep = vs_refl && !vs_refl->entry_point.empty() ? vs_refl->entry_point : "vs_main";
        const std::string fs_ep = fs_refl && !fs_refl->entry_point.empty() ? fs_refl->entry_point : "fs_main";

        wgpu::RenderPipelineDescriptor rd{};
        if (has_reflected) rd.layout = reflected.pipeline_layout;  // else nullptr: 'auto'
        wgpu::ColorTargetState target{};
        target.format = stream_format;  // _getRenderTargetFormat()
        wgpu::FragmentState fragment{};
        ResolvedFragmentStage fs_resolved;
        if (fs) {
            fs_resolved = resolve_interstage_fragment_module(vs, *fs, fs_ep, vs_refl, fs_refl);
            fragment.module = fs_resolved.mod;
            fragment.entryPoint = {fs_ep.data(), fs_ep.size()};
            fragment.targetCount = 1;
            fragment.targets = &target;
            rd.fragment = &fragment;
        }
        wgpu::ShaderModule vs_mod =
            fs ? resolve_interstage_vertex_module(vs, vs_ep, fs_resolved.effective_io()) : vs.module;
        rd.vertex.module = vs_mod;
        rd.vertex.entryPoint = {vs_ep.data(), vs_ep.size()};
        rd.vertex.bufferCount = has_buffer ? 1 : 0;
        rd.vertex.buffers = &vb;
        rd.primitive.topology = wgpu_topology(static_cast<uint8_t>(std::min<uint32_t>(h.topology, 255)));
        RenderPipelineEntry e;
        e.pipeline = device.CreateRenderPipeline(&rd);
        e.expects_group0 = declares_group0_of(vs) || (fs && declares_group0_of(*fs));
        e.auto_meta.gen = ++pipeline_gen_counter;
        e.perf_hash = fs && fs->hash ? fs->hash : vs.hash;
        e.quarantined_hash = quarantined_stage(fs ? fs->hash : 0, vs.hash);
        render_pipelines[h.id] = std::move(e);
        if (has_reflected) reflected_render[h.id] = std::move(reflected);
        else reflected_render.erase(h.id);
        ++stats.render_pipelines;
        ++stats.v1_render_pipelines;
    }

    void create_compute_pipeline1(const Packet& p) {
        const auto h = read_payload<GpuCreateComputePipelinePayload>(p);
        auto cit = shaders.find(h.cs_shader_id);
        if (cit == shaders.end()) return;  // `_buildComputePipelineDescriptorV1` returns null silently
        const ShaderEntry& cs = *cit->second;
        shader_here_now(cit->second);
        ensure_shader(cs);
        const reflect::StageRecord* cs_refl = resolve_shader_reflection(cs, "compute");
        ReflectedLayout reflected;
        bool layout_error = false;
        const bool has_reflected = cs_refl && build_reflected_layout({cs_refl}, &reflected, &layout_error);
        if (layout_error) return;
        if (has_reflected) {
            ++stats.reflected_compute_pipelines;
        } else {
            ++stats.reflection_unavailable;
        }
        const std::string cs_ep = cs_refl && !cs_refl->entry_point.empty() ? cs_refl->entry_point : "cs_main";
        wgpu::ComputePipelineDescriptor cd{};
        if (has_reflected) cd.layout = reflected.pipeline_layout;  // else nullptr: 'auto'
        cd.compute.module = cs.module;
        cd.compute.entryPoint = {cs_ep.data(), cs_ep.size()};
        compute_pipelines[h.id].pipeline = device.CreateComputePipeline(&cd);
        if (has_reflected) reflected_compute[h.id] = std::move(reflected);
        else reflected_compute.erase(h.id);
        compute_meta.erase(h.id);
        note_compute_hash(h.id, cs);
        ++stats.compute_pipelines;
        ++stats.v1_compute_pipelines;
    }

    void create_bind_group1(const Packet& p) {
        const auto h = read_payload<GpuCreateBindGroupPayload>(p);
        if (uint64_t{16} + uint64_t{h.entry_count} * sizeof(GpuBindGroupEntry) > p.payload_bytes) {
            ++stats.op_errors;  // truncated payload
            return;
        }
        wgpu::BindGroupLayout layout;
        bool compute = false;
        // getBindGroupLayout: the reflected layout of the pipeline first, else pipeline.getBindGroupLayout.
        const std::vector<reflect::LayoutEntryDesc>* synth_entries = nullptr;
        std::vector<reflect::LayoutEntryDesc> synth_from_bgl;
        auto reflected_group = [&](const std::unordered_map<uint32_t, ReflectedLayout>& m) -> const ReflectedLayout* {
            auto it = m.find(h.pipeline_id);
            return it != m.end() && h.group_index < it->second.bgls.size() ? &it->second : nullptr;
        };
        const ReflectedLayout* rl = reflected_group(reflected_render);
        const ReflectedLayout* cl = reflected_group(reflected_compute);
        auto rit = render_pipelines.find(h.pipeline_id);
        auto cit = compute_pipelines.find(h.pipeline_id);
        if (rit != render_pipelines.end()) {
            if (rl) layout = rl->bgls[h.group_index];
            else if (cl) layout = cl->bgls[h.group_index];
            else {
                // No reflection: the only source of the layout is the compiled pipeline. Budgeted; past it
                // the bind group is skipped and counted as pipeline_pending.
                const wgpu::RenderPipeline* rp = resolve_budgeted(rit->second);
                if (!rp) { if (rit->second.failed) note_pipeline_failed(rit->second.perf_hash, false); else note_pipeline_pending(rit->second.perf_hash, false); return; }
                layout = rp->GetBindGroupLayout(h.group_index);
            }
        } else if (cit != compute_pipelines.end()) {
            if (rl) layout = rl->bgls[h.group_index];
            else if (cl) layout = cl->bgls[h.group_index];
            else {
                const wgpu::ComputePipeline* cp = resolve_budgeted(cit->second);
                if (!cp) {
                    const uint64_t hash = compute_hash_of(h.pipeline_id);
                    if (cit->second.failed) note_pipeline_failed(hash, true); else note_pipeline_pending(hash, true);
                    return;
                }
                layout = cp->GetBindGroupLayout(h.group_index);
            }
            compute = true;
        } else {
            auto bit = bgls.find(h.pipeline_id);  // a v2 bind group layout id works here too
            if (bit == bgls.end()) {
                ++stats.op_errors;  // unknown pipeline or bind group layout
                return;
            }
            layout = bit->second.layout;
        }
        // _getBindGroupLayoutEntriesForSynthesis: the reflected group, else the v2 layout record's entries.
        if (rl) {
            synth_entries = &rl->groups[h.group_index];
        } else if (cl) {
            synth_entries = &cl->groups[h.group_index];
        } else if (rit == render_pipelines.end() && cit == compute_pipelines.end()) {
            auto bit = bgls.find(h.pipeline_id);
            if (bit != bgls.end() && bit->second.entries_known && !bit->second.entries.empty()) {
                for (const LayoutEntry& le : bit->second.entries) {
                    if (le.kind != 1) continue;
                    reflect::LayoutEntryDesc d;
                    d.kind = reflect::LayoutEntryDesc::Kind::Sampler;
                    d.binding = le.binding;
                    d.sampler_type = le.subtype;
                    synth_from_bgl.push_back(d);
                }
                synth_entries = &synth_from_bgl;
            }
        }
        struct Entry {
            uint32_t binding;
            wgpu::Buffer buffer;
            uint64_t offset = 0, size = wgpu::kWholeSize;
            wgpu::TextureView view;
            wgpu::Sampler sampler;
        };
        std::vector<Entry> entries;
        for (uint32_t i = 0; i < h.entry_count; ++i) {
            const auto e = read_payload<GpuBindGroupEntry>(p, 16 + size_t{i} * sizeof(GpuBindGroupEntry));
            Entry pe;
            pe.binding = e.binding;
            if (e.resource_type == static_cast<uint32_t>(GpuBindResourceType::Buffer)) {
                auto it = buffers.find(e.resource_id);
                if (it == buffers.end()) {
                    ++stats.op_errors;  // unknown buffer
                    return;
                }
                pe.buffer = it->second.buffer;
                pe.offset = e.offset;
                if (e.size > 0) pe.size = e.size;
                // The reflected group's minBindingSize (the pipeline's layout rejects a smaller binding):
                // extended within the buffer, else a zero-padded copy of the range, else the whole range as given.
                if (synth_entries) {
                    for (const reflect::LayoutEntryDesc& d : *synth_entries) {
                        if (d.kind != reflect::LayoutEntryDesc::Kind::Buffer || d.binding != e.binding || !d.min_binding_size)
                            continue;
                        const uint64_t buf_size = it->second.size;
                        const bool storage = d.buffer_type != 0;
                        const BufferBindingFit fit = fit_buffer_binding(
                            storage, buf_size, e.offset, e.size, d.min_binding_size,
                            storage ? max_storage_binding : max_uniform_binding, true);
                        if (!fit.ok) {
                            ++stats.v1_min_size_unfit;
                        } else if (fit.padded) {
                            wgpu::Buffer twin = static_min_twin(pe.buffer, e.offset, fit.data_size, fit.size);
                            if (twin) {
                                ++stats.v1_min_size_twins;
                                pe.buffer = twin;
                                pe.offset = 0;
                                pe.size = fit.size;
                            } else {
                                ++stats.v1_min_size_unfit;
                            }
                        } else if (fit.extended) {
                            ++stats.v1_min_size_extended;
                            pe.size = fit.size;
                        }
                        break;
                    }
                }
            } else if (e.resource_type == static_cast<uint32_t>(GpuBindResourceType::TextureView)) {
                auto it = textures.find(e.resource_id);
                if (it == textures.end() || !it->second.default_view) {
                    ++stats.op_errors;  // unknown texture
                    return;
                }
                pe.view = it->second.default_view;
            } else if (e.resource_type == static_cast<uint32_t>(GpuBindResourceType::Sampler)) {
                auto it = samplers.find(e.resource_id);
                if (it != samplers.end()) {
                    pe.sampler = it->second;
                } else if (e.resource_id == 0) {
                    if (!default_filtering_sampler) {
                        wgpu::SamplerDescriptor sd{};
                        sd.magFilter = wgpu::FilterMode::Linear;
                        sd.minFilter = wgpu::FilterMode::Linear;
                        sd.mipmapFilter = wgpu::MipmapFilterMode::Linear;
                        default_filtering_sampler = device.CreateSampler(&sd);
                    }
                    pe.sampler = default_filtering_sampler;
                } else {
                    ++stats.op_errors;  // unknown sampler
                    return;
                }
            } else {
                ++stats.op_errors;  // invalid resourceType
                return;
            }
            entries.push_back(std::move(pe));
        }
        // synthesizeFallbackSamplerEntries: a sampler slot of the layout nothing is bound to gets the
        // default sampler of its kind; the entries then come back keyed (last wins) and sorted by binding.
        if (synth_entries) {
            std::vector<uint32_t> bound;
            for (const Entry& pe : entries) bound.push_back(pe.binding);
            std::vector<Entry> added;
            for (const reflect::LayoutEntryDesc& le : *synth_entries) {
                if (le.kind != reflect::LayoutEntryDesc::Kind::Sampler) continue;
                if (std::find(bound.begin(), bound.end(), le.binding) != bound.end()) continue;
                Entry se;
                se.binding = le.binding;
                se.sampler = fallback_sampler_kind(le.sampler_type < 3 ? le.sampler_type : 0);
                added.push_back(std::move(se));
                bound.push_back(le.binding);
                ++stats.v1_synth_samplers;
            }
            if (!added.empty()) {
                std::map<uint32_t, Entry> by_binding;
                for (Entry& pe : entries) by_binding[pe.binding] = std::move(pe);
                for (Entry& se : added) by_binding[se.binding] = std::move(se);
                entries.clear();
                for (auto& kv : by_binding) entries.push_back(std::move(kv.second));
            }
        }
        std::vector<wgpu::BindGroupEntry> wes(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            wes[i].binding = entries[i].binding;
            wes[i].buffer = entries[i].buffer;
            wes[i].offset = entries[i].offset;
            wes[i].size = entries[i].size;
            wes[i].sampler = entries[i].sampler;
            wes[i].textureView = entries[i].view;
        }
        wgpu::BindGroupDescriptor bd{};
        bd.layout = layout;
        bd.entryCount = wes.size();
        bd.entries = wes.data();
        bind_groups[h.id] = device.CreateBindGroup(&bd);
        if (compute) compute_bind_groups.insert(h.id);
        else compute_bind_groups.erase(h.id);
        ++stats.bind_groups;
        ++stats.v1_bind_groups;
    }

    // ---- bind groups (RenderStatePackets._createBindGroup / _dummyResource / _setBindGroup) ----

    struct Dummy {
        wgpu::Buffer buffer;
        wgpu::Sampler sampler;
        wgpu::TextureView view;
    };

    Dummy dummy_resource(const LayoutEntry& le, uint64_t owner = 0) {
        Dummy d;
        if (le.kind == 0) {
            const uint64_t size = std::max<uint64_t>(256, (le.min_binding_size + 3) / 4 * 4);
            // A read-write storage dummy is its own buffer per (owner, binding): two bindings of one buffer, one
            // of them writable, are rejected inside a dispatch (Dawn: "Writable storage buffer binding aliasing").
            DummyKey key;
            key.a = size;
            if (le.subtype == 1) {
                key.owner = owner;
                key.binding = le.binding;
                key.per_binding = 1;
            }
            auto it = dummy_buffers.find(key);
            if (it == dummy_buffers.end()) {
                wgpu::BufferDescriptor bd{};
                bd.size = size;
                bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
                it = dummy_buffers.emplace(key, device.CreateBuffer(&bd)).first;
            }
            d.buffer = it->second;
            return d;
        }
        if (le.kind == 1) {
            DummyKey key;
            key.a = le.subtype;
            auto it = dummy_samplers.find(key);
            if (it == dummy_samplers.end()) {
                wgpu::SamplerDescriptor sd{};
                if (le.subtype == 2) sd.compare = wgpu::CompareFunction::Always;
                it = dummy_samplers.emplace(key, device.CreateSampler(&sd)).first;
            }
            d.sampler = it->second;
            return d;
        }
        const bool storage = le.kind == 3;
        uint8_t format = 22;
        if (storage) {
            const StorageResolution sr = resolve_storage_format(le.storage_format, features);
            format = sr.supported && sr.storage_format ? sr.storage_format : 22;
        } else {
            static const uint8_t kByType[5] = {22, 16, 48, 26, 25};  // float, unfilterable, depth, sint, uint
            format = kByType[le.subtype < 5 ? le.subtype : 0];
        }
        const bool ms = !storage && le.multisampled;
        if (ms && (!render_attachment_supported(format, features) || format_is_float32(format) || format_is_integer(format)))
            format = 22;
        DummyKey key;
        key.a = uint64_t{format} | uint64_t{le.view_dim} << 8 | uint64_t{ms} << 16 | uint64_t{storage} << 17;
        // Writable storage textures must not alias inside one pass (Dawn: "writable storage texture
        // used twice"): each (owner, binding) gets its own dummy.
        if (storage) {
            key.owner = owner;
            key.binding = le.binding;
            key.per_binding = 1;
        }
        auto it = dummy_views.find(key);
        if (it == dummy_views.end()) {
            const uint32_t layers = le.view_dim == 4 || le.view_dim == 5 ? 6 : 1;
            wgpu::TextureDescriptor td{};
            td.dimension = le.view_dim == 1 ? wgpu::TextureDimension::e1D
                           : le.view_dim == 6 ? wgpu::TextureDimension::e3D
                                              : wgpu::TextureDimension::e2D;
            td.size = {1, 1, layers};
            td.format = wgpu_format(format);
            td.usage = storage ? wgpu::TextureUsage::StorageBinding : wgpu::TextureUsage::TextureBinding;
            td.sampleCount = ms && td.dimension == wgpu::TextureDimension::e2D && layers == 1 ? 4 : 1;
            wgpu::Texture tex = device.CreateTexture(&td);
            dummy_textures.push_back(tex);
            wgpu::TextureViewDescriptor vd{};
            vd.dimension = wgpu_view_dim(le.view_dim);
            it = dummy_views.emplace(key, tex.CreateView(&vd)).first;
        }
        d.view = it->second;
        return d;
    }

    // Records the buffer bindings of a created group (pick(i, info) fills the writable / dynamic facts and says
    // whether entry i is a real buffer binding).
    // tex_writable[i] != 0: entry i is a writable storage texture (empty: none known).
    // `entries` by value: a caller that has no further use for its entries moves them in (no handle copies).
    template <class Pick>
    void register_bg_info(const wgpu::BindGroup& g, const wgpu::BindGroupLayout& layout,
                          std::vector<wgpu::BindGroupEntry> entries, Pick pick,
                          const std::vector<uint8_t>& tex_writable = {},
                          std::vector<std::pair<uint32_t, uint32_t>> dummies = {}) {
        if (!g) return;
        auto info = std::make_shared<BgInfo>();
        info->group = g;
        info->layout = layout;
        info->entries = std::move(entries);
        const std::vector<wgpu::BindGroupEntry>& wes = info->entries;
        size_t buffer_entries = 0, view_entries = 0;
        for (const wgpu::BindGroupEntry& e : wes) {
            buffer_entries += e.buffer ? 1 : 0;
            view_entries += e.textureView ? 1 : 0;
        }
        info->bufs.reserve(buffer_entries);
        info->texs.reserve(view_entries);
        for (size_t i = 0; i < wes.size(); ++i) {
            if (wes[i].textureView) {
                auto mit = view_meta.find(wes[i].textureView.Get());
                if (mit != view_meta.end() && mit->second.view.Get() == wes[i].textureView.Get()) {
                    BgTexInfo ti;
                    ti.entry = i;
                    ti.meta = mit->second;
                    ti.writable = i < tex_writable.size() && tex_writable[i] != 0;
                    info->texs.push_back(std::move(ti));
                }
            }
            if (!wes[i].buffer) continue;
            BgBufInfo bi;
            bi.binding = wes[i].binding;
            bi.buffer = wes[i].buffer;
            bi.offset = wes[i].offset;
            bi.entry = i;
            const uint64_t total = wes[i].buffer.GetSize();
            bi.size = wes[i].size == wgpu::kWholeSize ? (total > bi.offset ? total - bi.offset : 0) : wes[i].size;
            if (!pick(i, bi)) continue;
            info->bufs.push_back(std::move(bi));
        }
        info->dummies = std::move(dummies);
        if (info->bufs.empty() && info->texs.empty() && info->dummies.empty()) return;
        if (bg_infos.size() >= 16384) bg_infos.clear();  // only costs a missed fix for groups still live
        bg_infos[g.Get()] = std::move(info);
    }

    // The explicit bind groups' counterpart of min_size_twin: a persistent group cannot refill a twin per
    // bind, so the copy of the range (zero past it) is taken when the group is created. Null: no copy possible.
    wgpu::Buffer static_min_twin(const wgpu::Buffer& src, uint64_t offset, uint64_t data, uint64_t size) {
        if (!src || !(src.GetUsage() & wgpu::BufferUsage::CopySrc) || offset % 4 != 0 || data == 0 ||
            offset + data > src.GetSize())
            return {};
        wgpu::BufferDescriptor bd{};
        bd.size = std::max<uint64_t>(256, (size + 255) & ~uint64_t{255});
        bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        wgpu::Buffer twin = device.CreateBuffer(&bd);
        wgpu::CommandEncoder enc = device.CreateCommandEncoder();
        enc.CopyBufferToBuffer(src, offset, twin, 0, data);
        wgpu::CommandBuffer cb = enc.Finish();
        queue.Submit(1, &cb);
        pending_queue_write_bytes = 0;
        return twin;
    }

    // debug_describe_bind_group: what a v2 group resolved to, with every handle named by the stream id it
    // belongs to (b/t/s<id>; a texture view adds its range and format) or `other` (a dummy, a twin).
    std::string describe_bind_group(uint32_t id) const {
        auto name_buffer = [&](WGPUBuffer b) -> std::string {
            if (!b) return "-";
            for (const auto& [bid, be] : buffers)
                if (be.buffer.Get() == b) return "b" + std::to_string(bid);
            return "other";
        };
        auto name_view = [&](WGPUTextureView v) -> std::string {
            if (!v) return "-";
            std::string tex = "other";
            for (const auto& [tid, te] : textures) {
                if (te.default_view.Get() == v) return "t" + std::to_string(tid) + "/default";
                for (const auto& [k, tv] : te.views)
                    if (tv.Get() == v) tex = "t" + std::to_string(tid);
            }
            auto mit = view_meta.find(v);
            if (mit == view_meta.end()) return tex;
            const TexViewMeta& m = mit->second;
            return tex + "/mip" + std::to_string(m.base_mip) + "+" + std::to_string(m.mip_count) + "/layer" +
                   std::to_string(m.base_layer) + "+" + std::to_string(m.layer_count) + "/dim" +
                   std::to_string(static_cast<int>(m.dim)) + "/fmt" + std::to_string(static_cast<int>(m.fmt)) + "/asp" +
                   std::to_string(static_cast<int>(m.aspect));
        };
        auto name_sampler = [&](WGPUSampler s) -> std::string {
            if (!s) return "-";
            for (const auto& [sid, sm] : samplers)
                if (sm.Get() == s) return "s" + std::to_string(sid);
            return "other";
        };
        auto entry_text = [&](const wgpu::BindGroupEntry& e) {
            return std::to_string(e.binding) + ":" + name_buffer(e.buffer.Get()) + "@" + std::to_string(e.offset) + "+" +
                   (e.size == wgpu::kWholeSize ? std::string("whole") : std::to_string(e.size)) + "," +
                   name_view(e.textureView.Get()) + "," + name_sampler(e.sampler.Get());
        };
        std::string o;
        auto git = bind_groups.find(id);
        if (git == bind_groups.end()) return "none";
        o += git->second ? "group" : "no-group";
        if (invalid_bind_group_ids.count(id)) o += " invalid";
        if (git->second) {
            auto iit = bg_infos.find(git->second.Get());
            if (iit != bg_infos.end() && iit->second) {
                const BgInfo& bi = *iit->second;
                o += "\ninfo:";
                for (const auto& e : bi.entries) o += " [" + entry_text(e) + "]";
                for (const auto& b : bi.bufs)
                    o += " buf(" + std::to_string(b.binding) + " " + name_buffer(b.buffer.Get()) + " " + std::to_string(b.offset) +
                         "+" + std::to_string(b.size) + " w" + std::to_string(b.writable) + " d" + std::to_string(b.dyn_rank) +
                         " e" + std::to_string(b.entry) + ")";
                for (const auto& t : bi.texs)
                    o += " tex(e" + std::to_string(t.entry) + " w" + std::to_string(t.writable) + " " +
                         name_view(t.meta.view.Get()) + ")";
            }
        }
        if (auto uit = bg_usage.find(id); uit != bg_usage.end() && uit->second) {
            const BgUsage& u = *uit->second;
            o += "\nusage: any_writable " + std::to_string(u.m.any_writable);
            for (const auto& e : u.entries) o += " [" + entry_text(e) + "]";
            for (size_t i = 0; i < u.m.uses.size(); ++i) {
                const ResUse& r = u.m.uses[i];
                o += " use(e" + std::to_string(r.entry) + " k" + std::to_string(static_cast<int>(r.kind)) + " tex" +
                     std::to_string(r.texture) + " " + std::to_string(r.offset) + "+" + std::to_string(r.size) + " d" +
                     std::to_string(r.dyn_index) + " mip" + std::to_string(r.mip_base) + "+" + std::to_string(r.mip_count) +
                     " layer" + std::to_string(r.layer_base) + "+" + std::to_string(r.layer_count) + " a" +
                     std::to_string(r.aspects) + " min" + std::to_string(r.min_size) + ")";
                if (i < u.src.size()) {
                    const BgSnapSrc& s = u.src[i];
                    o += "src(" + name_buffer(s.buffer.Get()) + " " + std::to_string(static_cast<int>(s.tex_format)) + "/" +
                         std::to_string(static_cast<int>(s.view_format)) + " " + std::to_string(s.width) + "x" +
                         std::to_string(s.height) + "x" + std::to_string(s.depth) + " vd" + std::to_string(s.view_dim) +
                         " c" + std::to_string(s.copyable) + " t" + std::to_string(s.texture ? 1 : 0) + ")";
                }
            }
        }
        if (auto dit = bg_descs.find(id); dit != bg_descs.end() && dit->second) {
            const BgDesc& d = *dit->second;
            o += "\ndesc:";
            for (size_t i = 0; i < d.model.size(); ++i) {
                const RemapResource& r = d.model[i];
                o += " res(" + std::to_string(r.binding) + " k" + std::to_string(static_cast<int>(r.kind)) + " bu" +
                     (r.buffer_usage ? std::to_string(*r.buffer_usage) : "-") + " tu" +
                     (r.texture_usage ? std::to_string(*r.texture_usage) : "-") + " f" +
                     (r.format ? std::to_string(*r.format) : "-") + " vd" + (r.view_dim ? std::to_string(*r.view_dim) : "-") +
                     " ms" + (r.multisampled ? std::to_string(*r.multisampled) : "-") + " cmp" +
                     (r.comparison ? std::to_string(*r.comparison) : "-") + " " + std::to_string(r.buffer_offset) + "+" +
                     std::to_string(r.buffer_size) + "/" + std::to_string(r.buffer_total) + " dyn" +
                     std::to_string(r.has_dynamic_offset) + ":" + std::to_string(r.dynamic_offset_index) + ")";
                if (i < d.handles.size()) {
                    const BgHandles& hd = d.handles[i];
                    o += "h(" + name_buffer(hd.buffer.Get()) + "," + name_view(hd.view.Get()) + "," +
                         name_sampler(hd.sampler.Get()) + (hd.tex_use ? " tex_use" : "") + ")";
                }
            }
            for (uint32_t t : d.twin_texs) o += " twin(t" + std::to_string(t) + ")";
        }
        return o;
    }

    // A bind group entry being resolved (create_bind_group2).
    struct BgPending {
        uint32_t binding = 0;
        wgpu::Buffer buffer;
        uint64_t offset = 0, size = wgpu::kWholeSize;
        wgpu::Sampler sampler;
        wgpu::TextureView view;
        bool real_buffer = false, writable = false;  // a real (non-dummy) buffer, bound to a read-write storage entry
        bool tex_writable = false;                   // a real texture view bound to a writable storage-texture entry
        int dyn_rank = -1;
        bool dummy = false;        // bound to an executor dummy (BgInfo::dummies)
        uint32_t resource_id = 0;  // the stream's resource id
    };
    struct BgScratch {
        std::vector<BgPending> entries;
        std::vector<uint32_t> dyn_bindings;
        std::vector<uint8_t> tex_w;
    } bg_scratch;

    bool create_bind_group2(const Packet& p) {
        if (p.payload_bytes < 16) return false;
        const auto h = read_payload<GpuCreateBindGroup2Payload>(p);
        if (uint64_t{16} + uint64_t{h.entry_count} * 48 > p.payload_bytes) return false;
        auto lit = bgls.find(h.layout_id);
        if (lit == bgls.end()) return fail("bind group " + std::to_string(h.id) + ": unknown bind group layout");
        const BglEntry& rec = lit->second;
        // Scratch kept across groups (create_bind_group2 never runs nested): no per-group allocation for
        // the pending entries, the dynamic bindings or the writable-texture flags.
        std::vector<BgPending>& entries = bg_scratch.entries;
        entries.clear();
        entries.reserve(h.entry_count);
        // The handles leave the scratch with the call (a destroyed resource is not kept alive by it).
        struct ClearOnExit {
            std::vector<BgPending>& v;
            ~ClearOnExit() { v.clear(); }
        } clear_on_exit{entries};
        auto desc = std::make_shared<BgDesc>();
        desc->model.reserve(h.entry_count);
        desc->handles.reserve(h.entry_count);
        BgUses uses;
        uses.uses.reserve(h.entry_count);
        std::vector<BgSnapSrc> use_src;
        use_src.reserve(h.entry_count);
        // dynamicOffsetIndicesForLayoutEntries: the rank of a dynamic-offset buffer binding
        std::vector<uint32_t>& dyn_bindings = bg_scratch.dyn_bindings;
        dyn_bindings.clear();
        for (const LayoutEntry& x : rec.entries)
            if (x.kind == 0 && x.dynamic) dyn_bindings.push_back(x.binding);
        std::sort(dyn_bindings.begin(), dyn_bindings.end());
        // The layout's leading entries in strictly increasing binding order: entry i of that run is the first
        // (the one a scan finds) with its binding.
        size_t ordered = rec.entries.empty() ? 0 : 1;
        while (ordered < rec.entries.size() && rec.entries[ordered].binding > rec.entries[ordered - 1].binding) ++ordered;
        // Bindings seen so far (duplicates): a bit per binding below 256, a scan of the entries above.
        uint64_t seen[4] = {};
        bool view_dim_dummied = false;  // an entry got its dummy: no view of the texture has the entry's dimension
        std::vector<SampleTypeDummy> st_dummies;  // entries that got their dummy for the view's sample type
        for (uint32_t i = 0; i < h.entry_count; ++i) {
            const auto e = read_payload<GpuBindGroupEntry2>(p, 16 + size_t{i} * 48);
            if (e.binding < 256) {
                uint64_t& word = seen[e.binding >> 6];
                const uint64_t bit = uint64_t{1} << (e.binding & 63);
                if (word & bit) return fail("bind group: duplicate binding " + std::to_string(e.binding));
                word |= bit;
            } else {
                for (const BgPending& prev : entries)
                    if (prev.binding == e.binding) return fail("bind group: duplicate binding " + std::to_string(e.binding));
            }
            // The layout entry: usually the i-th (entries in binding order, like the layout's), else a scan.
            const LayoutEntry* le = nullptr;
            if (i < ordered && rec.entries[i].binding == e.binding) le = &rec.entries[i];
            else
                for (const LayoutEntry& x : rec.entries)
                    if (x.binding == e.binding) { le = &x; break; }
            // A manifest layout has no entry list but still its buffer entries' type and minBindingSize.
            const LayoutEntry* mle = nullptr;
            if (!le)
                for (const LayoutEntry& x : rec.manifest_buffers)
                    if (x.binding == e.binding) { mle = &x; break; }
            const bool expects_buffer = le && le->kind == 0, expects_texture = le && (le->kind == 2 || le->kind == 3),
                       expects_sampler = le && le->kind == 1;
            const uint32_t type = e.resource_type;
            const bool kind_mismatch = e.resource_id != 0 && le &&
                                       ((expects_buffer && type != 0) || (expects_texture && type != 1) ||
                                        (expects_sampler && type != 2));
            BgPending pe;
            pe.binding = e.binding;
            bool have = false;
            // The descriptor entry the layout:'auto' remap matches on (`descriptorResources`): only
            // real resources are recorded; a dummy entry is never picked.
            bool rec_real = false;
            RemapResource rm;
            BgHandles rh;
            rm.binding = e.binding;
            // Its usage-scope record (storage-capable resources bound as themselves; usage_scope_model.h).
            std::optional<ResUse> ru;
            BgSnapSrc rs;
            bool remap_only_use = false;  // ru describes rh only: the group itself binds a dummy there
            auto tex_use = [&](TextureEntry& t, const GpuTextureViewDesc& v, bool one_mip, UseKind kind, uint8_t view_fmt) {
                uint8_t dim = v.dimension;
                uint32_t bm = v.base_mip_level, mc = one_mip ? 1u : v.mip_level_count;
                uint32_t bl = v.base_array_layer, lc = v.array_layer_count;
                if (dim == 1 && (t.geom.dimension == 1 || t.promoted_1d)) {  // as texture_view()
                    dim = 2;
                    bl = 0;
                    lc = 1;
                    if (t.promoted_1d || t.geom.mips == 1) { bm = 0; mc = 1; }
                }
                const ViewRange r = resolve_view_range(t.geom.dimension, t.geom.mips, t.geom.depth_or_layers, dim, bm, mc, bl, lc);
                ResUse u;
                u.res = t.texture.Get();
                u.texture = true;
                u.kind = kind;
                u.mip_base = r.mip_base;
                u.mip_count = r.mip_count;
                u.layer_base = r.layer_base;
                u.layer_count = r.layer_count;
                u.aspects = v.aspect == 1 ? 1 : v.aspect == 2 ? 2 : 3;
                ru = u;
                rs.texture = t.texture;
                rs.tex_format = wgpu_format(t.geom.format);
                rs.view_format = wgpu_format(view_fmt ? view_fmt : t.geom.format);
                rs.tex_3d = t.geom.dimension == 2;
                rs.width = t.geom.width;
                rs.height = t.geom.height;
                rs.depth = rs.tex_3d ? t.geom.depth_or_layers : 1;
                rs.view_dim = r.view_dim;
                rs.copyable = !format_is_depth(t.geom.format) && !format_is_bc(t.geom.format) && t.sample_count == 1 &&
                              !t.bc3d_fallback && !(view_fmt && format_is_depth(view_fmt));
            };
            pe.resource_id = e.resource_id;
            auto use_dummy = [&](const LayoutEntry& l) {
                const Dummy d = dummy_resource(l, h.layout_id);
                pe.dummy = true;
                pe.buffer = d.buffer;
                pe.offset = 0;
                pe.size = wgpu::kWholeSize;
                pe.sampler = d.sampler;
                pe.view = d.view;
                have = true;
            };
            if (e.resource_id == 0) {
                if (le) use_dummy(*le);
            } else if (type == 0) {
                if (const BufferEntry* bp = buffer_ids.find(buffers, e.resource_id)) {
                    const BufferEntry& b = *bp;
                    const uint64_t buf_offset = e.offset, requested = e.size;
                    const uint64_t buf_size = b.size > 0 ? b.size : 0;
                    uint32_t required_usage = 0;
                    if (expects_buffer) required_usage = le->subtype == 0 ? 0x40u : 0x80u;
                    const bool usage_mismatch = expects_buffer && required_usage && !(b.usage & required_usage);
                    uint64_t min_binding = expects_buffer && !usage_mismatch ? le->min_binding_size : 0;
                    if (mle) min_binding = mle->min_binding_size;
                    if (buf_size && buf_offset >= buf_size) {
                        if (le) use_dummy(*le);
                    } else {
                        uint64_t eff = requested;
                        if (buf_size && eff > 0 && buf_offset + eff > buf_size) eff = buf_size - buf_offset;
                        const uint64_t remaining = buf_size ? buf_size - buf_offset : 0;
                        bool undersized = false;
                        if (min_binding > 0) {
                            const uint64_t bound = eff > 0 ? eff : remaining;
                            if (buf_size && bound < min_binding) {
                                if (remaining >= min_binding) eff = min_binding;
                                else if (le) undersized = true;
                            }
                        }
                        if (undersized) {
                            use_dummy(*le);
                        } else {
                            rec_real = true;  // realResource is set even when the entry itself is a dummy
                            if (!kind_mismatch && !usage_mismatch && le && le->kind == 0)
                                rm.kind = le->subtype == 0   ? WgslBindingKind::Uniform
                                          : le->subtype == 1 ? WgslBindingKind::Storage
                                                             : WgslBindingKind::ReadOnlyStorage;
                            else
                                rm.kind = (b.usage & 0x80u) && !(b.usage & 0x40u) ? WgslBindingKind::Storage
                                                                                   : WgslBindingKind::Uniform;
                            rm.buffer_usage = b.usage;
                            rm.buffer_offset = buf_offset;
                            rm.buffer_size = eff;
                            rm.buffer_total = buf_size;
                            if (le && le->kind == 0) {
                                const auto rank = std::lower_bound(dyn_bindings.begin(), dyn_bindings.end(), e.binding);
                                if (rank != dyn_bindings.end() && *rank == e.binding) {
                                    rm.has_dynamic_offset = true;
                                    rm.dynamic_offset_index = static_cast<uint32_t>(rank - dyn_bindings.begin());
                                }
                            }
                            rh.buffer = b.buffer;
                            if (kind_mismatch || usage_mismatch) {
                                use_dummy(*le);
                            } else {
                                // Into the device's binding-size rules (binding_fit_model.h): a uniform
                                // range over 64 KiB, an unaligned storage range, ... is cut, not rejected.
                                const LayoutEntry* fe = le ? le : mle;
                                const bool storage = fe && fe->kind == 0 && fe->subtype != 0;
                                const BufferBindingFit fit = fit_buffer_binding(
                                    storage, buf_size, buf_offset, eff, min_binding,
                                    !fe || fe->kind != 0 ? 0 : storage ? max_storage_binding : max_uniform_binding, true);
                                wgpu::Buffer twin;
                                if (fit.ok && fit.padded) {
                                    // The buffer ends before the layout's minimum: a zero-padded copy of the range.
                                    twin = static_min_twin(b.buffer, buf_offset, fit.data_size, fit.size);
                                    if (twin) ++stats.explicit_min_size_twins;
                                }
                                if (!fit.ok || (fit.padded && !twin)) {
                                    ++stats.buffer_bindings_dummied;
                                    if (min_binding) ++stats.explicit_min_size_dummies;
                                    if (le) use_dummy(*le);
                                    else if (fe) {
                                        pe.buffer = dummy_resource(*fe, h.layout_id).buffer;
                                        pe.offset = 0;
                                        pe.size = wgpu::kWholeSize;
                                        have = true;
                                    }
                                } else if (twin) {
                                    pe.buffer = twin;
                                    pe.offset = 0;
                                    pe.size = fit.size;
                                    have = true;  // not a real_buffer: the usage scope sees the original only through the remap record
                                } else {
                                    if (fit.clamped) ++stats.buffer_bindings_clamped;
                                    if (fit.extended) ++stats.explicit_min_size_extended;
                                    pe.buffer = b.buffer;
                                    pe.offset = buf_offset;
                                    pe.size = fit.size > 0 ? fit.size : wgpu::kWholeSize;
                                    pe.real_buffer = true;
                                    pe.writable = le && le->kind == 0 && le->subtype == 1;
                                    if (rm.has_dynamic_offset) pe.dyn_rank = static_cast<int>(rm.dynamic_offset_index);
                                    have = true;
                                    if ((b.usage & 0x80u) && le && le->kind == 0) {
                                        ResUse u;
                                        u.res = b.buffer.Get();
                                        u.kind = le->subtype == 0   ? UseKind::Uniform
                                                 : le->subtype == 1 ? UseKind::StorageWrite
                                                                    : UseKind::StorageRead;
                                        u.offset = buf_offset;
                                        u.size = fit.size > 0 ? fit.size : (buf_size > buf_offset ? buf_size - buf_offset : 0);
                                        u.min_size = le->min_binding_size;
                                        if (le->dynamic) {
                                            const auto rank = std::lower_bound(dyn_bindings.begin(), dyn_bindings.end(), e.binding);
                                            if (rank != dyn_bindings.end() && *rank == e.binding)
                                                u.dyn_index = static_cast<int32_t>(rank - dyn_bindings.begin());
                                        }
                                        ru = u;
                                        rs.buffer = b.buffer;
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (type == 1) {
                TextureEntry* tp = texture_ids.find(textures, e.resource_id);
                GpuTextureViewDesc ev = e.view;
                const GpuTextureViewDesc* vd = &ev;
                if (tp) {
                    TextureEntry& t = *tp;
                    // The view must have the layout entry's viewDimension (Dawn: "Dimension (CubeArray) ... doesn't
                    // match the expected dimension"): a cube-array view of a BC texture meeting a 2d entry becomes a
                    // single-slice 2d view, a cube view meeting a 2d-array entry a 2d-array view, ... (cached per
                    // texture / dimension / range by texture_view).
                    // No view of the texture has the entry's dimension (a volume meeting a texture_2d entry, a cube
                    // entry over < 6 layers): the entry's dummy, so the group (and its draws) stay valid.
                    bool dim_unfixable = false;
                    if (!kind_mismatch && le && (le->kind == 2 || le->kind == 3) && !t.promoted_1d) {
                        const uint8_t entry_dim = le->kind == 3 && (le->view_dim == 4 || le->view_dim == 5) ? 3 : le->view_dim;
                        const EntryViewFit vf = fit_view_to_entry(t.geom.dimension, t.geom.depth_or_layers, ev.dimension,
                                                                  ev.base_array_layer, ev.array_layer_count, entry_dim);
                        if (vf.fit == ViewFit::Coerced) {
                            ev.dimension = vf.dim;
                            ev.base_array_layer = vf.base_layer;
                            ev.array_layer_count = vf.layer_count;
                            ++stats.view_dim_coerced;
                        } else if (vf.fit == ViewFit::Unfixable) {
                            ++stats.view_dim_unfixable;
                            dim_unfixable = true;
                            view_dim_dummied = true;
                            const uint8_t tex_vdim = t.geom.dimension == 2 ? 6
                                                     : ev.dimension ? ev.dimension
                                                     : t.geom.dimension == 0 ? 1
                                                     : t.geom.depth_or_layers > 1 ? 3 : 2;
                            const std::string kind = std::string(reflect::view_dim_name(tex_vdim)) + "->" + reflect::view_dim_name(entry_dim);
                            if (stats.view_dim_unfixable_kinds.size() < 16 || stats.view_dim_unfixable_kinds.count(kind))
                                ++stats.view_dim_unfixable_kinds[kind];
                        }
                    }
                    uint8_t tex_format = ev.format ? ev.format : t.geom.format;
                    uint8_t rec_format = 0;  // the descriptor's textureFormat (0 = unknown)
                    if (ev.format && t.bc3d_fallback && format_is_bc(ev.format)) tex_format = t.geom.format;
                    rec_format = tex_format;
                    if (!kind_mismatch && !dim_unfixable && le && le->kind == 3 && tex_format) {
                        const StorageResolution sr = resolve_storage_format(tex_format, features);
                        if (!sr.supported || !sr.storage_format) {
                            use_dummy(*le);
                        } else if (sr.linear_sibling) {
                            GpuTextureViewDesc lv = ev;
                            lv.format = sr.storage_format;
                            lv.mip_level_count = 1;
                            pe.view = texture_view(t, &lv);
                            have = static_cast<bool>(pe.view);
                            if (!have) use_dummy(*le);
                            else { rec_real = true; rec_format = sr.storage_format; rh.view = pe.view; }
                        } else {
                            GpuTextureViewDesc sv = ev;
                            sv.mip_level_count = 1;
                            pe.view = texture_view(t, ev.mip_level_count == 1 ? vd : &sv);
                            have = static_cast<bool>(pe.view);
                            if (have) { rec_real = true; rh.view = pe.view; }
                        }
                        if (have && rec_real)
                            tex_use(t, e.view, true, le->subtype == 1 ? UseKind::StorageTexRead : UseKind::StorageTexWrite,
                                    rec_format);
                    } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && tex_format &&
                               integer_sample_type_mismatch(le->subtype, tex_format)) {
                        ++stats.bind_group_sample_type_dummies;
                        st_dummies.push_back(SampleTypeDummy{e.binding, tex_format});
                        // The view is still recorded for the remap: an auto-layout group 0 binds it where the WGSL
                        // declares the slot integer, and records the hint where it does not (get_remapped).
                        pe.view = texture_view(t, vd);
                        if (pe.view) {
                            rec_real = true;
                            rh.view = pe.view;
                            if (t.usage & 0x8u) {
                                tex_use(t, e.view, false, UseKind::Sampled, tex_format);
                                remap_only_use = true;
                            }
                        }
                        use_dummy(*le);
                    } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && tex_format &&
                               unfilterable_float_mismatch(le->subtype, tex_format, features.float32_filterable)) {
                        // norm16: a float copy (norm16_twin); the dummy only when no twin can exist
                        const uint32_t nc = norm16_components(tex_format);
                        if (nc != 0 && tex_format == t.geom.format && norm16_twin(e.resource_id, t)) {
                            // ev: the view fitted to the layout entry above (the title's own range can be
                            // longer than the texture when the entry took a single slice of it)
                            const wgpu::TextureViewDescriptor vd2 =
                                twin_view_desc(t, norm_twin_format(nc), ev, "norm16 twin view");
                            pe.view = twin_view(t, static_cast<uint32_t>(kDepthReadCount), t.norm_twin.tex, vd2);
                            have = static_cast<bool>(pe.view);
                            if (have) {
                                ++stats.norm16_twin_binds;
                                desc->read_texs.push_back(e.resource_id);
                            }
                        }
                        if (!have) {
                            ++stats.bind_group_unfilterable_dummies;
                            if (nc == 0) ++stats.unfilterable_dummy_not_norm16;
                            else if (tex_format != t.geom.format) ++stats.unfilterable_dummy_view_format;
                            else ++stats.unfilterable_dummy_no_twin;
                            if (stats.bind_group_unfilterable_dummies <= 40 && std::getenv("PG6_LOG_UNFILTERABLE"))
                                std::fprintf(stderr, "unfilterable_dummy tex=%u texfmt=%u viewfmt=%u dim=%u vdim=%u mips=%u layers=%u samples=%u promoted1d=%d vmip=%u+%u vlayer=%u+%u\n",
                                             e.resource_id, (unsigned)t.geom.format, (unsigned)e.view.format, (unsigned)t.geom.dimension,
                                             (unsigned)e.view.dimension, t.geom.mips, t.geom.depth_or_layers, t.sample_count,
                                             (int)t.promoted_1d, (unsigned)e.view.base_mip_level, (unsigned)e.view.mip_level_count,
                                             (unsigned)e.view.base_array_layer, (unsigned)e.view.array_layer_count);
                            use_dummy(*le);
                        }
                    } else if (!kind_mismatch && !dim_unfixable && le && le->kind == 2 && tex_format && format_is_depth(tex_format) &&
                               pick_depth_read(le->subtype, le->multisampled, tex_format, ev.aspect,
                                               t.sample_count, t.geom.dimension, features.float32_filterable) !=
                                   DepthRead::Direct) {
                        const DepthRead dr = pick_depth_read(le->subtype, le->multisampled, tex_format, ev.aspect,
                                                             t.sample_count, t.geom.dimension, features.float32_filterable);
                        if (dr == DepthRead::StencilDirect) {
                            GpuTextureViewDesc sv = ev;
                            sv.aspect = 2;  // the stencil plane (a uint entry); Dawn rejects an all-aspect view
                            pe.view = texture_view(t, &sv);
                            have = static_cast<bool>(pe.view);
                            if (have) {
                                ++stats.depth_stencil_direct_binds;
                                desc->read_texs.push_back(e.resource_id);
                            }
                        } else if (dr != DepthRead::Dummy && depth_twin(e.resource_id, t, dr)) {
                            pe.view = depth_twin_view(t, dr, ev);
                            have = static_cast<bool>(pe.view);
                            if (have) desc->twin_texs.push_back(e.resource_id);
                        }
                        if (!have) {
                            ++stats.bind_group_depth_layout_dummies;
                            use_dummy(*le);
                        }
                    } else {
                        pe.view = texture_view(t, vd);
                        if (pe.view) {
                            rec_real = true;
                            rh.view = pe.view;
                            const bool as_dummy = kind_mismatch || dim_unfixable;
                            if (as_dummy) use_dummy(*le);
                            else have = true;
                            if (t.usage & 0x8u) {
                                tex_use(t, e.view, false, UseKind::Sampled, tex_format);
                                // bound as a dummy here: the record only serves the remap (BgHandles::tex_use)
                                remap_only_use = !(have && !as_dummy && le && le->kind == 2);
                            }
                        }
                    }
                    pe.tex_writable = !kind_mismatch && !dim_unfixable && le && le->kind == 3 && le->subtype != 1;
                    if (rec_real) {
                        if (!kind_mismatch && le && le->kind == 3) rm.kind = WgslBindingKind::StorageTexture;
                        else if (!kind_mismatch && le && le->kind == 2) rm.kind = WgslBindingKind::Texture;
                        else
                            rm.kind = (t.usage & 0x8u) && !(t.usage & 0x4u) ? WgslBindingKind::StorageTexture
                                                                             : WgslBindingKind::Texture;
                        rm.texture_usage = t.usage;
                        if (rec_format) rm.format = rec_format;
                        // textureViewDimension: the view's, with the 1d <-> 2d promotion rules, else the texture's
                        const uint8_t vdim = ev.dimension;
                        const bool actual_1d = t.geom.dimension == 0;
                        uint8_t dim;
                        if (vdim != 0) {
                            if (vdim == 1 && (t.geom.dimension == 1 || t.promoted_1d)) dim = 2;
                            else if (actual_1d && vdim != 1) dim = 1;
                            else dim = vdim;
                        } else {
                            const uint8_t base = t.geom.dimension == 0 ? 1 : t.geom.dimension == 2 ? 6 : 2;
                            dim = base == 2 && t.geom.depth_or_layers > 1 ? 3 : base;
                        }
                        rm.view_dim = dim;
                        rm.multisampled = t.sample_count > 1;
                    }
                }
            } else if (type == 2) {
                auto sit = samplers.find(e.resource_id);
                if (sit != samplers.end()) {
                    rec_real = true;
                    rm.kind = WgslBindingKind::Sampler;
                    rm.comparison = comparison_samplers.count(e.resource_id) != 0;
                    rh.sampler = sit->second;
                    if (kind_mismatch) {
                        use_dummy(*le);
                    } else {
                        pe.sampler = sit->second;
                        have = true;
                    }
                }
            }
            if (!have)
                return fail("bind group " + std::to_string(h.id) + ": binding " + std::to_string(e.binding) +
                            " resource " + std::to_string(e.resource_id) + " unavailable");
            if (rec_real) {
                if (ru && ru->texture && rh.view) {
                    rh.tex_use = *ru;
                    rh.tex_src = rs;
                }
                desc->model.push_back(rm);
                desc->handles.push_back(std::move(rh));
            }
            if (remap_only_use) ru.reset();
            if (ru) {
                ru->entry = static_cast<uint32_t>(entries.size());
                uses.add(*ru);
                use_src.push_back(std::move(rs));
            }
            entries.push_back(std::move(pe));
        }
        std::vector<wgpu::BindGroupEntry> wes(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            wes[i].binding = entries[i].binding;
            wes[i].buffer = entries[i].buffer;
            wes[i].offset = entries[i].offset;
            wes[i].size = entries[i].size;
            wes[i].sampler = entries[i].sampler;
            wes[i].textureView = entries[i].view;
        }
        wgpu::BindGroupDescriptor bd{};
        bd.layout = rec.layout;
        bd.entryCount = wes.size();
        bd.entries = wes.data();
        if (rec.over_limits) bind_groups[h.id] = nullptr;  // recorded (desc) for the remap only
        else {
            const uint64_t dawn0 = now_ns();
            wgpu::BindGroup created = device.CreateBindGroup(&bd);
            stats.bind_group_dawn_ns += now_ns() - dawn0;
            bind_groups[h.id] = std::move(created);
            std::vector<uint8_t>& tex_w = bg_scratch.tex_w;
            tex_w.assign(entries.size(), 0);
            for (size_t i = 0; i < entries.size(); ++i) tex_w[i] = entries[i].tex_writable ? 1 : 0;
            // The usage record below keeps the entries too: a copy for it, else they move into the registry.
            const bool keep_wes = !uses.uses.empty();
            std::vector<std::pair<uint32_t, uint32_t>> dummies;
            if (!options.dump_inputs.empty())
                for (const BgPending& pe : entries)
                    if (pe.dummy) dummies.emplace_back(pe.binding, pe.resource_id);
            register_bg_info(bind_groups[h.id], rec.layout, keep_wes ? wes : std::move(wes), [&](size_t i, BgBufInfo& bi) {
                if (!entries[i].real_buffer) return false;
                bi.writable = entries[i].writable;
                bi.dyn_rank = entries[i].dyn_rank;
                return true;
            }, tex_w, std::move(dummies));
        }
        bg_descs[h.id] = std::move(desc);
        if (view_dim_dummied) view_dim_dummy_bg_ids.insert(h.id);
        else view_dim_dummy_bg_ids.erase(h.id);
        if (!st_dummies.empty())
            sample_type_dummy_bgs[h.id] = std::make_shared<const std::vector<SampleTypeDummy>>(std::move(st_dummies));
        else
            sample_type_dummy_bgs.erase(h.id);
        if (!uses.uses.empty() && !rec.over_limits) {
            auto u = std::make_shared<BgUsage>();
            u->m = std::move(uses);
            u->src = std::move(use_src);
            u->layout = rec.layout;
            u->entries = std::move(wes);
            bg_usage[h.id] = std::move(u);
        } else {
            bg_usage.erase(h.id);
        }
        compute_bind_groups.erase(h.id);  // a v2 group of the same id is not a v1 compute group
        BgTrack& tr = bg_track[h.id];
        tr.last_use = stats.present_packets;
        tr.layout = h.layout_id;
        bg_evicted.erase(h.id);  // created again under the same id
        ++stats.bind_groups;
        return true;
    }

    // ---- bind group budget ----
    //
    // Titles leak bind groups: the stream creates groups it never destroys (one per texture copy, per-list
    // caches of every command list), and a std-pack boot reached ~530k live Dawn bind groups at ~150 s, where
    // Dawn's D3D12 backend failed CreateDescriptorHeap with E_OUTOFMEMORY (with VRAM and commit to spare) and
    // the device was lost. Above the budget, the groups not bound for a few frames lose their Dawn object;
    // the id stays valid and the group is created again from its journaled CreateBindGroup2 packet when the
    // stream binds it (the resources are looked up by id again, like the first time).
    struct BgTrack {
        uint64_t last_use = 0;  // present count at the last create / bind
        uint32_t layout = 0;
    };
    std::unordered_map<uint32_t, BgTrack> bg_track;  // v2 groups (live or evicted)
    std::unordered_set<uint32_t> bg_evicted;          // ids whose Dawn group was dropped for the budget
    size_t bind_group_budget = [] {
        const char* v = std::getenv("PG6_BIND_GROUP_BUDGET");
        return v && *v ? static_cast<size_t>(std::strtoull(v, nullptr, 10)) : size_t{131072};
    }();

    // The live journaled CreateBindGroup2 packet of `id` (null: none, the group cannot be rebuilt).
    const JournalEntry* journaled_bind_group(uint32_t id) const {
        auto it = journal_by_id.find(id);
        if (it == journal_by_id.end()) return nullptr;
        for (auto r = it->second.rbegin(); r != it->second.rend(); ++r) {
            const JournalEntry& e = journal[*r];
            if (e.live && e.opcode == static_cast<uint16_t>(GpuOpcode::CreateBindGroup2)) return &e;
        }
        return nullptr;
    }

    // Between frames (pass_cmds empty): drops the Dawn objects of the least recently bound groups until the
    // live count is 3/4 of the budget. Groups bound in the last 2 frames, or without a journaled packet, stay.
    void enforce_bind_group_budget() {
        if (bind_group_budget == 0 || bind_groups.size() <= bind_group_budget || !pass_cmds.empty()) return;
        journal_fence();  // journaled_bind_group reads the journal
        std::vector<std::pair<uint64_t, uint32_t>> cand;
        cand.reserve(bind_groups.size());
        for (const auto& [id, tr] : bg_track)
            if (tr.last_use + 2 < stats.present_packets && bind_groups.count(id) && journaled_bind_group(id))
                cand.push_back({tr.last_use, id});
        const size_t target = bind_group_budget - bind_group_budget / 4;
        const size_t want = bind_groups.size() > target ? bind_groups.size() - target : 0;
        if (cand.size() > want)
            std::nth_element(cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(want), cand.end());
        const size_t n = std::min(want, cand.size());
        for (size_t i = 0; i < n; ++i) {
            const uint32_t id = cand[i].second;
            auto it = bind_groups.find(id);
            retired_bg.add(it->second);
            bind_groups.erase(it);
            bg_descs.erase(id);
            bg_usage.erase(id);
            bg_evicted.insert(id);
        }
        stats.bind_groups_evicted += n;
        ++stats.bind_group_budget_passes;
    }

    // The layouts with the most v2 bind groups (live + evicted), with the entry kinds of each (b buffer,
    // s sampler, t texture, w storage texture): tells which stream path leaks groups.
    std::string bind_groups_by_layout_json() const {
        std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> by;  // layout -> live, evicted
        for (const auto& [id, tr] : bg_track) {
            auto& c = by[tr.layout];
            if (bg_evicted.count(id)) ++c.second;
            else ++c.first;
        }
        std::vector<std::pair<uint64_t, uint32_t>> order;
        for (const auto& [l, c] : by) order.push_back({c.first + c.second, l});
        std::sort(order.begin(), order.end(), std::greater<>());
        std::string j = "[";
        for (size_t i = 0; i < order.size() && i < 8; ++i) {
            const uint32_t l = order[i].second;
            std::string kinds;
            if (auto it = bgls.find(l); it != bgls.end())
                for (const LayoutEntry& e : it->second.entries) kinds += "bstw"[e.kind & 3];
            if (i) j += ", ";
            j += "{\"layout\": " + std::to_string(l) + ", \"live\": " + std::to_string(by[l].first) +
                 ", \"evicted\": " + std::to_string(by[l].second) + ", \"entries\": \"" + kinds + "\"}";
        }
        return j + "]";
    }

    // An evicted group the stream binds again: rebuilt from its journaled packet. False: it cannot be.
    bool recreate_bind_group(uint32_t id) {
        if (!bg_evicted.erase(id)) return false;
        journal_fence();
        const JournalEntry* e = journaled_bind_group(id);
        if (!e) return false;
        const std::vector<uint8_t> payload = e->payload;  // create_bind_group2 must not see the journal move
        Packet p;
        p.opcode = e->opcode;
        p.flags = e->flags;
        p.payload_bytes = static_cast<uint32_t>(payload.size());
        p.payload = payload.data();
        bool ok = true;
        // In a validation scope, like its first creation: a group Dawn rejects is tracked and never encoded.
        const bool valid = created_valid([&] { ok = create_bind_group2(p); });
        note_bind_group_validity(id, valid);
        if (ok) ++stats.bind_groups_recreated;
        else ++stats.bind_groups_recreate_failed;
        return ok && bind_groups.count(id) != 0;
    }

    bool set_bind_group2(const Packet& p) {
        if (p.payload_bytes < sizeof(GpuSetBindGroup2Payload)) return false;
        const auto h = read_payload<GpuSetBindGroup2Payload>(p);
        if (uint64_t{16} + uint64_t{h.dynamic_offset_count} * 4 > p.payload_bytes) return false;
        auto it = bind_groups.find(h.bind_group_id);
        if (it == bind_groups.end() && bg_evicted.count(h.bind_group_id) && recreate_bind_group(h.bind_group_id))
            it = bind_groups.find(h.bind_group_id);
        if (it == bind_groups.end()) return fail("unknown bind group " + std::to_string(h.bind_group_id));
        if (auto tit = bg_track.find(h.bind_group_id); tit != bg_track.end()) tit->second.last_use = stats.present_packets;
        SetBindGroup2Cmd c;
        c.group = h.group_index;
        c.bind_group = it->second;
        c.bind_group_id = h.bind_group_id;
        c.invalid = invalid_bind_group_ids.count(h.bind_group_id) != 0;
        c.view_dim_dummy = view_dim_dummy_bg_ids.count(h.bind_group_id) != 0;
        if (!sample_type_dummy_bgs.empty())
            if (auto sit = sample_type_dummy_bgs.find(h.bind_group_id); sit != sample_type_dummy_bgs.end())
                c.sample_type_dummies = sit->second;
        if (auto dit = bg_descs.find(h.bind_group_id); dit != bg_descs.end()) c.desc = dit->second;
        if (auto uit = bg_usage.find(h.bind_group_id); uit != bg_usage.end()) c.usage = uit->second;
        for (uint32_t i = 0; i < h.dynamic_offset_count; ++i) c.offsets.push_back(read_payload<uint32_t>(p, 16 + size_t{i} * 4));
        pass_cmds.emplace_back(std::move(c));
        return true;
    }

    // ---- BeginRenderPass (render_state_packets.js _beginRenderPass) ----

    // _textureAttachmentSize
    AttachmentSize texture_attachment_size(const TextureEntry& t, const GpuTextureViewDesc& v) {
        return mip_size(AttachmentSize{t.geom.width, t.geom.height}, v.base_mip_level);
    }

    bool begin_render_pass(const Packet& p) {
        const auto plan = decode_begin_render_pass(p);
        if (!plan) return false;
        BeginPassCmd cmd;
        cmd.color_count = plan->color_count;
        for (uint32_t i = 0; i < plan->color_count; ++i) {
            const ColorAttachmentPlan& c = plan->colors[i];
            if (c.texture_id == 0) continue;
            ColorAtt& a = cmd.colors[i];
            a.texture_id = c.texture_id;
            a.load = c.load;
            a.store = c.store;
            a.clear = c.clear;
            if (c.texture_id == kGpuSwapchainTextureId) {
                a.swapchain = true;
                if (c.view.format != 0) set_swapchain_format(c.view.format);  // #709
                continue;
            }
            auto it = textures.find(c.texture_id);
            if (it == textures.end()) {
                ++stats.render_pass_missing_texture;
                return fail("render pass: unknown texture " + std::to_string(c.texture_id));
            }
            a.base_mip = c.view.base_mip_level;
            a.base_layer = c.view.base_array_layer;
            a.view = texture_view(it->second, &c.view);
            if (!a.view) {
                ++stats.render_pass_missing_texture;
                return fail("render pass: texture " + std::to_string(c.texture_id) + " createView failed");
            }
            a.size = texture_attachment_size(it->second, c.view);
            a.fmt = c.view.format != 0 ? c.view.format : it->second.geom.format;
            a.samples = it->second.sample_count;
        }
        if (plan->has_depth_stencil) {
            const GpuRenderPassDepthStencilAttachment& d = plan->depth_stencil;
            auto it = d.texture_id == kGpuSwapchainTextureId ? textures.end() : textures.find(d.texture_id);
            if (it == textures.end()) {
                ++stats.render_pass_missing_texture;
                return fail("render pass: unknown texture " + std::to_string(d.texture_id));
            }
            cmd.has_ds = true;
            cmd.ds = d;
            cmd.ds_view = texture_view(it->second, &d.view);
            if (!cmd.ds_view) {
                ++stats.render_pass_missing_texture;
                return fail("render pass: depth texture createView failed");
            }
            cmd.ds_size = texture_attachment_size(it->second, d.view);
            cmd.ds_fmt = d.view.format != 0 ? d.view.format : it->second.geom.format;
            cmd.ds_samples = it->second.sample_count;
        }
        pass_cmds.emplace_back(std::make_unique<const BeginPassCmd>(std::move(cmd)));
        return true;
    }

    // ---- Present (wgpu_worker.js _flushPresent) ----

    struct FrameTarget {
        wgpu::Texture texture;
        wgpu::TextureView view;  // what the stream renders into (the canvas, or the intermediate texture)
        wgpu::TextureView canvas_view;  // the canvas the frame is presented to
        wgpu::Texture canvas_texture;   // its texture (the probe reads it back); empty headless
        bool blit = false;  // view is the intermediate texture: Present blits it into canvas_view
        bool written = false;  // the render target starts each frame as transparent black
    };

    // The canvas texture of the current frame: kept across an early read-back flush, released by Present.
    std::optional<FrameTarget> frame_target;
    bool acquire_target() {
        if (frame_target) return true;
        FrameTarget t;
        if (!acquire(&t)) return false;
        frame_target = std::move(t);
        return true;
    }

    bool acquire(FrameTarget* t) {
        if (!acquire_canvas(t)) return false;
        t->blit = blit_active();
        if (t->blit) {
            ensure_intermediate();
            t->texture = intermediate;
            t->view = intermediate_view;
        } else {
            t->view = t->canvas_view;
        }
        return true;
    }

    bool acquire_canvas(FrameTarget* t) {
        if (!surface) {
            t->texture = offscreen;
            t->canvas_texture = offscreen;
            t->canvas_view = offscreen.CreateView();
            return true;
        }
        uint32_t w = 0, h = 0;
        window->client_size(&w, &h);
        const SurfacePlan plan = surface_state.plan(w, h);
        if (plan == SurfacePlan::SkipMinimized) {
            ++stats.surface_minimized_skips;  // the frame is dropped; the surface keeps its configuration
            return false;
        }
        if (plan == SurfacePlan::Configure || !surface_configured) configure_surface(w, h);
        for (int attempt = 0; attempt < 2; ++attempt) {
            wgpu::SurfaceTexture st;
            surface.GetCurrentTexture(&st);
            AcquireStatus as = AcquireStatus::Error;
            switch (st.status) {
                case wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal: as = AcquireStatus::Optimal; break;
                case wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal: as = AcquireStatus::Suboptimal; break;
                case wgpu::SurfaceGetCurrentTextureStatus::Timeout: as = AcquireStatus::Timeout; break;
                case wgpu::SurfaceGetCurrentTextureStatus::Outdated: as = AcquireStatus::Outdated; break;
                case wgpu::SurfaceGetCurrentTextureStatus::Lost: as = AcquireStatus::Lost; break;
                case wgpu::SurfaceGetCurrentTextureStatus::Error: as = AcquireStatus::Error; break;
                default: as = AcquireStatus::Error; break;
            }
            switch (surface_state.on_acquire(as, attempt)) {
                case AcquireNext::Use:
                    t->texture = st.texture;
                    t->canvas_texture = st.texture;
                    t->canvas_view = st.texture.CreateView();
                    return true;
                case AcquireNext::Reconfigure:
                    ++stats.surface_acquire_retries;
                    window->client_size(&w, &h);  // the size may have changed since the plan
                    if (w == 0 || h == 0) {
                        ++stats.surface_minimized_skips;
                        return false;
                    }
                    configure_surface(w, h);
                    break;
                case AcquireNext::Drop:
                case AcquireNext::Fatal:
                    return false;
            }
        }
        return false;
    }

    // A swapchain color attachment. A 'load' of the canvas before anything was drawn this frame
    // reads transparent black (a fresh canvas texture), so it becomes a clear to 0 here.
    wgpu::RenderPassColorAttachment swapchain_attachment(FrameTarget& t, LoadOp load, StoreOp store,
                                                         const ClearValue& clear) {
        wgpu::RenderPassColorAttachment a{};
        a.view = t.view;
        if (load == LoadOp::Clear) {
            a.loadOp = wgpu::LoadOp::Clear;
            a.clearValue = {clear.r, clear.g, clear.b, clear.a};
        } else if (!t.written) {
            a.loadOp = wgpu::LoadOp::Clear;
            a.clearValue = {0, 0, 0, 0};
        } else {
            a.loadOp = wgpu::LoadOp::Load;
        }
        a.storeOp = store == StoreOp::Discard ? wgpu::StoreOp::Discard : wgpu::StoreOp::Store;
        t.written = true;
        return a;
    }

    // The encode-time state of _flushPresent (`_presentState`) plus _preparePassCommandsForFlush.
    struct Encoder {
        Impl& s;
        FrameTarget& target;
        wgpu::CommandEncoder enc;
        wgpu::RenderPassEncoder rpass;
        wgpu::ComputePassEncoder cpass;
        bool render_pass_opened = false;
        bool explicit_pass = false;       // the active render pass came from BeginRenderPass
        std::optional<AttachmentSize> explicit_size;
        // Color attachments of another size than the pass's depth attachment render through proxies
        // (plan_attachment_proxies): each proxy's shared region goes back to the title's texture when the pass
        // ends (and in again when a copy ended it in between). render_area: the scissor limit (the intersection).
        struct AttachmentProxy {
            wgpu::Texture proxy, real;
            uint32_t mip = 0, layer = 0, w = 0, h = 0;
            bool store = true;
        };
        std::vector<AttachmentProxy> proxies;
        bool proxy_reload = false;
        std::optional<AttachmentSize> render_area;
        void proxy_copy(const AttachmentProxy& p, bool out) {
            wgpu::TexelCopyTextureInfo real{};
            real.texture = p.real;
            real.mipLevel = p.mip;
            real.origin = {0, 0, p.layer};
            wgpu::TexelCopyTextureInfo prox{};
            prox.texture = p.proxy;
            const wgpu::Extent3D size{p.w, p.h, 1};
            if (out) enc.CopyTextureToTexture(&prox, &real, &size);
            else enc.CopyTextureToTexture(&real, &prox, &size);
        }
        void proxies_out() {
            for (const AttachmentProxy& p : proxies)
                if (p.store) proxy_copy(p, true);
        }
        bool group0_bound = false;
        uint8_t bound_groups = 0;  // groups the active pass bound (bit = group): fitted dummies skip them
        // Groups whose last SetBindGroup named an invalid bind group (bit = group): not encoded, and every
        // draw / dispatch is skipped until the slot is set to a valid group or the pass ends.
        uint32_t invalid_binds = 0;
        uint32_t view_dim_binds = 0;  // groups set to a group with a view-dimension dummy (bit = group)
        // Groups set to a group with sample-type dummies (bit = group < 8) and those entries.
        uint32_t sample_type_binds = 0;
        std::array<std::shared_ptr<const std::vector<SampleTypeDummy>>, 8> sample_type_groups;
        // The stream's own bind groups 1..3 of the active pass, to restore after a padded pipeline's
        // draw bound its padding over them (`overridden`).
        struct StreamGroup {
            wgpu::BindGroup group;
            std::vector<uint32_t> offsets;
            std::shared_ptr<const BgUsage> usage;
        };
        // Lazy bind groups (usage_scope_model.h): SetBindGroup is recorded here and encoded at the next draw /
        // dispatch (flush_binds), after the usage-scope check that may split the pass or bind snapshots.
        static constexpr uint32_t kBindSlots = 8;
        std::array<StreamGroup, kBindSlots> want;
        uint8_t want_mask = 0;
        uint8_t dirty_binds = 0;   // groups to (re)encode at the next flush
        uint8_t subst_applied = 0;  // groups whose encoded group is a snapshot substitute
        uint8_t drop_applied = 0;   // ... of them: with dummies for bindings the pipeline does not reference
        bool snap_volatile = false;  // a snapshot bound now must be retaken before the next draw / dispatch
        // Buffer snapshots kept for reuse (this encoder only): a snapshot of a range stays valid until a draw /
        // dispatch binds a writable range overlapping it.
        struct WriteRange {
            uint64_t off, end, seq;
        };
        struct SnapEntry {
            const void* buf;
            uint64_t off, size, seq;
            wgpu::Buffer snap;
        };
        std::unordered_map<const void*, std::vector<WriteRange>> buf_writes;
        uint64_t write_seq = 0;
        std::vector<SnapEntry> snap_cache;
        uint64_t snap_cache_bytes = 0;
        const uint64_t serial;  // tells encoders apart for refresh_depth_twins' look-ahead cache
        Encoder(Impl& impl, FrameTarget& t, wgpu::CommandEncoder ce)
            : s(impl), target(t), enc(std::move(ce)), serial(++impl.encoder_serial) {}
        Encoder(const Encoder&) = delete;
        Encoder& operator=(const Encoder&) = delete;
        ~Encoder() { release_snaps(); }
        void release_snaps() {
            for (SnapEntry& se : snap_cache) s.snap_free.push_back(std::move(se.snap));
            snap_cache.clear();
            snap_cache_bytes = 0;
        }
        // The cached snapshot of [off, off + size) of buf, when nothing wrote it since.
        wgpu::Buffer snap_lookup(const void* buf, uint64_t off, uint64_t size) const {
            for (const SnapEntry& se : snap_cache) {
                if (se.buf != buf || se.off != off || se.size != size) continue;
                auto it = buf_writes.find(buf);
                if (it != buf_writes.end())
                    for (const WriteRange& w : it->second)
                        if (w.seq > se.seq && w.off < off + size && off < w.end) return nullptr;
                return se.snap;
            }
            return nullptr;
        }
        void note_write(const void* buf, uint64_t off, uint64_t size) {
            std::vector<WriteRange>& v = buf_writes[buf];
            const uint64_t end = size ? off + size : UINT64_MAX;
            ++write_seq;
            for (WriteRange& w : v)  // the same range again: refresh it
                if (w.off == off && w.end == end) {
                    w.seq = write_seq;
                    return;
                }
            if (v.size() >= 32) {  // collapse: one range covering all, newest seq
                uint64_t lo = off, hi = end;
                for (const WriteRange& w : v) {
                    lo = std::min(lo, w.off);
                    hi = std::max(hi, w.end);
                }
                v.assign(1, WriteRange{lo, hi, write_seq});
                return;
            }
            v.push_back(WriteRange{off, end, write_seq});
        }
        UsageScope scope;            // render: the uses encoded in the current pass segment
        // The uses of each encoded group (by use index) that a substitute binds in place of the original
        // (snapshot, unreferenced dummy), and the entries the compute aliasing pass rebuilt (with alias_replaced):
        // what is left is what Dawn sees at the draw / dispatch (scope_violation).
        std::array<std::vector<uint32_t>, kBindSlots> repl;
        std::vector<std::pair<uint32_t, size_t>> alias_swapped;  // (group, entry)
        uint64_t snap_budget_used = 0;  // small snapshot bytes copied in this encoder (usage_snapshot_budget)
        // What a continuation of a split pass replays: the attachments with load ops, and the pass state.
        std::array<wgpu::RenderPassColorAttachment, kGpuMaxColorAttachments> cont_colors{};
        uint32_t cont_color_count = 0;
        wgpu::RenderPassDepthStencilAttachment cont_ds{};
        bool cont_has_ds = false;
        bool cont_discards = false;  // an attachment of the pass stores Discard (a split loses its contents)
        wgpu::RenderPipeline cur_rpipe;
        wgpu::ComputePipeline cur_cpipe;
        struct VertexBinding {
            wgpu::Buffer buffer;
            uint64_t offset = 0;
        };
        std::array<VertexBinding, 16> vbs{};
        wgpu::Buffer ib;
        wgpu::IndexFormat ib_format = wgpu::IndexFormat::Uint16;
        uint64_t ib_offset = 0;
        std::optional<std::array<float, 6>> viewport;
        std::optional<std::array<uint32_t, 4>> scissor;
        std::optional<wgpu::Color> blend;
        std::optional<uint32_t> stencil_ref;

        // Per-pass Dawn state diff tracker (zero heap allocations, #2268): compares exact Dawn C
        // handles and parameters to elide redundant Set* calls within the active pass only.
        static constexpr uint32_t kTrackedBindGroups = 4;
        static constexpr uint32_t kTrackedDynamicOffsets = 16;
        static constexpr uint32_t kTrackedVertexBuffers = 8;

        struct BoundGroup {
            WGPUBindGroup handle = nullptr;
            uint32_t offset_count = 0;
            uint32_t offsets[kTrackedDynamicOffsets]{};
            bool valid = false;
        };
        struct BoundVb {
            WGPUBuffer handle = nullptr;
            uint64_t offset = 0;
            uint64_t size = 0;
            bool valid = false;
        };
        struct BoundIb {
            WGPUBuffer handle = nullptr;
            wgpu::IndexFormat format = wgpu::IndexFormat::Undefined;
            uint64_t offset = 0;
            uint64_t size = 0;
            bool valid = false;
        };
        struct BoundViewport {
            float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f, min_d = 0.0f, max_d = 0.0f;
            bool valid = false;
        };
        struct BoundScissor {
            uint32_t x = 0, y = 0, w = 0, h = 0;
            bool valid = false;
        };
        struct BoundStencilRef {
            uint32_t ref = 0;
            bool valid = false;
        };
        struct BoundBlendConst {
            double r = 0.0, g = 0.0, b = 0.0, a = 0.0;
            bool valid = false;
        };

        WGPURenderPipeline bound_render_pipe = nullptr;
        BoundGroup bound_render_groups[kTrackedBindGroups]{};
        BoundVb bound_vbs[kTrackedVertexBuffers]{};
        BoundIb bound_ib{};
        BoundViewport bound_viewport{};
        BoundScissor bound_scissor{};
        BoundStencilRef bound_stencil_ref{};
        BoundBlendConst bound_blend_const{};

        WGPUComputePipeline bound_compute_pipe = nullptr;
        BoundGroup bound_compute_groups[kTrackedBindGroups]{};

        void reset_render_pass_state() {
            bound_render_pipe = nullptr;
            for (BoundGroup& g : bound_render_groups) g = BoundGroup{};
            for (BoundVb& vb : bound_vbs) vb = BoundVb{};
            bound_ib = BoundIb{};
            bound_viewport = BoundViewport{};
            bound_scissor = BoundScissor{};
            bound_stencil_ref = BoundStencilRef{};
            bound_blend_const = BoundBlendConst{};
        }
        void reset_compute_pass_state() {
            bound_compute_pipe = nullptr;
            for (BoundGroup& g : bound_compute_groups) g = BoundGroup{};
        }

        static bool float_bits_eq(float a, float b) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &a, sizeof ba);
            std::memcpy(&bb, &b, sizeof bb);
            return ba == bb;
        }
        static bool double_bits_eq(double a, double b) {
            uint64_t ba = 0, bb = 0;
            std::memcpy(&ba, &a, sizeof ba);
            std::memcpy(&bb, &b, sizeof bb);
            return ba == bb;
        }
        static bool bind_group_matches(const BoundGroup& cur, WGPUBindGroup h, size_t offset_count,
                                       const uint32_t* offsets) {
            if (!cur.valid || cur.handle != h || static_cast<size_t>(cur.offset_count) != offset_count) return false;
            for (size_t i = 0; i < offset_count; ++i) {
                if (cur.offsets[i] != offsets[i]) return false;
            }
            return true;
        }
        static void record_bind_group(BoundGroup& cur, WGPUBindGroup h, size_t offset_count, const uint32_t* offsets) {
            if (offset_count > kTrackedDynamicOffsets || (offset_count > 0 && offsets == nullptr)) {
                cur = BoundGroup{};
                return;
            }
            cur.handle = h;
            cur.offset_count = static_cast<uint32_t>(offset_count);
            if (offset_count > 0) std::memcpy(cur.offsets, offsets, offset_count * sizeof(uint32_t));
            cur.valid = true;
        }

        void set_render_pipeline(const wgpu::RenderPipeline& pipe) {
            const WGPURenderPipeline h = pipe.Get();
            if (h != nullptr && bound_render_pipe == h) {
                ++s.stats.redundant_state_calls_skipped;
                return;
            }
            rpass.SetPipeline(pipe);
            bound_render_pipe = h;
        }
        void set_render_bind_group(uint32_t group_index, const wgpu::BindGroup& group, size_t offset_count,
                                   const uint32_t* offsets) {
            const WGPUBindGroup h = group.Get();
            if (group_index < kTrackedBindGroups) {
                BoundGroup& cur = bound_render_groups[group_index];
                if (offset_count <= kTrackedDynamicOffsets && (offset_count == 0 || offsets != nullptr) &&
                    bind_group_matches(cur, h, offset_count, offsets)) {
                    ++s.stats.redundant_state_calls_skipped;
                    return;
                }
                rpass.SetBindGroup(group_index, group, offset_count, offsets);
                record_bind_group(cur, h, offset_count, offsets);
                return;
            }
            rpass.SetBindGroup(group_index, group, offset_count, offsets);
        }
        void set_vertex_buffer(uint32_t slot, const wgpu::Buffer& buffer, uint64_t offset, uint64_t size) {
            const WGPUBuffer h = buffer.Get();
            if (slot < kTrackedVertexBuffers) {
                BoundVb& cur = bound_vbs[slot];
                if (cur.valid && cur.handle == h && cur.offset == offset && cur.size == size) {
                    ++s.stats.redundant_state_calls_skipped;
                    return;
                }
                rpass.SetVertexBuffer(slot, buffer, offset, size);
                cur = BoundVb{h, offset, size, true};
                return;
            }
            rpass.SetVertexBuffer(slot, buffer, offset, size);
        }
        void set_index_buffer(const wgpu::Buffer& buffer, wgpu::IndexFormat format, uint64_t offset, uint64_t size) {
            const WGPUBuffer h = buffer.Get();
            if (bound_ib.valid && bound_ib.handle == h && bound_ib.format == format && bound_ib.offset == offset &&
                bound_ib.size == size) {
                ++s.stats.redundant_state_calls_skipped;
                return;
            }
            rpass.SetIndexBuffer(buffer, format, offset, size);
            bound_ib = BoundIb{h, format, offset, size, true};
        }
        void set_viewport(float x, float y, float w, float h, float min_d, float max_d) {
            if (bound_viewport.valid && float_bits_eq(bound_viewport.x, x) && float_bits_eq(bound_viewport.y, y) &&
                float_bits_eq(bound_viewport.w, w) && float_bits_eq(bound_viewport.h, h) &&
                float_bits_eq(bound_viewport.min_d, min_d) && float_bits_eq(bound_viewport.max_d, max_d)) {
                ++s.stats.redundant_state_calls_skipped;
                return;
            }
            rpass.SetViewport(x, y, w, h, min_d, max_d);
            bound_viewport = BoundViewport{x, y, w, h, min_d, max_d, true};
        }
        void set_scissor_rect(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
            if (bound_scissor.valid && bound_scissor.x == x && bound_scissor.y == y && bound_scissor.w == w &&
                bound_scissor.h == h) {
                ++s.stats.redundant_state_calls_skipped;
                return;
            }
            rpass.SetScissorRect(x, y, w, h);
            bound_scissor = BoundScissor{x, y, w, h, true};
        }
        void set_stencil_reference(uint32_t ref) {
            if (bound_stencil_ref.valid && bound_stencil_ref.ref == ref) {
                ++s.stats.redundant_state_calls_skipped;
                return;
            }
            rpass.SetStencilReference(ref);
            bound_stencil_ref = BoundStencilRef{ref, true};
        }
        void set_blend_constant(const wgpu::Color& color) {
            if (bound_blend_const.valid && double_bits_eq(bound_blend_const.r, color.r) &&
                double_bits_eq(bound_blend_const.g, color.g) && double_bits_eq(bound_blend_const.b, color.b) &&
                double_bits_eq(bound_blend_const.a, color.a)) {
                ++s.stats.redundant_state_calls_skipped;
                return;
            }
            rpass.SetBlendConstant(&color);
            bound_blend_const = BoundBlendConst{color.r, color.g, color.b, color.a, true};
        }
        void set_compute_pipeline(const wgpu::ComputePipeline& pipe) {
            const WGPUComputePipeline h = pipe.Get();
            if (h != nullptr && bound_compute_pipe == h) {
                ++s.stats.redundant_state_calls_skipped;
                return;
            }
            cpass.SetPipeline(pipe);
            bound_compute_pipe = h;
        }
        void set_compute_bind_group(uint32_t group_index, const wgpu::BindGroup& group, size_t offset_count,
                                    const uint32_t* offsets) {
            const WGPUBindGroup h = group.Get();
            if (group_index < kTrackedBindGroups) {
                BoundGroup& cur = bound_compute_groups[group_index];
                if (offset_count <= kTrackedDynamicOffsets && (offset_count == 0 || offsets != nullptr) &&
                    bind_group_matches(cur, h, offset_count, offsets)) {
                    ++s.stats.redundant_state_calls_skipped;
                    return;
                }
                cpass.SetBindGroup(group_index, group, offset_count, offsets);
                record_bind_group(cur, h, offset_count, offsets);
                return;
            }
            cpass.SetBindGroup(group_index, group, offset_count, offsets);
        }

        void bind(uint32_t g, const wgpu::BindGroup& group, const std::vector<uint32_t>& offsets,
                  std::shared_ptr<const BgUsage> usage) {
            if (g >= kBindSlots) {  // outside the tracked slots: encoded right away
                if (rpass) set_render_bind_group(g, group, offsets.size(), offsets.data());
                else if (cpass) set_compute_bind_group(g, group, offsets.size(), offsets.data());
                return;
            }
            const uint8_t bit = static_cast<uint8_t>(1u << g);
            StreamGroup& w = want[g];
            w.group = group;
            w.offsets.assign(offsets.begin(), offsets.end());  // keeps the slot's capacity
            w.usage = std::move(usage);
            want_mask |= bit;
            dirty_binds |= bit;
        }
        // flush_binds_impl / compute_scope_blocked scratch, reused across draws and dispatches.
        std::vector<BoundUses> flush_bound;
        std::vector<std::vector<uint8_t>> flush_snapped;
        std::array<std::vector<uint32_t>, kBindSlots> flush_drops, flush_subst_dyn;
        std::array<BgUses, kBindSlots> flush_masked;
        // The continuation of a render pass: every attachment loads what the earlier segment stored.
        void set_continuation(const wgpu::RenderPassColorAttachment* colors, uint32_t count,
                              const wgpu::RenderPassDepthStencilAttachment* ds) {
            cont_color_count = std::min<uint32_t>(count, kGpuMaxColorAttachments);
            cont_discards = false;
            for (uint32_t i = 0; i < cont_color_count; ++i) {
                cont_colors[i] = colors[i];
                if (!cont_colors[i].view) continue;
                cont_colors[i].loadOp = wgpu::LoadOp::Load;
                if (colors[i].storeOp == wgpu::StoreOp::Discard) cont_discards = true;
            }
            cont_has_ds = ds != nullptr;
            if (ds) {
                cont_ds = *ds;
                if (cont_ds.depthLoadOp != wgpu::LoadOp::Undefined) cont_ds.depthLoadOp = wgpu::LoadOp::Load;
                if (cont_ds.stencilLoadOp != wgpu::LoadOp::Undefined) cont_ds.stencilLoadOp = wgpu::LoadOp::Load;
                if (ds->depthStoreOp == wgpu::StoreOp::Discard || ds->stencilStoreOp == wgpu::StoreOp::Discard)
                    cont_discards = true;
            }
        }
        // A split: the active pass ends here (its commands become their own command buffer with split_passes).
        void end_segment() {
            seg_close();
            occ_seg_close();
            const bool was_compute = static_cast<bool>(cpass);
            const uint64_t key = pass_key;
            if (rpass) { rpass.End(); rpass = nullptr; }
            if (cpass) { cpass.End(); cpass = nullptr; }
            reset_render_pass_state();
            reset_compute_pass_state();
            note_pass_timing(false, 0);
            s.breadcrumb_pass_end(was_compute, key);
            cut();
            if (!input_caps.empty()) s.inputs_copy(*this);
            dirty_binds = want_mask;
            subst_applied = drop_applied = 0;
            scope.clear();
        }
        // ... and continues in a new pass of the same kind with the same state (no timestamps).
        void resume_render(bool timed = false, uint64_t key = 0) {
            if (proxy_reload) {  // a copy between the segments may have written the title's textures
                for (const AttachmentProxy& p : proxies) proxy_copy(p, false);
                proxy_reload = false;
            }
            wgpu::RenderPassDescriptor rp{};
            rp.colorAttachmentCount = cont_color_count;
            rp.colorAttachments = cont_colors.data();
            if (cont_has_ds) rp.depthStencilAttachment = &cont_ds;
            rp.occlusionQuerySet = s.occ_pool;
            wgpu::PassTimestampWrites tw{};
            const bool stamped = timed && s.timer_pass(*this, d3d12_guest::GpuPassKind::Render, key, &tw);
            if (stamped) rp.timestampWrites = &tw;
            reset_render_pass_state();
            rpass = enc.BeginRenderPass(&rp);
            note_pass_timing(stamped, key);
            if (cur_rpipe) set_render_pipeline(cur_rpipe);
            for (uint32_t i = 0; i < vbs.size(); ++i)
                if (vbs[i].buffer) set_vertex_buffer(i, vbs[i].buffer, vbs[i].offset, wgpu::kWholeSize);
            if (ib) set_index_buffer(ib, ib_format, ib_offset, wgpu::kWholeSize);
            if (viewport) {
                const auto& v = *viewport;
                set_viewport(v[0], v[1], v[2], v[3], v[4], v[5]);
            }
            if (scissor) set_scissor_rect((*scissor)[0], (*scissor)[1], (*scissor)[2], (*scissor)[3]);
            if (blend) set_blend_constant(*blend);
            if (stencil_ref) set_stencil_reference(*stencil_ref);
        }
        void resume_compute(bool timed = false, uint64_t key = 0) {
            wgpu::ComputePassDescriptor cd{};
            wgpu::PassTimestampWrites tw{};
            const bool stamped = timed && s.timer_pass(*this, d3d12_guest::GpuPassKind::Compute, key, &tw);
            if (stamped) cd.timestampWrites = &tw;
            reset_compute_pass_state();
            cpass = enc.BeginComputePass(&cd);
            note_pass_timing(stamped, key);
            if (cur_cpipe) set_compute_pipeline(cur_cpipe);
        }
        std::array<StreamGroup, kFitMaxGroups> stream_groups;
        uint8_t overridden = 0;
        // The compute pass's bound groups as the stream set them (bit of alias_replaced: a rebuilt group with a
        // buffer copy is what the pass has actually bound).
        std::array<StreamGroup, 8> cbound;
        uint8_t alias_replaced = 0;
        std::optional<uint32_t> active_pipeline;
        PassFormats pass_fmt;              // the active explicit pass's attachment state (known = false: not tracked)
        bool variant_blocked = false;      // the attachment-state variant of the active pipeline is still compiling
        std::optional<uint32_t> active_compute;
        // _preparePassCommandsForFlush compute filter state
        bool had_explicit_compute = false, compute_valid = false;
        bool compute_failed = false;  // the compute pipeline's async compile failed
        bool compute_pending = false;  // compute pipeline still compiling past the wait budget
        uint64_t compute_pending_hash = 0;
        uint64_t compute_quarantined_hash = 0;  // the bound compute shader's hash when it is quarantined
        // GPU pass timestamps: the commands being encoded (for the pass's pipeline look-ahead) and
        // the ring slot of this submit (-2: not opened yet, -1: no free slot).
        const std::vector<PassCmd>* cmds = nullptr;
        size_t idx = 0;
        int timer_slot = -2;
        size_t timer_passes = 0;
        // gpu_time_per_dispatch: the open pass's timing (timestamp pair, its key, dispatches / draws encoded into it).
        bool pass_timed = false;
        uint64_t pass_key = 0;
        uint32_t pass_ops = 0;
        // compute_pass_max_dispatches: dispatches the title put into the open compute pass across its splits, and
        // whether the pass is being ended by such a split right now (cut() counts the submits made there).
        uint32_t cpass_dispatches = 0;
        uint64_t cpass_key = 0;  // its timing key: every part of it is timed under this key (estimate = parts x average part)
        bool splitting_compute = false;
        void note_pass_timing(bool timed, uint64_t key) {
            pass_timed = timed;
            pass_key = key;
            pass_ops = 0;
        }
        // gpu_time_split: the open per-pipeline segment of the active pass (its end query, key and kind).
        bool seg_open = false;
        uint32_t seg_end = 0;
        uint64_t seg_hash = 0;
        // split_passes: the command buffers of the passes already ended, submitted in order by submit().
        std::vector<wgpu::CommandBuffer> done;

        // Guest occlusion queries: the active one (one at a time) and the ended ones whose pool slots
        // (occ_before_draw) are folded into their results (occ_fold) before this encoder is submitted.
        std::vector<GuestOcclusionQuery> occ = s.occ_carry;  // the active ones go on from the last encoder
        bool occ_seg_open = false;  // the active render pass has the active queries' slot begun
        std::vector<GuestOcclusionQuery> occ_done;
        uint32_t occ_used = 0;  // pool slots taken in this encoder
        // --dump-probe: the probed draws of this encoder (two pool slots each; resolved by probe_resolve).
        struct Probe {
            uint32_t passed_slot = 0, covered_slot = 0, pass = 0;
            uint64_t hash = 0;
            std::string skipped;  // non-empty: not probed, why
            wgpu::RenderPipeline pipe;
        };
        std::vector<Probe> probes;
        // --dump-inputs: the dumped draws of this encoder whose ranges are copied out when their pass ends
        // (Impl::inputs_copy).
        struct InputCap {
            struct Range {
                std::string label;
                wgpu::Buffer buf;
                WatchCopy c;
                uint64_t at = 0;  // in the staging buffer
            };
            uint32_t seq = 0;
            std::string head;
            std::vector<Range> ranges;
            std::shared_ptr<ShaderEntry> vs, fs;
        };
        std::vector<InputCap> input_caps;
        void occ_seg_close() {
            if (!occ_seg_open) return;
            occ_seg_open = false;
            if (rpass) rpass.EndOcclusionQuery();
        }

        // split_passes: a pass just ended; its commands become a command buffer of their own, so a
        // validation error in it cannot invalidate the passes before or after it.
        // submit_budget_ns: the passes encoded so far are estimated to keep the GPU busy for the budget: they
        // are submitted now (at this pass boundary) so the rest of the frame goes into a later submit.
        void cut() {
            const SubmitSplit trigger = submit_split_trigger(s.options.submit_budget_ns, s.sub_est_ns,
                                                             s.options.submit_worst_budget_ns, s.sub_est_worst_ns,
                                                             s.options.breadcrumbs ? 1 : s.options.submit_max_passes, s.sub_passes,
                                                             s.options.submit_max_indirect, s.sub_indirect,
                                                             s.options.submit_max_dispatches, s.sub_direct);
            const bool over = trigger != SubmitSplit::None;
            if (!s.options.split_passes && !over) return;
            done.push_back(enc.Finish());
            enc = s.device.CreateCommandEncoder();
            if (!over) return;
            for (wgpu::CommandBuffer& cb : done) s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
            s.stats.command_buffers += done.size();
            switch (trigger) {
                case SubmitSplit::WorstCase: ++s.stats.submit_worst_splits; break;
                case SubmitSplit::CountPasses: ++s.stats.submit_count_splits_passes; break;
                case SubmitSplit::CountIndirect: ++s.stats.submit_count_splits_indirect; break;
                case SubmitSplit::CountDispatches: ++s.stats.submit_count_splits_dispatches; break;
                default: ++s.stats.submit_budget_splits; break;
            }
            if (splitting_compute) ++s.stats.compute_pass_split_submits;
            s.track_submit(done.size());
            done.clear();
            s.maybe_trim_alias_scratch_midframe();
        }
        // Outside a pass: everything encoded so far is submitted now; encoding goes on in a new encoder.
        void submit_now() {
            done.push_back(enc.Finish());
            enc = s.device.CreateCommandEncoder();
            for (wgpu::CommandBuffer& cb : done) s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
            s.stats.command_buffers += done.size();
            s.track_submit(done.size());
            done.clear();
            s.maybe_trim_alias_scratch_midframe();
        }
        // Finishes the last command buffer and submits every one in encode order (one Submit each: Dawn
        // rejects a whole Submit when any buffer in it is invalid).
        void submit() {
            done.push_back(enc.Finish());
            for (wgpu::CommandBuffer& cb : done) s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
            s.stats.command_buffers += done.size();
            s.track_submit(done.size());
            done.clear();
        }

        // gpu_time_split: the pass-level write keeps only the begin query; the end is written inside the
        // pass (seg_close) so later segments can follow.
        void seg_begin(wgpu::PassTimestampWrites& tw, bool timed, uint64_t hash) {
            seg_open = false;
            if (!timed || !s.features.timestamp_inside_passes) return;
            seg_open = true;
            seg_end = tw.endOfPassWriteIndex;
            seg_hash = hash;
            tw.endOfPassWriteIndex = wgpu::kQuerySetIndexUndefined;
        }
        wgpu::QuerySet timer_queries() const { return s.timer_slots[static_cast<size_t>(timer_slot)].queries; }
        void seg_close() {  // writes the open segment's end timestamp into the active pass
            if (!seg_open) return;
            seg_open = false;
            if (rpass) rpass.WriteTimestamp(timer_queries(), seg_end);
            else if (cpass) cpass.WriteTimestamp(timer_queries(), seg_end);
        }
        // A SetPipeline / SetComputePipeline in the active pass: a different timing key closes the segment
        // and starts the next one.
        void seg_switch(uint64_t hash, d3d12_guest::GpuPassKind kind) {
            if (!seg_open || hash == seg_hash) return;
            seg_close();
            uint32_t b = 0, en = 0;
            if (!s.time_ring->add_pass(hash, kind, &b, &en)) return;
            if (rpass) rpass.WriteTimestamp(timer_queries(), b);
            else if (cpass) cpass.WriteTimestamp(timer_queries(), b);
            else return;
            seg_open = true;
            seg_end = en;
            seg_hash = hash;
            ++s.stats.timer_segments;
        }

        void end_active() {
            seg_close();
            occ_seg_close();
            const bool ended = rpass || cpass;
            const bool was_compute = static_cast<bool>(cpass);
            const uint64_t key = pass_key;
            if (rpass) {
                rpass.End();
                rpass = nullptr;
                proxies_out();
            }
            if (cpass) { cpass.End(); cpass = nullptr; }
            reset_render_pass_state();
            reset_compute_pass_state();
            note_pass_timing(false, 0);
            if (ended) {
                s.breadcrumb_pass_end(was_compute, key);
                cut();
            }
            if (!input_caps.empty()) s.inputs_copy(*this);
            proxies.clear();
            proxy_reload = false;
            render_area.reset();
            keep_kind = 0;
            explicit_pass = false;
            group0_bound = false;
            bound_groups = 0;
            invalid_binds = 0;
            view_dim_binds = 0;
            sample_type_binds = 0;
            for (auto& g : sample_type_groups) g.reset();
            overridden = 0;
            for (auto& sg : stream_groups) sg = StreamGroup{};
            for (auto& sg : cbound) sg = StreamGroup{};
            alias_replaced = 0;
            alias_swapped.clear();
            for (auto& r : repl) r.clear();
            for (auto& w : want) w = StreamGroup{};
            want_mask = dirty_binds = subst_applied = drop_applied = 0;
            snap_volatile = false;
            scope.clear();
            cur_rpipe = nullptr;
            cur_cpipe = nullptr;
            for (auto& v : vbs) v = VertexBinding{};
            ib = nullptr;
            viewport.reset();
            scissor.reset();
            blend.reset();
            stencil_ref.reset();
            active_pipeline.reset();
            // active_compute survives: the title's compute pipeline stays set across a copy that ended the pass
            // (restore_compute_pipeline re-sets it on the next pass); had_explicit_compute / compute_valid gate it.
            pass_fmt = PassFormats{};
            variant_blocked = false;
        }
        // A copy / readback the executor records itself ends the open pass, but the title's state (bind groups,
        // vertex / index buffers, pipeline, dynamic state) is still current: it is kept, and the next pass of the
        // same kind re-sets it lazily (resume_render / the dirty binds). keep_kind: 0 none, 1 render, 2 compute.
        uint8_t keep_kind = 0;
        void end_for_copy() {
            const uint8_t kind = rpass ? 1 : cpass ? 2 : keep_kind;
            auto w = want;
            const uint8_t wm = want_mask, bg = bound_groups;
            const uint32_t ib_mask = invalid_binds, vd_mask = view_dim_binds, st_mask = sample_type_binds;
            auto st_groups = sample_type_groups;
            auto cb = vbs;
            auto sgs = stream_groups;
            auto ibuf = ib;
            const auto ibf = ib_format;
            const auto ibo = ib_offset;
            auto vp = viewport;
            auto sc = scissor;
            auto bl = blend;
            auto sr = stencil_ref;
            auto rp = cur_rpipe;
            auto ap = active_pipeline;
            auto pf = pass_fmt;
            const bool ep = explicit_pass, g0 = group0_bound;
            const bool vb = variant_blocked;
            auto px = proxies;  // their contents went to the title's textures (end_active): reloaded on resume
            const auto ra = render_area;
            end_active();
            if (!kind) return;
            keep_kind = kind;
            want = std::move(w);
            want_mask = wm;
            dirty_binds = wm;
            bound_groups = bg;
            invalid_binds = ib_mask;
            view_dim_binds = vd_mask;
            sample_type_binds = st_mask;
            sample_type_groups = std::move(st_groups);
            stream_groups = std::move(sgs);
            group0_bound = g0;
            if (kind == 1) {
                vbs = cb;
                ib = ibuf;
                ib_format = ibf;
                ib_offset = ibo;
                viewport = vp;
                scissor = sc;
                blend = bl;
                stencil_ref = sr;
                cur_rpipe = rp;
                active_pipeline = ap;
                pass_fmt = pf;
                explicit_pass = ep;
                variant_blocked = vb;
                proxies = std::move(px);
                proxy_reload = !proxies.empty();
                render_area = ra;
            }
        }
        void ensure_render() {  // _ensurePresentRenderPass
            if (rpass) return;
            if (keep_kind == 1) {
                keep_kind = 0;
                resume_render();
                return;
            }
            end_active();
            s.refresh_depth_twins(enc, this, this);
            wgpu::RenderPassColorAttachment a = s.swapchain_attachment(
                target, render_pass_opened ? LoadOp::Load : LoadOp::Clear, StoreOp::Store, s.clear_color);
            wgpu::RenderPassDescriptor rp{};
            rp.colorAttachmentCount = 1;
            rp.colorAttachments = &a;
            wgpu::PassTimestampWrites tw{};
            const uint64_t key = s.lookahead_hash(*this, idx, false);
            if (s.timer_pass(*this, d3d12_guest::GpuPassKind::Render, key, &tw)) rp.timestampWrites = &tw;
            seg_begin(tw, rp.timestampWrites != nullptr, key);
            rp.occlusionQuerySet = s.occ_pool;
            reset_render_pass_state();
            rpass = enc.BeginRenderPass(&rp);
            note_pass_timing(rp.timestampWrites != nullptr, key);
            render_pass_opened = true;
            set_continuation(&a, 1, nullptr);
        }
        void ensure_compute() {
            if (cpass) return;
            const bool kept = keep_kind == 2;
            if (kept) {
                keep_kind = 0;  // the state kept across a copy stays; the pass restarts with no pipeline
            } else {
                end_active();
            }
            s.refresh_depth_twins(enc, kept ? nullptr : this, this);  // kept groups are bound without a command ahead
            wgpu::ComputePassDescriptor cd{};
            wgpu::PassTimestampWrites tw{};
            const uint64_t key = s.lookahead_hash(*this, idx, true, active_compute);
            if (s.timer_pass(*this, d3d12_guest::GpuPassKind::Compute, key, &tw)) cd.timestampWrites = &tw;
            seg_begin(tw, cd.timestampWrites != nullptr, key);
            reset_compute_pass_state();
            cpass = enc.BeginComputePass(&cd);
            note_pass_timing(cd.timestampWrites != nullptr, key);
            cpass_dispatches = 0;
            cpass_key = key;
        }
        std::optional<AttachmentSize> swapchain_size() const { return AttachmentSize{s.stream_w, s.stream_h}; }
        // _getActivePassTargetSize
        std::optional<AttachmentSize> target_size() const {
            if (explicit_pass) return explicit_size;
            return swapchain_size();
        }
    };

    void begin_explicit_pass(Encoder& e, const BeginPassCmd& b) {
        if (show_spec) {
            PassTarget pt;
            pt.pass = frame_pass_count++;
            for (uint32_t i = 0; i < b.color_count && !pt.color_id; ++i) {
                if (b.colors[i].swapchain || b.colors[i].texture_id == 0) continue;
                pt.color_id = b.colors[i].texture_id;
                pt.color_mip = b.colors[i].base_mip;
                pt.color_layer = b.colors[i].base_layer;
            }
            if (b.has_ds && b.ds.texture_id != 0) {
                pt.depth_id = b.ds.texture_id;
                pt.depth_mip = b.ds.view.base_mip_level;
                pt.depth_layer = b.ds.view.base_array_layer;
            }
            frame_passes.push_back(pt);
        }
        if (!options.dump_targets_at.empty()) dump_note_pass(b);
        e.end_active();
        if (!options.dump_targets_at.empty()) dump_note_run_end(e.enc);
        refresh_depth_twins(e.enc, &e, &e);
        for (uint32_t i = 0; i < b.color_count; ++i) {  // a norm16 color target: its float twin goes stale
            auto cit = b.colors[i].swapchain ? textures.end() : textures.find(b.colors[i].texture_id);
            if (cit != textures.end() && cit->second.norm_twin.tex) ++cit->second.depth_gen;
        }
        if (b.has_ds && !b.ds.depth_read_only && b.ds.depth_load_op != 0) {
            auto wit = textures.find(b.ds.texture_id);
            if (wit != textures.end()) ++wit->second.depth_gen;
        }
        std::array<AttachmentSize, kGpuMaxColorAttachments> sizes{};
        RenderPassPlan plan;
        plan.color_count = b.color_count;
        for (uint32_t i = 0; i < b.color_count; ++i) {
            plan.colors[i].texture_id = b.colors[i].texture_id;
            sizes[i] = b.colors[i].swapchain ? AttachmentSize{stream_w, stream_h} : b.colors[i].size;
        }
        plan.has_depth_stencil = b.has_ds;
        // Attachments of different sizes: proxies keep them all where they can (plan_attachment_proxies).
        uint32_t proxyable = 0;
        std::array<const TextureEntry*, kGpuMaxColorAttachments> reals{};
        for (uint32_t i = 0; i < b.color_count; ++i) {
            const ColorAtt& c = b.colors[i];
            if (c.texture_id == 0 || c.swapchain) continue;
            auto it = textures.find(c.texture_id);
            if (it == textures.end()) continue;
            const TextureEntry& t = it->second;
            const bool copy_out_ok = c.store == StoreOp::Discard || (t.usage & 0x2u) != 0;  // CopyDst
            if (t.geom.dimension == 1 && t.sample_count == 1 && copy_out_ok) {
                proxyable |= 1u << i;
                reals[i] = &t;
            }
        }
        std::optional<AttachmentProxyPlan> proxy_plan = plan_attachment_proxies(plan, sizes, b.ds_size, proxyable);
        const uint32_t dropped = proxy_plan ? 0 : drop_mismatched_colors(plan, sizes, b.ds_size);
        // sanitizeRenderPassAttachments reference size: first color with a known size, else depth.
        AttachmentSize ref{};
        for (uint32_t i = 0; i < b.color_count; ++i)
            if (b.colors[i].texture_id != 0 && sizes[i].known()) { ref = sizes[i]; break; }
        if (!ref.known() && b.has_ds) ref = b.ds_size;
        if (proxy_plan) ref = proxy_plan->pass;
        bool drop_ds = b.has_ds && ref.known() && b.ds_size.known() && !(b.ds_size == ref);
        if ((dropped || drop_ds || proxy_plan) && attachment_size_notes < 6) {
            ++attachment_size_notes;
            std::string m = "[native_exec] render pass attachments of different sizes (";
            m += proxy_plan ? "proxied" : "dropped";
            m += "): colors";
            for (uint32_t i = 0; i < b.color_count; ++i)
                m += " " + std::to_string(b.colors[i].texture_id) + ":" + std::to_string(sizes[i].width) + "x" +
                     std::to_string(sizes[i].height) + "/" + std::to_string(b.colors[i].fmt);
            if (b.has_ds)
                m += "; depth " + std::to_string(b.ds.texture_id) + ":" + std::to_string(b.ds_size.width) + "x" +
                     std::to_string(b.ds_size.height) + "/" + std::to_string(b.ds_fmt);
            m += "; proxyable " + std::to_string(proxyable);
            std::fprintf(stderr, "%s\n", m.c_str());
        }

        std::array<wgpu::RenderPassColorAttachment, kGpuMaxColorAttachments> colors{};
        for (uint32_t i = 0; i < b.color_count; ++i) {
            const ColorAtt& c = b.colors[i];
            if (c.texture_id == 0 || (dropped & (1u << i))) {
                if (dropped & (1u << i)) ++stats.render_pass_dropped_colors;
                continue;
            }
            if (proxy_plan && (proxy_plan->proxied >> i & 1u)) {
                const TextureEntry& t = *reals[i];
                Encoder::AttachmentProxy px;
                px.real = t.texture;
                px.mip = c.base_mip;
                px.layer = c.base_layer;
                px.w = proxy_plan->copy[i].width;
                px.h = proxy_plan->copy[i].height;
                px.store = c.store != StoreOp::Discard;
                wgpu::TextureView pv;
                px.proxy = attachment_proxy(t.geom.format, c.fmt, i, proxy_plan->pass, &pv);
                if (!px.proxy || !pv) {  // cannot happen for a valid view; the attachment is left out
                    ++stats.render_pass_dropped_colors;
                    continue;
                }
                if (c.load != LoadOp::Clear) e.proxy_copy(px, false);  // e has no open pass (end_active above)
                colors[i].view = pv;
                colors[i].loadOp = c.load == LoadOp::Clear ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
                colors[i].storeOp = wgpu::StoreOp::Store;
                if (c.load == LoadOp::Clear) colors[i].clearValue = {c.clear.r, c.clear.g, c.clear.b, c.clear.a};
                e.proxies.push_back(std::move(px));
                ++stats.render_pass_proxied_colors;
                continue;
            }
            if (c.swapchain) {
                colors[i] = swapchain_attachment(e.target, c.load, c.store, c.clear);
            } else {
                colors[i].view = c.view;
                colors[i].loadOp = c.load == LoadOp::Clear ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
                colors[i].storeOp = c.store == StoreOp::Discard ? wgpu::StoreOp::Discard : wgpu::StoreOp::Store;
                if (c.load == LoadOp::Clear) colors[i].clearValue = {c.clear.r, c.clear.g, c.clear.b, c.clear.a};
            }
        }
        wgpu::RenderPassDepthStencilAttachment ds{};
        wgpu::RenderPassDescriptor rp{};
        rp.colorAttachmentCount = b.color_count;
        rp.colorAttachments = colors.data();
        if (b.has_ds && !drop_ds) {
            const GpuRenderPassDepthStencilAttachment& d = b.ds;
            auto lop = [](uint8_t v) {
                return v == 1 ? wgpu::LoadOp::Load : v == 2 ? wgpu::LoadOp::Clear : wgpu::LoadOp::Undefined;
            };
            auto sop = [](uint8_t v) {
                return v == 1 ? wgpu::StoreOp::Store : v == 2 ? wgpu::StoreOp::Discard : wgpu::StoreOp::Undefined;
            };
            ds.view = b.ds_view;
            if (d.depth_load_op != 0 && !d.depth_read_only) {
                ds.depthLoadOp = lop(d.depth_load_op);
                ds.depthStoreOp = sop(d.depth_store_op);
                if (ds.depthLoadOp == wgpu::LoadOp::Clear) {
                    const double c = std::min(1.0, std::max(0.0, finite_or(d.depth_clear_value, 1)));
                    ds.depthClearValue = static_cast<float>(or_zero(c));
                }
            }
            if (d.stencil_load_op != 0 && !d.stencil_read_only) {
                ds.stencilLoadOp = lop(d.stencil_load_op);
                ds.stencilStoreOp = sop(d.stencil_store_op);
                if (ds.stencilLoadOp == wgpu::LoadOp::Clear) ds.stencilClearValue = d.stencil_clear_value;
            }
            if (d.depth_read_only) ds.depthReadOnly = true;
            if (d.stencil_read_only) ds.stencilReadOnly = true;
            rp.depthStencilAttachment = &ds;
        } else if (drop_ds) {
            ++stats.render_pass_dropped_colors;
        }
        wgpu::PassTimestampWrites tw{};
        if (timer_pass(e, d3d12_guest::GpuPassKind::Render, lookahead_hash(e, e.idx + 1, false), &tw))
            rp.timestampWrites = &tw;
        e.seg_begin(tw, rp.timestampWrites != nullptr, lookahead_hash(e, e.idx + 1, false));
        if (!occ_pool && probe_on()) ensure_occlusion_pool();
        rp.occlusionQuerySet = occ_pool;  // guest occlusion queries count this pass's draws (occ_before_draw)
        e.reset_render_pass_state();
        e.rpass = e.enc.BeginRenderPass(&rp);
        e.render_pass_opened = true;
        e.explicit_pass = true;
        e.set_continuation(colors.data(), b.color_count, rp.depthStencilAttachment);
        e.pass_fmt = pass_formats_of(b, dropped, b.has_ds && !drop_ds);
        // BeginRenderPassCommand.run: the pass's target size is the sanitized reference size, else the
        // swapchain size (swapchain target) or the static attachment size.
        if (ref.known()) e.explicit_size = ref;
        else e.explicit_size = std::nullopt;
        if (proxy_plan && !(proxy_plan->area == proxy_plan->pass)) {
            // D3D12 draws only inside every attachment: the scissor stays within the shared region.
            e.render_area = proxy_plan->area;
            const std::array<uint32_t, 4> r{0, 0, proxy_plan->area.width, proxy_plan->area.height};
            e.set_scissor_rect(r[0], r[1], r[2], r[3]);
            e.scissor = r;
        }
        // A new pass resets the compute filter state (_preparePassCommandsForFlush).
        e.had_explicit_compute = false;
        e.compute_valid = false;
    }

    static std::array<uint32_t, 4> clamp_to_area(std::array<uint32_t, 4> r, AttachmentSize a) {
        r[0] = std::min(r[0], a.width);
        r[1] = std::min(r[1], a.height);
        r[2] = std::min(r[2], a.width - r[0]);
        r[3] = std::min(r[3], a.height - r[1]);
        return r;
    }

    // The proxy color texture of a slot (plan_attachment_proxies), reused across passes: the title texture's
    // format, the pass size, the attachment view's format.
    std::unordered_map<uint64_t, std::pair<wgpu::Texture, wgpu::TextureView>> att_proxies;
    uint32_t attachment_size_notes = 0;
    wgpu::Texture attachment_proxy(uint8_t format, uint8_t view_format, uint32_t slot, AttachmentSize size,
                                   wgpu::TextureView* view) {
        const uint64_t key = uint64_t{size.width & 0xffffu} | uint64_t{size.height & 0xffffu} << 16 |
                             uint64_t{format} << 32 | uint64_t{view_format} << 40 | uint64_t{slot & 0xffu} << 48;
        if (auto it = att_proxies.find(key); it != att_proxies.end()) {
            *view = it->second.second;
            return it->second.first;
        }
        if (att_proxies.size() >= 64) att_proxies.clear();
        const wgpu::TextureFormat vf = wgpu_format(view_format ? view_format : format);
        wgpu::TextureDescriptor td{};
        td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {size.width, size.height, 1};
        td.format = wgpu_format(format);
        if (vf != td.format) {
            td.viewFormatCount = 1;
            td.viewFormats = &vf;
        }
        wgpu::Texture t = device.CreateTexture(&td);
        if (!t) return nullptr;
        wgpu::TextureViewDescriptor vd{};
        vd.format = vf;
        vd.dimension = wgpu::TextureViewDimension::e2D;
        vd.mipLevelCount = 1;
        vd.arrayLayerCount = 1;
        *view = t.CreateView(&vd);
        ++stats.render_pass_proxy_textures;
        att_proxies.emplace(key, std::make_pair(t, *view));
        return t;
    }

    // The attachment state of the pass about to be encoded (attachments dropped by the sanitizer are null).
    static PassFormats pass_formats_of(const BeginPassCmd& b, uint32_t dropped, bool ds_kept) {
        PassFormats f;
        f.known = true;
        f.samples_known = true;
        bool sampled = false;
        for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i) {
            const bool present = i < b.color_count && b.colors[i].texture_id != 0 && !(dropped & (1u << i));
            if (present && b.colors[i].swapchain) continue;  // the swapchain format is not tracked here
            f.color_known |= 1u << i;
            if (!present) continue;
            f.color[i] = b.colors[i].fmt;
            if (!sampled) { f.samples = b.colors[i].samples; sampled = true; }
        }
        if (ds_kept) {
            f.depth = b.ds_fmt;
            if (!sampled) f.samples = b.ds_samples;
        }
        return f;
    }

    // True when a pipeline's attachment state differs from the pass's in a known slot.
    static bool attachment_state_differs(const GpuRenderPipelineKey& k, const PassFormats& pf) {
        const uint32_t n = std::min<uint32_t>(k.color_target_count, 8);
        for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i) {
            if (!(pf.color_known >> i & 1u)) continue;
            const uint8_t kf = i < n && format_valid(k.color_targets[i].format) ? k.color_targets[i].format : 0;
            if (kf != pf.color[i]) return true;
        }
        if (pf.depth_known) {
            const uint8_t kd = k.depth_stencil.format != 0 && format_valid(k.depth_stencil.format) ? k.depth_stencil.format : 0;
            if (kd != pf.depth) return true;
        }
        if (pf.samples_known && std::max<uint32_t>(k.multisample.count, 1) != pf.samples) return true;
        return false;
    }

    // The variant of `base` for the pass's attachment state (built on first use). `v` is null when the
    // pipeline already matches (or cannot be judged); `block` is set when it differs from the pass but no
    // variant can be had (auto layout, a failed build): the draws are dropped, because encoding them would
    // invalidate the whole command buffer ("attachment state not compatible").
    struct VariantPick {
        const RenderPipelineEntry* v = nullptr;
        bool block = false;
    };
    void note_variant_problem(const char* why, uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf) {
        if (stats.pipeline_variants_unsupported + stats.pipeline_variants_failed > 6) return;
        const GpuRenderPipelineKey& k = base.rebuild->h.key;
        std::string m = "[native_exec] pipeline " + std::to_string(id) + " cannot match its pass (" + why + "): pipeline targets";
        for (uint32_t i = 0; i < std::min<uint32_t>(k.color_target_count, 8); ++i) m += " " + std::to_string(k.color_targets[i].format);
        m += " depth " + std::to_string(k.depth_stencil.format) + " ms " + std::to_string(k.multisample.count) + "; pass";
        for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i)
            if (pf.color_known >> i & 1u) m += " " + std::to_string(pf.color[i]);
        m += " depth " + std::to_string(pf.depth) + " ms " + std::to_string(pf.samples);
        std::fprintf(stderr, "%s\n", m.c_str());
    }
    VariantPick pipeline_variant(uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf) {
        if (!base.rebuild || base.deferred || base.failed || base.pending) return {};
        if (!attachment_state_differs(base.rebuild->h.key, pf)) return {};
        if (!base.rebuild->layout || base.auto_meta.remap) {
            note_variant_problem("auto layout", id, base, pf);
            ++stats.pipeline_variants_unsupported;
            return {nullptr, true};
        }
        const uint64_t key = pf.hash();
        auto it = base.variants.find(key);
        if (it != base.variants.end()) return {it->second.get(), false};
        auto v = std::make_shared<RenderPipelineEntry>();
        const PipelineRebuild& rb = *base.rebuild;
        if (!build_render_pipeline2(rb.h, &*rb.layout, *rb.vs, rb.fs.get(), &pf, v.get())) {
            note_variant_problem("build failed", id, base, pf);
            ++stats.pipeline_variants_unsupported;
            return {nullptr, true};
        }
        ++stats.pipeline_variants_created;
        return {base.variants.emplace(key, std::move(v)).first->second.get(), false};
    }

    void run_cmd(Encoder& e, const PassCmd& cmd) {
        const uint64_t t0 = now_ns();
        run_cmd_body(e, cmd);
        const size_t k = cmd.index();
        stats.pass_cmd_ns[k] += now_ns() - t0;
        ++stats.pass_cmd_count[k];
    }

    void run_cmd_body(Encoder& e, const PassCmd& cmd) {
        if (const auto* b = std::get_if<BeginPassBox>(&cmd)) {
            remap_pass_boundary(true);
            begin_explicit_pass(e, **b);
        } else if (std::get_if<EndPassCmd>(&cmd)) {
            remap_pass_boundary(false);
            if (e.rpass || e.keep_kind == 1) e.end_active();  // EndRenderPass: `if (ctl.passKind === 'render') ctl.endPass()`
            e.explicit_pass = false;
            e.had_explicit_compute = false;
            e.compute_valid = false;
        } else if (const auto* sp = std::get_if<SetPipelineCmd>(&cmd)) {
            // A pipeline still waiting for its shaders is built first (within the budget): the remap
            // state below reads what the build decides.
            if (auto dit = render_pipelines.find(sp->id); dit != render_pipelines.end()) settle_budgeted(dit->second);
            remap_set_render_pipeline(sp->id);
            e.ensure_render();
            e.active_pipeline = sp->id;
            e.dirty_binds |= e.drop_applied;
            e.had_explicit_compute = false;
            e.compute_valid = false;
            auto it = render_pipelines.find(sp->id);
            const wgpu::RenderPipeline* plp = it != render_pipelines.end() ? resolve_budgeted(it->second) : &sp->at_packet;
            e.variant_blocked = false;
            if (plp && *plp && it != render_pipelines.end() && e.pass_fmt.known) {
                // The pipeline must have the attachment state of the pass it is drawn into.
                const VariantPick vp = pipeline_variant(sp->id, it->second, e.pass_fmt);
                if (vp.block) {
                    e.variant_blocked = true;
                } else if (vp.v) {
                    if (const wgpu::RenderPipeline* p = resolve_budgeted(*vp.v)) {
                        plp = p;
                    } else {
                        // Still compiling past the budget, or failed: the base pipeline would not match the pass.
                        if (vp.v->failed) {
                            note_variant_problem("variant failed", sp->id, it->second, e.pass_fmt);
                            ++stats.pipeline_variants_failed;
                        }
                        e.variant_blocked = true;
                    }
                }
            }
            if (e.variant_blocked) plp = nullptr;
            if (!plp) {
                // Still compiling past the budget (or failed): draw_allowed() drops the draws.
            } else if (*plp) {
                e.set_render_pipeline(*plp);
                e.cur_rpipe = *plp;
            } else {
                ++stats.op_errors;  // SetPipeline: render pipeline not found
            }
            if (e.seg_open) e.seg_switch(it != render_pipelines.end() ? it->second.perf_hash : 0, d3d12_guest::GpuPassKind::Render);
        } else if (const auto* vb = std::get_if<SetVertexBufferCmd>(&cmd)) {
            e.ensure_render();
            auto it = buffers.find(vb->id);
            if (it != buffers.end()) {
                e.set_vertex_buffer(vb->slot, it->second.buffer, vb->offset, wgpu::kWholeSize);
                if (vb->slot < e.vbs.size()) e.vbs[vb->slot] = {it->second.buffer, vb->offset};
            }
        } else if (const auto* ib = std::get_if<SetIndexBufferCmd>(&cmd)) {
            e.ensure_render();
            auto it = buffers.find(ib->id);
            if (it != buffers.end()) {
                const wgpu::IndexFormat f = ib->format == 1 ? wgpu::IndexFormat::Uint32 : wgpu::IndexFormat::Uint16;
                e.set_index_buffer(it->second.buffer, f, ib->offset, wgpu::kWholeSize);
                e.ib = it->second.buffer;
                e.ib_format = f;
                e.ib_offset = ib->offset;
            }
        } else if (const auto* d = std::get_if<DrawCmd>(&cmd)) {
            e.had_explicit_compute = false;
            e.compute_valid = false;
            remap_before_draw(e);
            if (draw_ready(e)) {
                occ_before_draw(e);
                const int probe = options.dump_targets_at.empty() ? -1 : probe_begin(e);
                const auto draw = [&] {
                    e.rpass.Draw(d->vertex_count, clamp_draw_instances(d->vertex_count, d->instance_count),
                                 d->first_vertex, d->first_instance);
                };
                draw();
                if (probe >= 0) probe_end(e, probe, draw);
                if (!options.dump_inputs.empty())
                    inputs_note(e, "draw", d->vertex_count, d->instance_count, d->first_vertex, 0, d->first_instance, nullptr, 0);
                ++stats.draws;
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, false);
                if (!options.dump_targets_at.empty())
                    dump_note_work(e, false, "v" + std::to_string(d->vertex_count) + "x" + std::to_string(d->instance_count));
            }
        } else if (const auto* di = std::get_if<DrawIndexedCmd>(&cmd)) {
            e.had_explicit_compute = false;
            e.compute_valid = false;
            remap_before_draw(e);
            if (draw_ready(e)) {
                occ_before_draw(e);
                const int probe = options.dump_targets_at.empty() ? -1 : probe_begin(e);
                const auto draw = [&] {
                    e.rpass.DrawIndexed(di->index_count, clamp_draw_instances(di->index_count, di->instance_count),
                                        di->first_index, di->base_vertex, di->first_instance);
                };
                draw();
                if (probe >= 0) probe_end(e, probe, draw);
                if (!options.dump_inputs.empty())
                    inputs_note(e, "indexed", di->index_count, di->instance_count, di->first_index, di->base_vertex,
                                di->first_instance, nullptr, 0);
                ++stats.draws;
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, false);
                if (!options.dump_targets_at.empty())
                    dump_note_work(e, false, "i" + std::to_string(di->index_count) + "x" + std::to_string(di->instance_count));
            }
        } else if (const auto* in = std::get_if<IndirectCmd>(&cmd)) {
            auto it = buffers.find(in->id);
            if (it == buffers.end()) {
                ++stats.op_errors;  // indirect buffer not found
                return;
            }
            if (in->kind == 2) {
                if (dispatch_pipeline_skipped(e)) return;
                if (!options.watch_dispatch.empty()) watch_dispatch_call(e, &it->second.buffer, in->offset, nullptr, nullptr);
                if (!prepare_dispatch(e)) return;
                e.cpass.DispatchWorkgroupsIndirect(it->second.buffer, in->offset);
                ++stats.dispatches;
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, true);
                note_dispatch_dummies(e);
                ++sub_indirect;
                note_sub_dispatch(e.active_compute, 0, true);
                if (!options.dump_targets_at.empty()) dump_note_dispatch(e);
                if (!options.dump_targets_at.empty()) dump_note_work(e, true);
                alias_post_dispatch(e);
            } else if (draw_ready(e)) {
                occ_before_draw(e);
                const int probe = options.dump_targets_at.empty() ? -1 : probe_begin(e);
                const auto draw = [&] {
                    if (in->kind == 1) e.rpass.DrawIndexedIndirect(it->second.buffer, in->offset);
                    else e.rpass.DrawIndirect(it->second.buffer, in->offset);
                };
                draw();
                if (probe >= 0) probe_end(e, probe, draw);
                if (!options.dump_inputs.empty())
                    inputs_note(e, in->kind == 1 ? "indexed-indirect" : "indirect", 0, 0, 0, 0, 0, &it->second.buffer,
                                in->offset);
                ++stats.draws;
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, false);
                if (!options.dump_targets_at.empty()) dump_note_work(e, false, in->kind == 1 ? "indexed-indirect" : "indirect");
                ++sub_indirect;
            }
        } else if (const auto* sc = std::get_if<SetComputePipelineCmd>(&cmd)) {
            if (auto dit = compute_pipelines.find(sc->id); dit != compute_pipelines.end()) settle_budgeted(dit->second);
            remap_set_compute_pipeline(sc->id);
            e.ensure_compute();
            e.active_compute = sc->id;
            e.dirty_binds |= e.drop_applied;
            e.had_explicit_compute = true;
            auto it = compute_pipelines.find(sc->id);
            e.compute_valid = it != compute_pipelines.end();
            e.compute_pending_hash = 0;
            e.compute_pending = false;
            e.compute_failed = false;
            e.compute_quarantined_hash = 0;
            if (!options.quarantine.empty()) {
                auto qh = compute_hash.find(sc->id);
                if (qh != compute_hash.end() && options.quarantine.contains(qh->second))
                    e.compute_quarantined_hash = qh->second;
            }
            if (e.compute_valid) {
                if (const wgpu::ComputePipeline* cp = resolve_budgeted(it->second)) {
                    e.set_compute_pipeline(*cp);
                    e.cur_cpipe = *cp;
                } else {
                    e.compute_valid = false;
                    e.compute_failed = it->second.failed;
                    e.compute_pending = !e.compute_failed;
                    e.compute_pending_hash = compute_hash_of(sc->id);
                }
            }
            if (e.seg_open) {
                auto hit = compute_hash.find(sc->id);
                e.seg_switch(hit != compute_hash.end() ? hit->second : 0, d3d12_guest::GpuPassKind::Compute);
            }
        } else if (const auto* dc = std::get_if<DispatchCmd>(&cmd)) {
            if (dispatch_pipeline_skipped(e)) return;
            // validateComputeDispatch
            if (dc->x == 0 || dc->y == 0 || dc->z == 0) {
                ++stats.dispatches_skipped;
                return;
            }
            uint32_t x = dc->x, y = dc->y, z = dc->z;
            if (x > max_workgroups_per_dim || y > max_workgroups_per_dim || z > max_workgroups_per_dim) {
                ++stats.dispatches_clamped;
                x = std::min(x, max_workgroups_per_dim);
                y = std::min(y, max_workgroups_per_dim);
                z = std::min(z, max_workgroups_per_dim);
            }
            if (clamp_dispatch_groups(&x, &y, &z)) ++stats.dispatches_clamped;
            if (!options.watch_dispatch.empty()) {
                const uint32_t want[3] = {dc->x, dc->y, dc->z}, got[3] = {x, y, z};
                watch_dispatch_call(e, nullptr, 0, want, got);
            }
            if (!prepare_dispatch(e)) return;
            e.cpass.DispatchWorkgroups(x, y, z);
            ++stats.dispatches;
            ++sub_direct;
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::Executed, true);
            note_dispatch_dummies(e);
            if (!options.dump_targets_at.empty()) dump_note_dispatch(e);
            if (!options.dump_targets_at.empty()) dump_note_work(e, true);
            note_sub_dispatch(e.active_compute, uint64_t{x} * y * z, false);
            if (uint64_t{x} * y * z > sub_max_groups) {
                sub_max_groups = uint64_t{x} * y * z;
                sub_max_groups_key = sub_pipe_key(e.active_compute);
            }
            alias_post_dispatch(e);
        } else if (const auto* vp = std::get_if<ViewportCmd>(&cmd)) {
            if (!e.rpass) return;
            const auto ts = e.target_size();
            const Viewport c = clamp_viewport_to_target(vp->vp, ts ? ts->width : 0, ts ? ts->height : 0);
            const std::array<float, 6> v{static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.width),
                                         static_cast<float>(c.height), static_cast<float>(c.min_depth),
                                         static_cast<float>(c.max_depth)};
            e.set_viewport(v[0], v[1], v[2], v[3], v[4], v[5]);
            e.viewport = v;
        } else if (const auto* sr = std::get_if<ScissorCmd>(&cmd)) {
            if (!e.rpass) return;
            const auto ts = e.target_size();
            const Rect c = clamp_scissor_to_target(sr->x, sr->y, sr->w, sr->h, ts ? ts->width : 0, ts ? ts->height : 0);
            std::array<uint32_t, 4> r{static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y),
                                      static_cast<uint32_t>(c.width), static_cast<uint32_t>(c.height)};
            if (e.render_area) r = clamp_to_area(r, *e.render_area);
            e.set_scissor_rect(r[0], r[1], r[2], r[3]);
            e.scissor = r;
        } else if (const auto* bc = std::get_if<BlendConstantCmd>(&cmd)) {
            if (!e.rpass) return;
            const wgpu::Color color{bc->r, bc->g, bc->b, bc->a};
            e.set_blend_constant(color);
            e.blend = color;
        } else if (const auto* st = std::get_if<StencilRefCmd>(&cmd)) {
            if (!e.rpass) return;
            e.set_stencil_reference(st->ref);
            e.stencil_ref = st->ref;
        } else if (const auto* bg = std::get_if<SetBindGroup2Cmd>(&cmd)) {
            if (bg->invalid) {  // Dawn rejected the group: never encoded (not even through the remap)
                ++stats.skip_invalid_bind_group_sets;
                if ((e.rpass || e.cpass || e.keep_kind) && bg->group < 32) e.invalid_binds |= 1u << bg->group;
                return;
            }
            if (bg->group < 32) {
                e.invalid_binds &= ~(1u << bg->group);
                if (bg->view_dim_dummy) e.view_dim_binds |= 1u << bg->group;
                else e.view_dim_binds &= ~(1u << bg->group);
                if (bg->group < e.sample_type_groups.size()) {
                    e.sample_type_groups[bg->group] = bg->sample_type_dummies;
                    if (bg->sample_type_dummies) e.sample_type_binds |= 1u << bg->group;
                    else e.sample_type_binds &= ~(1u << bg->group);
                }
            }
            if (bg->group == 0 && remap_set_group0(e, *bg)) return;  // layout:'auto' remap
            if (!e.rpass && !e.cpass) return;  // `if (!ctl.pass) return`
            if (!bg->bind_group) {  // a group of an over-limit layout: only a fitted pipeline can use it (remap)
                ++stats.over_limit_binds_skipped;
                return;
            }
            e.bind(bg->group, bg->bind_group, bg->offsets, bg->usage);
            if (bg->group == 0) e.group0_bound = true;
            if (bg->group < 8) e.bound_groups |= static_cast<uint8_t>(1u << bg->group);
            if (bg->group > 0 && bg->group < kFitMaxGroups) {
                Encoder::StreamGroup& sg = e.stream_groups[bg->group];
                sg.group = bg->bind_group;
                sg.offsets.assign(bg->offsets.begin(), bg->offsets.end());  // keeps the slot's capacity
                sg.usage = bg->usage;
                e.overridden &= static_cast<uint8_t>(~(1u << bg->group));
            }
        } else if (const auto* b1 = std::get_if<SetBindGroup1Cmd>(&cmd)) {
            // `this.bindGroups.get(id) || cmd.bindGroup`; a missing group is a validation error.
            auto it = bind_groups.find(b1->id);
            wgpu::BindGroup bg = it != bind_groups.end() ? it->second : b1->at_packet;
            if (!bg) {
                ++stats.op_errors;  // bind group not found
                return;
            }
            if (!e.rpass && !e.cpass) {
                if (compute_bind_groups.count(b1->id)) e.ensure_compute();
                else e.ensure_render();
            }
            if (invalid_bind_group_ids.count(b1->id)) {  // Dawn rejected the group: never encoded
                ++stats.skip_invalid_bind_group_sets;
                if (b1->group < 32) e.invalid_binds |= 1u << b1->group;
                return;
            }
            if (b1->group < 32) e.invalid_binds &= ~(1u << b1->group);
            e.bind(b1->group, bg, {}, nullptr);
            if (b1->group == 0) e.group0_bound = true;
            if (b1->group < 8) e.bound_groups |= static_cast<uint8_t>(1u << b1->group);
            if (b1->group > 0 && b1->group < kFitMaxGroups) {
                e.stream_groups[b1->group] = {bg, {}, nullptr};
                e.overridden &= static_cast<uint8_t>(~(1u << b1->group));
            }
        } else if (const auto* rb = std::get_if<ReadbackCmd>(&cmd)) {
            e.end_for_copy();  // _recordReadbackCopy: pc.endPass(); the title's state survives
            HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::Readback);
            record_readback_copy(e.enc, rb->req);
        } else if (const auto* ct = std::get_if<CopyTextureCmd>(&cmd)) {
            e.end_for_copy();
            HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::TitleCopy);
            record_texture_copy(e.enc, *ct);
        } else if (const auto* qc = std::get_if<QueryCmd>(&cmd)) {
            run_query(e, *qc);
        } else if (const auto* rq = std::get_if<ResolveQueryCmd>(&cmd)) {
            e.end_active();
            resolve_query(e, *rq);
        }
    }

    // ---- guest query heaps (kGpuOpcodeCreateQuerySet / Query / ResolveQuery) ----

    // Adds each entry's pool slots (u64 sample counts; `slots[first ..]`) to its result (flags: 1 start from
    // zero, 2 binary).
    static constexpr const char* kOcclusionFoldWgsl = R"(
struct Entry { dst: u32, first: u32, count: u32, flags: u32 }
@group(0) @binding(0) var<storage, read> pool: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> entries: array<Entry>;
@group(0) @binding(2) var<storage, read_write> results: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> slots: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&entries)) { return; }
  let e = entries[id.x];
  var lo = 0u;
  var hi = 0u;
  if ((e.flags & 1u) == 0u) { lo = results[e.dst].x; hi = results[e.dst].y; }
  for (var i = 0u; i < e.count; i++) {
    let v = pool[slots[e.first + i]];
    let s = lo + v.x;
    hi = hi + v.y + select(0u, 1u, s < lo);
    lo = s;
  }
  if ((e.flags & 2u) != 0u) { lo = select(0u, 1u, lo != 0u || hi != 0u); hi = 0u; }
  results[e.dst] = vec2<u32>(lo, hi);
}
)";

    bool ensure_occlusion_pool() {
        if (occ_pool && occ_pool_resolve && occ_fold_pipeline) return true;
        wgpu::QuerySetDescriptor qd{};
        qd.type = wgpu::QueryType::Occlusion;
        qd.count = kOcclusionPoolSlots;
        occ_pool = device.CreateQuerySet(&qd);
        wgpu::BufferDescriptor bd{};
        bd.size = uint64_t{kOcclusionPoolSlots} * 8;
        bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::Storage;
        occ_pool_resolve = device.CreateBuffer(&bd);
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {kOcclusionFoldWgsl, WGPU_STRLEN};
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        md.label = {"playgta6-occlusion-fold", WGPU_STRLEN};
        wgpu::ComputePipelineDescriptor cd{};
        cd.compute.module = device.CreateShaderModule(&md);
        cd.compute.entryPoint = {"main", 4};
        occ_fold_pipeline = device.CreateComputePipeline(&cd);
        return occ_pool && occ_pool_resolve && occ_fold_pipeline;
    }

    // The storage of a guest query heap: occlusion results (zero until a query ends) or a timestamp set.
    void create_query_set(const GpuCreateQuerySetPayload& c) {
        if (c.count == 0 || c.count > kOcclusionPoolSlots) {
            ++stats.query_unsupported;
            return;
        }
        auto qs = std::make_shared<GuestQuerySet>();
        qs->kind = c.kind;
        qs->count = c.count;
        wgpu::BufferDescriptor bd{};
        bd.size = uint64_t{c.count} * 8;
        if (c.kind == GpuQuerySetKind::Occlusion && ensure_occlusion_pool()) {
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc;
            qs->results = device.CreateBuffer(&bd);
        } else if (c.kind == GpuQuerySetKind::Timestamp && features.timestamp_query) {
            wgpu::QuerySetDescriptor qd{};
            qd.type = wgpu::QueryType::Timestamp;
            qd.count = c.count;
            qs->stamps = device.CreateQuerySet(&qd);
            bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
            qs->resolve = device.CreateBuffer(&bd);
        } else {
            ++stats.query_unsupported;  // no timestamp-query on this device (or an unknown kind)
            return;
        }
        query_sets[c.id] = std::move(qs);
        ++stats.query_sets_created;
    }

    // ---- --dump-probe (native_executor.h): occlusion counts of a dumped frame's draws as run / covering ----

    std::filesystem::path dump_dir_now() const {
        const std::filesystem::path base =
            options.dump_targets_dir.empty() ? shot_dir / "targets" : std::filesystem::path(options.dump_targets_dir);
        return base / ("present-" + std::to_string(frame_count));
    }
    bool probe_on() const { return !options.dump_targets_at.empty() && (options.dump_probe_all || !options.dump_probe.empty()); }
    static constexpr size_t kMaxProbesPerEncoder = 1024;
    std::unordered_map<uint64_t, std::shared_ptr<RenderPipelineEntry>> probe_pipes;  // by pipeline id and pass formats
    struct ProbeRead {
        wgpu::Buffer buf;  // MapRead, `slots` u64 occlusion results
        uint32_t slots = 0;
        std::vector<Encoder::Probe> probes;
        std::filesystem::path dir;
    };
    std::vector<ProbeRead> probe_reads;  // resolved this encoder, mapped by probe_collect after the submit

    // The probe variant of a pipeline: its shaders and layout (so the bound groups stay valid), the pass's
    // attachment formats, depth / stencil Always, no depth / stencil / colour writes, culling off, full sample mask.
    const wgpu::RenderPipeline* probe_pipeline(uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf,
                                               std::string* why) {
        if (!base.rebuild || !base.rebuild->layout || base.auto_meta.remap) {
            *why = "auto / remapped layout";
            return nullptr;
        }
        const PipelineRebuild& rb = *base.rebuild;
        if (rb.fs) {
            const ShaderBindingAccess& acc = access_of(*rb.fs);
            bool writes = !acc.known;
            for (const BindingAccessEntry& b : acc.entries) writes = writes || b.access == BindingAccess::Written;
            if (writes) {
                *why = "fragment stage writes storage";
                return nullptr;
            }
        }
        const uint64_t key = uint64_t{id} * 0x9E3779B97F4A7C15ull ^ (pf.known ? pf.hash() : 0);
        auto [it, fresh] = probe_pipes.try_emplace(key);
        if (fresh) {
            it->second = std::make_shared<RenderPipelineEntry>();
            GpuCreateRenderPipeline2Payload h = rb.h;
            GpuRenderPipelineKey& k = h.key;
            constexpr uint8_t always = 8;  // compare function code (wgpu_compare)
            k.depth_stencil.depth_compare = always;
            k.depth_stencil.depth_write_enabled = 0;
            for (GpuStencilFaceKey* f : {&k.depth_stencil.stencil_front, &k.depth_stencil.stencil_back})
                *f = GpuStencilFaceKey{always, 0, 0, 0};
            k.depth_stencil.stencil_write_mask = 0;
            k.depth_stencil.depth_bias = 0;
            k.depth_stencil.depth_bias_slope_scale_bits = 0;
            k.depth_stencil.depth_bias_clamp_bits = 0;
            k.primitive.cull_mode = 0;
            for (GpuColorTargetKey& t : k.color_targets) {
                t.write_mask = 0;
                t.blend_enabled = 0;
            }
            k.multisample.mask = 0xFFFFFFFFu;
            k.multisample.alpha_to_coverage_enabled = 0;
            if (!build_render_pipeline2(h, &*rb.layout, *rb.vs, rb.fs.get(), pf.known ? &pf : nullptr, it->second.get()))
                it->second->failed = true;
        }
        const RenderPipelineEntry& pe = *it->second;
        const wgpu::RenderPipeline& p = resolve(pe);
        if (pe.failed || !p) {
            *why = "probe pipeline failed";
            return nullptr;
        }
        return &p;
    }

    // Before a draw: whether it is probed (the index of its Encoder::Probe, the passed-query begun), else -1.
    int probe_begin(Encoder& e) {
        if (!probe_on() || !dump_wanted_now() || !e.rpass || !e.active_pipeline) return -1;
        auto it = render_pipelines.find(*e.active_pipeline);
        if (it == render_pipelines.end()) return -1;
        const RenderPipelineEntry& base = it->second;
        if (!options.dump_probe_all) {
            bool hit = false;
            for (uint64_t h : options.dump_probe) hit = hit || h == base.perf_hash || h == base.vs_hash || h == base.fs_hash;
            if (!hit) return -1;
        }
        if (e.probes.size() >= kMaxProbesPerEncoder) return -1;
        Encoder::Probe pr;
        pr.hash = base.perf_hash;
        pr.pass = dump_passes.empty() ? 0 : static_cast<uint32_t>(dump_passes.size() - 1);
        if (!e.explicit_pass || !occ_pool) pr.skipped = "not in an explicit pass with the occlusion pool";
        else if (e.occ_seg_open) pr.skipped = "a guest occlusion query is active";
        else if (e.occ_used + 2 > kOcclusionPoolSlots) pr.skipped = "occlusion pool full";
        else if (const wgpu::RenderPipeline* p = probe_pipeline(*e.active_pipeline, base, e.pass_fmt, &pr.skipped)) pr.pipe = *p;
        e.probes.push_back(std::move(pr));
        Encoder::Probe& q = e.probes.back();
        if (!q.skipped.empty()) return -1;
        q.passed_slot = e.occ_used;
        q.covered_slot = e.occ_used + 1;
        e.occ_used += 2;
        e.rpass.BeginOcclusionQuery(q.passed_slot);
        return static_cast<int>(e.probes.size() - 1);
    }

    // After the title's draw: ends its query, draws it again with the probe variant under the second one and puts
    // the title's pipeline back (the bound groups, buffers and dynamic state stay).
    template <class Draw>
    void probe_end(Encoder& e, int idx, const Draw& draw) {
        e.rpass.EndOcclusionQuery();
        const Encoder::Probe& q = e.probes[static_cast<size_t>(idx)];
        e.set_render_pipeline(q.pipe);
        e.rpass.BeginOcclusionQuery(q.covered_slot);
        draw();
        e.rpass.EndOcclusionQuery();
        e.set_render_pipeline(e.cur_rpipe);
    }

    // No pass open, before occ_fold resets the pool: copies the encoder's probe results out.
    void probe_resolve(Encoder& e) {
        if (e.probes.empty()) return;
        ProbeRead r;
        for (const Encoder::Probe& q : e.probes)
            if (q.skipped.empty()) r.slots = std::max(r.slots, q.covered_slot + 1);
        if (r.slots) {
            wgpu::BufferDescriptor bd{};
            bd.size = uint64_t{r.slots} * 8;
            bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
            wgpu::Buffer resolved = device.CreateBuffer(&bd);
            e.enc.ResolveQuerySet(occ_pool, 0, r.slots, resolved, 0);
            bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            r.buf = device.CreateBuffer(&bd);
            e.enc.CopyBufferToBuffer(resolved, 0, r.buf, 0, bd.size);
        }
        r.probes = std::move(e.probes);
        e.probes.clear();
        r.dir = dump_dir_now();
        probe_reads.push_back(std::move(r));
    }

    static void probe_write(const ProbeRead& r, const uint64_t* results) {
        std::string text;
        for (const Encoder::Probe& q : r.probes) {
            if (!q.skipped.empty()) {
                char buf[96];
                std::snprintf(buf, sizeof buf, "pass %u draw 0x%016llx not probed: ", q.pass,
                              static_cast<unsigned long long>(q.hash));
                text += buf + q.skipped + "\n";
            } else {
                text += probe_text(q.pass, q.hash, results ? results[q.passed_slot] : 0,
                                   results ? results[q.covered_slot] : 0) +
                        (results ? "" : " (read-back failed)") + "\n";
            }
        }
        std::error_code ec;
        std::filesystem::create_directories(r.dir, ec);
        std::ofstream f(r.dir / "probes.txt", std::ios::binary | std::ios::app);
        f << text;
        std::fprintf(stderr, "[native_exec] draw probes (%s):\n%s", (r.dir / "probes.txt").string().c_str(), text.c_str());
    }

    // After the submit: maps each resolved probe buffer and appends its lines to probes.txt.
    void probe_collect() {
        for (ProbeRead& r : probe_reads) {
            if (!r.buf) {
                probe_write(r, nullptr);
                continue;
            }
            struct Pending {
                Impl* self;
                ProbeRead r;
            };
            auto* pend = new Pending{this, std::move(r)};
            ++pending_maps;
            const wgpu::Buffer buf = pend->r.buf;
            buf.MapAsync(
                wgpu::MapMode::Read, 0, uint64_t{pend->r.slots} * 8, wgpu::CallbackMode::AllowProcessEvents,
                [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                    if (st == wgpu::MapAsyncStatus::Success) {
                        const auto* v =
                            static_cast<const uint64_t*>(pd->r.buf.GetConstMappedRange(0, uint64_t{pd->r.slots} * 8));
                        probe_write(pd->r, v);
                        pd->r.buf.Unmap();
                    } else {
                        probe_write(pd->r, nullptr);
                    }
                    --pd->self->pending_maps;
                    delete pd;
                },
                pend);
        }
        probe_reads.clear();
    }

    // ---- --dump-inputs (native_executor.h): the buffers a dumped frame's draws of the given pipelines read ----

    static constexpr uint32_t kMaxInputDumpsPerHash = 3;
    // Bound ranges are read whole up to 64 MiB: a per-instance storage buffer is often zero at its start only.
    static constexpr uint64_t kInputDumpVertexCap = 256 * 1024, kInputDumpBindCap = 64ull << 20;
    std::unordered_map<uint64_t, uint32_t> inputs_taken;  // per matched hash, in the dumped frame inputs_frame
    uint64_t inputs_frame = ~uint64_t{0};
    uint32_t inputs_seq = 0;
    struct InputRead {
        wgpu::Buffer buf;  // MapRead: the cap's ranges at their `at`
        uint64_t bytes = 0;
        Encoder::InputCap cap;
        std::filesystem::path dir;
    };
    std::vector<InputRead> input_reads;  // copied this encoder, mapped by inputs_collect after the submit

    // After a draw: whether it is dumped; if so its layout, arguments and bound ranges are noted (copied when the
    // pass ends: buffers keep what the pass read until then, a later pass of the encoder may overwrite them).
    void inputs_note(Encoder& e, const char* kind, uint32_t count, uint32_t instances, uint32_t first, int32_t base_vertex,
                     uint32_t first_instance, const wgpu::Buffer* indirect, uint64_t indirect_offset) {
        if (!dump_wanted_now() || !e.rpass || !e.active_pipeline) return;
        auto it = render_pipelines.find(*e.active_pipeline);
        if (it == render_pipelines.end()) return;
        const RenderPipelineEntry& base = it->second;
        uint64_t hit = 0;
        for (uint64_t h : options.dump_inputs)
            if (h == base.perf_hash || h == base.vs_hash || h == base.fs_hash) hit = h;
        if (!hit) return;
        if (inputs_frame != frame_count) {
            inputs_frame = frame_count;
            inputs_taken.clear();
        }
        if (inputs_taken[hit]++ >= kMaxInputDumpsPerHash) return;
        const bool plain = !std::strcmp(kind, "draw"), indexed = !std::strcmp(kind, "indexed");
        Encoder::InputCap cap;
        cap.seq = inputs_seq++;
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "input %u: pass %u pipeline %u perf 0x%016llx vs 0x%016llx fs 0x%016llx %s count %u instances %u "
                      "first %u base_vertex %d first_instance %u",
                      cap.seq, dump_passes.empty() ? 0u : static_cast<uint32_t>(dump_passes.size() - 1), *e.active_pipeline,
                      static_cast<unsigned long long>(base.perf_hash), static_cast<unsigned long long>(base.vs_hash),
                      static_cast<unsigned long long>(base.fs_hash), kind, count, instances, first, base_vertex, first_instance);
        cap.head = buf;
        const auto add = [&](const wgpu::Buffer& b, uint64_t off, uint64_t size, uint64_t cap_bytes, std::string label) {
            WatchCopy c;
            std::snprintf(buf, sizeof buf, " buf %u/%llu +%llu size %llu", watch_buffer_id(b),
                          static_cast<unsigned long long>(b ? b.GetSize() : 0), static_cast<unsigned long long>(off),
                          static_cast<unsigned long long>(size));
            label += buf;
            if (!b || !(b.GetUsage() & wgpu::BufferUsage::CopySrc) || !watch_copy_range(b.GetSize(), off, size, cap_bytes, &c)) {
                cap.head += "\n  " + label + " (not read)";
                return;
            }
            cap.ranges.push_back({std::move(label), b, c, 0});
        };
        // The vertex layout the pipeline was built with (the title's key) and the bound vertex buffers.
        uint32_t strides[8] = {};
        uint8_t steps[8] = {};
        if (base.rebuild) {
            const GpuRenderPipelineKey& k = base.rebuild->h.key;
            const uint32_t nb = std::min<uint32_t>(k.vertex_buffer_count, 8);
            for (uint32_t i = 0; i < nb; ++i) {
                strides[i] = k.vertex_buffers[i].array_stride;
                steps[i] = k.vertex_buffers[i].step_mode;
                std::snprintf(buf, sizeof buf, "\n  layout vb%u stride %u step %u:", i, strides[i], steps[i]);
                cap.head += buf;
                for (uint32_t a = 0; a < std::min<uint32_t>(k.vertex_attribute_count, 16); ++a) {
                    const GpuVertexAttributeKey& at = k.vertex_attributes[a];
                    if (at.buffer_index != i) continue;
                    std::snprintf(buf, sizeof buf, " loc%u fmt%u +%u", at.shader_location, at.format, at.offset);
                    cap.head += buf;
                }
            }
            cap.vs = base.rebuild->vs;
            cap.fs = base.rebuild->fs;
        }
        for (uint32_t i = 0; i < 8; ++i) {
            if (!e.vbs[i].buffer) continue;
            // From the draw's first vertex / instance on (when the step and stride are known); an indexed draw's
            // highest index is not known here, so its range runs to the cap.
            uint64_t from = 0, size = kInputDumpVertexCap;
            const bool inst = steps[i] == 2;
            const int64_t first_el = inst ? int64_t{first_instance} : plain ? int64_t{first} : int64_t{base_vertex};
            if (strides[i] && !indirect) {
                from = static_cast<uint64_t>(std::max<int64_t>(first_el, 0)) * strides[i];
                if (inst) size = uint64_t{std::max(instances, 1u)} * strides[i];
                else if (plain) size = uint64_t{count} * strides[i];
            }
            add(e.vbs[i].buffer, e.vbs[i].offset + from, size, kInputDumpVertexCap, "vb" + std::to_string(i));
        }
        const uint64_t isz = e.ib_format == wgpu::IndexFormat::Uint32 ? 4 : 2;
        const std::string ib_label = std::string("ib u") + (isz == 4 ? "32" : "16");
        if (e.ib && indexed)
            add(e.ib, e.ib_offset + uint64_t{first} * isz, uint64_t{count} * isz, kInputDumpVertexCap, ib_label);
        else if (e.ib && indirect && !std::strcmp(kind, "indexed-indirect"))
            add(e.ib, e.ib_offset, kInputDumpVertexCap, kInputDumpVertexCap, ib_label);
        if (indirect) add(*indirect, indirect_offset, 20, 20, "indirect args");
        // A layout:'auto' remap pipeline: the stream's group 0 the remap picked from (binding, kind, dummy, buffer)
        // and the WGSL bindings it filled (by number, else by kind in order).
        if (base.auto_meta.remap && remap.has_last_render && remap.last_render.desc) {
            static const char* const kinds[] = {"uniform", "ro-storage", "storage", "texture", "storage-texture", "sampler"};
            const BgDesc& d = *remap.last_render.desc;
            cap.head += "\n  remap " + std::string(base.auto_meta.by_binding ? "by binding" : "by kind") + ", wgsl:";
            for (const WgslBinding& b : base.auto_meta.bindings)
                cap.head += " b" + std::to_string(b.binding) + "=" + kinds[static_cast<size_t>(b.kind) % 6];
            cap.head += "\n  remap source bg " + std::to_string(remap.last_render.id) + ":";
            for (size_t i = 0; i < d.model.size(); ++i) {
                const RemapResource& m = d.model[i];
                cap.head += " b" + std::to_string(m.binding) + "=" + kinds[static_cast<size_t>(m.kind) % 6];
                if (m.is_dummy) cap.head += "(dummy)";
                if (i < d.handles.size() && d.handles[i].buffer) {
                    std::snprintf(buf, sizeof buf, "(buf %u +%llu size %llu usage 0x%x)", watch_buffer_id(d.handles[i].buffer),
                                  static_cast<unsigned long long>(m.buffer_offset),
                                  static_cast<unsigned long long>(m.buffer_size), m.buffer_usage.value_or(0));
                    cap.head += buf;
                }
            }
        }
        for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
            if (!(e.want_mask & (1u << g))) continue;
            const auto& w = e.want[g];
            auto bit = bg_infos.find(w.group.Get());
            if (bit == bg_infos.end() || !bit->second) {
                cap.head += "\n  g" + std::to_string(g) + " (no buffer record)";
                continue;
            }
            for (const BgBufInfo& bi : bit->second->bufs) {
                const uint64_t off = watch_bound_offset(bi.offset, bi.dyn_rank, w.offsets);
                add(bi.buffer, off, bi.size, kInputDumpBindCap,
                    "g" + std::to_string(g) + " b" + std::to_string(bi.binding) + (bi.dyn_rank >= 0 ? " dyn" : "") +
                        (bi.writable ? " rw" : ""));
            }
            // Entries the stream left null (or bound to something unusable here): an executor dummy, all zeros.
            for (const auto& [binding, res] : bit->second->dummies)
                cap.head += "\n  g" + std::to_string(g) + " b" + std::to_string(binding) +
                            (res == 0 ? " null (dummy)" : " dummy (stream resource " + std::to_string(res) + ")");
        }
        e.input_caps.push_back(std::move(cap));
    }

    // Outside a pass (the dumped draws' pass ended): copies the noted ranges into one staging buffer per draw.
    void inputs_copy(Encoder& e) {
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::InputsCopy);
        for (Encoder::InputCap& cap : e.input_caps) {
            InputRead r;
            for (Encoder::InputCap::Range& rg : cap.ranges) {
                rg.at = r.bytes;
                r.bytes += (rg.c.size + 255) & ~uint64_t{255};
            }
            if (r.bytes) {
                wgpu::BufferDescriptor bd{};
                bd.size = r.bytes;
                bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
                r.buf = device.CreateBuffer(&bd);
                for (const Encoder::InputCap::Range& rg : cap.ranges)
                    e.enc.CopyBufferToBuffer(rg.buf, rg.c.offset, r.buf, rg.at, rg.c.size);
            }
            r.cap = std::move(cap);
            r.dir = dump_dir_now();
            input_reads.push_back(std::move(r));
        }
        e.input_caps.clear();
    }

    static void inputs_write(const InputRead& r, const uint8_t* data) {
        std::error_code ec;
        const std::filesystem::path sub = r.dir / "inputs";
        std::filesystem::create_directories(sub, ec);
        std::string text = r.cap.head;
        const std::string stem = std::to_string(r.cap.seq) + "-";
        for (size_t i = 0; i < r.cap.ranges.size(); ++i) {
            const Encoder::InputCap::Range& rg = r.cap.ranges[i];
            text += "\n  " + rg.label + " read +" + std::to_string(rg.c.offset) + " " + std::to_string(rg.c.size) + ": ";
            if (!data) {
                text += "(read-back failed)";
                continue;
            }
            const uint8_t* p = data + rg.at;
            text += input_range_stats_text(p, static_cast<size_t>(rg.c.size));
            std::ofstream(sub / (stem + std::to_string(i) + ".bin"), std::ios::binary)
                .write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(rg.c.size));
        }
        if (r.cap.vs && !r.cap.vs->code.empty()) std::ofstream(sub / (stem + "vs.wgsl"), std::ios::binary) << r.cap.vs->code;
        if (r.cap.fs && !r.cap.fs->code.empty()) std::ofstream(sub / (stem + "fs.wgsl"), std::ios::binary) << r.cap.fs->code;
        text += "\n";
        std::ofstream(r.dir / "inputs.txt", std::ios::binary | std::ios::app) << text;
        std::fprintf(stderr, "[native_exec] draw inputs (%s):\n%s", (r.dir / "inputs.txt").string().c_str(), text.c_str());
    }

    // After the submit: maps each staging buffer and appends the draw's lines to inputs.txt.
    void inputs_collect() {
        for (InputRead& r : input_reads) {
            if (!r.buf) {
                inputs_write(r, nullptr);
                continue;
            }
            struct Pending {
                Impl* self;
                InputRead r;
            };
            auto* pend = new Pending{this, std::move(r)};
            ++pending_maps;
            const wgpu::Buffer buf = pend->r.buf;
            buf.MapAsync(
                wgpu::MapMode::Read, 0, pend->r.bytes, wgpu::CallbackMode::AllowProcessEvents,
                [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                    if (st == wgpu::MapAsyncStatus::Success) {
                        inputs_write(pd->r, static_cast<const uint8_t*>(pd->r.buf.GetConstMappedRange(0, pd->r.bytes)));
                        pd->r.buf.Unmap();
                    } else {
                        inputs_write(pd->r, nullptr);
                    }
                    --pd->self->pending_maps;
                    delete pd;
                },
                pend);
        }
        input_reads.clear();
    }

    // Before a draw in the active render pass: the active occlusion queries count it, in a pool slot begun
    // at the first such draw of this pass segment (ended by occ_seg_close when the segment ends or the set
    // of active queries changes).
    void occ_before_draw(Encoder& e) {
        if (e.occ.empty() || e.occ_seg_open || !e.rpass) return;
        if (e.occ_used >= kOcclusionPoolSlots) {
            for (GuestOcclusionQuery& q : e.occ) {
                if (!q.lost) ++stats.query_pool_exhausted;
                q.lost = true;
            }
            return;
        }
        for (GuestOcclusionQuery& q : e.occ) q.slots.push_back(e.occ_used);
        e.rpass.BeginOcclusionQuery(e.occ_used);
        ++e.occ_used;
        e.occ_seg_open = true;
        ++stats.query_occlusion_segments;
    }

    void run_query(Encoder& e, const QueryCmd& c) {
        const GuestQuerySet& qs = *c.set;
        if (c.q.index >= qs.count) {
            ++stats.query_unsupported;
            return;
        }
        if (qs.kind == GpuQuerySetKind::Timestamp) {
            if (c.q.op == 1 && c.q.type == 2) write_timestamp(e, qs, c.q.index);
            else ++stats.query_unsupported;
            return;
        }
        if (c.q.type > 1) {
            ++stats.query_unsupported;
            return;
        }
        auto it = std::find_if(e.occ.begin(), e.occ.end(),
                               [&](const GuestOcclusionQuery& q) { return q.set == c.set && q.index == c.q.index; });
        if ((c.q.op == 0) == (it != e.occ.end())) {
            ++stats.query_unsupported;  // a begin of an active query, an end of one not begun
            return;
        }
        e.occ_seg_close();  // the next draw counts for the new set of active queries
        if (c.q.op == 0) {
            GuestOcclusionQuery q;
            q.set = c.set;
            q.index = c.q.index;
            q.binary = c.q.type == 1;
            e.occ.push_back(std::move(q));
            ++stats.query_begins;
            return;
        }
        e.occ_done.push_back(std::move(*it));
        e.occ.erase(it);
        ++stats.query_ends;
    }

    // A timestamp at this point of the stream: inside the pass with timestamps-inside-passes, else in an
    // empty compute pass between the two halves of the split pass (or between passes).
    void write_timestamp(Encoder& e, const GuestQuerySet& qs, uint32_t index) {
        if ((e.rpass || e.cpass) && features.timestamp_inside_passes) {
            if (e.rpass) e.rpass.WriteTimestamp(qs.stamps, index);
            else e.cpass.WriteTimestamp(qs.stamps, index);
            ++stats.query_timestamps;
            return;
        }
        const bool render = static_cast<bool>(e.rpass), compute = static_cast<bool>(e.cpass);
        if (render || compute) {
            e.end_segment();
            ++stats.query_timestamp_splits;
        }
        wgpu::PassTimestampWrites tw{};
        tw.querySet = qs.stamps;
        tw.beginningOfPassWriteIndex = index;
        tw.endOfPassWriteIndex = wgpu::kQuerySetIndexUndefined;
        wgpu::ComputePassDescriptor cd{};
        cd.timestampWrites = &tw;
        e.enc.BeginComputePass(&cd).End();
        if (render) e.resume_render();
        else if (compute) e.resume_compute();
        ++stats.query_timestamps;
    }

    // Folds this encoder's ended occlusion queries (with `active`, also what the active one counted so
    // far: it goes on adding in the next encoder) into their heaps' results. No pass may be open.
    void occ_fold(Encoder& e, bool active) {
        std::vector<GuestOcclusionQuery> todo = std::move(e.occ_done);
        e.occ_done.clear();
        if (active) {
            for (GuestOcclusionQuery& q : e.occ) {
                todo.push_back(q);
                q.reset = false;
                q.slots.clear();
            }
            occ_carry = e.occ;
        }
        // The encoder is about to be submitted: the next one starts the pool over.
        const uint32_t used = e.occ_used;
        if (active) e.occ_used = 0;
        if (todo.empty()) return;
        // Per heap, its entries {result index, first of its slots, slot count, flags} and their slot lists; a later
        // begin of the same query replaces an earlier one (whose result it would overwrite anyway).
        struct Group {
            GuestQuerySet* set;
            std::vector<uint32_t> words, slots;
        };
        std::vector<Group> groups;
        for (size_t i = 0; i < todo.size(); ++i) {
            const GuestOcclusionQuery& q = todo[i];
            if (q.lost || !q.set || !q.set->results) continue;
            bool superseded = false;
            for (size_t j = i + 1; j < todo.size() && !superseded; ++j)
                superseded = todo[j].set == q.set && todo[j].index == q.index && todo[j].reset;
            if (superseded) continue;
            auto g = std::find_if(groups.begin(), groups.end(), [&](const Group& x) { return x.set == q.set.get(); });
            if (g == groups.end()) g = groups.insert(groups.end(), Group{q.set.get(), {}, {}});
            g->words.insert(g->words.end(), {q.index, static_cast<uint32_t>(g->slots.size()),
                                             static_cast<uint32_t>(q.slots.size()),
                                             (q.reset ? 1u : 0u) | (q.binary ? 2u : 0u)});
            g->slots.insert(g->slots.end(), q.slots.begin(), q.slots.end());
        }
        if (groups.empty()) return;
        if (used > 0) e.enc.ResolveQuerySet(occ_pool, 0, used, occ_pool_resolve, 0);
        wgpu::ComputePassEncoder pass = e.enc.BeginComputePass();
        pass.SetPipeline(occ_fold_pipeline);
        for (Group& g : groups) {
            const std::vector<uint32_t>& words = g.words;
            if (g.slots.empty()) g.slots.push_back(0);  // a binding cannot be empty
            wgpu::BufferDescriptor bd{};
            bd.size = words.size() * sizeof(uint32_t);
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            wgpu::Buffer entries = device.CreateBuffer(&bd);
            queue.WriteBuffer(entries, 0, words.data(), bd.size);
            wgpu::BufferDescriptor sd{};
            sd.size = (g.slots.size() * sizeof(uint32_t) + 15) & ~uint64_t{15};
            sd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            wgpu::Buffer slot_list = device.CreateBuffer(&sd);
            queue.WriteBuffer(slot_list, 0, g.slots.data(), g.slots.size() * sizeof(uint32_t));
            GuestQuerySet* set = g.set;
            wgpu::BindGroupEntry be[4] = {};
            be[0].binding = 0;
            be[0].buffer = occ_pool_resolve;
            be[0].size = uint64_t{kOcclusionPoolSlots} * 8;
            be[1].binding = 1;
            be[1].buffer = entries;
            be[1].size = bd.size;
            be[2].binding = 2;
            be[2].buffer = set->results;
            be[2].size = uint64_t{set->count} * 8;
            be[3].binding = 3;
            be[3].buffer = slot_list;
            be[3].size = sd.size;
            wgpu::BindGroupDescriptor bgd{};
            bgd.layout = occ_fold_pipeline.GetBindGroupLayout(0);
            bgd.entryCount = 4;
            bgd.entries = be;
            pass.SetBindGroup(0, device.CreateBindGroup(&bgd));
            pass.DispatchWorkgroups(static_cast<uint32_t>((words.size() / 4 + 63) / 64));
        }
        pass.End();
    }

    // ResolveQueryData: the queries' 64-bit results into the destination buffer (no pass is open).
    void resolve_query(Encoder& e, const ResolveQueryCmd& c) {
        const GuestQuerySet& qs = *c.set;
        const GpuResolveQueryPayload& r = c.r;
        const uint64_t bytes = uint64_t{r.count} * 8;
        const bool type_ok = qs.kind == GpuQuerySetKind::Timestamp ? r.type == 2 : r.type <= 1;
        if (!c.dst || !type_ok || r.count == 0 || r.first > qs.count || r.count > qs.count - r.first ||
            (r.dst_offset & 7u) != 0 || r.dst_offset > c.dst_size || bytes > c.dst_size - r.dst_offset ||
            !(c.dst.GetUsage() & wgpu::BufferUsage::CopyDst)) {
            ++stats.query_unsupported;
            return;
        }
        if (qs.kind == GpuQuerySetKind::Occlusion) {
            occ_fold(e, false);
            e.enc.CopyBufferToBuffer(qs.results, uint64_t{r.first} * 8, c.dst, r.dst_offset, bytes);
        } else {
            e.enc.ResolveQuerySet(qs.stamps, r.first, r.count, qs.resolve, 0);
            e.enc.CopyBufferToBuffer(qs.resolve, 0, c.dst, r.dst_offset, bytes);
        }
        ++stats.query_resolves;
        stats.query_results_written += r.count;
    }


    // ---- layout:'auto' bind group remap (_getOrCreateRemappedBindGroup / _preparePassCommandsForFlush) ----

    // pipelineCache.getOrCreateDefaultSampler('filtering' | 'comparison')
    wgpu::Sampler fallback_sampler(bool comparison) { return fallback_sampler_kind(comparison ? 2 : 0); }
    // kind: 0 filtering, 1 non-filtering, 2 comparison (DEFAULT_SAMPLER_DESCRIPTORS)
    wgpu::Sampler fallback_sampler_kind(int kind) {
        wgpu::Sampler& s = fallback_samplers[kind];
        if (!s) {
            wgpu::SamplerDescriptor sd{};
            const bool nearest = kind == 1;
            sd.magFilter = nearest ? wgpu::FilterMode::Nearest : wgpu::FilterMode::Linear;
            sd.minFilter = nearest ? wgpu::FilterMode::Nearest : wgpu::FilterMode::Linear;
            sd.mipmapFilter = kind == 0 ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
            if (kind == 2) sd.compare = wgpu::CompareFunction::LessEqual;
            s = device.CreateSampler(&sd);
        }
        return s;
    }

    struct RemapResult {
        enum class Status { Ok, Empty, Unsupported, Invalid } status = Status::Unsupported;
        wgpu::BindGroup group;
        std::shared_ptr<const BgUsage> usage;  // its storage-capable resources (null: none)
    };

    // Slot `slot` of the padded twins for one remapped group (a fresh buffer starts zero; the copy into
    // it clears what follows the range).
    wgpu::Buffer min_size_twin(bool compute, uint32_t slot, uint64_t size) {
        std::vector<wgpu::Buffer>& pool = compute ? min_twins_compute : min_twins_render;
        if (slot >= pool.size()) pool.resize(slot + 1);
        wgpu::Buffer& tb = pool[slot];
        if (!tb || tb.GetSize() < size) {
            wgpu::BufferDescriptor bd{};
            bd.size = std::max<uint64_t>(256, (size + 255) & ~uint64_t{255});
            bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            tb = device.CreateBuffer(&bd);  // a replaced twin stays alive while recorded commands use it
        }
        return tb;
    }

    // Builds (or reuses) the bind group for the auto layout's group 0 from the recorded descriptor of
    // the group the stream bound: each WGSL binding takes the first matching real resource, else a
    // default sampler / a dummy. Dynamic offsets are folded into the static buffer offsets.
    RemapResult get_remapped(Encoder& e, bool compute, uint32_t pipeline_id, const AutoLayoutMeta& meta, uint32_t bg_id,
                             const std::shared_ptr<BgDesc>& desc, const std::vector<uint32_t>& dyn) {
        RemapResult out;
        const bool has_pipeline = compute ? compute_pipelines.count(pipeline_id) != 0 : render_pipelines.count(pipeline_id) != 0;
        if (!has_pipeline) return out;  // 'unsupported': the original command stays
        out.status = RemapResult::Status::Empty;
        if (meta.bindings.empty()) return out;
        if (meta.reflected_over_limits) {  // no group 0 layout within the limits: never bound
            ++stats.remap_over_limit_skips;
            out.status = RemapResult::Status::Invalid;
            return out;
        }

        static const std::vector<RemapResource> kNone;
        const std::vector<RemapResource>& av = desc ? desc->model : kNone;
        std::string dyn_key;
        {
            bool any = false;
            for (uint32_t v : dyn) any = any || v > 0;
            if (any) {
                bool non_zero = false;
                std::string parts;
                for (const RemapResource& r : av) {
                    if (!r.has_dynamic_offset || r.is_dummy) continue;
                    const uint32_t v = r.dynamic_offset_index < dyn.size() ? dyn[r.dynamic_offset_index] : 0;
                    if (v > 0) non_zero = true;
                    if (!parts.empty()) parts += ',';
                    parts += std::to_string(r.binding) + "=" + std::to_string(v);
                }
                if (non_zero) dyn_key = parts;
            }
        }
        auto dit = bg_descs.find(bg_id);
        const bool live = bg_id == 0 || (dit != bg_descs.end() && dit->second == desc);
        const std::string key = std::string(compute ? "c:" : "r:") + std::to_string(pipeline_id) + ":" +
                                std::to_string(bg_id) + (dyn_key.empty() ? "" : "@" + dyn_key);
        if (live) {
            auto cit = remap_cache.find(key);
            if (cit != remap_cache.end() && cit->second.desc == desc.get() && cit->second.gen == meta.gen) {
                ++stats.remap_cache_hits;
                if (cit->second.invalid) {
                    out.status = RemapResult::Status::Invalid;
                } else if (cit->second.group) {
                    out.status = RemapResult::Status::Ok;
                    out.group = cit->second.group;
                    out.usage = cit->second.usage;
                }
                return out;
            }
        }

        wgpu::BindGroupLayout auto_bgl = meta.reflected_bgl0;
        if (!auto_bgl) {
            // layout:'auto' pipeline without reflection: its layout needs the compiled pipeline. Budgeted; past
            // it (or when the compile failed) nothing is bound and nothing is cached. No drop is recorded here: a
            // remap is not a draw / dispatch, and the draw / dispatch that uses the pipeline is dropped and counted
            // (pipeline_pending / pipeline_failed, under its hash) by its own pipeline check.
            if (compute) {
                const wgpu::ComputePipeline* cp = resolve_budgeted(compute_pipelines.find(pipeline_id)->second);
                if (!cp) return out;
                auto_bgl = cp->GetBindGroupLayout(0);
            } else {
                const wgpu::RenderPipeline* rp = resolve_budgeted(render_pipelines.find(pipeline_id)->second);
                if (!rp) return out;
                auto_bgl = rp->GetBindGroupLayout(0);
            }
        }
        wgpu::BindGroup group;
        std::shared_ptr<BgUsage> usage;
        bool remap_invalid = false;
        bool twinned = false;  // a padded twin is bound: the group is not cached (the twin is refilled per bind)
        if (auto_bgl) {
            RemapPicker picker(av, dyn, features.float32_filterable);
            std::vector<wgpu::BindGroupEntry> wes(meta.bindings.size());
            // The padded twins of this group (copied once, after every binding is picked).
            struct TwinCopy {
                wgpu::Buffer src, dst;
                uint64_t offset = 0, data = 0;
            };
            std::vector<TwinCopy> twins;
            for (size_t i = 0; i < meta.bindings.size(); ++i) {
                const WgslBinding& b = meta.bindings[i];
                wgpu::BindGroupEntry& w = wes[i];
                w.binding = b.binding;
                PickResult r = meta.by_binding ? picker.pick_binding(b) : picker.pick(b);
                BufferBindingFit fit;
                wgpu::Buffer twin;
                if (r.kind == PickResult::Kind::Resource && desc->handles[r.index].buffer) {
                    // The device's binding-size rules (binding_fit_model.h), at least the WGSL's minimum size:
                    // extended within the buffer, else a zero-padded twin; no range fits: a dummy.
                    const bool storage = b.kind != WgslBindingKind::Uniform;
                    const uint64_t min_size = i < meta.min_sizes.size() ? meta.min_sizes[i] : 0;
                    fit = fit_buffer_binding(storage, av[r.index].buffer_total, r.offset, r.size, min_size,
                                             storage ? max_storage_binding : max_uniform_binding, true);
                    if (fit.ok && fit.padded) {
                        const wgpu::Buffer& src = desc->handles[r.index].buffer;
                        if ((src.GetUsage() & wgpu::BufferUsage::CopySrc) && r.offset % 4 == 0 &&
                            r.offset + fit.data_size <= src.GetSize()) {
                            twin = min_size_twin(compute, static_cast<uint32_t>(twins.size()), fit.size);
                            twins.push_back({src, twin, r.offset, fit.data_size});
                        } else {
                            fit.ok = false;
                        }
                    }
                    if (!fit.ok) {
                        ++stats.buffer_bindings_dummied;
                        if (min_size) ++stats.remap_min_size_dummies;
                        r = PickResult{PickResult::Kind::Dummy};
                    } else {
                        if (fit.clamped) ++stats.buffer_bindings_clamped;
                        if (fit.extended) ++stats.remap_min_size_extended;
                        if (fit.padded) ++stats.remap_min_size_twins;
                        if ((fit.extended || fit.padded) && ++remap_min_size_logged <= 12)
                            std::fprintf(stderr,
                                         "[native_exec] remap %s pipeline %u binding %u (%s): range %llu at %llu of a "
                                         "%llu-byte buffer < WGSL minimum %llu -> %s\n",
                                         compute ? "compute" : "render", pipeline_id, b.binding,
                                         storage ? "storage" : "uniform", static_cast<unsigned long long>(r.size),
                                         static_cast<unsigned long long>(r.offset),
                                         static_cast<unsigned long long>(av[r.index].buffer_total),
                                         static_cast<unsigned long long>(min_size),
                                         fit.padded ? "zero-padded twin" : "extended in place");
                    }
                }
                if (r.kind == PickResult::Kind::Resource) {
                    const BgHandles& hnd = desc->handles[r.index];
                    w.buffer = twin ? twin : hnd.buffer;
                    w.textureView = hnd.view;
                    w.sampler = hnd.sampler;
                    if (hnd.buffer) {
                        w.offset = twin ? 0 : r.offset;
                        w.size = fit.size > 0 ? fit.size : wgpu::kWholeSize;
                        if (r.folded) ++stats.remap_dynamic_offsets;
                        if (r.dyn_clamped) ++stats.remap_dynamic_clamps;
                    }
                    // Its usage-scope record (usage_scope_model.h) in the kind this WGSL binding uses it as: the
                    // remapped group is checked, snapshotted and skipped like a group the stream created. A
                    // padded twin is a private copy and conflicts with nothing.
                    std::optional<ResUse> ru;
                    BgSnapSrc rs;
                    if (hnd.buffer && !twin && (hnd.buffer.GetUsage() & wgpu::BufferUsage::Storage)) {
                        ResUse u;
                        u.res = hnd.buffer.Get();
                        u.kind = b.kind == WgslBindingKind::Storage           ? UseKind::StorageWrite
                                 : b.kind == WgslBindingKind::ReadOnlyStorage ? UseKind::StorageRead
                                                                              : UseKind::Uniform;
                        u.offset = r.offset;
                        const uint64_t total = hnd.buffer.GetSize();
                        u.size = fit.size > 0 ? fit.size : (total > r.offset ? total - r.offset : 0);
                        u.min_size = i < meta.min_sizes.size() ? meta.min_sizes[i] : 0;
                        ru = u;
                        rs.buffer = hnd.buffer;
                    } else if (hnd.view && hnd.tex_use &&
                               (b.kind == WgslBindingKind::Texture || b.kind == WgslBindingKind::StorageTexture)) {
                        ru = *hnd.tex_use;
                        // a remapped storage texture is write-only (synth_layout_entry) unless reflected otherwise:
                        // counted writable either way
                        ru->kind = b.kind == WgslBindingKind::StorageTexture ? UseKind::StorageTexWrite : UseKind::Sampled;
                        rs = hnd.tex_src;
                    }
                    if (ru) {
                        if (!usage) usage = std::make_shared<BgUsage>();
                        ru->entry = static_cast<uint32_t>(i);
                        usage->m.add(*ru);
                        usage->src.push_back(std::move(rs));
                    }
                } else if (r.kind == PickResult::Kind::FallbackSampler) {
                    w.sampler = fallback_sampler(b.comparison);
                    ++stats.remap_fallback_samplers;
                } else {
                    if (r.dyn_oob) ++stats.remap_dynamic_clamps;
                    if (b.kind == WgslBindingKind::Texture)
                        if (const auto k = picker.pick_integer_texture(b, meta.by_binding))
                            note_remap_sample_type_hint(compute, pipeline_id, b.binding, *av[*k].format);
                    const SynthLayoutEntry se = synth_layout_entry(b);
                    LayoutEntry le;
                    le.binding = se.binding;
                    le.kind = se.kind;
                    le.subtype = se.subtype;
                    le.view_dim = se.view_dim;
                    le.storage_format = se.storage_format;
                    le.multisampled = se.multisampled;
                    le.min_binding_size = se.min_binding_size;
                    for (const LayoutEntry& x : meta.by_binding_entries)
                        if (x.binding == b.binding) {
                            le = x;
                            le.min_binding_size = std::max<uint64_t>(x.min_binding_size, se.min_binding_size);
                        }
                    // The dummy covers the WGSL binding's minimum size too (its reflection can ask for more than
                    // the synthesized entry's default).
                    if (le.kind == 0 && i < meta.min_sizes.size())
                        le.min_binding_size = std::max<uint64_t>(le.min_binding_size, meta.min_sizes[i]);
                    const Dummy d = dummy_resource(le);
                    w.buffer = d.buffer;
                    w.sampler = d.sampler;
                    w.textureView = d.view;
                    w.offset = 0;
                    w.size = wgpu::kWholeSize;
                    ++stats.remap_dummies;
                }
            }
            if (!twins.empty()) {
                // Encoded where the group is bound: the open pass ends around the copies and continues.
                twinned = true;
                const bool split = e.rpass || e.cpass;
                const bool render = static_cast<bool>(e.rpass);
                if (split) {
                    if (render && e.cont_discards) ++stats.usage_split_discards;
                    ++stats.remap_min_size_splits;
                    e.end_segment();
                }
                for (const TwinCopy& t : twins) {
                    if (t.data) e.enc.CopyBufferToBuffer(t.src, t.offset, t.dst, 0, t.data);
                    if (t.dst.GetSize() > t.data) e.enc.ClearBuffer(t.dst, t.data, t.dst.GetSize() - t.data);
                }
                if (split) {
                    if (render) e.resume_render();
                    else e.resume_compute();
                }
            }
            wgpu::BindGroupDescriptor bd{};
            bd.label = {"pg-remap", WGPU_STRLEN};
            bd.layout = auto_bgl;
            bd.entryCount = wes.size();
            bd.entries = wes.data();
            remap_invalid = !created_valid([&] { group = device.CreateBindGroup(&bd); });
            if (remap_invalid && ++remap_invalid_logged <= 8) {
                std::string ents;
                for (size_t i = 0; i < wes.size(); ++i)
                    if (wes[i].buffer)
                        ents += " b" + std::to_string(wes[i].binding) + "=" + std::to_string(wes[i].size) + "@" +
                                std::to_string(wes[i].offset) + "/" + std::to_string(wes[i].buffer.GetSize()) + "(min " +
                                std::to_string(i < meta.min_sizes.size() ? meta.min_sizes[i] : 0) + ")";
                std::fprintf(stderr, "[native_exec] remap %s pipeline %u: bind group rejected; buffers:%s\n",
                             compute ? "compute" : "render", pipeline_id, ents.c_str());
            }
            ++stats.remapped_bind_groups;
            if (usage) {
                usage->layout = auto_bgl;
                usage->entries = wes;
            }
            std::vector<uint8_t> tex_w(wes.size(), 0);
            for (size_t i = 0; i < wes.size(); ++i) tex_w[i] = meta.bindings[i].kind == WgslBindingKind::StorageTexture ? 1 : 0;
            register_bg_info(group, auto_bgl, wes, [&](size_t i, BgBufInfo& bi) {
                bi.writable = meta.bindings[i].kind == WgslBindingKind::Storage;
                return true;
            }, tex_w);
        }
        if (live && !twinned) {
            if (remap_cache.size() >= 8192) remap_cache.clear();
            remap_cache[key] = RemapCacheEntry{remap_invalid ? nullptr : group, remap_invalid ? nullptr : usage,
                                               remap_invalid, desc.get(), meta.gen};
        }
        if (remap_invalid) {
            ++stats.invalid_bind_groups;
            out.status = RemapResult::Status::Invalid;
        } else if (group) {
            out.status = RemapResult::Status::Ok;
            out.group = group;
            out.usage = usage;
        }
        return out;
    }

    // Before a draw / dispatch: the fitted groups the pass has not bound get their dummies.
    // Every draw / dispatch: a group a padded pipeline bound over the stream's own is restored first
    // (unless this pipeline pads it too).
    void bind_fit_dummies(Encoder& e, const FitDummies& fd) {
        if (!e.rpass && !e.cpass) return;
        for (uint32_t g = 1; g < kFitMaxGroups && e.overridden; ++g) {
            const uint8_t bit = static_cast<uint8_t>(1u << g);
            if (!(e.overridden & bit) || (fd.force & bit)) continue;
            e.overridden &= static_cast<uint8_t>(~bit);
            const auto& sg = e.stream_groups[g];
            if (!sg.group) continue;
            e.bind(g, sg.group, sg.offsets, sg.usage);
            ++stats.layout_fit_restores;
        }
        if (!fd.mask) return;
        for (uint32_t g = 0; g < kFitMaxGroups; ++g) {
            const uint8_t bit = static_cast<uint8_t>(1u << g);
            const bool force = (fd.force & bit) != 0;
            if (!(fd.mask & bit) || !fd.groups[g]) continue;
            if (!force && (e.bound_groups & bit)) continue;
            if (force && (e.overridden & bit)) continue;  // still bound from the previous draw
            e.bind(g, fd.groups[g], {}, nullptr);
            e.bound_groups |= bit;
            if (force) e.overridden |= bit;
            ++stats.layout_fit_dummy_binds;
        }
    }

    // SetBindGroup on the compute pass, remembering what the stream bound.
    void cset(Encoder& e, uint32_t g, const wgpu::BindGroup& bg, const uint32_t* offs, size_t n) {
        e.set_compute_bind_group(g, bg, n, offs);
        if (g < e.cbound.size()) {
            e.cbound[g].group = bg;
            e.cbound[g].offsets.assign(offs, offs + n);
            e.alias_replaced &= static_cast<uint8_t>(~(1u << g));
        }
    }

    wgpu::Buffer alias_scratch_buffer(uint64_t size) {
        return alias_scratch_pool.acquire(size, frame_count, [&](uint64_t bucket_bytes) {
            wgpu::BufferDescriptor bd{};
            bd.size = bucket_bytes;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            return device.CreateBuffer(&bd);
        });
    }

    // Post-submit idle / soft-budget trim for storage-alias scratch buffers (alias_scratch_model.h)
    // and idle alias twin textures (`alias_tex_pool`). Must only run after `queue.Submit` when no
    // unsubmitted command encoder can reference a scratch buffer or twin texture.
    void trim_alias_scratch(bool include_tex_pool = true) {
        alias_scratch_pool.end_dispatch();
        const uint64_t live_before = alias_scratch_pool.live_bytes();
        const uint64_t urgent_threshold = std::max(options.alias_scratch_soft_budget_bytes, kAliasScratchUrgentBytes);
        uint64_t pressure_bytes = 0;
        bool pressure_queried = false;
        auto ensure_pressure_bytes = [&]() -> uint64_t {
            if (pressure_queried) return pressure_bytes;
            pressure_queried = true;
            if (device && !lost) {
                pressure_bytes = dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory;
            }
            if (pressure_bytes < kAliasScratchVramPressureBytes) {
                playgta6::os::GpuMemoryUsage g{};
                if (playgta6::os::gpu_memory_usage(&g) && g.local_usage > pressure_bytes) {
                    pressure_bytes = g.local_usage;
                }
            }
            return pressure_bytes;
        };
        uint64_t alloc_bytes = 0;
        if (live_before > options.alias_scratch_soft_budget_bytes && live_before <= urgent_threshold) {
            alloc_bytes = ensure_pressure_bytes();
        }
        const AliasScratchPolicy policy = alias_scratch_effective_policy(
            live_before, options.alias_scratch_soft_budget_bytes, options.alias_scratch_idle_frames, alloc_bytes);
        const size_t evicted = alias_scratch_pool.trim_idle(frame_count, policy, [](wgpu::Buffer& buf) {
            if (buf) buf.Destroy();
        });
        uint64_t buf_freed = 0;
        if (evicted > 0) {
            // Drop cached copy/merge bind groups so none retain references to destroyed scratch buffers
            // (or collide on a newly allocated buffer at the same pointer address).
            alias_kernel_groups.clear();
            const uint64_t live_after = alias_scratch_pool.live_bytes();
            buf_freed = live_before > live_after ? (live_before - live_after) : 0;
        }
        uint64_t tex_freed = 0;
        if (include_tex_pool && !alias_tex_pool.empty()) {
            const bool vram_pressure = ensure_pressure_bytes() >= kAliasScratchVramPressureBytes;
            const uint64_t normal_idle =
                std::max<uint64_t>(options.alias_scratch_idle_frames, kAliasScratchPressureMinIdleFrames);
            const uint64_t tex_idle_limit = vram_pressure ? kAliasScratchPressureMinIdleFrames : normal_idle;
            for (auto it = alias_tex_pool.begin(); it != alias_tex_pool.end();) {
                auto& entries = it->second;
                for (size_t i = 0; i < entries.size();) {
                    const uint64_t last = entries[i].last_used_frame;
                    const uint64_t age = frame_count >= last ? (frame_count - last) : 0;
                    if (age >= tex_idle_limit) {
                        tex_freed += entries[i].bytes;
                        if (entries[i].tex) entries[i].tex.Destroy();
                        if (i + 1 < entries.size()) entries[i] = std::move(entries.back());
                        entries.pop_back();
                    } else {
                        ++i;
                    }
                }
                if (entries.empty()) {
                    alias_tex_used.erase(it->first);
                    it = alias_tex_pool.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto& kv : alias_tex_used) kv.second = 0;
        }
        if (buf_freed + tex_freed >= kAliasScratchTrimDawnMinFreedBytes) {
            maybe_trim_dawn_slack(true, true);
        }
    }

    // Safe post-submit mid-frame reclaim for storage-alias scratch buffers: only called right after
    // all recorded command buffers have been submitted (no open pass, no unsubmitted commands, no
    // active dispatch borrow/merge/snapshot state). Sheds burst allocations (> soft_budget_bytes,
    // e.g. 192 MiB) immediately after mid-frame submits instead of holding them until Present (#2419, #663).
    void maybe_trim_alias_scratch_midframe() {
        if (!device || lost) return;
        if (!should_trim_alias_scratch_midframe(alias_scratch_pool.live_bytes(),
                                                options.alias_scratch_soft_budget_bytes,
                                                alias_scratch_pool.borrowed_buckets(),
                                                alias_merges.size(),
                                                alias_snaps.size())) {
            return;
        }
        trim_alias_scratch(/*include_tex_pool=*/false);
    }

    static bool alias_fmt_depth(wgpu::TextureFormat f) {
        return f == wgpu::TextureFormat::Stencil8 || f == wgpu::TextureFormat::Depth16Unorm ||
               f == wgpu::TextureFormat::Depth24Plus || f == wgpu::TextureFormat::Depth24PlusStencil8 ||
               f == wgpu::TextureFormat::Depth32Float || f == wgpu::TextureFormat::Depth32FloatStencil8;
    }
    static bool alias_fmt_compressed(wgpu::TextureFormat f) {
        return f >= wgpu::TextureFormat::BC1RGBAUnorm && f <= wgpu::TextureFormat::BC7RGBAUnormSrgb;
    }

    // A twin texture to copy a binding's subresource range into (pooled by shape, reused every dispatch).
    wgpu::Texture alias_texture_twin(const wgpu::Texture& src) {
        std::string key;
        const uint32_t k[7] = {static_cast<uint32_t>(src.GetFormat()), static_cast<uint32_t>(src.GetDimension()),
                               src.GetWidth(), src.GetHeight(), src.GetDepthOrArrayLayers(), src.GetMipLevelCount(),
                               static_cast<uint32_t>(src.GetUsage() & wgpu::TextureUsage::StorageBinding)};
        key.assign(reinterpret_cast<const char*>(k), sizeof k);
        auto& pool = alias_tex_pool[key];
        size_t& used = alias_tex_used[key];
        if (used < pool.size()) {
            AliasTexEntry& entry = pool[used++];
            entry.last_used_frame = frame_count;
            return entry.tex;
        }
        wgpu::TextureDescriptor td{};
        td.dimension = src.GetDimension();
        td.size = {src.GetWidth(), src.GetHeight(), src.GetDepthOrArrayLayers()};
        td.format = src.GetFormat();
        td.mipLevelCount = src.GetMipLevelCount();
        td.sampleCount = 1;
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
                   (src.GetUsage() & wgpu::TextureUsage::StorageBinding);
        wgpu::Texture created = device.CreateTexture(&td);
        const uint64_t bytes = tex_bytes(created);
        pool.push_back(AliasTexEntry{std::move(created), bytes, frame_count});
        return pool[used++].tex;
    }

    // The compute kernels that copy / merge buffer ranges inside the pass (no pass split).
    struct AliasKernels {
        wgpu::ComputePipeline copy1, copy2, merge;
        bool ready = false;
    } ak;
    std::unordered_map<std::string, wgpu::BindGroup> alias_kernel_groups;

    void ensure_alias_kernels() {
        if (ak.ready) return;
        auto build = [&](const std::string& body) {
            wgpu::ComputePipelineDescriptor cd{};
            cd.compute.module = make_module(body);
            cd.compute.entryPoint = {"main", WGPU_STRLEN};
            return device.CreateComputePipeline(&cd);
        };
        const std::string head =
            "fn gi(w: vec3<u32>, n: vec3<u32>, l: u32) -> u32 { return (w.y * n.x + w.x) * 64u + l; }\n";
        const std::string sig =
            "@compute @workgroup_size(64) fn main(@builtin(workgroup_id) w: vec3<u32>, "
            "@builtin(num_workgroups) n: vec3<u32>, @builtin(local_invocation_index) l: u32) {\n"
            "  let i = gi(w, n, l);\n";
        ak.copy1 = build(head +
                         "@group(0) @binding(0) var<storage, read> src: array<u32>;\n"
                         "@group(0) @binding(1) var<storage, read_write> d0: array<u32>;\n" +
                         sig + "  if (i < arrayLength(&src) && i < arrayLength(&d0)) { d0[i] = src[i]; }\n}\n");
        ak.copy2 = build(head +
                         "@group(0) @binding(0) var<storage, read> src: array<u32>;\n"
                         "@group(0) @binding(1) var<storage, read_write> d0: array<u32>;\n"
                         "@group(0) @binding(2) var<storage, read_write> d1: array<u32>;\n" +
                         sig +
                         "  if (i < arrayLength(&src) && i < arrayLength(&d0) && i < arrayLength(&d1)) {\n"
                         "    let v = src[i]; d0[i] = v; d1[i] = v; }\n}\n");
        // dst takes every word the writer changed (scratch != the copy the dispatch started from)
        ak.merge = build(head +
                         "@group(0) @binding(0) var<storage, read_write> dst: array<u32>;\n"
                         "@group(0) @binding(1) var<storage, read> cur: array<u32>;\n"
                         "@group(0) @binding(2) var<storage, read> base: array<u32>;\n" +
                         sig +
                         "  if (i < arrayLength(&dst) && i < arrayLength(&cur) && i < arrayLength(&base)) {\n"
                         "    let c = cur[i]; if (c != base[i]) { dst[i] = c; } }\n}\n");
        ak.ready = true;
    }

    struct KBuf {
        wgpu::Buffer buf;
        uint64_t offset, size;
    };
    // Runs a kernel on `words` words with the given buffers (binding i = bufs[i]) as bindings 0..n-1.
    void alias_run_kernel(Encoder& e, const wgpu::ComputePipeline& pl, const std::vector<KBuf>& bufs, uint64_t words) {
        std::string key(1, static_cast<char>(bufs.size()));
        const void* plp = pl.Get();
        key.append(reinterpret_cast<const char*>(&plp), sizeof plp);
        for (const KBuf& b : bufs) {
            const void* p = b.buf.Get();
            key.append(reinterpret_cast<const char*>(&p), sizeof p);
            key.append(reinterpret_cast<const char*>(&b.offset), sizeof b.offset);
            key.append(reinterpret_cast<const char*>(&b.size), sizeof b.size);
        }
        auto it = alias_kernel_groups.find(key);
        if (it == alias_kernel_groups.end()) {
            if (alias_kernel_groups.size() >= 512) alias_kernel_groups.clear();
            std::vector<wgpu::BindGroupEntry> es(bufs.size());
            for (size_t i = 0; i < bufs.size(); ++i) {
                es[i].binding = static_cast<uint32_t>(i);
                es[i].buffer = bufs[i].buf;
                es[i].offset = bufs[i].offset;
                es[i].size = bufs[i].size;
            }
            wgpu::BindGroupDescriptor bd{};
            bd.layout = pl.GetBindGroupLayout(0);
            bd.entryCount = es.size();
            bd.entries = es.data();
            it = alias_kernel_groups.emplace(std::move(key), device.CreateBindGroup(&bd)).first;
        }
        // --gpu-time-split: the kernel is its own segment of the title's pass; the title's key resumes after it.
        const uint64_t seg_prev = e.seg_hash;
        if (e.seg_open)
            e.seg_switch(d3d12_guest::gpu_helper_key(d3d12_guest::GpuHelper::AliasKernel), d3d12_guest::GpuPassKind::Compute);
        e.set_compute_pipeline(pl);
        e.set_compute_bind_group(0, it->second, 0, nullptr);
        const uint64_t groups = (words + 63) / 64;
        const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(groups, max_workgroups_per_dim));
        const uint32_t gy = static_cast<uint32_t>((groups + gx - 1) / gx);
        e.cpass.DispatchWorkgroups(gx, std::max<uint32_t>(gy, 1), 1);
        if (e.seg_open && e.seg_hash != seg_prev) e.seg_switch(seg_prev, d3d12_guest::GpuPassKind::Compute);
        ++stats.storage_alias_copy_dispatches;
    }

    struct AliasSwap {
        uint32_t group = 0;
        size_t entry = 0;
        wgpu::Buffer scratch;  // buffer swap (size bytes at offset), or
        uint64_t offset = 0, size = 0;
        wgpu::TextureView view;  // texture swap
    };
    struct AliasMerge {
        wgpu::Buffer dst;
        uint64_t offset, size;
        wgpu::Buffer cur, base;
        uint64_t base_offset = 0;
    };
    struct AliasSnap {
        uint64_t buffer = 0;
        uint64_t offset = 0;
        uint64_t size = 0;
        wgpu::Buffer scratch;
    };
    // resolve_buffer_aliases scratch: the bound buffer / texture bindings of the dispatch and where they come from.
    struct AliasRef {
        uint32_t group;
        size_t buf;
        const BgInfo* info;
    };
    std::vector<AliasBinding> alias_bs;
    std::vector<AliasRef> alias_refs;
    std::vector<AliasTexBinding> alias_ts;
    std::vector<std::pair<const BgInfo*, size_t>> alias_trefs;
    std::vector<AliasMerge> alias_merges;  // after the dispatch: fold the changed words of each twin writer back
    std::vector<AliasSnap> alias_snaps;    // pre-dispatch read-only snapshots reusable as twin-writer `base`
    struct AliasCopyKey {
        uint64_t buffer, offset, size;
        bool operator==(const AliasCopyKey&) const = default;
    };
    std::vector<AliasCopyKey> alias_prev_copies, alias_cur_copies;  // storage_alias_repeat_prev

    // A new compute pass (after a copy ended the previous one) starts without a pipeline; the title's compute
    // pipeline is still the current one, so set it before the dispatch.
    void restore_compute_pipeline(Encoder& e) {
        if (e.cur_cpipe || !e.cpass || !e.had_explicit_compute || !e.compute_valid || !e.active_compute) return;
        auto pit = compute_pipelines.find(*e.active_compute);
        if (pit == compute_pipelines.end()) return;
        if (const wgpu::ComputePipeline* cp = resolve_budgeted(pit->second)) {
            e.set_compute_pipeline(*cp);
            e.cur_cpipe = *cp;
        }
    }

    // The pipeline and groups of a compute pass as the stream set them (swaps applied to the groups they name).
    void alias_restore_state(Encoder& e, const std::vector<AliasSwap>& swaps) {
        e.alias_swapped.clear();
        if (e.active_compute && e.compute_valid) {
            auto pit = compute_pipelines.find(*e.active_compute);
            if (pit != compute_pipelines.end())
                if (const wgpu::ComputePipeline* cp = resolve_budgeted(pit->second)) e.set_compute_pipeline(*cp);
        }
        for (uint32_t g = 0; g < e.cbound.size(); ++g) {
            const auto& sg = e.cbound[g];
            if (!sg.group) continue;
            wgpu::BindGroup use = sg.group;
            std::vector<uint32_t> offs = sg.offsets;
            auto it = bg_infos.find(sg.group.Get());
            const BgInfo* info =
                it != bg_infos.end() && it->second->group.Get() == sg.group.Get() ? it->second.get() : nullptr;
            if (info && !swaps.empty()) {
                std::vector<wgpu::BindGroupEntry> wes = info->entries;
                bool changed = false;
                for (const AliasSwap& sw : swaps) {
                    if (sw.group != g) continue;
                    wgpu::BindGroupEntry& w = wes[sw.entry];
                    if (sw.view) {
                        w.textureView = sw.view;
                    } else {
                        w.buffer = sw.scratch;
                        w.offset = sw.offset;
                        w.size = sw.size;
                        for (const BgBufInfo& b : info->bufs)
                            if (b.entry == sw.entry && b.dyn_rank >= 0 && static_cast<size_t>(b.dyn_rank) < offs.size())
                                offs[static_cast<size_t>(b.dyn_rank)] = 0;  // the copy already starts at the dynamic offset
                    }
                    changed = true;
                }
                if (changed) {
                    wgpu::BindGroupDescriptor bd{};
                    bd.label = {"pg-alias", WGPU_STRLEN};
                    bd.layout = info->layout;
                    bd.entryCount = wes.size();
                    bd.entries = wes.data();
                    use = device.CreateBindGroup(&bd);
                    e.alias_replaced |= static_cast<uint8_t>(1u << g);
                    for (const AliasSwap& sw : swaps)
                        if (sw.group == g) e.alias_swapped.emplace_back(g, sw.entry);
                }
            }
            e.set_compute_bind_group(g, use, offs.size(), offs.data());
        }
    }

    // After a dispatch that ran on twin scratch buffers: fold the words the shader changed back into the buffer.
    void alias_post_dispatch(Encoder& e) {
        if (!alias_merges.empty()) {
            if (!e.cpass) {
                alias_merges.clear();
            } else {
                for (const AliasMerge& m : alias_merges)
                    alias_run_kernel(
                        e, ak.merge, {{m.dst, m.offset, m.size}, {m.cur, 0, m.size}, {m.base, m.base_offset, m.size}},
                        m.size / 4);
                alias_merges.clear();
                e.alias_replaced = 0;
                alias_restore_state(e, {});
            }
        }
        alias_scratch_pool.end_dispatch();
    }

    // Dawn rejects a dispatch whose writable storage buffer binding overlaps another binding of the same buffer
    // (inside one bind group or across groups), and one that uses a storage-write texture subresource as anything
    // else. Read-only buffer sides are bound through a copy of their range (a kernel inside the pass: no split);
    // a later writable buffer overlapping an earlier one runs on a scratch copy whose changed words are merged back
    // after the dispatch; a texture read side is bound through a twin texture (that needs the pass split).
    void resolve_buffer_aliases(Encoder& e) {
        alias_merges.clear();
        if (!e.cpass) return;
        // Per-dispatch scratch (keeps its capacity).
        std::vector<AliasBinding>& bs = alias_bs;
        std::vector<AliasRef>& refs = alias_refs;
        std::vector<AliasTexBinding>& ts = alias_ts;
        std::vector<std::pair<const BgInfo*, size_t>>& trefs = alias_trefs;
        bs.clear();
        refs.clear();
        ts.clear();
        trefs.clear();
        bool any_writable = false, any_tex_writable = false;
        for (uint32_t g = 0; g < e.cbound.size(); ++g) {
            const auto& sg = e.cbound[g];
            if (!sg.group) continue;
            auto it = bg_infos.find(sg.group.Get());
            if (it == bg_infos.end() || it->second->group.Get() != sg.group.Get()) continue;
            const BgInfo& info = *it->second;
            for (size_t i = 0; i < info.bufs.size(); ++i) {
                const BgBufInfo& b = info.bufs[i];
                AliasBinding ab;
                ab.buffer = reinterpret_cast<uint64_t>(b.buffer.Get());
                ab.group = g;
                ab.binding = b.binding;
                ab.offset = b.offset + (b.dyn_rank >= 0 && static_cast<size_t>(b.dyn_rank) < sg.offsets.size()
                                            ? sg.offsets[static_cast<size_t>(b.dyn_rank)]
                                            : 0);
                ab.size = b.size;
                ab.writable = b.writable;
                any_writable = any_writable || b.writable;
                bs.push_back(ab);
                refs.push_back({g, i, &info});
            }
            for (size_t i = 0; i < info.texs.size(); ++i) {
                const BgTexInfo& t = info.texs[i];
                AliasTexBinding tb;
                tb.texture = reinterpret_cast<uint64_t>(t.meta.tex.Get());
                tb.group = g;
                tb.binding = info.entries[t.entry].binding;
                tb.base_mip = t.meta.base_mip;
                tb.mip_count = t.meta.mip_count;
                tb.base_layer = t.meta.base_layer;
                tb.layer_count = t.meta.layer_count;
                tb.writable = t.writable;
                any_tex_writable = any_tex_writable || t.writable;
                ts.push_back(tb);
                trefs.push_back({&info, i});
            }
        }
        AliasPlan plan;
        if (any_writable) plan = plan_alias_copies(bs);
        TexAliasPlan tplan;
        if (any_tex_writable) tplan = plan_texture_alias(ts);
        stats.storage_alias_unfixable += tplan.unfixable;
        stats.storage_alias_unfixable_tex_writers += tplan.unfixable;
        // Groups the pass still has rebuilt from an earlier dispatch but that no longer need it: back to the stream's.
        uint8_t need = 0;
        for (size_t c : plan.copy) need |= static_cast<uint8_t>(1u << bs[c].group);
        for (size_t c : plan.twin) need |= static_cast<uint8_t>(1u << bs[c].group);
        for (size_t c : tplan.copy) need |= static_cast<uint8_t>(1u << ts[c].group);
        for (uint32_t g = 0; g < e.cbound.size(); ++g) {
            const uint8_t bit = static_cast<uint8_t>(1u << g);
            if ((e.alias_replaced & bit) && !(need & bit)) {
                e.set_compute_bind_group(g, e.cbound[g].group, e.cbound[g].offsets.size(), e.cbound[g].offsets.data());
                e.alias_replaced &= static_cast<uint8_t>(~bit);
            }
        }
        if (plan.copy.empty() && plan.twin.empty() && tplan.copy.empty()) return;

        alias_scratch_pool.begin_dispatch();
        for (auto& kv : alias_tex_used) kv.second = 0;
        std::vector<AliasSwap> swaps;

        // Texture twins: CopyTextureToTexture needs the pass closed, then the pass is re-opened.
        std::vector<std::pair<size_t, wgpu::Texture>> tcopies;
        for (size_t c : tplan.copy) {
            const TexViewMeta& m = trefs[c].first->texs[trefs[c].second].meta;
            const wgpu::Texture& src = m.tex;
            uint64_t* why = nullptr;
            if (src.GetSampleCount() > 1) why = &stats.storage_alias_unfixable_tex_ms;
            else if (alias_fmt_depth(src.GetFormat())) why = &stats.storage_alias_unfixable_tex_depth;
            else if (alias_fmt_compressed(src.GetFormat())) why = &stats.storage_alias_unfixable_tex_bc;
            else if (m.fmt != src.GetFormat() ||
                     (m.aspect != wgpu::TextureAspect::All && m.aspect != wgpu::TextureAspect::Undefined))
                why = &stats.storage_alias_unfixable_tex_view;
            else if (!(src.GetUsage() & wgpu::TextureUsage::CopySrc)) why = &stats.storage_alias_unfixable_tex_copysrc;
            if (why) {
                ++*why;
                ++stats.storage_alias_unfixable;
                continue;
            }
            tcopies.push_back({c, alias_texture_twin(src)});
        }
        if (!tcopies.empty()) {
            const uint8_t saved_subst = e.subst_applied, saved_drop = e.drop_applied;
            e.end_segment();
            HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::UsageSnapshot);
            for (auto& tc : tcopies) {
                const BgTexInfo& ti = trefs[tc.first].first->texs[trefs[tc.first].second];
                const TexViewMeta& m = ti.meta;
                const wgpu::Texture& src = m.tex;
                const bool tex3d = src.GetDimension() == wgpu::TextureDimension::e3D;
                for (uint32_t mip = m.base_mip; mip < m.base_mip + m.mip_count && mip < src.GetMipLevelCount(); ++mip) {
                    wgpu::TexelCopyTextureInfo s{}, d{};
                    s.texture = src;
                    s.mipLevel = mip;
                    s.origin = {0, 0, tex3d ? 0 : m.base_layer};
                    d.texture = tc.second;
                    d.mipLevel = mip;
                    d.origin = s.origin;
                    const wgpu::Extent3D ext{std::max<uint32_t>(1, src.GetWidth() >> mip),
                                             std::max<uint32_t>(1, src.GetHeight() >> mip),
                                             tex3d ? std::max<uint32_t>(1, src.GetDepthOrArrayLayers() >> mip)
                                                   : m.layer_count};
                    e.enc.CopyTextureToTexture(&s, &d, &ext);
                }
                wgpu::TextureViewDescriptor vd{};
                vd.format = m.fmt;
                vd.dimension = m.dim;
                vd.baseMipLevel = m.base_mip;
                vd.mipLevelCount = m.mip_count;
                vd.baseArrayLayer = m.base_layer;
                vd.arrayLayerCount = m.layer_count;
                AliasSwap sw{};
                sw.group = ts[tc.first].group;
                sw.entry = ti.entry;
                sw.view = tc.second.CreateView(&vd);
                swaps.push_back(std::move(sw));
                ++stats.storage_tex_alias_copies;
            }
            ++stats.storage_tex_alias_restarts;
            // The pass state survives the split (Encoder::end_segment / resume_compute); the groups are set below.
            e.resume_compute();
            e.dirty_binds = 0;
            e.subst_applied = saved_subst;
            e.drop_applied = saved_drop;
        }

        // Buffer copies and twin writers: kernels inside the pass.
        auto fit_words = [&](size_t c, uint64_t* words) {
            const AliasBinding& ab = bs[c];
            const BgBufInfo& b = refs[c].info->bufs[refs[c].buf];
            const uint64_t total = b.buffer.GetSize();
            *words = ab.size / 4;
            if (*words == 0 || ab.offset + *words * 4 > total) {
                ++stats.storage_alias_unfixable;
                ++stats.storage_alias_unfixable_buf_range;
                return false;
            }
            return true;
        };
        bool kernels = false;
        // Read-only sides: one copy per binding, or (alias_share_copies) one per group of bindings plan_shared_copies
        // puts together. The bindings it could share are counted either way.
        std::vector<size_t> copyable;
        for (size_t c : plan.copy) {
            uint64_t words;
            if (fit_words(c, &words)) copyable.push_back(c);
        }
        const std::vector<SharedCopy> shared = plan_shared_copies(bs, copyable, storage_offset_align);
        const bool share = alias_share_env >= 0 ? alias_share_env == 1 : options.alias_share_copies;
        std::vector<SharedCopy> runs;
        if (share) {
            runs = shared;
        } else {
            for (size_t c : copyable) runs.push_back({bs[c].buffer, bs[c].offset, bs[c].size, {c}, {0}});
        }
        for (const SharedCopy& sc : shared)
            for (size_t m = 1; m < sc.members.size(); ++m) {
                ++stats.storage_alias_shareable;
                stats.storage_alias_shareable_bytes += bs[sc.members[m]].size;
            }
        alias_snaps.clear();
        for (const SharedCopy& sc : runs) {
            if (!kernels) ensure_alias_kernels();
            kernels = true;
            const size_t lead = sc.members.front();
            const BgBufInfo& lb = refs[lead].info->bufs[refs[lead].buf];
            const uint64_t words = sc.size / 4;
            const uint64_t copy_bytes = words * 4;
            wgpu::Buffer scratch = alias_scratch_buffer((sc.size + 3) / 4 * 4);
            alias_run_kernel(e, ak.copy1, {{lb.buffer, sc.offset, copy_bytes}, {scratch, 0, copy_bytes}}, words);
            stats.storage_alias_copy_bytes += copy_bytes;
            alias_snaps.push_back({sc.buffer, sc.offset, copy_bytes, scratch});
            const AliasCopyKey key{sc.buffer, sc.offset, sc.size};
            if (std::find(alias_prev_copies.begin(), alias_prev_copies.end(), key) != alias_prev_copies.end()) {
                ++stats.storage_alias_repeat_prev;
                stats.storage_alias_repeat_prev_bytes += copy_bytes;
            }
            alias_cur_copies.push_back(key);
            for (size_t m = 0; m < sc.members.size(); ++m) {
                const size_t c = sc.members[m];
                const AliasBinding& ab = bs[c];
                AliasSwap sw{};
                sw.group = ab.group;
                sw.entry = refs[c].info->bufs[refs[c].buf].entry;
                sw.scratch = scratch;
                sw.offset = sc.at[m];
                sw.size = ab.size;
                swaps.push_back(std::move(sw));
                ++stats.storage_alias_copies;
                if (m) {
                    ++stats.storage_alias_shared;
                    stats.storage_alias_shared_bytes += ab.size;
                }
            }
        }
        if (!alias_cur_copies.empty()) alias_prev_copies.swap(alias_cur_copies);
        alias_cur_copies.clear();
        const uint64_t align = storage_offset_align ? storage_offset_align : 1;
        for (size_t c : plan.twin) {
            uint64_t words;
            if (!fit_words(c, &words)) continue;
            if (!kernels) ensure_alias_kernels();
            kernels = true;
            const AliasBinding& ab = bs[c];
            const BgBufInfo& b = refs[c].info->bufs[refs[c].buf];
            const uint64_t twin_bytes = words * 4;
            wgpu::Buffer cur = alias_scratch_buffer((ab.size + 3) / 4 * 4);
            wgpu::Buffer base;
            uint64_t base_offset = 0;
            for (const AliasSnap& snap : alias_snaps) {
                if (snap.buffer == ab.buffer && ab.offset >= snap.offset && twin_bytes <= snap.size &&
                    (ab.offset - snap.offset) <= snap.size - twin_bytes &&
                    (ab.offset - snap.offset) % align == 0) {
                    base = snap.scratch;
                    base_offset = ab.offset - snap.offset;
                    break;
                }
            }
            if (base) {
                alias_run_kernel(e, ak.copy1, {{b.buffer, ab.offset, twin_bytes}, {cur, 0, twin_bytes}}, words);
            } else {
                base = alias_scratch_buffer((ab.size + 3) / 4 * 4);
                alias_run_kernel(
                    e, ak.copy2, {{b.buffer, ab.offset, twin_bytes}, {cur, 0, twin_bytes}, {base, 0, twin_bytes}},
                    words);
                alias_snaps.push_back({ab.buffer, ab.offset, twin_bytes, base});
            }
            AliasSwap sw{};
            sw.group = ab.group;
            sw.entry = b.entry;
            sw.scratch = cur;
            sw.size = ab.size;
            swaps.push_back(std::move(sw));
            alias_merges.push_back({b.buffer, ab.offset, twin_bytes, cur, std::move(base), base_offset});
            ++stats.storage_alias_twin_writers;
        }
        alias_snaps.clear();
        if (swaps.empty() && !kernels) return;
        alias_restore_state(e, swaps);
    }

    // ---- usage scopes (usage_scope_model.h) ----

    // Copies the read range of use `ui` of `u` into a scratch resource (slot `slot` of this split) and points
    // `entry` at it; a dynamic offset of the entry becomes 0 in `dyn`. False: no snapshot could be made.
    bool snapshot_use(Encoder& e, const BgUsage& u, uint32_t ui, std::vector<uint32_t>& dyn,
                      wgpu::BindGroupEntry& entry, std::unordered_map<std::string, uint32_t>& tex_slots, uint32_t& buf_slot,
                      bool vol) {
        wgpu::CommandEncoder& enc = e.enc;
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::UsageSnapshot);
        const ResUse& r = u.m.uses[ui];
        const BgSnapSrc& s = u.src[ui];
        if (!r.texture) {
            const uint64_t off = use_offset(r, &dyn);
            const uint64_t total = s.buffer ? s.buffer.GetSize() : 0;
            const uint64_t size = r.size;
            const uint64_t copy = (size + 3) & ~uint64_t{3};
            if (!s.buffer || size == 0 || off % 4 || off + copy > total) return false;
            if (!vol) {  // a range nothing wrote since its snapshot: reuse it (no copy)
                if (wgpu::Buffer hit = e.snap_lookup(s.buffer.Get(), off, size)) {
                    entry.buffer = hit;
                    entry.offset = 0;
                    entry.size = size;
                    if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
                    ++stats.usage_snapshot_reused;
                    stats.usage_snapshot_bytes_saved += copy;
                    return true;
                }
                if (e.snap_cache.size() >= 256 || e.snap_cache_bytes + copy > (uint64_t{512} << 20)) {
                    e.release_snaps();
                    // the released buffers may still be bound by recorded commands; queue order keeps reuse safe
                }
                uint64_t cls = 256;
                while (cls < copy) cls <<= 1;
                wgpu::Buffer nb;
                for (size_t i = 0; i < snap_free.size(); ++i)
                    if (snap_free[i].GetSize() == cls) {
                        nb = std::move(snap_free[i]);
                        snap_free.erase(snap_free.begin() + static_cast<std::ptrdiff_t>(i));
                        break;
                    }
                if (!nb) {
                    wgpu::BufferDescriptor bd{};
                    bd.size = cls;
                    bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
                    nb = device.CreateBuffer(&bd);
                }
                enc.CopyBufferToBuffer(s.buffer, off, nb, 0, copy);
                e.snap_cache.push_back({s.buffer.Get(), off, size, e.write_seq, nb});
                e.snap_cache_bytes += cls;
                entry.buffer = nb;
                entry.offset = 0;
                entry.size = size;
                if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
                ++stats.usage_buffer_snapshots;
                stats.usage_snapshot_bytes += copy;
                return true;
            }
            if (buf_slot >= snap_buffers.size()) snap_buffers.resize(buf_slot + 1);
            wgpu::Buffer& sb = snap_buffers[buf_slot++];
            if (!sb || sb.GetSize() < copy) {
                wgpu::BufferDescriptor bd{};
                bd.size = std::max<uint64_t>((copy + 0xffff) & ~uint64_t{0xffff}, sb ? sb.GetSize() : 0);
                bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
                sb = device.CreateBuffer(&bd);
            }
            enc.CopyBufferToBuffer(s.buffer, off, sb, 0, copy);
            entry.buffer = sb;
            entry.offset = 0;
            entry.size = size;
            if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
            ++stats.usage_buffer_snapshots;
            stats.usage_snapshot_bytes += copy;
            return true;
        }
        if (!s.copyable || !s.texture) return false;
        const uint32_t w = std::max<uint32_t>(1, s.width >> r.mip_base), h = std::max<uint32_t>(1, s.height >> r.mip_base);
        const uint32_t d = s.tex_3d ? std::max<uint32_t>(1, s.depth >> r.mip_base) : r.layer_count;
        const std::string key = std::to_string(static_cast<uint32_t>(s.tex_format)) + ":" +
                                std::to_string(static_cast<uint32_t>(s.view_format)) + ":" + (s.tex_3d ? "3" : "2") + ":" +
                                std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(d) + ":" +
                                std::to_string(r.mip_count);
        const uint32_t slot = tex_slots[key]++;
        std::vector<wgpu::Texture>& pool = snap_textures[key];
        if (slot >= pool.size()) {
            if (snap_texture_count >= 64) {  // bounded: in-flight copies keep their textures alive
                snap_textures.clear();
                snap_texture_count = 0;
                tex_slots.clear();
                return snapshot_use(e, u, ui, dyn, entry, tex_slots, buf_slot, vol);
            }
            wgpu::TextureDescriptor td{};
            td.dimension = s.tex_3d ? wgpu::TextureDimension::e3D : wgpu::TextureDimension::e2D;
            td.size = {w, h, d};
            td.format = s.tex_format;
            td.mipLevelCount = r.mip_count;
            td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
            if (s.view_format != s.tex_format) {
                td.viewFormatCount = 1;
                td.viewFormats = &s.view_format;
            }
            pool.push_back(device.CreateTexture(&td));
            ++snap_texture_count;
        }
        const wgpu::Texture& st = pool[slot];
        for (uint32_t m = 0; m < r.mip_count; ++m) {
            wgpu::TexelCopyTextureInfo src{}, dst{};
            src.texture = s.texture;
            src.mipLevel = r.mip_base + m;
            src.origin = {0, 0, s.tex_3d ? 0 : r.layer_base};
            dst.texture = st;
            dst.mipLevel = m;
            const wgpu::Extent3D ext{std::max<uint32_t>(1, w >> m), std::max<uint32_t>(1, h >> m),
                                     s.tex_3d ? std::max<uint32_t>(1, d >> m) : d};
            enc.CopyTextureToTexture(&src, &dst, &ext);
            stats.usage_snapshot_bytes += uint64_t{ext.width} * ext.height * ext.depthOrArrayLayers * 4;
        }
        wgpu::TextureViewDescriptor vd{};
        vd.format = s.view_format;
        vd.dimension = wgpu_view_dim(s.view_dim);
        vd.baseMipLevel = 0;
        vd.mipLevelCount = r.mip_count;
        vd.baseArrayLayer = 0;
        vd.arrayLayerCount = s.tex_3d ? 1 : r.layer_count;
        entry.textureView = st.CreateView(&vd);
        ++stats.usage_texture_snapshots;
        return true;
    }

    // Before a draw / dispatch: encodes the bind groups recorded since the last one (Encoder::bind), after the
    // usage-scope check. A conflict inside the draw / dispatch binds snapshots of the read-only uses; a render
    // draw conflicting with an earlier draw of the pass continues in a new pass segment (load ops).
    // The writable buffer ranges the draw / dispatch about to be encoded binds (they invalidate cached snapshots).
    void note_bound_writes(Encoder& e) {
        const ShaderBindingAccess* acc = nullptr;
        bool acc_done = false;
        for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
            if (!(e.want_mask >> g & 1u) || !e.want[g].usage || !e.want[g].usage->m.any_writable) continue;
            const BgUsage& u = *e.want[g].usage;
            for (const ResUse& r : u.m.uses) {
                if (r.texture || !use_writable(r.kind)) continue;
                if (!acc_done) {
                    acc = active_access(e);
                    acc_done = true;
                }
                // A binding the pipeline never writes through does not invalidate cached snapshots.
                if (acc && r.entry < u.entries.size() && acc->of(g, u.entries[r.entry].binding) != BindingAccess::Written) {
                    ++stats.usage_writes_not_noted;
                    continue;
                }
                e.note_write(r.res, use_offset(r, &e.want[g].offsets), r.size);
            }
        }
    }

    // The binding access of the pipeline the next draw / dispatch runs (null: unknown, everything is written).
    const ShaderBindingAccess* active_access(const Encoder& e) {
        if (!binding_access_on) return nullptr;
        const ShaderBindingAccess* a = nullptr;
        if (e.rpass) {
            if (!e.active_pipeline) return nullptr;
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it != render_pipelines.end()) a = it->second.access.get();
        } else if (e.cpass) {
            if (!e.active_compute) return nullptr;
            auto it = compute_pipelines.find(*e.active_compute);
            if (it != compute_pipelines.end()) a = it->second.access.get();
        }
        return a && a->known ? a : nullptr;
    }

    // A dummy for an unreferenced buffer binding: slot `slot` of the writable / read-only pool, at least `need`.
    wgpu::Buffer unref_dummy(bool writable, uint32_t slot, uint64_t need) {
        std::vector<wgpu::Buffer>& pool = writable ? unref_dummy_w : unref_dummy_r;
        if (slot >= pool.size()) pool.resize(slot + 1);
        wgpu::Buffer& b = pool[slot];
        if (!b || b.GetSize() < need) {
            uint64_t cls = 256;
            while (cls < need) cls <<= 1;
            wgpu::BufferDescriptor bd{};
            bd.size = cls;
            bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            b = device.CreateBuffer(&bd);
        }
        return b;
    }

    // False: the draw is skipped (a render draw whose bindings would still break a usage scope rule; nothing
    // of it is encoded). A dispatch is checked after the aliasing pass (compute_scope_blocked).
    bool flush_binds(Encoder& e) {
        if (!flush_binds_impl(e)) return false;
        note_bound_writes(e);
        return true;
    }

    void count_scope_skip(ScopeViolation v, bool dispatch) {
        switch (v) {
            case ScopeViolation::RwBuffer: ++stats.skip_usage_rw_buffer; break;
            case ScopeViolation::RwTexture: ++stats.skip_usage_rw_texture; break;
            case ScopeViolation::AliasBuffer: ++stats.skip_usage_alias_buffer; break;
            case ScopeViolation::AliasTexture: ++stats.skip_usage_alias_texture; break;
            case ScopeViolation::None: return;
        }
        if (dispatch) ++stats.dispatches_skipped;
        else ++stats.draws_skipped;
    }

    // A dispatch about to be encoded (after flush_binds and resolve_buffer_aliases): true = skipped, what it
    // binds would still break a usage scope rule and invalidate the command buffer.
    bool compute_scope_blocked(Encoder& e) {
        if (!e.cpass) return false;
        std::vector<BoundUses>& bound = e.flush_bound;  // per-dispatch scratch (keeps its capacity)
        std::vector<std::vector<uint8_t>>& replaced = e.flush_snapped;
        bound.clear();
        for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
            if (!(e.want_mask >> g & 1u) || !e.want[g].usage) continue;
            const BgUses& m = e.want[g].usage->m;
            if (replaced.size() <= bound.size()) replaced.resize(bound.size() + 1);
            std::vector<uint8_t>& rp = replaced[bound.size()];
            rp.assign(m.uses.size(), 0);
            for (uint32_t ui : e.repl[g])
                if (ui < rp.size()) rp[ui] = 1;
            if (e.alias_replaced >> g & 1u)
                for (const auto& sw : e.alias_swapped)
                    if (sw.first == g)
                        for (size_t ui = 0; ui < m.uses.size(); ++ui)
                            if (m.uses[ui].entry == sw.second) rp[ui] = 1;
            bound.push_back(BoundUses{g, &m, &e.want[g].offsets});
        }
        const ScopeViolation v = bound.empty() ? ScopeViolation::None : scope_violation(bound, &replaced);
        if (v == ScopeViolation::None) return false;
        count_scope_skip(v, true);
        return true;
    }

    // Bytes a snapshot of use `sn` copies (textures at 4 per texel); 0 when a cached copy serves it.
    uint64_t snapshot_cost(const Encoder& e, const std::vector<BoundUses>& bound, const SnapshotUse& sn) const {
        const uint32_t g = bound[sn.group].group;
        const BgUsage& u = *e.want[g].usage;
        const ResUse& r = u.m.uses[sn.use];
        const BgSnapSrc& src = u.src[sn.use];
        if (!r.texture) {
            if (!sn.volatile_ && src.buffer && r.size &&
                e.snap_lookup(src.buffer.Get(), use_offset(r, &e.want[g].offsets), r.size))
                return 0;
            return r.size ? (r.size + 3) & ~uint64_t{3} : UINT64_MAX;
        }
        uint64_t total = 0;
        const uint32_t w = std::max<uint32_t>(1, src.width >> r.mip_base), h = std::max<uint32_t>(1, src.height >> r.mip_base);
        const uint32_t d = src.tex_3d ? std::max<uint32_t>(1, src.depth >> r.mip_base) : r.layer_count;
        for (uint32_t m = 0; m < r.mip_count && m < 16; ++m)
            total += uint64_t{std::max<uint32_t>(1, w >> m)} * std::max<uint32_t>(1, h >> m) *
                     (src.tex_3d ? std::max<uint32_t>(1, d >> m) : d) * 4;
        return total;
    }

    bool flush_binds_impl(Encoder& e) {
        const bool render = static_cast<bool>(e.rpass);
        if (!render && !e.cpass) return true;
        if (!e.dirty_binds && !e.snap_volatile) return true;
        std::vector<BoundUses>& bound = e.flush_bound;  // per-draw scratch (keeps its capacity)
        bound.clear();
        std::array<int, Encoder::kBindSlots> bound_of{};
        bound_of.fill(-1);
        for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
            if (!(e.want_mask >> g & 1u) || !e.want[g].usage) continue;
            bound_of[g] = static_cast<int>(bound.size());
            bound.push_back(BoundUses{g, &e.want[g].usage->m, &e.want[g].offsets});
        }
        // Buffer bindings the pipeline never references that touch another binding of the same buffer: bound
        // to a dummy (no snapshot, no alias copy); writable ones it never writes keep their reads cacheable.
        std::array<std::vector<uint32_t>, Encoder::kBindSlots>& drops = e.flush_drops;
        for (std::vector<uint32_t>& d : drops) d.clear();
        std::array<BgUses, Encoder::kBindSlots>& masked = e.flush_masked;  // read only where `touched` set it
        uint8_t drop_mask = 0;
        if (const ShaderBindingAccess* acc = bound.empty() ? nullptr : active_access(e)) {
            bool any_w = false;
            for (const BoundUses& b : bound) any_w = any_w || b.uses->any_writable;
            if (any_w || (render && !e.scope.empty())) {
                uint8_t touched = 0;
                for (BoundUses& b : bound) {
                    const BgUsage& u = *e.want[b.group].usage;
                    for (uint32_t ui = 0; ui < u.m.uses.size(); ++ui) {
                        const ResUse& r = u.m.uses[ui];
                        if (r.texture || r.entry >= u.entries.size()) continue;
                        const BindingAccess a = acc->of(b.group, u.entries[r.entry].binding);
                        if (a == BindingAccess::Written) continue;
                        if (a == BindingAccess::Read) {
                            if (!use_writable(r.kind)) continue;
                            if (!(touched >> b.group & 1u)) masked[b.group] = u.m;
                            touched |= static_cast<uint8_t>(1u << b.group);
                            masked[b.group].uses[ui].never_written = true;
                            ++stats.usage_never_written_uses;
                            continue;
                        }
                        bool hit = render && e.scope.conflicts(r);
                        for (const BoundUses& o : bound) {
                            if (hit) break;
                            const std::vector<ResUse>& ov = e.want[o.group].usage->m.uses;
                            for (uint32_t oj = 0; oj < ov.size() && !hit; ++oj)
                                hit = !(o.group == b.group && oj == ui) && !ov[oj].texture && ov[oj].res == r.res &&
                                      (use_writable(r.kind) || use_writable(ov[oj].kind));
                        }
                        if (!hit) continue;
                        if (!(touched >> b.group & 1u)) masked[b.group] = u.m;
                        touched |= static_cast<uint8_t>(1u << b.group);
                        masked[b.group].uses[ui].res = nullptr;  // out of every conflict check
                        masked[b.group].uses[ui].kind = UseKind::Uniform;
                        drops[b.group].push_back(ui);
                        drop_mask |= static_cast<uint8_t>(1u << b.group);
                    }
                }
                for (BoundUses& b : bound) {
                    if (!(touched >> b.group & 1u)) continue;
                    BgUses& m = masked[b.group];
                    m.any_writable = false;
                    for (const ResUse& r : m.uses) m.any_writable = m.any_writable || (r.res && use_writable(r.kind));
                    b.uses = &m;
                }
            }
        }
        BindPlan plan = bound.empty() ? BindPlan{} : plan_binds(bound, e.scope, render);
        if (!options.usage_snapshots && !plan.snapshots.empty()) {
            // Snapshots are opt-in (ExecutorOptions::usage_snapshots). Off, only small ones are taken where
            // nothing cheaper fixes the conflict: in a render draw, and in a dispatch for a buffer range the
            // dispatch does not write (the aliasing pass copies overlapping buffer ranges and texture read sides
            // itself). The rest stay bound as themselves; scope_violation skips what Dawn would still reject.
            std::vector<SnapshotUse> kept;
            for (const SnapshotUse& sn : plan.snapshots) {
                const ResUse& r = bound[sn.group].uses->uses[sn.use];
                if (!render && (r.texture || sn.volatile_)) {
                    ++stats.usage_snapshots_off;
                    continue;
                }
                const uint64_t cost = snapshot_cost(e, bound, sn);
                if (cost > options.usage_snapshot_cap) {
                    ++stats.usage_snapshot_over_cap;
                    ++stats.usage_snapshots_off;
                    continue;
                }
                if (e.snap_budget_used + cost > options.usage_snapshot_budget) {
                    ++stats.usage_snapshot_over_budget;
                    ++stats.usage_snapshots_off;
                    continue;
                }
                e.snap_budget_used += cost;
                ++stats.usage_small_snapshots;
                kept.push_back(sn);
            }
            plan.snapshots = std::move(kept);
            if (plan.snapshots.empty() && !plan.scope_conflict) plan.split = false;
        }
        if (!render && !plan.snapshots.empty()) {
            // A big read-only range against a small writable one: the writer runs on a scratch copy instead
            // (resolve_buffer_aliases), so the big range is not copied.
            auto writer_twinnable = [&](const BoundUses& rb, const ResUse& r) {
                if (r.texture || !r.size) return false;
                bool any = false;
                for (const BoundUses& wb : bound) {
                    if (!wb.uses || !wb.uses->any_writable) continue;
                    for (const ResUse& w : wb.uses->uses) {
                        if (!use_writable(w.kind) || !uses_conflict(r, w)) continue;
                        if (w.texture || !prefer_writer_twin(r.size, w.size)) return false;
                        // the aliasing pass only twins a writer whose range overlaps the read
                        const uint64_t ro = use_offset(r, rb.dyn), wo = use_offset(w, wb.dyn);
                        if (!spans_overlap(ro, r.size, wo, w.size ? w.size : UINT64_MAX - wo)) return false;
                        auto bit = bg_infos.find(e.want[wb.group].group.Get());
                        if (bit == bg_infos.end() || bit->second->group.Get() != e.want[wb.group].group.Get()) return false;
                        any = true;
                    }
                }
                return any;
            };
            std::vector<SnapshotUse> kept;
            for (const SnapshotUse& sn : plan.snapshots)
                if (!writer_twinnable(bound[sn.group], bound[sn.group].uses->uses[sn.use])) kept.push_back(sn);
            if (kept.size() != plan.snapshots.size()) {
                stats.usage_snapshots_to_writer_twin += plan.snapshots.size() - kept.size();
                plan.snapshots = std::move(kept);
                if (plan.snapshots.empty() && !plan.scope_conflict) plan.split = false;
            }
        }
        std::array<wgpu::BindGroup, Encoder::kBindSlots> subst{};
        std::array<std::vector<uint32_t>, Encoder::kBindSlots>& subst_dyn = e.flush_subst_dyn;  // read only where subst is set
        // Per bound group: uses bound from a snapshot (scratch; entries past bound.size() are stale, never read).
        std::vector<std::vector<uint8_t>>& snapped = e.flush_snapped;
        if (snapped.size() < bound.size()) snapped.resize(bound.size());
        for (size_t gi = 0; gi < bound.size(); ++gi) snapped[gi].assign(bound[gi].uses->uses.size(), 0);
        bool volatile_now = false;
        // Every snapshot a reusable, still valid buffer snapshot (and no render scope conflict): no copy, no split.
        bool all_hit = plan.split && !plan.scope_conflict && !plan.snapshots.empty();
        for (const SnapshotUse& sn : plan.snapshots) {
            if (!all_hit) break;
            const BgUsage& u = *e.want[bound[sn.group].group].usage;
            const ResUse& r = u.m.uses[sn.use];
            const uint64_t off = use_offset(r, &e.want[bound[sn.group].group].offsets);
            all_hit = !sn.volatile_ && !r.texture && u.src[sn.use].buffer && r.size &&
                      e.snap_lookup(u.src[sn.use].buffer.Get(), off, r.size);
        }
        if (plan.split || drop_mask) {
            if (plan.split) {
                if (plan.scope_conflict) ++stats.usage_scope_splits;
                if (!plan.snapshots.empty() && !all_hit) ++stats.usage_snapshot_splits;
                if (render && e.cont_discards) ++stats.usage_split_discards;
                if (!all_hit) e.end_segment();
            }
            // The snapshots, between the two halves: per group, its entries with the snapshot ones replaced
            // (and the unreferenced ones by dummies, which need no copy).
            std::unordered_map<std::string, uint32_t> tex_slots;
            uint32_t buf_slot = 0, dummy_w = 0, dummy_r = 0;
            for (uint32_t gi = 0; gi < bound.size(); ++gi) {
                const uint32_t g = bound[gi].group;
                const BgUsage& u = *e.want[g].usage;
                std::vector<wgpu::BindGroupEntry> entries;
                std::vector<uint32_t> dyn = e.want[g].offsets;
                bool any = false;
                for (const SnapshotUse& sn : plan.snapshots) {
                    if (sn.group != gi) continue;
                    if (entries.empty()) entries = u.entries;
                    const uint32_t ei = u.m.uses[sn.use].entry;
                    if (ei >= entries.size() || !snapshot_use(e, u, sn.use, dyn, entries[ei], tex_slots, buf_slot, sn.volatile_)) {
                        ++stats.usage_snapshot_skipped;
                        continue;
                    }
                    snapped[gi][sn.use] = 1;
                    any = true;
                    volatile_now = volatile_now || sn.volatile_;
                }
                for (uint32_t ui : drops[g]) {
                    const ResUse& r = u.m.uses[ui];
                    if (entries.empty()) entries = u.entries;
                    const bool w = use_writable(r.kind);
                    const uint64_t need = std::max<uint64_t>(256, (r.min_size + 255) & ~uint64_t{255});
                    wgpu::BindGroupEntry& en = entries[r.entry];
                    en.buffer = unref_dummy(w, w ? dummy_w++ : dummy_r++, need);
                    en.offset = 0;
                    en.size = need;
                    if (r.dyn_index >= 0 && static_cast<size_t>(r.dyn_index) < dyn.size()) dyn[static_cast<size_t>(r.dyn_index)] = 0;
                    ++stats.usage_unref_dummies;
                    any = true;
                }
                if (!any) continue;
                if (!drops[g].empty()) ++stats.usage_unref_groups;
                wgpu::BindGroupDescriptor bd{};
                bd.label = {"pg-subst", WGPU_STRLEN};
                bd.layout = u.layout;
                bd.entryCount = entries.size();
                bd.entries = entries.data();
                subst[g] = device.CreateBindGroup(&bd);
                // The substitute stays visible to the buffer / texture aliasing pass (resolve_buffer_aliases).
                auto oit = bg_infos.find(e.want[g].group.Get());
                if (oit != bg_infos.end() && oit->second->group.Get() == e.want[g].group.Get() && subst[g]) {
                    auto ni = std::make_shared<BgInfo>(*oit->second);
                    ni->group = subst[g];
                    ni->entries = entries;
                    for (BgBufInfo& b : ni->bufs) {
                        const wgpu::BindGroupEntry& en = entries[b.entry];
                        if (en.buffer.Get() == b.buffer.Get()) continue;
                        b.buffer = en.buffer;
                        b.offset = en.offset;
                        b.size = en.size == wgpu::kWholeSize ? en.buffer.GetSize() - en.offset : en.size;
                    }
                    ni->texs.erase(std::remove_if(ni->texs.begin(), ni->texs.end(),
                                                  [&](const BgTexInfo& t) {
                                                      return entries[t.entry].textureView.Get() != t.meta.view.Get();
                                                  }),
                                   ni->texs.end());
                    if (bg_infos.size() >= 16384) bg_infos.clear();
                    bg_infos[subst[g].Get()] = std::move(ni);
                }
                subst_dyn[g] = std::move(dyn);
            }
            if (plan.split && !all_hit) {
                if (render) e.resume_render();
                else e.resume_compute();
            }
        }
        if (render && !bound.empty()) {
            // What the draw binds after the snapshots and dummies: anything Dawn would still reject skips the
            // draw (nothing of it encoded; its groups stay dirty for the next one). Dummies have res == null.
            const ScopeViolation v = scope_violation(bound, &snapped);
            if (v != ScopeViolation::None) {
                count_scope_skip(v, false);
                return false;
            }
        }
        for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
            const uint8_t bit = static_cast<uint8_t>(1u << g);
            if (!(e.want_mask & bit)) continue;
            const bool use_subst = static_cast<bool>(subst[g]);
            if (!(e.dirty_binds & bit) && !use_subst && !(e.subst_applied & bit)) continue;
            const wgpu::BindGroup& grp = use_subst ? subst[g] : e.want[g].group;
            const std::vector<uint32_t>& dyn = use_subst ? subst_dyn[g] : e.want[g].offsets;
            if (render) e.set_render_bind_group(g, grp, dyn.size(), dyn.data());
            else cset(e, g, grp, dyn.data(), dyn.size());
            if (use_subst) e.subst_applied |= bit;
            else e.subst_applied &= static_cast<uint8_t>(~bit);
            e.repl[g].clear();
            if (use_subst && bound_of[g] >= 0) {
                const std::vector<uint8_t>& sp = snapped[static_cast<size_t>(bound_of[g])];
                for (uint32_t ui = 0; ui < sp.size(); ++ui)
                    if (sp[ui]) e.repl[g].push_back(ui);
                for (uint32_t d : drops[g]) e.repl[g].push_back(d);
            }
            // A group with dummies is only right for this pipeline: a pipeline change re-encodes it.
            if (use_subst && !drops[g].empty()) e.drop_applied |= bit;
            else e.drop_applied &= static_cast<uint8_t>(~bit);
            if (render && bound_of[g] >= 0) {
                const BgUses& m = e.want[g].usage->m;
                for (uint32_t ui = 0; ui < m.uses.size(); ++ui) {
                    bool snapped = false;
                    if (use_subst) {
                        for (const SnapshotUse& sn : plan.snapshots)
                            snapped = snapped || (sn.group == static_cast<uint32_t>(bound_of[g]) && sn.use == ui);
                        for (uint32_t d : drops[g]) snapped = snapped || d == ui;
                    }
                    if (!snapped) e.scope.add(m.uses[ui]);
                }
            }
        }
        e.dirty_binds = 0;
        e.snap_volatile = volatile_now;
        return true;
    }

    void bind_compute_fit_dummies(Encoder& e) {
        static const FitDummies kNone;
        if (!e.active_compute || !e.compute_valid) return bind_fit_dummies(e, kNone);
        auto it = compute_pipelines.find(*e.active_compute);
        bind_fit_dummies(e, it != compute_pipelines.end() ? it->second.fit : kNone);
    }

    // RemappedSetBindGroupCommand.run: `if (!ctl.pass) return`.
    void apply_remapped(Encoder& e, const RemapResult& r) {
        if (!e.rpass && !e.cpass) return;
        e.bind(0, r.group, {}, r.usage);
        e.invalid_binds &= ~1u;  // a valid group 0 replaces an invalid one
        if (e.rpass) e.group0_bound = true;  // _recordPassBindGroup
        e.bound_groups |= 1u;
    }

    void remap_reset_compute() {
        remap.compute_pipe = 0;
        remap.compute_valid = false;
        remap.compute_auto = false;
        remap.had_explicit_compute = false;
        remap.group0_compute = false;
        remap.has_last_compute = false;
    }
    void remap_reset_render() {
        remap.render_pipe = 0;
        remap.render_auto = false;
        remap.group0_render = false;
        remap.has_last_render = false;
    }
    void remap_pass_boundary(bool begin) {
        remap.mode = begin ? 1 : 0;
        remap_reset_compute();
        remap_reset_render();
    }
    void remap_set_render_pipeline(uint32_t id) {
        remap.mode = 1;
        remap_reset_compute();
        remap.render_pipe = id;
        auto it = render_pipelines.find(id);
        remap.render_auto = it != render_pipelines.end() && it->second.auto_meta.remap;
        remap.group0_render = false;
    }
    void remap_set_compute_pipeline(uint32_t id) {
        remap.mode = 2;
        remap_reset_render();
        remap.had_explicit_compute = true;
        remap.compute_pipe = id;
        remap.compute_valid = compute_pipelines.count(id) != 0;
        auto it = compute_meta.find(id);
        remap.compute_auto = remap.compute_valid && it != compute_meta.end() && it->second.remap;
        remap.group0_compute = false;
    }

    // SetBindGroup2 of group 0: true = the command was replaced (the original is not run).
    bool remap_set_group0(Encoder& e, const SetBindGroup2Cmd& c) {
        const Group0Src src{c.bind_group_id, c.desc, c.offsets};
        if (remap.mode == 2) {
            remap.last_compute = src;
            remap.has_last_compute = true;
            if (remap.compute_valid && remap.compute_auto) {
                auto mit = compute_meta.find(remap.compute_pipe);
                const RemapResult r = get_remapped(e, true, remap.compute_pipe, mit->second, c.bind_group_id, c.desc, c.offsets);
                remap.group0_compute = true;
                if (r.status == RemapResult::Status::Ok) {
                    apply_remapped(e, r);
                    return true;
                }
                if (r.status == RemapResult::Status::Empty) return true;
                if (r.status == RemapResult::Status::Invalid) {  // never encoded: the draws / dispatches are skipped
                    e.invalid_binds |= 1u;
                    return true;
                }
            }
        } else if (remap.mode == 1) {
            remap.last_render = src;
            remap.has_last_render = true;
            if (remap.render_auto) {
                auto pit = render_pipelines.find(remap.render_pipe);
                if (pit != render_pipelines.end()) {
                    const RemapResult r =
                        get_remapped(e, false, remap.render_pipe, pit->second.auto_meta, c.bind_group_id, c.desc, c.offsets);
                    remap.group0_render = true;
                    if (r.status == RemapResult::Status::Ok) {
                        apply_remapped(e, r);
                        return true;
                    }
                    if (r.status == RemapResult::Status::Empty) return true;  // NoopRenderGroup0Command
                    if (r.status == RemapResult::Status::Invalid) {
                        e.invalid_binds |= 1u;
                        return true;
                    }
                } else {
                    remap.group0_render = true;
                }
            }
        } else {
            remap.last_render = src;
            remap.has_last_render = true;
            remap.last_compute = src;
            remap.has_last_compute = true;
        }
        return false;
    }

    // A draw / dispatch of an auto-layout pipeline with no group 0 set yet in this pass binds the
    // remap of the last group 0 the stream bound (or none: dummies).
    void remap_before_draw(Encoder& e) {
        remap.mode = 1;
        remap_reset_compute();
        if (!remap.render_auto || remap.group0_render) return;
        auto pit = render_pipelines.find(remap.render_pipe);
        const Group0Src none;
        const Group0Src& src = remap.has_last_render ? remap.last_render : none;
        remap.group0_render = true;
        if (pit == render_pipelines.end()) return;
        const RemapResult r = get_remapped(e, false, remap.render_pipe, pit->second.auto_meta, src.id, src.desc, src.dyn);
        if (r.status == RemapResult::Status::Ok) apply_remapped(e, r);
        else if (r.status == RemapResult::Status::Invalid) e.invalid_binds |= 1u;
    }
    void remap_before_dispatch(Encoder& e) {
        if (!remap.compute_auto || remap.group0_compute) return;
        auto mit = compute_meta.find(remap.compute_pipe);
        const Group0Src none;
        const Group0Src& src = remap.has_last_compute ? remap.last_compute : none;
        remap.group0_compute = true;
        if (mit == compute_meta.end()) return;
        const RemapResult r = get_remapped(e, true, remap.compute_pipe, mit->second, src.id, src.desc, src.dyn);
        if (r.status == RemapResult::Status::Ok) apply_remapped(e, r);
        else if (r.status == RemapResult::Status::Invalid) e.invalid_binds |= 1u;
    }

    // One outcome of a draw / dispatch against the stage hashes of the pipeline it ran (or would have run)
    // with: the per-pipeline draw table of the boot report (gpu/pipeline_draw_table.h). A watched hash
    // (--watch-pipeline) logs its first executed draw / dispatch.
    void note_pipeline_outcome(const Encoder& e, PipelineDrawTable::Outcome outcome, bool dispatch) {
        uint64_t hashes[2] = {0, 0};
        if (dispatch) {
            if (e.active_compute) hashes[0] = compute_hash_of(*e.active_compute);
        } else if (e.active_pipeline) {
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it != render_pipelines.end()) {
                hashes[0] = it->second.vs_hash;
                hashes[1] = it->second.fs_hash;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (hashes[i] == 0 || (i == 1 && hashes[1] == hashes[0])) continue;
            if (pipeline_draw_table().record(hashes[i], outcome, dispatch, stats.present_packets))
                std::fprintf(stderr, "[native_exec] watch-pipeline %s: first %s executed at present %llu\n",
                             hash_hex(hashes[i]).c_str(), dispatch ? "dispatch" : "draw",
                             static_cast<unsigned long long>(stats.present_packets));
        }
    }

    // Direct and indirect dispatches share these two steps. A dispatch is dropped before anything is encoded when
    // its compute shader is quarantined or its pipeline was not set (unknown, still compiling past the budget,
    // failed).
    bool dispatch_pipeline_skipped(Encoder& e) {
        if (e.had_explicit_compute && e.compute_quarantined_hash) {
            note_quarantined(e.compute_quarantined_hash, true);
            note_pipeline_outcome(e, PipelineDrawTable::Outcome::Quarantined, true);
            return true;
        }
        if (e.had_explicit_compute && !e.compute_valid) {
            ++stats.dispatches_skipped;
            if (e.compute_failed) {
                note_pipeline_failed(e.compute_pending_hash, true);
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelineFailed, true);
            } else if (e.compute_pending) {
                note_pipeline_pending(e.compute_pending_hash, true);
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelinePending, true);
            }
            return true;
        }
        return false;
    }
    // Dispatch watch (dispatch_watch_model.h): logs a watched compute shader's dispatch with its arguments and
    // the buffers its groups bind, read back right before it. The pass ends here, the copies follow in the same
    // encoder, everything so far is submitted and waited for, and the pass continues with the same state.
    std::unordered_map<uint64_t, uint64_t> watch_calls;       // compute hash -> dispatches seen
    std::unordered_map<std::string, uint64_t> watch_digests;  // "<hash> <binding label>" -> last read-back digest
    uint32_t watch_buffer_id(const wgpu::Buffer& b) const {
        for (const auto& kv : buffers)
            if (kv.second.buffer.Get() == b.Get()) return kv.first;
        return 0;  // not a title buffer (a dummy, snapshot or scratch copy)
    }
    void watch_dispatch_call(Encoder& e, const wgpu::Buffer* indirect, uint64_t indirect_offset, const uint32_t* want,
                             const uint32_t* got) {
        const uint64_t hash = e.active_compute ? compute_hash_of(*e.active_compute) : 0;
        if (std::find(options.watch_dispatch.begin(), options.watch_dispatch.end(), hash) == options.watch_dispatch.end())
            return;
        remap_before_dispatch(e);  // group 0 of a remapped pipeline is what the dispatch binds
        const uint64_t call = ++watch_calls[hash];
        char head[160];
        std::snprintf(head, sizeof head, "[dispatch-watch] cs 0x%016llx call %llu present %llu",
                      static_cast<unsigned long long>(hash), static_cast<unsigned long long>(call),
                      static_cast<unsigned long long>(stats.present_packets));
        std::string line = head;
        struct Src {
            wgpu::Buffer buf;
            WatchCopy c;
            uint64_t at = 0;  // in the staging buffer
            std::string label;
        };
        std::vector<Src> srcs;
        uint64_t staging_bytes = 0;
        const auto add = [&](const wgpu::Buffer& b, uint64_t off, uint64_t size, std::string label) {
            WatchCopy c;
            if (!b || !(b.GetUsage() & wgpu::BufferUsage::CopySrc) ||
                !watch_copy_range(b.GetSize(), off, size, kDispatchWatchCopyCap, &c)) {
                line += "\n  " + label + " (not read)";
                return;
            }
            srcs.push_back({b, c, staging_bytes, std::move(label)});
            staging_bytes += (c.size + 255) & ~uint64_t{255};
        };
        if (indirect) {
            line += " indirect buf " + std::to_string(watch_buffer_id(*indirect)) + " +" + std::to_string(indirect_offset) +
                    " (size " + std::to_string(indirect->GetSize()) + ")";
            add(*indirect, indirect_offset, 12, "args");
        } else if (want && got) {
            char d[96];
            std::snprintf(d, sizeof d, " direct %u %u %u -> %u %u %u", want[0], want[1], want[2], got[0], got[1], got[2]);
            line += d;
        }
        for (uint32_t g = 0; g < Encoder::kBindSlots; ++g) {
            if (!(e.want_mask & (1u << g))) continue;
            const auto& w = e.want[g];
            auto it = bg_infos.find(w.group.Get());
            std::string dyn;
            for (uint32_t o : w.offsets) dyn += (dyn.empty() ? "" : ",") + std::to_string(o);
            line += " g" + std::to_string(g) + "[dyn " + (dyn.empty() ? std::string("-") : dyn) + "]";
            if (it == bg_infos.end() || !it->second) {
                line += "?";
                continue;
            }
            for (const BgBufInfo& bi : it->second->bufs) {
                const uint64_t off = watch_bound_offset(bi.offset, bi.dyn_rank, w.offsets);
                add(bi.buffer, off, bi.size,
                    "g" + std::to_string(g) + " b" + std::to_string(bi.binding) + " buf " +
                        std::to_string(watch_buffer_id(bi.buffer)) + "/" + std::to_string(bi.buffer.GetSize()) + " +" +
                        std::to_string(bi.offset) + (bi.dyn_rank >= 0 ? "+dyn" + std::to_string(off - bi.offset) : "") +
                        " size " + std::to_string(bi.size) + (bi.writable ? " rw" : ""));
            }
        }
        std::vector<uint8_t> data;
        if (staging_bytes) {
            wgpu::BufferDescriptor bd{};
            bd.size = staging_bytes;
            bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            wgpu::Buffer staging = device.CreateBuffer(&bd);
            const bool open = static_cast<bool>(e.cpass);
            if (open) e.end_segment();
            for (const Src& sc : srcs) e.enc.CopyBufferToBuffer(sc.buf, sc.c.offset, staging, sc.at, sc.c.size);
            e.submit_now();
            std::string err;
            if (map_read(staging, staging_bytes, &err)) {
                const auto* m = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(staging_bytes)));
                data.assign(m, m + staging_bytes);
                staging.Unmap();
            } else {
                line += " (read-back failed: " + err + ")";
            }
            if (open) e.resume_compute();
        }
        for (const Src& sc : srcs) {
            if (data.empty()) break;
            const uint8_t* p = data.data() + sc.at;
            const uint64_t digest = watch_fnv1a(p, static_cast<size_t>(sc.c.size));
            char d[40];
            std::snprintf(d, sizeof d, " fnv %016llx", static_cast<unsigned long long>(digest));
            line += "\n  " + sc.label + d;
            uint64_t& last = watch_digests[std::to_string(hash) + " " + sc.label];
            if (sc.label == "args" || last != digest) line += watch_words(p, static_cast<size_t>(sc.c.size), kDispatchWatchPrintWords);
            else line += " (same)";
            last = digest;
        }
        std::fprintf(stderr, "%s\n", line.c_str());
        std::fflush(stderr);
    }

    // The group 0 remap, then the bind groups and buffer aliases, in the order both dispatch kinds need them.
    // False = the dispatch is dropped (blocked binds or compute scope).
    bool prepare_dispatch(Encoder& e) {
        remap_before_dispatch(e);
        if (invalid_binds_block(e, true)) return false;
        e.ensure_compute();
        compute_pass_split_before(e);
        time_split_before(e, true);
        restore_compute_pipeline(e);
        bind_compute_fit_dummies(e);
        flush_binds(e);
        resolve_buffer_aliases(e);
        if (compute_scope_blocked(e)) {
            alias_post_dispatch(e);
            return false;
        }
        return true;
    }

    // ---- GPU pass timestamps (gpu_timer.js, #1608) ----

    // The key of the pass that is about to open: the pipeline its first SetPipeline /
    // SetComputePipeline selects (a pass can only be timed as a whole; WebGPU has no timestamp
    // writes inside a pass). Render pipelines count under the fragment shader's hash (else the
    // vertex shader's), compute pipelines under the compute shader's; 0 = no pipeline or an inline
    // WGSL shader. `from` is the first command that belongs to the pass.
    // The timing key of a compute pipeline: its shader hash, else (a runtime helper) its WGSL text hash.
    uint64_t compute_timing_key(uint32_t id) const {
        auto it = compute_hash.find(id);
        if (it != compute_hash.end() && it->second) return it->second;
        auto in = compute_inline_hash.find(id);
        return in != compute_inline_hash.end() ? in->second : 0;
    }

    // `carried`: the compute pipeline the title already had set (a pass that starts at a dispatch, with no
    // SetComputePipeline of its own, runs that one).
    uint64_t lookahead_hash(const Encoder& e, size_t from, bool compute,
                            const std::optional<uint32_t>& carried = std::nullopt) const {
        if (!e.cmds) return 0;
        const std::vector<PassCmd>& cmds = *e.cmds;
        for (size_t j = from; j < cmds.size(); ++j) {
            const PassCmd& c = cmds[j];
            if (std::get_if<BeginPassBox>(&c) || std::get_if<EndPassCmd>(&c) || std::get_if<ReadbackCmd>(&c) ||
                std::get_if<CopyTextureCmd>(&c) || std::get_if<ResolveQueryCmd>(&c))
                break;
            const auto* ind = std::get_if<IndirectCmd>(&c);
            const bool compute_op = std::get_if<SetComputePipelineCmd>(&c) || std::get_if<DispatchCmd>(&c) ||
                                    (ind && ind->kind == 2);
            const bool render_op = std::get_if<SetPipelineCmd>(&c) || std::get_if<SetVertexBufferCmd>(&c) ||
                                   std::get_if<SetIndexBufferCmd>(&c) || std::get_if<DrawCmd>(&c) ||
                                   std::get_if<DrawIndexedCmd>(&c) || (ind && ind->kind != 2);
            if (compute ? render_op : compute_op) break;
            if (compute) {
                // An inline module (a runtime helper) is timed under its text hash, not lumped under 0.
                if (const auto* sc = std::get_if<SetComputePipelineCmd>(&c)) return compute_timing_key(sc->id);
                if (carried && (std::get_if<DispatchCmd>(&c) || (ind && ind->kind == 2))) return compute_timing_key(*carried);
            } else if (const auto* sp = std::get_if<SetPipelineCmd>(&c)) {
                auto it = render_pipelines.find(sp->id);
                return it != render_pipelines.end() ? it->second.perf_hash : 0;
            }
        }
        return 0;
    }

    // compute_pass_max_dispatches: before a dispatch, ends the open compute pass once it holds the limit and begins
    // a new one with the same state (the bind groups are re-set by the dirty binds, the pipeline by resume_compute).
    // The pass boundary is also a cut for the submit budgets (Encoder::cut), the point of the split. The new
    // part is timed under the key of the pass it continues, so a pass's estimate stays parts x the average part
    // (a key of its own would borrow the average of unrelated short passes and hide the cost from the budgets).
    void compute_pass_split_before(Encoder& e) {
        ++e.cpass_dispatches;
        stats.compute_pass_max_dispatches = std::max<uint64_t>(stats.compute_pass_max_dispatches, e.cpass_dispatches);
        if (!compute_pass_split_wanted(options.compute_pass_max_dispatches, e.pass_ops) || !e.cpass) return;
        e.splitting_compute = true;
        e.end_segment();
        e.splitting_compute = false;
        ++stats.compute_pass_splits;
        e.resume_compute(true, e.cpass_key);
    }

    // --gpu-time-per-dispatch: before a dispatch (compute) or a draw (render), ends the open pass and begins a
    // timed one keyed to the shader about to run, so the pass timestamps land on single shaders. The commands and
    // their state are unchanged (Encoder::end_segment / resume_*); only the pass boundaries move.
    void time_split_before(Encoder& e, bool compute) {
        if (!options.gpu_time_per_dispatch || !time_ring) {
            ++e.pass_ops;
            return;
        }
        uint64_t key = 0;
        if (compute) {
            if (e.active_compute) key = compute_timing_key(*e.active_compute);
        } else if (e.active_pipeline) {
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it != render_pipelines.end()) key = it->second.perf_hash;
        }
        TimeSplitPass p;
        p.open = compute ? static_cast<bool>(e.cpass) : static_cast<bool>(e.rpass);
        p.timed = e.pass_timed;
        p.key = e.pass_key;
        p.ops = e.pass_ops;
        p.discards = !compute && e.cont_discards;
        const bool can_time = e.timer_slot != -1 && (e.timer_slot == -2 || time_ring->has_room());
        if (time_split_wanted(true, can_time, p, compute, key)) {
            e.end_segment();
            ++stats.timer_splits;
            if (compute) e.resume_compute(true, key);
            else e.resume_render(true, key);
        }
        ++e.pass_ops;
    }

    // Reserves the query pair of one pass in this submit's ring slot; false = the pass goes untimed.
    bool timer_pass(Encoder& e, d3d12_guest::GpuPassKind kind, uint64_t hash, wgpu::PassTimestampWrites* out) {
        note_pass_estimate(hash, kind);
        if (!time_ring) return false;
        if (e.timer_slot == -2) {
            e.timer_slot = time_ring->begin_frame();
            if (e.timer_slot < 0) {
                ++stats.timer_frames_skipped;
                time_table->note_skipped_frame();
            }
        }
        if (e.timer_slot < 0) return false;
        uint32_t b = 0, en = 0;
        if (!time_ring->add_pass(hash, kind, &b, &en)) return false;
        out->querySet = timer_slots[static_cast<size_t>(e.timer_slot)].queries;
        out->beginningOfPassWriteIndex = b;
        out->endOfPassWriteIndex = en;
        ++e.timer_passes;
        ++stats.timer_passes;
        return true;
    }

    // --gpu-time-split: the executor's own passes and copies get timing rows of their own (gpu_time.h GpuHelper).
    bool helper_timing_on() const { return options.gpu_time_split && time_ring != nullptr; }

    // A helper pass (twin refresh): its own query pair under the helper's key; false = untimed.
    bool helper_pass(Encoder* e, d3d12_guest::GpuHelper h, d3d12_guest::GpuPassKind kind, wgpu::PassTimestampWrites* tw) {
        if (!e || !helper_timing_on()) return false;
        return timer_pass(*e, kind, d3d12_guest::gpu_helper_key(h), tw);
    }

    // Brackets the copies (or the pass) of one helper with two timestamp-only compute passes, so the GPU time
    // between them lands on the helper's row. Needs no pass open on `e` at both ends; otherwise (or without a free
    // query pair) the region goes untimed.
    struct HelperCopyScope {
        Encoder* e = nullptr;
        wgpu::QuerySet qs;
        uint32_t end_q = 0;
        static void stamp(Encoder& enc, const wgpu::QuerySet& q, uint32_t index) {
            wgpu::PassTimestampWrites t{};
            t.querySet = q;
            t.beginningOfPassWriteIndex = index;
            t.endOfPassWriteIndex = wgpu::kQuerySetIndexUndefined;
            wgpu::ComputePassDescriptor cd{};
            cd.timestampWrites = &t;
            enc.enc.BeginComputePass(&cd).End();
        }
        HelperCopyScope(Impl& s, Encoder& enc, d3d12_guest::GpuHelper h) {
            if (!s.helper_timing_on() || enc.rpass || enc.cpass || enc.timer_slot == -1) return;
            wgpu::PassTimestampWrites tw{};
            if (!s.timer_pass(enc, d3d12_guest::GpuPassKind::Copy, d3d12_guest::gpu_helper_key(h), &tw)) return;
            stamp(enc, tw.querySet, tw.beginningOfPassWriteIndex);
            e = &enc;
            qs = tw.querySet;
            end_q = tw.endOfPassWriteIndex;
        }
        ~HelperCopyScope() {
            if (e && !e->rpass && !e->cpass) stamp(*e, qs, end_q);
        }
        HelperCopyScope(const HelperCopyScope&) = delete;
        HelperCopyScope& operator=(const HelperCopyScope&) = delete;
    };

    // Before encoder.Finish(): resolves the slot's queries and copies them to the mappable buffer.
    void timer_resolve(Encoder& e) {
        if (e.timer_slot < 0) return;
        const size_t n = time_ring->end_frame(e.timer_slot);
        if (n == 0) {
            time_ring->abandon(e.timer_slot, *time_table);
            e.timer_slot = -1;
            return;
        }
        TimerSlot& ts = timer_slots[static_cast<size_t>(e.timer_slot)];
        e.enc.ResolveQuerySet(ts.queries, 0, static_cast<uint32_t>(n * 2), ts.resolve, 0);
        e.enc.CopyBufferToBuffer(ts.resolve, 0, ts.staging, 0, n * 2 * 8);
        ++stats.timer_frames;
        e.timer_passes = n;
    }

    // After queue.Submit(): maps the slot; the table is fed when the GPU is done (poll / wait_idle).
    void timer_collect(const Encoder& e) {
        if (e.timer_slot < 0) return;
        struct Pending {
            Impl* self;
            int slot;
            size_t count;
            uint64_t epoch;
        };
        auto* pend = new Pending{this, e.timer_slot, e.timer_passes * 2, submit_epoch};
        TimerSlot& ts = timer_slots[static_cast<size_t>(e.timer_slot)];
        ++pending_maps;
        ts.staging.MapAsync(
            wgpu::MapMode::Read, 0, pend->count * 8, wgpu::CallbackMode::AllowProcessEvents,
            [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                Impl& s = *pd->self;
                // A device loss releases the ring and the slots (release_device_objects) before it delivers the
                // old device's maps: such a callback, or one landing after a new device built a new ring, has
                // nothing left to complete (dereferencing the reset ring was a host access violation at 0x8).
                if (pd->epoch != s.submit_epoch || !s.time_ring || !s.time_table ||
                    static_cast<size_t>(pd->slot) >= s.timer_slots.size()) {
                    --s.pending_maps;
                    delete pd;
                    return;
                }
                TimerSlot& slot = s.timer_slots[static_cast<size_t>(pd->slot)];
                if (st == wgpu::MapAsyncStatus::Success) {
                    const auto* ticks = static_cast<const uint64_t*>(slot.staging.GetConstMappedRange(0, pd->count * 8));
                    // Dawn resolves timestamps to nanoseconds: the period is 1.
                    s.time_ring->complete(pd->slot, ticks, ticks ? pd->count : 0, 1.0, *s.time_table);
                    slot.staging.Unmap();
                } else {
                    s.time_ring->abandon(pd->slot, *s.time_table);
                }
                --s.pending_maps;
                delete pd;
            },
            pend);
    }

    // ---- read-backs (wgpu_worker.js _recordReadbackCopy / _startRecordedReadbacks) ----

    // Same format up to sRGB-ness (copyTextureToTexture's copy-compatibility).
    static bool copy_compatible_formats(uint8_t a, uint8_t b) {
        if (a == b) return true;
        std::string x = format_info(a).name, y = format_info(b).name;
        for (std::string* f : {&x, &y}) {
            const size_t k = f->find("-srgb");
            if (k != std::string::npos) f->erase(k, 5);
        }
        return x == y;
    }

    // CopyTexture with reserved = kCopyTextureTranscode: a block-compressed texture and an uncompressed one with
    // the same bytes per block, through a scratch buffer (texture -> buffer -> texture).
    template <class Bad>
    void record_texture_transcode_copy(wgpu::CommandEncoder& enc, const GpuCopyTexturePayload& c, TextureEntry& dt,
                                       const TextureEntry& st, Bad&& bad) {
        const TextureGeometry& dg = dt.geom;
        const TextureGeometry& sg = st.geom;
        const FormatInfo& sf = format_info(sg.format);
        const FormatInfo& df = format_info(dg.format);
        if (dg.dimension != 1 || sg.dimension != 1 || dt.promoted_1d || st.promoted_1d || dt.bc3d_fallback ||
            st.bc3d_fallback || dt.sample_count != 1 || st.sample_count != 1 ||
            format_is_depth_or_stencil(dg.format) || format_is_depth_or_stencil(sg.format)) {
            return bad("block reinterpretation needs single-sample 2D color textures");
        }
        if (sf.bytes == 0 || sf.bytes != df.bytes || sf.compressed == df.compressed) {
            return bad("block reinterpretation formats do not match");
        }
        if ((dt.usage & GpuTextureUsage::CopyDst) == 0) return bad("destination is not COPY_DST");
        if (c.src_mip >= sg.mips || c.dst_mip >= dg.mips) return bad("mip level out of range");
        if (c.width == 0 || c.height == 0 || c.depth_or_layers == 0) return;
        const uint32_t sbw = sf.compressed ? sf.block_w : 1, sbh = sf.compressed ? sf.block_h : 1;
        const uint32_t dbw = df.compressed ? df.block_w : 1, dbh = df.compressed ? df.block_h : 1;
        if (c.width % sbw || c.height % sbh || c.src_x % sbw || c.src_y % sbh || c.dst_x % dbw || c.dst_y % dbh) {
            return bad("block reinterpretation region is not block aligned");
        }
        const uint32_t cols = c.width / sbw, rows = c.height / sbh;
        const uint32_t dw = cols * dbw, dh = rows * dbh;
        auto up = [](uint32_t v, uint32_t b) { return (v + b - 1) / b * b; };
        auto mip_dim = [](uint32_t v, uint32_t m) { return std::max<uint32_t>(1u, v >> m); };
        const uint32_t sw = up(mip_dim(sg.width, c.src_mip), sbw), sh = up(mip_dim(sg.height, c.src_mip), sbh);
        const uint32_t pw = up(mip_dim(dg.width, c.dst_mip), dbw), ph = up(mip_dim(dg.height, c.dst_mip), dbh);
        if (uint64_t{c.src_x} + c.width > sw || uint64_t{c.src_y} + c.height > sh ||
            uint64_t{c.dst_x} + dw > pw || uint64_t{c.dst_y} + dh > ph ||
            uint64_t{c.src_z} + c.depth_or_layers > sg.depth_or_layers ||
            uint64_t{c.dst_z} + c.depth_or_layers > dg.depth_or_layers) {
            return bad("block reinterpretation region out of range");
        }
        const uint32_t row_bytes = cols * sf.bytes;
        const uint32_t bpr = (row_bytes + 255u) / 256u * 256u;
        wgpu::BufferDescriptor bd{};
        bd.usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
        bd.size = uint64_t{bpr} * rows * c.depth_or_layers;
        wgpu::Buffer scratch = device.CreateBuffer(&bd);
        wgpu::TexelCopyTextureInfo src{};
        src.texture = st.texture;
        src.mipLevel = c.src_mip;
        src.origin = {c.src_x, c.src_y, c.src_z};
        src.aspect = wgpu::TextureAspect::All;
        wgpu::TexelCopyBufferInfo mid{};
        mid.buffer = scratch;
        mid.layout.bytesPerRow = bpr;
        mid.layout.rowsPerImage = rows;
        const wgpu::Extent3D sext{c.width, c.height, c.depth_or_layers};
        enc.CopyTextureToBuffer(&src, &mid, &sext);
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = dt.texture;
        dst.mipLevel = c.dst_mip;
        dst.origin = {c.dst_x, c.dst_y, c.dst_z};
        dst.aspect = wgpu::TextureAspect::All;
        const wgpu::Extent3D dext{dw, dh, c.depth_or_layers};
        enc.CopyBufferToTexture(&mid, &dst, &dext);
        dt.dirty_by |= kDirtyCopy;
        ++dt.depth_gen;
        ++stats.texture_copies;
    }

    // CopyTexture (opcode 62): validated against the tracked geometry (a bad copy is a packet error,
    // never a Dawn validation error), then recorded as copyTextureToTexture.
    void record_texture_copy(wgpu::CommandEncoder& enc, const CopyTextureCmd& cmd) {
        const GpuCopyTexturePayload& c = cmd.copy;
        const uint16_t op = static_cast<uint16_t>(kGpuOpcodeCopyTexture);
        if (!cmd.dst || !cmd.src) {
            packet_error(op, "CopyTexture: unknown texture " + std::to_string(!cmd.dst ? c.dst_id : c.src_id));
            return;
        }
        // The live entry while it is still the texture of packet time (its depth_gen moves), else the
        // packet-time snapshot (the title released it after recording the copy).
        const auto di = textures.find(c.dst_id);
        const auto si = textures.find(c.src_id);
        const bool dst_live = di != textures.end() && di->second.texture.Get() == cmd.dst->texture.Get();
        const bool src_live = si != textures.end() && si->second.texture.Get() == cmd.src->texture.Get();
        TextureEntry& dt = dst_live ? di->second : *cmd.dst;
        const TextureEntry& st = src_live ? si->second : *cmd.src;
        const TextureGeometry& dg = dt.geom;
        const TextureGeometry& sg = st.geom;
        auto bad = [&](const char* why) { packet_error(op, std::string("CopyTexture: ") + why); };
        if (c.reserved == kCopyTextureTranscode) {
            return record_texture_transcode_copy(enc, c, dt, st, bad);
        }
        if (dg.dimension != sg.dimension || dt.promoted_1d || st.promoted_1d || dt.bc3d_fallback || st.bc3d_fallback) {
            return bad("textures are not both 2D or both 3D");
        }
        if (!copy_compatible_formats(dg.format, sg.format) || dt.sample_count != st.sample_count) {
            return bad("formats or sample counts are not copy-compatible");
        }
        if (c.src_mip >= sg.mips || c.dst_mip >= dg.mips) return bad("mip level out of range");
        if (c.width == 0 || c.height == 0 || c.depth_or_layers == 0) return;  // empty: nothing to copy
        const FormatInfo& fi = format_info(dg.format);
        const bool whole_only = format_is_depth_or_stencil(dg.format) || dt.sample_count > 1;
        const bool is3d = dg.dimension == 2;
        const uint32_t bw = fi.compressed ? fi.block_w : 1, bh = fi.compressed ? fi.block_h : 1;
        auto up = [](uint32_t v, uint32_t b) { return (v + b - 1) / b * b; };
        auto mip_dim = [](uint32_t v, uint32_t m) { return std::max<uint32_t>(1u, v >> m); };
        auto aligned = [](uint32_t v, uint32_t b) { return b <= 1 || v % b == 0; };
        // Compressed textures are addressed in their physical (block rounded) mip size.
        const uint32_t sw = up(mip_dim(sg.width, c.src_mip), bw), sh = up(mip_dim(sg.height, c.src_mip), bh);
        const uint32_t dw = up(mip_dim(dg.width, c.dst_mip), bw), dh = up(mip_dim(dg.height, c.dst_mip), bh);
        const uint32_t sd = is3d ? mip_dim(sg.depth_or_layers, c.src_mip) : sg.depth_or_layers;
        const uint32_t dd = is3d ? mip_dim(dg.depth_or_layers, c.dst_mip) : dg.depth_or_layers;
        const uint64_t sx = uint64_t{c.src_x} + c.width, sy = uint64_t{c.src_y} + c.height,
                       sz = uint64_t{c.src_z} + c.depth_or_layers;
        const uint64_t dx = uint64_t{c.dst_x} + c.width, dy = uint64_t{c.dst_y} + c.height,
                       dz = uint64_t{c.dst_z} + c.depth_or_layers;
        if (sx > sw || sy > sh || sz > sd || dx > dw || dy > dh || dz > dd) return bad("region out of range");
        if (!aligned(c.src_x, bw) || !aligned(c.dst_x, bw) || !aligned(c.src_y, bh) || !aligned(c.dst_y, bh) ||
            !aligned(c.width, bw) || !aligned(c.height, bh)) {
            return bad("compressed region is not block aligned");
        }
        if (whole_only && (c.width != sw || c.height != sh || c.depth_or_layers != sd || sw != dw || sh != dh ||
                           sd != dd || c.src_x || c.src_y || c.src_z || c.dst_x || c.dst_y || c.dst_z)) {
            return bad("depth/stencil or multisampled textures are copied whole");
        }
        wgpu::TexelCopyTextureInfo src{};
        src.texture = st.texture;
        src.mipLevel = c.src_mip;
        src.origin = {c.src_x, c.src_y, c.src_z};
        src.aspect = wgpu::TextureAspect::All;
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = dt.texture;
        dst.mipLevel = c.dst_mip;
        dst.origin = {c.dst_x, c.dst_y, c.dst_z};
        dst.aspect = wgpu::TextureAspect::All;
        const wgpu::Extent3D extent{c.width, c.height, c.depth_or_layers};
        enc.CopyTextureToTexture(&src, &dst, &extent);
        dt.dirty_by |= kDirtyCopy;
        ++dt.depth_gen;
        ++stats.texture_copies;
    }

    void record_readback_copy(wgpu::CommandEncoder& enc, const ReadbackRequest& req) {
        Impl_ReadbackEntry entry;
        entry.req = req;
        wgpu::BufferDescriptor sd{};
        sd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        if (req.kind == ReadbackRequest::Kind::Buffer) {
            auto it = buffers.find(req.id);
            ReadbackLayout l = readback_staging_layout(req);
            if (it != buffers.end() && l.valid) {
                const uint64_t src_size = it->second.size;
                if (l.copy_offset + l.staging_size > src_size)
                    l.staging_size = (src_size > l.copy_offset ? src_size - l.copy_offset : 0) & ~uint64_t{3};
                if (l.staging_size > 0 && l.skip + req.size <= l.staging_size) {
                    sd.size = l.staging_size;
                    entry.staging = device.CreateBuffer(&sd);
                    enc.CopyBufferToBuffer(it->second.buffer, l.copy_offset, entry.staging, 0, l.staging_size);
                    entry.layout = l;
                }
            }
        } else {
            auto it = textures.find(req.id);
            if (it != textures.end()) {
                TextureEntry& t = it->second;
                const ReadbackLayout l = readback_staging_layout(req, readback_block_height(t.geom.format, false));
                if (l.valid && l.row_bytes > 0 && static_cast<uint64_t>(l.row_bytes) <= req.bytes_per_row &&
                    l.staging_row <= 0xffffffffull) {
                    sd.size = l.staging_size;
                    entry.staging = device.CreateBuffer(&sd);
                    wgpu::TexelCopyTextureInfo src{};
                    src.texture = t.texture;
                    src.mipLevel = req.mip_level;
                    src.origin = {req.origin_x, req.origin_y, req.origin_z};
                    wgpu::TexelCopyBufferInfo dst{};
                    dst.buffer = entry.staging;
                    dst.layout.bytesPerRow = static_cast<uint32_t>(l.staging_row);
                    dst.layout.rowsPerImage = static_cast<uint32_t>(l.staging_rows_per_image);
                    const wgpu::Extent3D extent{req.width, req.height, std::max<uint32_t>(1, req.depth_or_layers)};
                    enc.CopyTextureToBuffer(&src, &dst, &extent);
                    entry.layout = l;
                }
            }
        }
        recorded_readbacks.push_back(std::move(entry));
    }

    void finish_readback(const Impl_ReadbackEntry& e, const uint8_t* mapped, size_t len) {
        if (deliver_readback(guest_mem, e.req, e.layout, mapped, len)) {
            ++stats.readbacks_delivered;
            stats.readback_bytes += e.req.size;
        } else {
            ++stats.readbacks_failed;
        }
    }

    // After the submit: map every staging buffer, then deliver (or fail) each read-back.
    void start_recorded_readbacks(bool submitted) {
        std::vector<Impl_ReadbackEntry> entries = std::move(recorded_readbacks);
        recorded_readbacks.clear();
        for (Impl_ReadbackEntry& e : entries) {
            if (!submitted || !e.staging) {
                finish_readback(e, nullptr, 0);
                if (e.staging) e.staging.Destroy();
                continue;
            }
            struct Pending {
                Impl* self;
                Impl_ReadbackEntry entry;
            };
            auto* pend = new Pending{this, std::move(e)};
            ++pending_maps;
            const uint64_t size = pend->entry.staging.GetSize();
            pend->entry.staging.MapAsync(
                wgpu::MapMode::Read, 0, static_cast<size_t>(size), wgpu::CallbackMode::AllowProcessEvents,
                [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                    Impl& s = *pd->self;
                    wgpu::Buffer& staging = pd->entry.staging;
                    if (st == wgpu::MapAsyncStatus::Success) {
                        const size_t n = static_cast<size_t>(staging.GetSize());
                        const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, n));
                        s.finish_readback(pd->entry, mapped, mapped ? n : 0);
                        staging.Unmap();
                    } else {
                        s.finish_readback(pd->entry, nullptr, 0);
                    }
                    staging.Destroy();
                    --s.pending_maps;
                    delete pd;
                },
                pend);
        }
    }

    // A frame that cannot be presented is dropped (the worker's `_resetFrameState`); its read-backs
    // complete as failed so the producer's fence hold is released.
    void fail_dropped_readbacks() {
        for (const PassCmd& c : pass_cmds) {
            if (const auto* rb = std::get_if<ReadbackCmd>(&c)) {
                Impl_ReadbackEntry e;
                e.req = rb->req;
                finish_readback(e, nullptr, 0);
            }
        }
    }

    // _flushReadbacksNow: submits everything recorded up to the last read-back (no present, no frame
    // accounting) so the maps can start while the title waits on the fence that guards the read-back.
    // The commands after it stay queued for the frame.
    void flush_readbacks_now() {
        readback_flush_wanted = false;
        if (lost) return;
        size_t last = pass_cmds.size();
        for (size_t i = pass_cmds.size(); i-- > 0;) {
            if (std::get_if<ReadbackCmd>(&pass_cmds[i])) {
                last = i;
                break;
            }
        }
        if (last == pass_cmds.size()) return;
        const uint64_t ta = now_ns();
        if (!acquire_target()) {  // `_notePresentSubmitFailure`: the commands stay queued
            start_recorded_readbacks(false);
            return;
        }
        const uint64_t tb = now_ns();
        stats.ns_flush_acquire += tb - ta;
        const auto split = pass_cmds.begin() + static_cast<std::ptrdiff_t>(last + 1);
        std::vector<PassCmd>& head = flush_head;
        head.clear();
        head.insert(head.end(), std::make_move_iterator(pass_cmds.begin()), std::make_move_iterator(split));
        pass_cmds.erase(pass_cmds.begin(), split);  // the tail stays queued, in place
        Encoder e{*this, *frame_target, device.CreateCommandEncoder()};
        {
            HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::PendingClear);
            encode_pending_clears(e.enc);
        }
        e.render_pass_opened = true;  // readbackOnly: the canvas already holds this frame's work
        e.cmds = &head;
        for (size_t i = 0; i < head.size(); ++i) {
            e.idx = i;
            run_cmd(e, head[i]);
        }
        e.end_active();
        probe_resolve(e);
        occ_fold(e, true);
        timer_resolve(e);
        const uint64_t tc = now_ns();
        e.submit();
        probe_collect();
        inputs_collect();
        const uint64_t td = now_ns();
        timer_collect(e);
        start_recorded_readbacks(true);
        maybe_trim_alias_scratch_midframe();
        const uint64_t te = now_ns();
        stats.ns_flush_encode += tc - tb;
        stats.ns_flush_submit += td - tc;
        stats.ns_flush_collect += te - td;
        ++stats.early_readback_flushes;
        early_flushed = true;
        head.clear();
    }

    // _executePresentRenderDraw: opens the lazy render pass, then skips a draw whose pipeline is
    // unavailable or whose expected @group(0) bind group is not bound.
    // A draw / dispatch with an invalid bind group set: skipped (encoded, it would invalidate the whole
    // command buffer and black out the frame).
    bool invalid_binds_block(Encoder& e, bool dispatch) {
        if (!e.invalid_binds) return false;
        ++stats.skip_invalid_bind_group;
        note_pipeline_outcome(e, PipelineDrawTable::Outcome::InvalidBindGroup, dispatch);
        if (dispatch) ++stats.dispatches_skipped;
        else ++stats.draws_skipped;
        return true;
    }

    // The draw is allowed and its binds are encoded (--gpu-time-per-dispatch: in a pass of its own pipeline).
    bool draw_ready(Encoder& e) {
        if (!draw_allowed(e)) return false;
        time_split_before(e, false);
        return flush_binds(e);
    }

    bool draw_allowed(Encoder& e) {
        e.ensure_render();
        if (invalid_binds_block(e, false)) return false;
        if (e.variant_blocked) {
            ++stats.draws_skipped;
            return false;
        }
        if (e.active_pipeline) {
            auto it = render_pipelines.find(*e.active_pipeline);
            if (it == render_pipelines.end()) {
                ++stats.draws_skipped;
                ++stats.op_errors;
                return false;
            }
            if (it->second.quarantined_hash) {
                note_quarantined(it->second.quarantined_hash, false);
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::Quarantined, false);
                return false;
            }
            if (it->second.failed) {
                ++stats.draws_skipped;
                note_pipeline_failed(it->second.perf_hash, false);
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelineFailed, false);
                return false;
            }
            if (pipe_still_pending(it->second)) {
                ++stats.draws_skipped;
                note_pipeline_pending(it->second.perf_hash, false);
                note_pipeline_outcome(e, PipelineDrawTable::Outcome::PipelinePending, false);
                return false;
            }
            if (it->second.expects_group0 && !e.group0_bound) {
                ++stats.draws_skipped;
                ++stats.op_errors;
                return false;
            }
            bind_fit_dummies(e, it->second.fit);
            if (e.view_dim_binds) note_view_dim_dummy(it->second.vs_hash, it->second.fs_hash);
            if (e.sample_type_binds) note_sample_type_hints(e, it->second, it->second.auto_meta.remap, false);
        }
        return true;
    }

    // A draw / dispatch that bound sample-type dummies: each such entry, by the stage(s) of the pipeline
    // (sample_type_hints_model.h). The vertex and fragment stage are both named (the hint's consumer keeps
    // the stage whose own reflection has a texture there). A remapped group 0 is skipped: its bindings
    // are the title's, not the WGSL's (get_remapped records it: note_remap_sample_type_hint).
    void note_sample_type_hints(const Encoder& e, const AsyncSlot& pipe, bool g0_remap, bool compute) {
        for (uint32_t g = 0; g < e.sample_type_groups.size(); ++g) {
            if (!(e.sample_type_binds >> g & 1u) || !e.sample_type_groups[g] || (g == 0 && g0_remap)) continue;
            for (const SampleTypeDummy& d : *e.sample_type_groups[g]) {
                auto note = [&](uint64_t hash, uint8_t stage, uint32_t shift) {
                    if (g == 0 && d.binding < shift) return;
                    if (sample_type_hints.note(hash, stage, g, g == 0 ? d.binding - shift : d.binding, d.format))
                        ++stats.sample_type_hints;
                };
                if (compute) {
                    note(pipe.vs_hash, 2, pipe.vs_g0_shift);
                } else {
                    note(pipe.vs_hash, 0, pipe.vs_g0_shift);
                    note(pipe.fs_hash, 1, pipe.fs_g0_shift);
                }
            }
        }
    }

    // A remapped group 0 that bound a dummy where the WGSL declares a float texture and the title's group has an
    // integer view (RemapPicker::pick_integer_texture): the hint, by the pipeline's stage(s). `binding` is the
    // WGSL's (renumbered by the stage's group0_binding_shift).
    void note_remap_sample_type_hint(bool compute, uint32_t pipeline_id, uint32_t binding, uint8_t format) {
        const AsyncSlot* pipe = nullptr;
        if (compute) {
            if (auto it = compute_pipelines.find(pipeline_id); it != compute_pipelines.end()) pipe = &it->second;
        } else if (auto it = render_pipelines.find(pipeline_id); it != render_pipelines.end()) {
            pipe = &it->second;
        }
        if (!pipe) return;
        auto note = [&](uint64_t hash, uint8_t stage, uint32_t shift) {
            if (binding >= shift && sample_type_hints.note(hash, stage, 0, binding - shift, format)) ++stats.sample_type_hints;
        };
        if (compute) {
            note(pipe->vs_hash, 2, pipe->vs_g0_shift);
        } else {
            note(pipe->vs_hash, 0, pipe->vs_g0_shift);
            note(pipe->fs_hash, 1, pipe->fs_g0_shift);
        }
    }

    // A dispatch (direct or indirect) that bound dummies: the view-dimension and sample-type records.
    void note_dispatch_dummies(const Encoder& e) {
        if (e.view_dim_binds) {
            auto hit = e.active_compute ? compute_hash.find(*e.active_compute) : compute_hash.end();
            note_view_dim_dummy(hit != compute_hash.end() ? hit->second : 0, 0);
        }
        if (e.sample_type_binds && e.active_compute) {
            if (auto cit = compute_pipelines.find(*e.active_compute); cit != compute_pipelines.end()) {
                const auto mit = compute_meta.find(*e.active_compute);
                note_sample_type_hints(e, cit->second, mit != compute_meta.end() && mit->second.remap, true);
            }
        }
    }

    // A draw / dispatch that bound a view-dimension dummy, by its stage hashes (fs 0: a compute pipeline).
    void note_view_dim_dummy(uint64_t vs, uint64_t fs) {
        ++stats.view_dim_dummy_uses;
        const auto key = std::make_pair(vs, fs);
        if (stats.view_dim_dummy_pipelines.size() < 64 || stats.view_dim_dummy_pipelines.count(key))
            ++stats.view_dim_dummy_pipelines[key];
    }

    void present() {
        const uint64_t ta = now_ns();
        const bool recovery_drop = drop_next_present;  // the frame under construction when the device was lost
        drop_next_present = false;
        const bool have_target = !lost && !recovery_drop && acquire_target();
        stats.ns_present_acquire += now_ns() - ta;
        if (!have_target) {
            ++stats.present_failures;
            if (recovery_drop) ++stats.recovery_frames_dropped;
            fail_dropped_readbacks();
            reset_frame_state();
            purge_retired();
            frame_target.reset();
            early_flushed = false;
            return;
        }
        const uint64_t tp0 = now_ns();
        FrameTarget& target = *frame_target;
        Encoder e{*this, target, device.CreateCommandEncoder()};
        {
            HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::PendingClear);
            encode_pending_clears(e.enc);
        }
        e.render_pass_opened = early_flushed;  // `ps.renderPassOpened = readbackOnly || earlyFlushedThisFrame`
        e.cmds = &pass_cmds;
        for (size_t i = 0; i < pass_cmds.size(); ++i) {
            e.idx = i;
            run_cmd(e, pass_cmds[i]);
        }
        e.end_active();
        probe_resolve(e);
        occ_fold(e, true);
        if (!e.render_pass_opened) {
            // The v1 clearing swapchain pass (_ensurePresentRenderPass with renderPassOpened false).
            wgpu::RenderPassColorAttachment a = swapchain_attachment(target, LoadOp::Clear, StoreOp::Store, clear_color);
            wgpu::RenderPassDescriptor rp{};
            rp.colorAttachmentCount = 1;
            rp.colorAttachments = &a;
            wgpu::PassTimestampWrites tw{};
            if (timer_pass(e, d3d12_guest::GpuPassKind::Render, 0, &tw)) rp.timestampWrites = &tw;
            e.enc.BeginRenderPass(&rp).End();
        }
        wgpu::Buffer digest_buf;
        uint32_t digest_padded_row = 0, digest_w = 0, digest_h = 0;
        wgpu::TextureFormat digest_format = stream_format;
        if (!options.frame_digest_path.empty() && target.texture && format_bytes(digest_format) == 4) {
            digest_w = target.blit ? stream_w : swap_width;
            digest_h = target.blit ? stream_h : swap_height;
            digest_padded_row = (digest_w * 4 + 255u) & ~255u;
            wgpu::BufferDescriptor bd{};
            bd.size = uint64_t{digest_padded_row} * digest_h;
            bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            digest_buf = device.CreateBuffer(&bd);
            wgpu::TexelCopyTextureInfo src{};
            src.texture = target.texture;
            wgpu::TexelCopyBufferInfo dst{};
            dst.buffer = digest_buf;
            dst.layout.bytesPerRow = digest_padded_row;
            dst.layout.rowsPerImage = digest_h;
            wgpu::Extent3D extent{digest_w, digest_h, 1};
            e.enc.CopyTextureToBuffer(&src, &dst, &extent);
        }
        const bool shown = show_spec.has_value() && encode_show_target(e.enc, target.canvas_view);
        if (target.blit && !shown) {
            HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::Present);
            encode_blit(e.enc, target.canvas_view);
        }
        // Direct present: the swapchain image is gone after Present, so keep a snapshot (about once a second, not
        // per frame) that the stop banner can be redrawn over if the guest stops (overlay_snapshot_due).
        bool snapped = false;
        if (!target.blit && surface && target.canvas_texture && overlay_snapshot_due(now_ns(), ov_snapshot_ns)) {
            ensure_intermediate();
            wgpu::TexelCopyTextureInfo cs{}, cd{};
            cs.texture = target.canvas_texture;
            cd.texture = intermediate;
            const wgpu::Extent3D ce{stream_w, stream_h, 1};
            e.enc.CopyTextureToTexture(&cs, &cd, &ce);
            ov_snapshot_ns = now_ns();
            snapped = true;
        }
        wgpu::Buffer probe_buf;
        uint32_t probe_row = 0, probe_w = 0, probe_h = 0;
        PresentRect probe_rect;
        if (probe_pending && surface && target.canvas_texture) {
            probe_pending = false;
            if (format_bytes(swap_format) == 4) {
                probe_w = swap_width;
                probe_h = swap_height;
                probe_row = (probe_w * 4 + 255u) & ~255u;
                probe_rect = target.blit ? window->present_rect(stream_w, stream_h)
                                         : PresentRect{0, 0, probe_w, probe_h};
                wgpu::BufferDescriptor bd{};
                bd.size = uint64_t{probe_row} * probe_h;
                bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
                probe_buf = device.CreateBuffer(&bd);
                wgpu::TexelCopyTextureInfo src{};
                src.texture = target.canvas_texture;
                wgpu::TexelCopyBufferInfo dst{};
                dst.buffer = probe_buf;
                dst.layout.bytesPerRow = probe_row;
                dst.layout.rowsPerImage = probe_h;
                wgpu::Extent3D extent{probe_w, probe_h, 1};
                e.enc.CopyTextureToBuffer(&src, &dst, &extent);
            }
        }
        wgpu::Buffer shot_buf;
        uint32_t shot_row = 0, shot_w = 0, shot_h = 0;
        ShotFormat shot_fmt = ShotFormat::Unsupported;
        if (shot_wanted() && target.texture) {
            shot_fmt = shot_format_of(stream_format);
            shot_w = target.blit ? stream_w : swap_width;
            shot_h = target.blit ? stream_h : swap_height;
            if (shot_fmt == ShotFormat::Unsupported || shot_w == 0 || shot_h == 0) {
                ++shot_failed;
                std::fprintf(stderr, "[native_exec] screenshot: stream format not supported\n");
            } else {
                shot_row = (shot_w * static_cast<uint32_t>(shot_format_bytes(shot_fmt)) + 255u) & ~255u;
                wgpu::BufferDescriptor bd{};
                bd.size = uint64_t{shot_row} * shot_h;
                bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
                shot_buf = device.CreateBuffer(&bd);
                wgpu::TexelCopyTextureInfo src{};
                src.texture = target.texture;
                wgpu::TexelCopyBufferInfo dst{};
                dst.buffer = shot_buf;
                dst.layout.bytesPerRow = shot_row;
                dst.layout.rowsPerImage = shot_h;
                wgpu::Extent3D extent{shot_w, shot_h, 1};
                e.enc.CopyTextureToBuffer(&src, &dst, &extent);
            }
        }
        std::shared_ptr<DumpFrame> dump = dump_wanted_now() ? encode_target_dump(e.enc) : nullptr;
        if (overlay_on || !ov_banner.empty()) encode_overlay(e.enc, target.canvas_view);  // after every copy of the guest's frame
        timer_resolve(e);
        const uint64_t tp1 = now_ns();
        stats.ns_present_encode += tp1 - tp0;
        e.submit();
        trim_alias_scratch();
        probe_collect();
        inputs_collect();
        timer_collect(e);
        start_recorded_readbacks(true);
        if (shot_buf) shot_collect(shot_buf, shot_row, shot_w, shot_h, shot_fmt);
        if (dump) dump_collect(dump);
        if (digest_buf) write_frame_digest(digest_buf, digest_padded_row, digest_w, digest_h, digest_format);
        if (probe_buf) run_probe(probe_buf, probe_row, probe_w, probe_h, probe_rect, target.blit);
        ++frame_count;
        ++stats.frames_submitted;
        {
            const uint64_t pn = now_ns();
            if (ov_last_present_ns) ov_hist.push(static_cast<double>(pn - ov_last_present_ns) / 1e6, static_cast<uint32_t>(stats.draws - ov_last_draws));
            ov_last_present_ns = pn;
            ov_last_draws = stats.draws;
            if (target.blit || snapped) have_last_frame = true;
        }
        const uint64_t tp2 = now_ns();
        stats.ns_present_submit += tp2 - tp1;
        if (surface) surface.Present();
        if (debug_hang_frame && stats.frames_submitted == debug_hang_frame) debug_hang_gpu();
        if (options.window) apply_frame_cap();
        stats.ns_present_swap += now_ns() - tp2;
        frame_target.reset();
        early_flushed = false;
        reset_frame_state();
        enforce_bind_group_budget();
        evict_cold_shader_modules();
        purge_retired();
        maybe_trim_dawn_slack(false);
    }

    // ---- screenshots ----

    static ShotFormat shot_format_of(wgpu::TextureFormat f) {
        switch (f) {
            case wgpu::TextureFormat::RGBA8Unorm:
            case wgpu::TextureFormat::RGBA8UnormSrgb: return ShotFormat::Rgba8;
            case wgpu::TextureFormat::BGRA8Unorm:
            case wgpu::TextureFormat::BGRA8UnormSrgb: return ShotFormat::Bgra8;
            case wgpu::TextureFormat::RGB10A2Unorm: return ShotFormat::Rgb10a2;
            case wgpu::TextureFormat::RGBA16Float: return ShotFormat::Rgba16Float;
            default: return ShotFormat::Unsupported;
        }
    }

    // True when the frame being presented (index frame_count) is to be captured: F12 pressed since the
    // last present, or a --screenshot-at index. Consumes the request.
    bool shot_wanted() {
        bool want = window && window->take_screenshot_request();
        while (shot_next < options.screenshot_at.size() && options.screenshot_at[shot_next] <= frame_count) {
            if (options.screenshot_at[shot_next] == frame_count) want = true;
            ++shot_next;
        }
        return want;
    }

    // After queue.Submit(): maps the buffer; ProcessEvents delivers it once the GPU is done.
    void shot_collect(wgpu::Buffer buf, uint32_t row, uint32_t w, uint32_t h, ShotFormat fmt) {
        struct Pending {
            Impl* self;
            wgpu::Buffer buf;
            uint32_t row, w, h;
            ShotFormat fmt;
        };
        auto* pend = new Pending{this, buf, row, w, h, fmt};
        ++pending_maps;
        const size_t size = static_cast<size_t>(uint64_t{row} * h);
        buf.MapAsync(
            wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::AllowProcessEvents,
            [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                Impl& s = *pd->self;
                if (st == wgpu::MapAsyncStatus::Success) {
                    const size_t sz = static_cast<size_t>(uint64_t{pd->row} * pd->h);
                    const auto* mapped = static_cast<const uint8_t*>(pd->buf.GetConstMappedRange(0, sz));
                    std::vector<uint8_t> copy(mapped, mapped + sz);
                    pd->buf.Unmap();
                    s.shot_spawn(std::move(copy), pd->row, pd->w, pd->h, pd->fmt);
                } else {
                    ++s.shot_failed;
                    std::fprintf(stderr, "[native_exec] screenshot: read-back map failed\n");
                }
                --s.pending_maps;
                delete pd;
            },
            pend);
    }

    void shot_spawn(std::vector<uint8_t> data, uint32_t row, uint32_t w, uint32_t h, ShotFormat fmt) {
        const std::filesystem::path dir = shot_dir;
        const std::string stamp = screenshot_timestamp(std::chrono::system_clock::now());
        std::lock_guard<std::mutex> lock(shot_mu);
        shot_threads.emplace_back([this, dir, stamp, d = std::move(data), row, w, h, fmt]() {
            std::vector<uint8_t> rgb = shot_to_rgb8(d.data(), row, w, h, fmt);
            const std::vector<uint8_t> png = png_encode_rgb(rgb.data(), w, h);
            std::error_code ec;
            if (!dir.empty()) std::filesystem::create_directories(dir, ec);
            std::string path;
            bool ok = !png.empty() && !dir.empty();
            if (ok) {
                std::lock_guard<std::mutex> l(shot_mu);  // one writer at a time picks a free file name
                const std::filesystem::path p = screenshot_unique_path(dir, stamp);
                std::ofstream f(p, std::ios::binary);
                f.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
                f.flush();
                ok = static_cast<bool>(f);
                if (ok) {
                    shot_last_path = p.string();
                    path = shot_last_path;
                }
            }
            if (ok) {
                ++shot_saved;
                shot_done = true;
                std::fprintf(stderr, "[native_exec] screenshot saved: %s (%ux%u)\n", path.c_str(), w, h);
            } else {
                ++shot_failed;
                std::fprintf(stderr, "[native_exec] screenshot: could not write into '%s'\n", dir.string().c_str());
            }
        });
    }

    void shot_join() {
        std::vector<std::thread> t;
        {
            std::lock_guard<std::mutex> lock(shot_mu);
            t.swap(shot_threads);
        }
        for (auto& th : t) th.join();
    }

    // Pump thread: shows "saved" in the title for a moment after a screenshot, then restores it.
    void shot_title_tick() {
        if (!window) return;
        if (shot_done.exchange(false)) {
            shot_title_until_ns = now_ns() + 2500000000ull;
            window->set_title(window_title());
        } else if (shot_title_until_ns && now_ns() >= shot_title_until_ns) {
            shot_title_until_ns = 0;
            window->set_title(window_title());
        }
    }

    // --window-script `probe`: the presented canvas (after the blit) is read back and the letterbox bars
    // must be black with a lit picture inside the present rect.
    void run_probe(wgpu::Buffer& buf, uint32_t padded_row, uint32_t w, uint32_t h, const PresentRect& r, bool blitted) {
        std::string err;
        const uint64_t size = uint64_t{padded_row} * h;
        ++stats.probes;
        if (!map_read(buf, size, &err)) {
            ++stats.probes_failed;
            std::fprintf(stderr, "[native_exec] window probe: %s\n", err.c_str());
            return;
        }
        const auto* mapped = static_cast<const uint8_t*>(buf.GetConstMappedRange(0, static_cast<size_t>(size)));
        const LetterboxProbe p = probe_letterbox(mapped, padded_row, w, h, r);
        buf.Unmap();
        if (!p.ok()) ++stats.probes_failed;
        std::fprintf(stderr,
                     "[native_exec] window probe %s: canvas %ux%u stream %ux%u blit=%d rect %d,%d %ux%u bars %llu nonblack %llu "
                     "inner %llu nonblack %llu\n",
                     p.ok() ? (p.blank() ? "OK(blank picture)" : "OK") : "FAIL", w, h, stream_w, stream_h, blitted ? 1 : 0, r.x, r.y, r.w, r.h,
                     static_cast<unsigned long long>(p.bar_pixels), static_cast<unsigned long long>(p.bar_nonblack),
                     static_cast<unsigned long long>(p.inner_pixels), static_cast<unsigned long long>(p.inner_nonblack));
    }

    // Drives the --window-script from poll(): actions come due relative to the first presented frame.
    void run_window_script() {
        if (script.finished() || !window) return;
        if (frame_count == 0) return;
        if (!script_start_ns) script_start_ns = now_ns();
        const uint64_t elapsed_ms = (now_ns() - script_start_ns) / 1000000;
        WindowAction a;
        while (script.pop_due(elapsed_ms, &a)) {
            if (a.kind == WindowActionKind::Probe) {
                probe_pending = true;
                continue;
            }
            const bool ok = window->apply_action(a);
            ++stats.window_actions;
            std::fprintf(stderr, "[native_exec] window script @%llu ms: action %d %ux%u -> %s\n",
                         static_cast<unsigned long long>(elapsed_ms), static_cast<int>(a.kind), a.w, a.h,
                         ok ? "ok" : "failed");
        }
    }

    // frame_digest_path: the replay digest of the frame just submitted (see ExecutorOptions).
    void write_frame_digest(wgpu::Buffer& buf, uint32_t padded_row, uint32_t w, uint32_t h, wgpu::TextureFormat f) {
        std::string err;
        const uint64_t size = uint64_t{padded_row} * h;
        if (!map_read(buf, size, &err)) {
            std::fprintf(stderr, "[native_exec] frame %llu digest: %s\n", static_cast<unsigned long long>(frame_count),
                         err.c_str());
            return;
        }
        const auto* mapped = static_cast<const uint8_t*>(buf.GetConstMappedRange(0, static_cast<size_t>(size)));
        std::vector<uint8_t> px(size_t{w} * 4 * h);
        for (uint32_t y = 0; y < h; ++y) std::memcpy(px.data() + size_t{w} * 4 * y, mapped + size_t{padded_row} * y, size_t{w} * 4);
        buf.Unmap();
        if (!digest_out.is_open()) digest_out.open(options.frame_digest_path, std::ios::binary | std::ios::app);
        digest_out << "digest frame " << frame_count << ": " << replay_digest(px.data(), w, h) << " " << w << "x" << h
                   << " " << format_name(f) << "\n";
        digest_out.flush();
    }
    std::ofstream digest_out;

    // ---- read-back helpers ----

    bool map_read(wgpu::Buffer& staging, uint64_t size, std::string* error) {
        struct MapResult {
            bool ok = false;
            std::string message;
        } mr;
        instance.WaitAny(staging.MapAsync(
                             wgpu::MapMode::Read, 0, static_cast<size_t>(size), wgpu::CallbackMode::WaitAnyOnly,
                             [](wgpu::MapAsyncStatus s, wgpu::StringView msg, MapResult* out) {
                                 out->ok = s == wgpu::MapAsyncStatus::Success;
                                 if (!out->ok) out->message = to_string(msg);
                             },
                             &mr),
                         kWaitForever);
        if (!mr.ok && error) *error = "MapAsync failed: " + mr.message;
        return mr.ok;
    }

    // Runs `record` inside a validation error scope; false (and *error) if WebGPU rejected it.
    template <class F>
    bool validated(F&& record, std::string* error) {
        device.PushErrorScope(wgpu::ErrorFilter::Validation);
        record();
        struct ScopeResult {
            bool error = false;
            std::string message;
        } sr;
        instance.WaitAny(device.PopErrorScope(
                             wgpu::CallbackMode::WaitAnyOnly,
                             [](wgpu::PopErrorScopeStatus, wgpu::ErrorType type, wgpu::StringView msg, ScopeResult* out) {
                                 out->error = type != wgpu::ErrorType::NoError;
                                 out->message = to_string(msg);
                             },
                             &sr),
                         kWaitForever);
        if (sr.error && error) *error = "validation error: " + sr.message;
        return !sr.error;
    }
};

std::unique_ptr<NativeExecutor> NativeExecutor::create(const ExecutorOptions& options, CreateStatus* status,
                                                       std::string* error) {
    CreateStatus local_status;
    std::string local_error;
    if (!status) status = &local_status;
    if (!error) error = &local_error;
    auto impl = std::make_unique<Impl>();
    g_compile_pending.store(0, std::memory_order_relaxed);
    g_gate.clear();
    g_shader_jobs_stop.store(false, std::memory_order_relaxed);
    g_slot_timeouts.store(0, std::memory_order_relaxed);
    {
        // The compile memory budget: PG6_COMPILE_BUDGET_MB, else what is left under the browser's private-RAM ceiling.
        const CompileBudgetPolicy bp = resolve_compile_budget(std::getenv("PG6_COMPILE_BUDGET_MB"));
        g_budget_fixed_bytes.store(bp.fixed ? bp.fixed_bytes : 0, std::memory_order_relaxed);
        g_budget_min_bytes.store(~uint64_t{0}, std::memory_order_relaxed);
        g_budget_waits.store(0, std::memory_order_relaxed);
        g_budget_wait_ns.store(0, std::memory_order_relaxed);
        g_budget_timeouts.store(0, std::memory_order_relaxed);
        g_budget.clear_peak();
        impl->stats.compile_budget_source = bp.fixed ? "env" : "headroom";
    }
    impl->options = options;
    // PG6_FORCE_WARP=1: Dawn's software adapter even where the caller did not ask for it (GPU-less CI, a test run that must not
    // touch the real GPU).
    if (const char* w = std::getenv("PG6_FORCE_WARP"); w && w[0] == '1') impl->options.force_fallback_adapter = true;
    impl->journal_init_budget();
    {
        // Env overrides for diagnosis (PG6_PIPELINE_WAIT_MS / PG6_PIPELINE_WAIT_FULLSCREEN_MS: ms, "inf", "0").
        uint64_t fr = impl->options.pipeline_wait_frame_ns, fs = impl->options.pipeline_wait_fullscreen_ns;
        parse_pipe_wait_ms(std::getenv("PG6_PIPELINE_WAIT_MS"), &fr);
        parse_pipe_wait_ms(std::getenv("PG6_PIPELINE_WAIT_FULLSCREEN_MS"), &fs);
        impl->pipe_budget.configure(fr, fs);
    }
    {
        // The compile cap: --compile-concurrency / PG6_COMPILE_CONCURRENCY, else from the machine's RAM.
        const uint64_t ram = playgta6::os::total_physical_bytes();
        const CompileCap cc = resolve_compile_cap(options.compile_concurrency, std::getenv("PG6_COMPILE_CONCURRENCY"), ram);
        g_gate.configure(cc.cap);
        impl->stats.compile_cap = cc.cap;
        impl->stats.compile_cap_source = compile_cap_source_name(cc.source);
        impl->stats.compile_cap_ram_mb = ram >> 20;
        impl->stats.replay_threads_requested = options.pipeline_replay_threads;
        impl->options.pipeline_replay_threads = clamp_to_compile_cap(options.pipeline_replay_threads, cc.cap);
        std::fprintf(stderr, "[native_exec] compile cap: %s (%s, %llu MiB RAM), pipeline replay builders %u of %u\n",
                     cc.cap ? std::to_string(cc.cap).c_str() : "unbounded", compile_cap_source_name(cc.source),
                     static_cast<unsigned long long>(ram >> 20), impl->options.pipeline_replay_threads, options.pipeline_replay_threads);
    }
    impl->overlay_on = options.overlay;
    if (!impl->init(status, error)) return nullptr;
    std::unique_ptr<NativeExecutor> ex(new NativeExecutor(std::move(impl)));
    if (!options.show_target.empty() && !ex->set_show_target(options.show_target, error)) {
        *status = CreateStatus::Failed;
        return nullptr;
    }
    return ex;
}

namespace {
struct AtomicTimeSplit {
    std::atomic<uint64_t> encode_ns{0}, bind_groups_ns{0}, textures_ns{0}, events_ns{0};
};
AtomicTimeSplit g_time_split;
}  // namespace

ExecutorTimeSplit executor_time_split() {
    ExecutorTimeSplit t;
    t.encode_ns = g_time_split.encode_ns.load(std::memory_order_relaxed);
    t.bind_groups_ns = g_time_split.bind_groups_ns.load(std::memory_order_relaxed);
    t.textures_ns = g_time_split.textures_ns.load(std::memory_order_relaxed);
    t.events_ns = g_time_split.events_ns.load(std::memory_order_relaxed);
    return t;
}

NativeExecutor::NativeExecutor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

NativeExecutor::~NativeExecutor() {
    if (impl_) impl_->shot_join();
    g_shader_jobs_stop.store(true, std::memory_order_relaxed);  // jobs waiting for a compile slot give up
    if (impl_) impl_->shader_workers.stop();  // before the device goes: a running compile finishes first
    if (impl_) impl_->replay_end();           // the replay builders too; then this run's descriptors are saved
    if (impl_) impl_->stall_shutdown();       // the watcher must not remove a device that is being torn down
    if (impl_ && impl_->device) {
        impl_->pass_cmds.clear();
        impl_->buffers.clear();
        impl_->textures.clear();
        impl_->buffer_ids.clear();
        impl_->texture_ids.clear();
        impl_->device.Destroy();
        // Maps that were still pending complete (as failures) now: their read-backs still advance
        // the producer's counter and their callback state is freed.
        for (int i = 0; i < 100 && impl_->pending_maps > 0; ++i) impl_->instance.ProcessEvents();
    }
    if (impl_ && impl_->exiting) (void)impl_.release();  // freed by the process exit, not one object at a time
}

void NativeExecutor::skip_host_teardown() { impl_->exiting = true; }

bool NativeExecutor::load_wgsl_pack(const std::string& path, std::string* error) {
    std::string local;
    return impl_->load_pack(path, error ? error : &local);
}

void NativeExecutor::wait_pipeline_replay() { impl_->replay_wait(); }

bool NativeExecutor::load_reflection(const std::string& path, std::string* error) {
    std::string local;
    return impl_->load_reflection_file(path, error ? error : &local);
}

bool NativeExecutor::load_reflection_text(const std::string& json, std::string* error) {
    std::string local;
    return impl_->load_reflection_text(json, error ? error : &local);
}

uint32_t NativeExecutor::execute(const uint8_t* data, size_t len) {
    Impl& s = *impl_;
    ++s.stats.batches;
    if (s.lost && !s.ensure_device()) {
        ++s.stats.dropped_while_lost;
        return 0;
    }
    const uint64_t presents_before = s.stats.present_packets;
    constexpr auto kPresentOp = static_cast<size_t>(GpuOpcode::Present);
    constexpr auto kBindGroupOp = static_cast<size_t>(GpuOpcode::CreateBindGroup);
    constexpr auto kBindGroup2Op = static_cast<size_t>(GpuOpcode::CreateBindGroup2);
    constexpr auto kTextureOp = static_cast<size_t>(GpuOpcode::CreateTexture2);
    const uint64_t present_ns0 = s.stats.opcode_ns[kPresentOp];
    const uint64_t bind_ns0 = s.stats.opcode_ns[kBindGroupOp] + s.stats.opcode_ns[kBindGroup2Op];
    const uint64_t texture_ns0 = s.stats.opcode_ns[kTextureOp];
    const uint64_t t0 = Impl::now_ns();
    const WalkResult r = walk_packets(data, len, [&](const Packet& p) {
        if (!s.options.reorder_measure) return s.dispatch(p);
        s.reorder_sync();
        const bool ok = s.dispatch(p);
        s.reorder_feed();
        return ok;
    });
    s.journal_publish();
    s.stats.packets += r.packets;
    s.stats.bytes += r.bytes;
    if (r.truncated) ++s.stats.truncated_batches;
    if (s.lost) s.ensure_device();  // lost during this batch: rebuild before the read-back flush
    const uint64_t t1 = Impl::now_ns();
    if (s.readback_flush_wanted) s.flush_readbacks_now();  // at the end of every batch, like the worker
    const uint64_t t2 = Impl::now_ns();
    s.instance.ProcessEvents();
    if (s.lost) s.ensure_device();  // the loss callback arrives here
    if (s.drain_completed_worker_shaders() > 0) s.evict_cold_shader_modules();
    const bool had_present = s.stats.present_packets != presents_before;
    if (had_present) s.enforce_bind_group_budget();
    s.maybe_purge_retired(had_present);
    s.maybe_trim_dawn_slack(false);
    s.sample_memory();
    const uint64_t t3 = Impl::now_ns();
    s.stats.ns_execute += t1 - t0;
    s.stats.ns_flush_readbacks += t2 - t1;
    s.stats.ns_process_events += t3 - t2;
    g_time_split.encode_ns.fetch_add(t2 - t1 + (s.stats.opcode_ns[kPresentOp] - present_ns0), std::memory_order_relaxed);
    g_time_split.bind_groups_ns.fetch_add(
        s.stats.opcode_ns[kBindGroupOp] + s.stats.opcode_ns[kBindGroup2Op] - bind_ns0, std::memory_order_relaxed);
    g_time_split.textures_ns.fetch_add(s.stats.opcode_ns[kTextureOp] - texture_ns0, std::memory_order_relaxed);
    g_time_split.events_ns.fetch_add(t3 - t2, std::memory_order_relaxed);
    return static_cast<uint32_t>(s.stats.present_packets - presents_before);
}

uint32_t NativeExecutor::execute_retained(std::shared_ptr<const std::vector<uint8_t>> batch) {
    if (!batch) return 0;
    impl_->cur_batch = std::move(batch);
    const uint32_t presents = execute(impl_->cur_batch->data(), impl_->cur_batch->size());
    impl_->cur_batch.reset();
    return presents;
}

bool NativeExecutor::poll() {
    const uint64_t t0 = Impl::now_ns();
    impl_->instance.ProcessEvents();
    impl_->settle_joined();
    if (impl_->drain_completed_worker_shaders() > 0) impl_->evict_cold_shader_modules();
    if (impl_->gpu_stall_stop.load(std::memory_order_acquire)) impl_->fail_stall();  // the stall watch ended the run
    if (impl_->lost) impl_->ensure_device();  // a driver reset between batches: rebuild now, not at the next packet
    if (impl_->fatal) return false;           // not recoverable: end the run (fault record in stats_json)
    const bool open = impl_->window ? impl_->window->pump() : true;
    if (impl_->window && impl_->show_spec) impl_->show_hotkeys(impl_->window->take_hotkeys());
    impl_->run_window_script();
    if (impl_->window && impl_->window->take_overlay_toggle()) set_overlay(!impl_->overlay_on);
    impl_->overlay_idle_redraw();
    impl_->shot_title_tick();
    impl_->stats.ns_poll += Impl::now_ns() - t0;
    return open;
}

void NativeExecutor::set_overlay(bool on) {
    if (impl_->overlay_on == on) return;
    impl_->overlay_on = on;
    impl_->overlay_dirty = true;
}

bool NativeExecutor::overlay_enabled() const { return impl_->overlay_on; }

void NativeExecutor::set_overlay_extra(int64_t audio_underruns, const std::string& fault) {
    Impl& s = *impl_;
    s.ov_underruns = audio_underruns;
    if (fault != s.ov_fault) {
        s.ov_fault = fault;
        s.overlay_dirty = true;
    }
}

void NativeExecutor::set_overlay_banner(const std::string& text) {
    Impl& s = *impl_;
    if (text != s.ov_banner) {
        s.ov_banner = text;
        s.overlay_dirty = true;
    }
}

void NativeExecutor::set_window_title(const std::string& title) {
    impl_->last_title = title;
    if (impl_->window) impl_->window->set_title(impl_->window_title());
}

std::string NativeExecutor::last_screenshot_path() const {
    std::lock_guard<std::mutex> lock(impl_->shot_mu);
    return impl_->shot_last_path;
}

bool NativeExecutor::set_show_target(const std::string& selector, std::string* error) {
    Impl& s = *impl_;
    if (selector.empty()) {
        s.show_spec.reset();
        s.show_manual = false;
        s.set_show_label("");
        if (s.window) s.window->enable_hotkeys(false);
        return true;
    }
    ShowTargetSpec spec;
    if (!parse_show_target(selector, &spec, error)) return false;
    s.show_spec = spec;
    s.show_manual = false;
    s.show_manual_target.reset();
    s.show_manual_layer = s.show_manual_mip = -1;
    if (s.window) s.window->enable_hotkeys(true);
    return true;
}

void NativeExecutor::show_target_hotkeys(uint32_t bits) { impl_->show_hotkeys(bits); }

std::string NativeExecutor::shown_target_label() const { return impl_->show_label; }

std::vector<ShowTargetCandidate> NativeExecutor::shown_target_candidates() const {
    std::vector<ShowTargetCandidate> v;
    for (const TargetRef& t : impl_->show_candidates) v.push_back({t.id, t.depth});
    return v;
}

std::string NativeExecutor::present_mode_name() const { return impl_->present_mode_name; }

void NativeExecutor::debug_fail_device_creations(int count) { impl_->debug_failed_acquires = count; }

void NativeExecutor::debug_hang_gpu() { impl_->debug_hang_gpu(); }

std::string NativeExecutor::debug_describe_bind_group(uint32_t id) const { return impl_->describe_bind_group(id); }

void NativeExecutor::debug_force_device_lost(const std::string& message) {
    if (impl_->device) impl_->device.ForceLoss(wgpu::DeviceLostReason::Unknown, {message.data(), message.size()});
    impl_->instance.ProcessEvents();  // delivers the lost callback
}

bool NativeExecutor::faulted() const { return impl_->fatal; }
bool NativeExecutor::gpu_stall_stopped() const { return impl_->gpu_stall_stop.load(std::memory_order_acquire); }
std::string NativeExecutor::gpu_stall_record() const {
    std::lock_guard<std::mutex> lock(impl_->stall_record_mu);
    return impl_->gpu_stall_last;
}

bool NativeExecutor::window_focused() const { return impl_->window && impl_->window->focused(); }

void NativeExecutor::wait_idle() {
    Impl& s = *impl_;
    // A failed recovery leaves no device (release_device_objects): nothing is in flight to wait for, and
    // OnSubmittedWorkDone on the null queue was a host access violation that hid the gpu_device_lost record.
    if (s.queue)
        s.instance.WaitAny(s.queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                                       [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {}),
                           kWaitForever);
    // Read-back and timer maps complete in ProcessEvents once the GPU is done.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (s.pending_maps > 0 && std::chrono::steady_clock::now() < deadline) {
        s.instance.ProcessEvents();
        if (s.pending_maps > 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    s.shot_join();  // screenshot files are on disk when this returns
    s.stats.screenshots_saved = s.shot_saved;
    s.stats.screenshots_failed = s.shot_failed;
    s.stats.targets_dumped = s.dump_saved;
    s.stats.targets_dump_failed = s.dump_failed;
}

void NativeExecutor::attach_guest_memory(const GuestMemory& memory) { impl_->guest_mem = memory; }

uint64_t NativeExecutor::frame_count() const { return impl_->frame_count; }
void NativeExecutor::Impl::snapshot_blob_stats() {
    stats.compile_inflight_max = static_cast<uint64_t>(g_gate.max_inflight());
    stats.compile_slot_timeouts = g_slot_timeouts.load(std::memory_order_relaxed);
    const uint64_t budget_min = g_budget_min_bytes.load(std::memory_order_relaxed);
    stats.compile_budget_min_mb = budget_min == ~uint64_t{0} ? 0 : budget_min >> 20;
    stats.compile_budget_peak_mb = g_budget.peak() >> 20;
    stats.compile_budget_waits = g_budget_waits.load(std::memory_order_relaxed);
    stats.compile_budget_wait_ns = g_budget_wait_ns.load(std::memory_order_relaxed);
    stats.compile_budget_timeouts = g_budget_timeouts.load(std::memory_order_relaxed);
    const AliasScratchStats& as = alias_scratch_pool.stats();
    stats.alias_scratch_live_count = as.live_count;
    stats.alias_scratch_live_bytes = as.live_bytes;
    stats.alias_scratch_peak_bytes = as.peak_bytes;
    stats.alias_scratch_hits = as.hits;
    stats.alias_scratch_upsized = as.upsized;
    stats.alias_scratch_misses = as.misses;
    stats.alias_scratch_evictions = as.evictions;
    stats.alias_scratch_evicted_bytes = as.evicted_bytes;
    const BlobCacheStats b = blob_cache.stats();
    stats.blob_cache_enabled = b.enabled;
    stats.blob_cache_dir = b.dir;
    stats.blob_hits = b.hits;
    stats.blob_misses = b.misses;
    stats.blob_stores = b.stores;
    stats.blob_bytes_loaded = b.bytes_loaded;
    stats.blob_bytes_stored = b.bytes_stored;
    stats.blob_evictions = b.evictions;
    stats.blob_corrupt = b.corrupt;
    stats.blob_entries = b.entries;
    stats.blob_total_bytes = b.total_bytes;
    stats.blob_max_bytes = b.max_bytes;
    stats.blob_io_max_ns = b.io_max_ns;
    stats.blob_io_slow = b.io_slow;
}

const ExecutorStats& NativeExecutor::stats() const {
    impl_->journal_stats_sync();
    impl_->snapshot_blob_stats();
    return impl_->stats;
}
const AdapterDescription& NativeExecutor::adapter() const { return impl_->adapter; }
std::string NativeExecutor::sample_type_hints_json() const { return impl_->sample_type_hints.json(); }

std::string NativeExecutor::stats_json() const {
    impl_->journal_stats_sync();
    impl_->snapshot_blob_stats();
    const ExecutorStats& st = impl_->stats;
    std::string j = "{";
    auto num = [&](const char* k, uint64_t v) {
        j += "\"";
        j += k;
        j += "\": " + std::to_string(v) + ", ";
    };
    num("batches", st.batches);
    num("packets", st.packets);
    num("bytes", st.bytes);
    num("present_packets", st.present_packets);
    num("frames_submitted", st.frames_submitted);
    num("present_failures", st.present_failures);
    num("truncated_batches", st.truncated_batches);
    num("op_errors", st.op_errors);
    num("device_errors", st.device_errors);
    num("device_lost", st.device_lost);
    num("dropped_while_lost", st.dropped_while_lost);
    num("device_lost_events", st.device_lost_events);
    num("recoveries", st.recoveries);
    num("recovery_failures", st.recovery_failures);
    num("recovery_ms", st.recovery_ns_total / 1000000ull);
    num("recovery_replayed_packets", st.recovery_replayed_packets);
    num("recovery_replay_errors", st.recovery_replay_errors);
    num("recovery_replay_device_errors", st.recovery_replay_device_errors);
    num("recovery_replay_pipeline_failures", st.recovery_replay_pipeline_failures);
    num("recovery_frames_dropped", st.recovery_frames_dropped);
    num("recovery_gpu_resources_reset", st.recovery_gpu_resources_reset);
    num("journal_bytes", st.journal_bytes);
    num("dawn_trims", st.dawn_trims);
    num("dawn_trim_freed_mb", st.dawn_trim_freed_mb);
    num("journal_overflows", st.journal_overflows);
    num("journal_create_bytes", st.journal_create_bytes);
    num("journal_budget", st.journal_budget);
    num("journal_evicted_resources", st.journal_evicted_resources);
    num("journal_evicted_bytes", st.journal_evicted_bytes);
    num("journal_offthread_batches", st.journal_offthread_batches);
    num("journal_offthread_ops", st.journal_offthread_ops);
    num("journal_offthread_drain_ns", st.journal_offthread_drain_ns);
    num("journal_offthread_fences", st.journal_offthread_fences);
    num("journal_offthread_fence_ns", st.journal_offthread_fence_ns);
    num("recovery_contents_lost", st.recovery_contents_lost);
    num("submits_tracked", st.submits_tracked);
    num("submit_gpu_max_ms", st.submit_gpu_max_ns / 1000000ull);
    num("submit_est_max_ms", st.submit_est_max_ns / 1000000ull);
    num("submit_budget_ms", impl_->options.submit_budget_ns / 1000000ull);
    num("submit_budget_splits", st.submit_budget_splits);
    num("submit_worst_budget_ms", impl_->options.submit_worst_budget_ns / 1000000ull);
    num("submit_worst_splits", st.submit_worst_splits);
    num("submit_max_passes", impl_->options.submit_max_passes);
    num("submit_max_indirect", impl_->options.submit_max_indirect);
    num("submit_max_dispatches", impl_->options.submit_max_dispatches);
    num("submit_count_splits_passes", st.submit_count_splits_passes);
    num("submit_count_splits_indirect", st.submit_count_splits_indirect);
    num("submit_count_splits_dispatches", st.submit_count_splits_dispatches);
    num("submit_passes_max", st.submit_passes_max);
    num("submit_indirect_max", st.submit_indirect_max);
    num("submit_dispatches_max", st.submit_dispatches_max);
    num("breadcrumbs", impl_->options.breadcrumbs ? 1 : 0);
    num("dawn_trim", impl_->options.dawn_trim ? 1 : 0);
    num("breadcrumb_passes", st.breadcrumb_passes);
    num("compute_pass_dispatch_limit", impl_->options.compute_pass_max_dispatches);
    num("compute_pass_splits", st.compute_pass_splits);
    num("compute_pass_split_submits", st.compute_pass_split_submits);
    num("compute_pass_max_dispatches", st.compute_pass_max_dispatches);
    num("submit_est_worst_max_ms", st.submit_est_worst_max_ns / 1000000ull);
    num("submits_over_1s", impl_->submit_gpu_times.slow());
    num("recovery_attempts", st.recovery_attempts);
    num("recovery_instance_resets", st.recovery_instance_resets);
    num("recovery_bind_groups_deferred", st.recovery_bind_groups_deferred);
    num("recovery_adapter_mismatches", st.recovery_adapter_mismatches);
    num("recovery_shader_jobs_dropped", st.recovery_shader_jobs_dropped);
    num("recovery_render_pipelines", st.recovery_render_pipelines);
    num("recovery_compute_pipelines", st.recovery_compute_pipelines);
    num("recovery_v1_pipelines", st.recovery_v1_pipelines);
    num("recovery_async_pipelines", st.recovery_async_pipelines);
    num("recovery_pipelines_deferred", st.recovery_pipelines_deferred);
    num("recovery_pipelines_hot", st.recovery_pipelines_hot);
    num("recovery_pipelines_warm", st.recovery_pipelines_warm);
    num("recovery_pipelines_unused", st.recovery_pipelines_unused);
    num("recovery_hot_wait_ms", st.recovery_hot_wait_ns / 1000000ull);
    num("recovery_hot_unfinished", st.recovery_hot_unfinished);
    num("recovery_blob_hits", st.recovery_blob_hits);
    num("recovery_blob_misses", st.recovery_blob_misses);
    num("debug_gpu_hangs", st.debug_gpu_hangs);
    num("gpu_stall_events", impl_->gpu_stall_events.load());
    num("gpu_stall_removals", impl_->gpu_stall_removals.load());
    num("gpu_stall_max_ms", impl_->gpu_stall_max_ns.load() / 1000000ull);
    num("gpu_stall_threshold_ms", impl_->gpu_stall_threshold / 1000000ull);
    num("gpu_stall_stops", impl_->gpu_stall_stops.load());
    j += std::string("\"gpu_stall_action\": \"") + gpu_stall_action_name(impl_->gpu_stall_action) + "\", ";
    if (const std::string last = gpu_stall_record(); !last.empty()) j += "\"gpu_stall_last\": " + last + ", ";
    if (!st.recovery_timeline.empty()) j += "\"recovery_timeline\": " + st.recovery_timeline + ", ";
    j += "\"recovery_journal\": {\"cap_mb\": " + std::to_string(st.journal_cap_bytes >> 20) + ", \"bytes\": " + std::to_string(st.journal_bytes) +
         ", \"bytes_peak\": " + std::to_string(st.journal_bytes_peak) + ", \"dropped_bytes\": " + std::to_string(st.journal_dropped_bytes) +
         ", \"evicted_resources\": " + std::to_string(st.journal_evicted_resources) + ", \"recoveries\": " + std::to_string(st.recoveries) +
         ", \"recoveries_with_cap\": " + std::to_string(st.recoveries_with_cap) + ", \"contents_lost\": " + std::to_string(st.recovery_contents_lost) + "}, ";
    num("submit_gpu_max_frame", st.submit_gpu_max_frame);
    j += "\"submit_gpu_hist\": " + impl_->submit_gpu_times.json() + ", ";
    num("draws_clamped", st.draws_clamped);
    num("textures_destroyed", st.textures_destroyed);
    num("buffers_destroyed", st.buffers_destroyed);
    num("bind_groups_destroyed", st.bind_groups_destroyed);
    num("cache_purges", st.cache_purges);
    num("cache_views_purged", st.cache_views_purged);
    num("cache_bg_infos_purged", st.cache_bg_infos_purged);
    num("bind_group_budget", impl_->bind_group_budget);
    num("bind_groups_evicted", st.bind_groups_evicted);
    num("bind_groups_recreated", st.bind_groups_recreated);
    num("bind_groups_recreate_failed", st.bind_groups_recreate_failed);
    num("bind_group_budget_passes", st.bind_group_budget_passes);
    num("bind_group_dawn_ns", st.bind_group_dawn_ns);
    j += "\"bind_groups_by_layout\": " + impl_->bind_groups_by_layout_json() + ", ";
    j += "\"memory_timeline\": " + impl_->memory_timeline_json() + ", ";
    if (!st.device_lost_reason.empty()) {
        j += "\"device_lost_reason\": \"" + Impl::json_escape(st.device_lost_reason) + "\", ";
        j += "\"device_removed_reason\": \"" + Impl::json_escape(st.device_removed_reason) + "\", ";
        j += "\"device_lost_message\": \"" + Impl::json_escape(st.device_lost_message) + "\", ";
        j += "\"device_lost_inflight\": " + (st.device_lost_inflight.empty() ? std::string("[]") : st.device_lost_inflight) + ", ";
        if (!st.device_lost_breadcrumb.empty()) j += "\"device_lost_breadcrumb\": " + st.device_lost_breadcrumb + ", ";
    }
    if (st.faulted) j += "\"fault_record\": " + st.fault_record + ", ";
    num("render_pass_missing_texture", st.render_pass_missing_texture);
    num("render_pass_dropped_colors", st.render_pass_dropped_colors);
    num("render_pass_proxied_colors", st.render_pass_proxied_colors);
    num("render_pass_proxy_textures", st.render_pass_proxy_textures);
    num("swapchain_format_unsupported", st.swapchain_format_unsupported);
    num("blit_frames", st.blit_frames);
    num("surface_configures", st.surface_configures);
    num("surface_minimized_skips", st.surface_minimized_skips);
    num("surface_acquire_retries", st.surface_acquire_retries);
    num("window_actions", st.window_actions);
    num("probes", st.probes);
    num("overlay_frames", st.overlay_frames);
    num("screenshots_saved", impl_->shot_saved);
    num("screenshots_failed", impl_->shot_failed);
    num("targets_dumped", impl_->dump_saved);
    num("targets_dump_failed", impl_->dump_failed);
    // --screenshot-at indices the run never reached (they are present indices, not milliseconds)
    num("screenshots_unreached", impl_->options.screenshot_at.size() - impl_->shot_next);
    num("probes_failed", st.probes_failed);
    num("packet_errors", st.packet_errors);
    num("shader_modules", st.shader_modules);
    num("shader_pack_hits", st.shader_pack_hits);
    num("shader_pack_misses", st.shader_pack_misses);
    num("shader_binding_shifted", st.shader_binding_shifted);
    num("shader_modules_evicted", st.shader_modules_evicted);
    num("shader_modules_live", st.shader_modules_live);
    num("shader_live_wgsl_bytes", st.shader_live_wgsl_bytes);
    num("shader_code_rereads", st.shader_code_rereads);
    num("shader_materialized", st.shader_materialized);
    num("shader_materialize_ms", st.shader_materialize_ns / 1000000ull);
    num("shader_materialize_max_ms", st.shader_materialize_max_ns / 1000000ull);
    {
        char h[24];
        std::snprintf(h, sizeof h, "0x%016llx", static_cast<unsigned long long>(st.shader_materialize_max_hash));
        j += std::string("\"shader_materialize_max_hash\": \"") + h + "\", ";
    }
    num("shader_materialize_max_bytes", st.shader_materialize_max_bytes);
    num("shader_scans", st.shader_scans);
    num("shader_scan_ms", st.shader_scan_ns / 1000000ull);
    num("shader_workers", st.shader_workers);
    num("shader_async_queued", st.shader_async_queued);
    num("shader_async", st.shader_async);
    num("shader_async_ms", st.shader_async_ns / 1000000ull);
    num("shader_async_max_ms", st.shader_async_max_ns / 1000000ull);
    {
        char h[24];
        std::snprintf(h, sizeof h, "0x%016llx", static_cast<unsigned long long>(st.shader_async_max_hash));
        j += std::string("\"shader_async_max_hash\": \"") + h + "\", ";
    }
    num("shader_async_max_bytes", st.shader_async_max_bytes);
    num("shader_async_private_mb_max", st.shader_async_private_mb_max);
    num("shader_async_max_cpu_ms", st.shader_async_max_cpu_ns / 1000000ull);
    num("shader_async_slow", st.shader_async_slow);
    num("shader_async_slow_blocked", st.shader_async_slow_blocked);
    num("shader_async_waits", st.shader_async_waits);
    num("shader_async_wait_ms", st.shader_async_wait_ns / 1000000ull);
    num("pipelines_deferred", st.pipelines_deferred);
    num("pipelines_deferred_built", st.pipelines_deferred_built);
    num("pipelines_deferred_max", st.pipelines_deferred_max);
    num("slow_packets", st.slow_packets);
    num("slow_packet_max_ms", st.slow_packet_max_ns / 1000000ull);
    num("textures_created", st.textures_created);
    num("texture_create_ns", st.texture_create.total_ns);
    num("texture_creates_slow", st.texture_create.slow);
    num("texture_create_slow_ns", st.texture_create.slow_ns);
    num("texture_uploads", st.texture_uploads);
    num("texture_upload_bytes", st.texture_upload_bytes);
    num("textures_cleared", st.textures_cleared);
    num("clear_copies", st.clear_copies);
    num("clear_bytes", st.clear_bytes);
    num("clear_flushes", st.clear_flushes);
    num("clears_covered", st.clears_covered);
    num("clears_missing", st.clears_missing);
    num("clears_skipped_clean", st.clears_skipped_clean);
    num("clear_bytes_skipped", st.clear_bytes_skipped);
    num("clear_dirty_write_count", st.clear_reason_count[0]);
    num("clear_dirty_write_bytes", st.clear_reason_bytes[0]);
    num("clear_dirty_copy_count", st.clear_reason_count[1]);
    num("clear_dirty_copy_bytes", st.clear_reason_bytes[1]);
    num("clear_gpu_writable_count", st.clear_reason_count[2]);
    num("clear_gpu_writable_bytes", st.clear_reason_bytes[2]);
    num("clear_size_lt64k", st.clear_size_count[0]);
    num("clear_size_lt1m", st.clear_size_count[1]);
    num("clear_size_lt4m", st.clear_size_count[2]);
    num("clear_size_lt16m", st.clear_size_count[3]);
    num("clear_size_ge16m", st.clear_size_count[4]);
    num("texture_copies", st.texture_copies);
    num("samplers_created", st.samplers_created);
    num("bind_group_layouts", st.bind_group_layouts);
    num("pipeline_layouts", st.pipeline_layouts);
    num("render_pipelines", st.render_pipelines);
    num("compute_pipelines", st.compute_pipelines);
    num("bind_groups", st.bind_groups);
    num("draws", st.draws);
    num("draws_skipped", st.draws_skipped);
    num("dispatches", st.dispatches);
    num("dispatches_skipped", st.dispatches_skipped);
    num("dispatches_clamped", st.dispatches_clamped);
    num("redundant_state_calls_skipped", st.redundant_state_calls_skipped);
    num("auto_layout_pipelines", st.auto_layout_pipelines);
    num("manifest_layouts_unavailable", st.manifest_layouts_unavailable);
    num("auto_layout_remap_pipelines", st.auto_layout_remap_pipelines);
    num("layout_over_limit_pipelines", st.layout_over_limit_pipelines);
    num("layout_over_limit_rows", impl_->layout_over_limit.rows());
    num("layout_over_limit_rows_dropped", impl_->layout_over_limit.dropped());
    num("remapped_bind_groups", st.remapped_bind_groups);
    num("remap_cache_hits", st.remap_cache_hits);
    num("remap_dynamic_offsets", st.remap_dynamic_offsets);
    num("remap_dynamic_clamps", st.remap_dynamic_clamps);
    num("remap_fallback_samplers", st.remap_fallback_samplers);
    num("remap_dummies", st.remap_dummies);
    num("readbacks_requested", st.readbacks_requested);
    num("readbacks_delivered", st.readbacks_delivered);
    num("readbacks_failed", st.readbacks_failed);
    num("readback_bytes", st.readback_bytes);
    num("early_readback_flushes", st.early_readback_flushes);
    num("command_buffers", st.command_buffers);
    num("usage_scope_splits", st.usage_scope_splits);
    num("usage_snapshot_splits", st.usage_snapshot_splits);
    num("usage_buffer_snapshots", st.usage_buffer_snapshots);
    num("usage_texture_snapshots", st.usage_texture_snapshots);
    num("usage_snapshot_bytes", st.usage_snapshot_bytes);
    num("usage_snapshot_skipped", st.usage_snapshot_skipped);
    num("usage_snapshots_off", st.usage_snapshots_off);
    num("usage_small_snapshots", st.usage_small_snapshots);
    num("usage_snapshot_over_cap", st.usage_snapshot_over_cap);
    num("usage_snapshot_over_budget", st.usage_snapshot_over_budget);
    num("skip_usage_rw_buffer", st.skip_usage_rw_buffer);
    num("skip_usage_rw_texture", st.skip_usage_rw_texture);
    num("skip_usage_alias_buffer", st.skip_usage_alias_buffer);
    num("skip_usage_alias_texture", st.skip_usage_alias_texture);
    num("usage_snapshot_reused", st.usage_snapshot_reused);
    num("usage_snapshots_to_writer_twin", st.usage_snapshots_to_writer_twin);
    num("usage_snapshot_bytes_saved", st.usage_snapshot_bytes_saved);
    num("usage_unref_dummies", st.usage_unref_dummies);
    num("usage_unref_groups", st.usage_unref_groups);
    num("usage_never_written_uses", st.usage_never_written_uses);
    num("usage_writes_not_noted", st.usage_writes_not_noted);
    num("shader_access_scans", st.shader_access_scans);
    num("shader_access_unknown", st.shader_access_unknown);
    num("shader_rw_never_written", st.shader_rw_never_written);
    num("usage_split_discards", st.usage_split_discards);
    num("v1_render_pipelines", st.v1_render_pipelines);
    num("v1_compute_pipelines", st.v1_compute_pipelines);
    num("v1_bind_groups", st.v1_bind_groups);
    num("reflection_unavailable", st.reflection_unavailable);
    num("reflection_documents", st.reflection_documents);
    num("reflection_load_errors", st.reflection_load_errors);
    if (!st.reflection_load_error.empty())
        j += "\"reflection_load_error\": \"" + Impl::json_escape(st.reflection_load_error) + "\", ";
    num("reflection_shaders", st.reflection_shaders);
    num("reflection_interstage_stages", st.reflection_interstage_stages);
    num("reflected_render_pipelines", st.reflected_render_pipelines);
    num("reflected_compute_pipelines", st.reflected_compute_pipelines);
    num("reflected_vertex_layouts", st.reflected_vertex_layouts);
    num("reflection_vertex_fallbacks", st.reflection_vertex_fallbacks);
    num("reflection_layout_errors", st.reflection_layout_errors);
    num("reflection_binding_conflicts", st.reflection_binding_conflicts);
    num("interstage_location_remaps", st.interstage_location_remaps);
    num("interstage_remap_cache_hits", st.interstage_remap_cache_hits);
    num("interstage_vs_compat_patches", st.interstage_vs_compat_patches);
    num("interstage_vs_missing_locations", st.interstage_vs_missing_locations);
    num("interstage_vs_interpolate_fixes", st.interstage_vs_interpolate_fixes);
    num("interstage_vs_type_fixes", st.interstage_vs_type_fixes);
    num("interstage_vs_compat_cache_hits", st.interstage_vs_compat_cache_hits);
    num("reflection_layout_unsupported", st.reflection_layout_unsupported);
    num("bind_group_depth_layout_dummies", st.bind_group_depth_layout_dummies);
    num("view_dim_coerced", st.view_dim_coerced);
    num("view_dim_unfixable", st.view_dim_unfixable);
    j += "\"view_dim_unfixable_kinds\": {";
    {
        bool first = true;
        for (const auto& [k, v] : st.view_dim_unfixable_kinds) {
            j += (first ? "\"" : ", \"") + k + "\": " + std::to_string(v);
            first = false;
        }
    }
    j += "}, ";
    num("view_dim_dummy_uses", st.view_dim_dummy_uses);
    j += "\"view_dim_dummy_pipelines\": [";
    {
        std::vector<std::pair<std::pair<uint64_t, uint64_t>, uint64_t>> top(st.view_dim_dummy_pipelines.begin(),
                                                                            st.view_dim_dummy_pipelines.end());
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        for (size_t i = 0; i < top.size(); ++i) {
            char b[128];
            std::snprintf(b, sizeof b, "%s{\"vs\": \"0x%016llx\", \"fs\": \"0x%016llx\", \"uses\": %llu}", i ? ", " : "",
                          static_cast<unsigned long long>(top[i].first.first),
                          static_cast<unsigned long long>(top[i].first.second), static_cast<unsigned long long>(top[i].second));
            j += b;
        }
    }
    j += "], ";
    num("view_layers_clamped", st.view_layers_clamped);
    num("view_mips_clamped", st.view_mips_clamped);
    num("view_range_unfixable", st.view_range_unfixable);
    num("storage_alias_copies", st.storage_alias_copies);
    num("query_sets_created", st.query_sets_created);
    num("query_begins", st.query_begins);
    num("query_ends", st.query_ends);
    num("query_occlusion_segments", st.query_occlusion_segments);
    num("query_timestamps", st.query_timestamps);
    num("query_timestamp_splits", st.query_timestamp_splits);
    num("query_resolves", st.query_resolves);
    num("query_results_written", st.query_results_written);
    num("query_unsupported", st.query_unsupported);
    num("query_pool_exhausted", st.query_pool_exhausted);
    num("storage_alias_dispatch_restarts", st.storage_alias_dispatch_restarts);
    num("storage_alias_unfixable", st.storage_alias_unfixable);
    num("storage_alias_unfixable_tex_writers", st.storage_alias_unfixable_tex_writers);
    num("storage_alias_unfixable_tex_ms", st.storage_alias_unfixable_tex_ms);
    num("storage_alias_unfixable_tex_depth", st.storage_alias_unfixable_tex_depth);
    num("storage_alias_unfixable_tex_bc", st.storage_alias_unfixable_tex_bc);
    num("storage_alias_unfixable_tex_view", st.storage_alias_unfixable_tex_view);
    num("storage_alias_unfixable_tex_copysrc", st.storage_alias_unfixable_tex_copysrc);
    num("storage_alias_unfixable_buf_range", st.storage_alias_unfixable_buf_range);
    num("storage_alias_twin_writers", st.storage_alias_twin_writers);
    num("storage_alias_copy_dispatches", st.storage_alias_copy_dispatches);
    num("storage_alias_copy_bytes", st.storage_alias_copy_bytes);
    num("storage_alias_shared", st.storage_alias_shared);
    num("storage_alias_shared_bytes", st.storage_alias_shared_bytes);
    num("storage_alias_shareable", st.storage_alias_shareable);
    num("storage_alias_shareable_bytes", st.storage_alias_shareable_bytes);
    num("storage_alias_repeat_prev", st.storage_alias_repeat_prev);
    num("storage_alias_repeat_prev_bytes", st.storage_alias_repeat_prev_bytes);
    num("alias_scratch_live_count", st.alias_scratch_live_count);
    num("alias_scratch_live_mb", st.alias_scratch_live_bytes / (1ull << 20));
    num("alias_scratch_peak_mb", st.alias_scratch_peak_bytes / (1ull << 20));
    num("alias_scratch_hits", st.alias_scratch_hits);
    num("alias_scratch_upsized", st.alias_scratch_upsized);
    num("alias_scratch_misses", st.alias_scratch_misses);
    num("alias_scratch_evictions", st.alias_scratch_evictions);
    num("alias_scratch_evicted_mb", st.alias_scratch_evicted_bytes / (1ull << 20));
    num("storage_tex_alias_copies", st.storage_tex_alias_copies);
    num("storage_tex_alias_restarts", st.storage_tex_alias_restarts);
    num("bind_group_unfilterable_dummies", st.bind_group_unfilterable_dummies);
    num("bind_group_sample_type_dummies", st.bind_group_sample_type_dummies);
    num("sample_type_hints", st.sample_type_hints);
    num("buffer_bindings_clamped", st.buffer_bindings_clamped);
    num("buffer_bindings_dummied", st.buffer_bindings_dummied);
    num("remap_min_size_extended", st.remap_min_size_extended);
    num("remap_min_size_twins", st.remap_min_size_twins);
    num("explicit_min_size_extended", st.explicit_min_size_extended);
    num("explicit_min_size_twins", st.explicit_min_size_twins);
    num("explicit_min_size_dummies", st.explicit_min_size_dummies);
    num("v1_min_size_extended", st.v1_min_size_extended);
    num("v1_min_size_twins", st.v1_min_size_twins);
    num("v1_min_size_unfit", st.v1_min_size_unfit);
    num("remap_min_size_splits", st.remap_min_size_splits);
    num("remap_min_size_dummies", st.remap_min_size_dummies);
    num("depth_float_copies", st.depth_float_copies);
    num("depth_twin_refreshes_deferred", st.depth_twin_refreshes_deferred);
    num("norm16_twins_created", st.norm16_twins_created);
    num("norm16_twin_copies", st.norm16_twin_copies);
    num("norm16_twin_binds", st.norm16_twin_binds);
    num("unfilterable_dummy_not_norm16", st.unfilterable_dummy_not_norm16);
    num("unfilterable_dummy_view_format", st.unfilterable_dummy_view_format);
    num("unfilterable_dummy_no_twin", st.unfilterable_dummy_no_twin);
    num("depth_twins_created", st.depth_twins_created);
    num("depth_int_twins_created", st.depth_int_twins_created);
    num("depth_half_twins_created", st.depth_half_twins_created);
    num("pipeline_variants_created", st.pipeline_variants_created);
    num("pipeline_variants_unsupported", st.pipeline_variants_unsupported);
    num("pipeline_variants_failed", st.pipeline_variants_failed);
    num("depth_stencil_direct_binds", st.depth_stencil_direct_binds);
    num("show_target_frames", st.show_target_frames);
    num("show_target_unavailable", st.show_target_unavailable);
    num("manifest_layouts_resolved", st.manifest_layouts_resolved);
    num("v1_synth_samplers", st.v1_synth_samplers);
    num("timer_frames", st.timer_frames);
    num("timer_passes", st.timer_passes);
    num("timer_segments", st.timer_segments);
    num("timer_splits", st.timer_splits);
    num("timer_split_supported", st.timer_split_supported ? 1 : 0);
    num("timer_frames_skipped", st.timer_frames_skipped);
    num("timer_supported", st.timer_supported ? 1 : 0);
    num("limits_raised", st.limits_raised ? 1 : 0);
    num("async_pipelines", st.async_pipelines);
    num("async_pipeline_waits", st.async_pipeline_waits);
    num("compile_cap", st.compile_cap);
    j += "\"compile_cap_source\": \"" + st.compile_cap_source + "\", ";
    num("compile_cap_ram_mb", st.compile_cap_ram_mb);
    num("compile_gated", st.compile_gated);
    num("compile_gated_forced", st.compile_gated_forced);
    num("compile_in_flight_max", st.compile_inflight_max);
    num("compile_guard_limit", kBrowserCompileBudget);
    num("compile_slot_timeouts", st.compile_slot_timeouts);
    j += "\"compile_budget_source\": \"" + st.compile_budget_source + "\", ";
    num("compile_budget_min_mb", st.compile_budget_min_mb);
    num("compile_budget_peak_mb", st.compile_budget_peak_mb);
    num("compile_budget_waits", st.compile_budget_waits);
    num("compile_budget_wait_ms", st.compile_budget_wait_ns / 1000000);
    num("compile_budget_timeouts", st.compile_budget_timeouts);
    num("replay_threads_requested", st.replay_threads_requested);
    num("async_pipeline_wait_ns", st.async_pipeline_wait_ns);
    num("pipeline_pending_skips", st.pipeline_pending_skips);
    num("remap_reflected_layouts", st.remap_reflected_layouts);
    num("remap_layouts_over_limits", st.remap_layouts_over_limits);
    num("remap_over_limit_skips", st.remap_over_limit_skips);
    num("layout_fit_pipelines", st.layout_fit_pipelines);
    num("layout_fit_wgsl_groups", st.layout_fit_wgsl_groups);
    num("layout_fit_over_limits", st.layout_fit_over_limits);
    num("layout_fit_still_over", st.layout_fit_still_over);
    num("layout_fit_dummy_binds", st.layout_fit_dummy_binds);
    num("layout_fit_unused_groups", st.layout_fit_unused_groups);
    num("layout_fit_restores", st.layout_fit_restores);
    num("over_limit_bind_group_layouts", st.over_limit_bind_group_layouts);
    num("over_limit_binds_skipped", st.over_limit_binds_skipped);
    num("invalid_bind_group_layouts", st.invalid_bind_group_layouts);
    num("invalid_textures", st.invalid_textures);
    num("error_scope_packets", st.error_scope_packets);
    num("invalid_pipeline_layouts", st.invalid_pipeline_layouts);
    num("invalid_bind_groups", st.invalid_bind_groups);
    num("scope_pop_waits", st.scope_pop_waits);
    num("invalid_pipelines", st.invalid_pipelines);
    num("skip_invalid_bind_group", st.skip_invalid_bind_group);
    num("skip_invalid_bind_group_sets", st.skip_invalid_bind_group_sets);
    j += "\"packet_error_kinds\": {";
    {
        bool first = true;
        for (const auto& [k, v] : st.packet_error_kinds) {
            j += (first ? "\"" : ", \"") + ErrorScopeLog::json_escape(k) + "\": " + std::to_string(v);
            first = false;
        }
    }
    j += "}, ";
    j += "\"async_failure_kinds\": {";
    {
        bool first = true;
        for (const auto& [k, v] : st.async_failure_kinds) {
            j += (first ? "\"" : ", \"") + k + "\": " + std::to_string(v);
            first = false;
        }
    }
    j += "}, ";
    j += "\"async_failure_summary\": [";
    {
        bool first = true;
        for (const auto& g : top_failure_groups(st.async_failure_groups, 20, &st.async_failure_samples)) {
            char b[128];
            std::snprintf(b, sizeof b, "{\"vs\": \"0x%016llx\", \"fs\": \"0x%016llx\", \"count\": %llu, \"kind\": \"",
                          static_cast<unsigned long long>(g.vs), static_cast<unsigned long long>(g.fs),
                          static_cast<unsigned long long>(g.count));
            j += first ? "" : ", ";
            j += b;
            j += g.kind + "\", \"sample\": \"" + g.sample + "\"}";
            first = false;
        }
    }
    j += "], ";
    num("limit_uniform_buffers_per_stage", st.limit_uniform_buffers_per_stage);
    num("limit_storage_buffers_per_stage", st.limit_storage_buffers_per_stage);
    num("limit_sampled_textures_per_stage", st.limit_sampled_textures_per_stage);
    num("limit_samplers_per_stage", st.limit_samplers_per_stage);
    num("limit_storage_textures_per_stage", st.limit_storage_textures_per_stage);
    num("quarantine_skips", st.quarantine_skips);
    num("async_pipeline_failures", st.async_pipeline_failures);
    num("pipeline_failed_skips", st.pipeline_failed_skips);
    j += "\"failed_pipeline_hashes\": [";
    for (size_t i = 0; i < st.failed_pipeline_hashes.size(); ++i) {
        char hb[32];
        std::snprintf(hb, sizeof hb, "%s\"0x%016llx\"", i ? ", " : "",
                      static_cast<unsigned long long>(st.failed_pipeline_hashes[i]));
        j += hb;
    }
    j += "], ";
    num("write_masks_cleared", st.write_masks_cleared);
    num("unknown_opcodes", st.unknown_opcodes);
    auto table = [&](const char* k, const std::array<uint64_t, kOpcodeSlots>& t) {
        j += "\"";
        j += k;
        j += "\": {";
        bool first = true;
        for (size_t i = 0; i < t.size(); ++i) {
            if (!t[i]) continue;
            if (!first) j += ", ";
            first = false;
            j += "\"" + std::to_string(i) + "\": " + std::to_string(t[i]);
        }
        j += "}";
    };
    num("ns_execute", st.ns_execute);
    num("ns_process_events", st.ns_process_events);
    num("ns_flush_readbacks", st.ns_flush_readbacks);
    num("ns_poll", st.ns_poll);
    num("ns_present_acquire", st.ns_present_acquire);
    num("ns_present_encode", st.ns_present_encode);
    num("ns_present_submit", st.ns_present_submit);
    num("ns_present_swap", st.ns_present_swap);
    num("ns_flush_acquire", st.ns_flush_acquire);
    num("ns_flush_encode", st.ns_flush_encode);
    num("ns_flush_submit", st.ns_flush_submit);
    num("ns_flush_collect", st.ns_flush_collect);
    if (!impl_->reorder_models.empty()) {
        auto rs = [](const ReorderStats& r) {
            std::string o = "{";
            auto f = [&](const char* k, uint64_t v) { o += (o.size() > 1 ? ", \"" : "\"") + std::string(k) + "\": " + std::to_string(v); };
            f("frames", r.frames);
            f("segments", r.segments);
            f("draws", r.draws);
            f("dispatches", r.dispatches);
            f("render_units", r.render_units);
            f("compute_units", r.compute_units);
            f("render_joined", r.render_joined);
            f("render_joined_adjacent", r.render_joined_adjacent);
            f("compute_joined", r.compute_joined);
            f("passes_removed", r.passes_removed());
            f("unknown_units", r.unknown_units);
            f("stop_dependency", r.stop_dependency);
            f("stop_unknown", r.stop_unknown);
            f("stop_window", r.stop_window);
            f("stop_segment", r.stop_segment);
            f("switches_before", r.switches_before);
            f("switches_after", r.switches_after);
            return o + "}";
        };
        j += "\"reorder_window\": [";
        for (size_t i = 0; i < impl_->reorder_models.size(); ++i) {
            const ReorderWindow& m = impl_->reorder_models[i];
            j += (i ? ", " : "") + std::string("{\"window\": ") + std::to_string(m.window()) +
                 ", \"ignore_hazards\": " + (m.ignore_hazards() ? "1" : "0") +
                 ", \"tight_ranges\": " + (m.tight_ranges() ? "1" : "0") + ", \"total\": " + rs(m.total()) +
                 ", \"heavy\": " + rs(m.heavy()) + "}";
        }
        j += "], \"reorder_unknown\": {";
        for (size_t i = 0; i < Impl::kRuCount; ++i)
            j += (i ? ", \"" : "\"") + std::string(Impl::kReorderUnknownNames[i]) + "\": " +
                 std::to_string(impl_->reorder_unknown[i]);
        j += "}, \"reorder_resolved\": {";
        for (size_t i = 0; i < Impl::kRrCount; ++i)
            j += (i ? ", \"" : "\"") + std::string(Impl::kReorderResolvedNames[i]) + "\": " +
                 std::to_string(impl_->reorder_resolved[i]);
        j += "}, ";
    }
    j += "\"pass_cmd_ns\": {";
    for (size_t i = 0, n = 0; i < kPassCmdKinds; ++i) {
        if (!st.pass_cmd_count[i]) continue;
        j += (n++ ? ", \"" : "\"") + std::string(kPassCmdNames[i]) + "\": [" + std::to_string(st.pass_cmd_ns[i]) +
             ", " + std::to_string(st.pass_cmd_count[i]) + "]";
    }
    j += "}, ";
    j += "\"present_mode_requested\": \"" + std::string(present_choice_name(impl_->options.present_mode)) +
         "\", \"present_mode_actual\": \"" + impl_->present_mode_name + "\", ";
    num("max_fps", impl_->options.max_fps);
    table("opcode_ns", st.opcode_ns);
    j += ", ";
    table("handled", st.handled);
    j += ", ";
    table("unhandled", st.unhandled);
    j += ", ";
    table("packet_errors_by_opcode", st.packet_errors_by_opcode);
    {
        // Persistent Dawn blob cache (blob_cache.h): hits are shader / pipeline compiles a previous run
        // already paid for; misses were compiled now (and stored).
        std::string dir;
        for (char c : st.blob_cache_dir) {
            if (c == '"' || c == '\\') dir += '\\';
            dir += c;
        }
        j += ", \"blob_cache\": {\"enabled\": ";
        j += st.blob_cache_enabled ? "true" : "false";
        j += ", \"dir\": \"" + dir + "\"";
        auto bn = [&](const char* k, uint64_t v) { j += std::string(", \"") + k + "\": " + std::to_string(v); };
        bn("hits", st.blob_hits);
        bn("misses", st.blob_misses);
        bn("stores", st.blob_stores);
        bn("bytes_loaded", st.blob_bytes_loaded);
        bn("bytes_stored", st.blob_bytes_stored);
        bn("evictions", st.blob_evictions);
        bn("corrupt", st.blob_corrupt);
        bn("entries", st.blob_entries);
        bn("total_bytes", st.blob_total_bytes);
        bn("max_bytes", st.blob_max_bytes);
        bn("io_max_ms", st.blob_io_max_ns / 1000000ull);
        bn("io_slow", st.blob_io_slow);
        j += "}, ";
    }
    j += "\"pipeline_replay\": " + impl_->replay_json() + ", ";
    if (impl_->device_error_kinds.total() > 0) j += "\"device_error_kinds\": " + impl_->device_error_kinds.json() + ", ";
    if (impl_->options.gpu_error_scopes || impl_->error_scope_log.total() > 0) {
        j += "\"error_scopes\": " + impl_->error_scope_log.json() + ", ";
    }
    if (impl_->options.gpu_validation) {
        auto esc = [](const std::string& in) {
            std::string o;
            for (char c : in) {
                if (c == '"' || c == '\\') {
                    o += '\\';
                    o += c;
                } else if (static_cast<unsigned char>(c) >= 0x20) {
                    o += c;
                }
            }
            return o;
        };
        std::lock_guard<std::mutex> lock(impl_->validation_mutex);
        std::vector<const std::pair<const std::string, Impl::ValidationEntry>*> rows;
        for (const auto& kv : impl_->validation_errors) rows.push_back(&kv);
        std::sort(rows.begin(), rows.end(), [](auto* a, auto* b) { return a->second.count > b->second.count; });
        j += "\"validation\": {\"scoped_packets\": " + std::to_string(impl_->validation_scoped_packets) +
             ", \"total_errors\": " + std::to_string(impl_->validation_total) +
             ", \"unique_errors\": " + std::to_string(rows.size()) + ", \"errors\": [";
        for (size_t i = 0; i < rows.size() && i < 60; ++i) {
            const auto& e = rows[i]->second;
            if (i) j += ", ";
            j += "{\"count\": " + std::to_string(e.count) + ", \"kind\": \"" + e.kind + "\", \"first_packet\": " +
                 std::to_string(e.first_packet) + ", \"first_opcode\": " + std::to_string(e.first_opcode) + ", \"opcodes\": {";
            bool first = true;
            for (const auto& oc : e.by_opcode) {
                if (!first) j += ", ";
                first = false;
                j += "\"" + std::to_string(oc.first) + "\": " + std::to_string(oc.second);
            }
            j += "}, \"text\": \"" + esc(rows[i]->first) + "\"}";
        }
        j += "]}, ";
    }
    j += "\"layout_over_limit\": " + impl_->layout_over_limit.json() + ", ";
    j += "\"adapter\": {\"backend\": \"" + impl_->adapter.backend + "\"}";
    j += ", \"device_error_log\": [";
    for (size_t i = 0; i < st.device_error_log.size(); ++i) {
        if (i) j += ", ";
        j += "\"";
        for (char c : st.device_error_log[i]) {
            if (c == '"' || c == '\\') {
                j += '\\';
                j += c;
            } else if (static_cast<unsigned char>(c) >= 0x20) {
                j += c;
            }
        }
        j += "\"";
    }
    j += "]";
    j += "}";
    return j;
}

bool NativeExecutor::read_last_frame(FrameImage* out, std::string* error) {
    Impl& s = *impl_;
    if (!s.offscreen) {
        if (error) *error = "read_last_frame: only the headless swapchain can be read back";
        return false;
    }
    const uint32_t bpp = format_bytes(s.swap_format);
    const uint32_t row = s.swap_width * bpp;
    const uint32_t padded_row = (row + 255u) & ~255u;
    const uint64_t size = uint64_t{padded_row} * s.swap_height;
    wgpu::BufferDescriptor bd{};
    bd.size = size;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer staging = s.device.CreateBuffer(&bd);
    const bool ok = s.validated(
        [&] {
            wgpu::CommandEncoder enc = s.device.CreateCommandEncoder();
            wgpu::TexelCopyTextureInfo src{};
            src.texture = s.offscreen;
            wgpu::TexelCopyBufferInfo dst{};
            dst.buffer = staging;
            dst.layout.bytesPerRow = padded_row;
            dst.layout.rowsPerImage = s.swap_height;
            wgpu::Extent3D extent{s.swap_width, s.swap_height, 1};
            enc.CopyTextureToBuffer(&src, &dst, &extent);
            wgpu::CommandBuffer cb = enc.Finish();
            s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
        },
        error);
    if (!ok || !s.map_read(staging, size, error)) return false;
    const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(size)));
    out->width = s.swap_width;
    out->height = s.swap_height;
    out->format = format_name(s.swap_format);
    out->bytes_per_pixel = bpp;
    out->pixels.resize(size_t{row} * s.swap_height);
    for (uint32_t y = 0; y < s.swap_height; ++y) {
        std::memcpy(out->pixels.data() + size_t{row} * y, mapped + size_t{padded_row} * y, row);
    }
    staging.Unmap();
    return true;
}

bool NativeExecutor::read_texture(uint32_t id, uint32_t mip, std::vector<uint8_t>* out, uint32_t* width,
                                  uint32_t* height, std::string* error) {
    Impl& s = *impl_;
    auto it = s.textures.find(id);
    if (it == s.textures.end()) {
        if (error) *error = "read_texture: unknown texture " + std::to_string(id);
        return false;
    }
    const TextureEntry& t = it->second;
    const FormatInfo& fi = format_info(t.geom.format);
    if (fi.compressed || t.geom.dimension == 2) {
        if (error) *error = "read_texture: uncompressed 2D textures only";
        return false;
    }
    const uint32_t w = mip_dimension(t.geom.width, mip), h = mip_dimension(t.geom.height, mip);
    const uint32_t row = w * fi.bytes, padded = (row + 255u) & ~255u;
    const uint64_t size = uint64_t{padded} * h;
    wgpu::BufferDescriptor bd{};
    bd.size = size;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer staging = s.device.CreateBuffer(&bd);
    const bool ok = s.validated(
        [&] {
            wgpu::CommandEncoder enc = s.device.CreateCommandEncoder();
            wgpu::TexelCopyTextureInfo src{};
            src.texture = t.texture;
            src.mipLevel = mip;
            wgpu::TexelCopyBufferInfo dst{};
            dst.buffer = staging;
            dst.layout.bytesPerRow = padded;
            dst.layout.rowsPerImage = h;
            wgpu::Extent3D extent{w, h, 1};
            enc.CopyTextureToBuffer(&src, &dst, &extent);
            wgpu::CommandBuffer cb = enc.Finish();
            s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
        },
        error);
    if (!ok || !s.map_read(staging, size, error)) return false;
    const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(size)));
    out->resize(size_t{row} * h);
    for (uint32_t y = 0; y < h; ++y) std::memcpy(out->data() + size_t{row} * y, mapped + size_t{padded} * y, row);
    staging.Unmap();
    if (width) *width = w;
    if (height) *height = h;
    return true;
}

bool NativeExecutor::read_buffer(uint32_t id, uint64_t offset, uint64_t size, std::vector<uint8_t>* out,
                                 std::string* error) {
    Impl& s = *impl_;
    auto it = s.buffers.find(id);
    if (it == s.buffers.end()) {
        if (error) *error = "read_buffer: unknown buffer " + std::to_string(id);
        return false;
    }
    const uint64_t copy = (size + 3) & ~uint64_t{3};
    wgpu::BufferDescriptor bd{};
    bd.size = copy;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer staging = s.device.CreateBuffer(&bd);
    const bool ok = s.validated(
        [&] {
            wgpu::CommandEncoder enc = s.device.CreateCommandEncoder();
            enc.CopyBufferToBuffer(it->second.buffer, offset, staging, 0, copy);
            wgpu::CommandBuffer cb = enc.Finish();
            s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
        },
        error);
    if (!ok || !s.map_read(staging, copy, error)) return false;
    const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(copy)));
    out->assign(mapped, mapped + size);
    staging.Unmap();
    return true;
}

bool compile_idle() noexcept { return g_compile_pending.load(std::memory_order_relaxed) <= 0; }

}  // namespace playgta6::gpu::native_exec
