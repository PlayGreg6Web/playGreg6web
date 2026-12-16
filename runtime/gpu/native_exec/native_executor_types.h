#pragma once
// Internal shared types, compile-gate globals, and format helpers for playgta6_native_exec.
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

// ---- Compile gate, memory budget, and format helpers (defined in native_exec_formats.cpp) ----
playgta6::os::HostAllocTag exec_alloc_tag(uint16_t op);
extern std::atomic<int64_t> g_compile_pending;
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
extern PurgeAwareGate g_gate;
extern std::atomic<bool> g_shader_jobs_stop;
extern std::atomic<uint64_t> g_slot_timeouts;
extern std::atomic<uint32_t> g_huge_compiles_inflight;
extern std::atomic<uint32_t> g_giant_compiles_inflight;
// Dawn's default AsyncWorkerThreadPool has 2 worker threads:
//   - >= 512 KiB ("giant") DXC compiles are capped at 1 in flight (`kMaxGiantCompilesInflight`) so
//     Dawn's 2nd worker thread ALWAYS stays free for hot 128..512 KiB deferred-lighting shaders and
//     fast/blob-cached pipelines (#3380).
//   - >= 256 KiB (`kColdDeferHugeBytes`) cold pipelines are deferred on arrival and only drain
//     strictly 1-at-a-time (both Tint module prep and Dawn async compile) when zero hot deferred
//     pipelines are waiting, so prewarmed giant shaders finish during loading without RAM spikes
//     or starving hot shaders.
//   - >= 128 KiB (`kHugeShaderBytes`) hot compiles allow up to 2 in flight (`kMaxHugeCompilesInflight`),
//     while cold 128..256 KiB compiles only start when `g_huge_compiles_inflight == 0`.
constexpr uint64_t kHugeShaderBytes = 128u * 1024u;
constexpr uint64_t kColdDeferHugeBytes = 256u * 1024u;
constexpr uint64_t kGiantShaderBytes = 512u * 1024u;
// Tiny / synthetic (hash == 0) helper pipelines compile synchronously when the async pool is
// busy with huge DXC compiles so StorageRedirect copy-outs and tiny shaders never starve.
constexpr uint64_t kTinySyncShaderBytes = 8u * 1024u;
constexpr uint64_t kShaderSlotWaitNs = 500ull * 1000000ull;
constexpr uint64_t kShaderSlotHardWaitNs = 1000ull * 1000000ull;
extern CompileBudget g_budget;
extern std::atomic<uint64_t> g_budget_fixed_bytes;
extern std::atomic<uint64_t> g_budget_min_bytes;
extern std::atomic<uint64_t> g_budget_waits;
extern std::atomic<uint64_t> g_budget_wait_ns;
extern std::atomic<uint64_t> g_budget_timeouts;
constexpr uint64_t kShaderBudgetWaitNs = 60ull * 1000000000ull;
uint64_t compile_budget_now();
bool acquire_compile_budget(uint64_t bytes);
uint64_t compiles_in_flight();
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
bool& shader_worker_tls();
uint64_t host_private_mb();
std::string to_string(wgpu::StringView sv);
const char* backend_name(wgpu::BackendType b);
bool canvas_format_for_code(uint8_t code, wgpu::TextureFormat* out);
const char* format_name(wgpu::TextureFormat f);
inline uint32_t format_bytes(wgpu::TextureFormat f) { return f == wgpu::TextureFormat::RGBA16Float ? 8 : 4; }
constexpr uint64_t kWaitForever = UINT64_MAX;
wgpu::TextureFormat wgpu_format(uint8_t code);
inline uint8_t wgpu_format_code(wgpu::TextureFormat f) noexcept {
    using F = wgpu::TextureFormat;
    switch (f) {
        case F::R8Unorm: return 1;
        case F::R8Snorm: return 2;
        case F::R8Uint: return 3;
        case F::R8Sint: return 4;
        case F::R16Unorm: return 5;
        case F::R16Snorm: return 6;
        case F::R16Uint: return 7;
        case F::R16Sint: return 8;
        case F::R16Float: return 9;
        case F::RG8Unorm: return 10;
        case F::RG8Snorm: return 11;
        case F::RG8Uint: return 12;
        case F::RG8Sint: return 13;
        case F::R32Uint: return 14;
        case F::R32Sint: return 15;
        case F::R32Float: return 16;
        case F::RG16Unorm: return 17;
        case F::RG16Snorm: return 18;
        case F::RG16Uint: return 19;
        case F::RG16Sint: return 20;
        case F::RG16Float: return 21;
        case F::RGBA8Unorm: return 22;
        case F::RGBA8UnormSrgb: return 23;
        case F::RGBA8Snorm: return 24;
        case F::RGBA8Uint: return 25;
        case F::RGBA8Sint: return 26;
        case F::BGRA8Unorm: return 27;
        case F::BGRA8UnormSrgb: return 28;
        case F::RGB9E5Ufloat: return 29;
        case F::RGB10A2Uint: return 30;
        case F::RGB10A2Unorm: return 31;
        case F::RG11B10Ufloat: return 32;
        case F::RG32Uint: return 33;
        case F::RG32Sint: return 34;
        case F::RG32Float: return 35;
        case F::RGBA16Unorm: return 36;
        case F::RGBA16Snorm: return 37;
        case F::RGBA16Uint: return 38;
        case F::RGBA16Sint: return 39;
        case F::RGBA16Float: return 40;
        case F::RGBA32Uint: return 41;
        case F::RGBA32Sint: return 42;
        case F::RGBA32Float: return 43;
        default: return 0;
    }
}
wgpu::VertexFormat wgpu_vertex_format(uint8_t code, uint32_t* bytes);
wgpu::BlendFactor wgpu_blend_factor(uint8_t c);
inline wgpu::BlendFactor wgpu_blend_dst_factor(uint8_t c) { return c < 17 ? wgpu_blend_factor(c) : wgpu::BlendFactor::Undefined; }
inline wgpu::BlendFactor sanitize_dual_source_blend_factor(wgpu::BlendFactor f, bool allow_dual_source) noexcept {
    if (allow_dual_source) return f;
    switch (f) {
        case wgpu::BlendFactor::Src1: return wgpu::BlendFactor::Src;
        case wgpu::BlendFactor::OneMinusSrc1: return wgpu::BlendFactor::OneMinusSrc;
        case wgpu::BlendFactor::Src1Alpha: return wgpu::BlendFactor::SrcAlpha;
        case wgpu::BlendFactor::OneMinusSrc1Alpha: return wgpu::BlendFactor::OneMinusSrcAlpha;
        default: return f;
    }
}
wgpu::BlendOperation wgpu_blend_op(uint8_t c);
wgpu::CompareFunction wgpu_compare(uint8_t c);
wgpu::StencilOperation wgpu_stencil_op(uint8_t c);
wgpu::PrimitiveTopology wgpu_topology(uint8_t c);
wgpu::TextureViewDimension wgpu_view_dim(uint8_t c);
wgpu::AddressMode wgpu_address(uint32_t c);

struct StorageResolution {
    uint8_t storage_format = 0;  // 0 = none
    bool supported = false;
    bool linear_sibling = false;
};

struct DeviceFeatures {
    bool bc = false, bc_sliced_3d = false, depth32_stencil8 = false, float32_filterable = false,
         float32_blendable = false, depth_clip_control = false, dual_source_blending = false,
         bgra8_storage = false, rg11b10_renderable = false, tier1 = false,
         subgroups = false, timestamp_query = false, timestamp_inside_passes = false;
};

// Bounded 2-slot swapchain blit cache keyed by (target_format, apply_srgb) (zero per-frame allocs).
// Slot 0 = passthrough (kBlitWgsl); slot 1 = IEC 61966-2-1 linear -> sRGB encode (kBlitSrgbEncodeWgsl).
struct BlitPipelineSlot {
    wgpu::ShaderModule module;
    wgpu::RenderPipeline pipeline;
    wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
    wgpu::BindGroup bind_group;

    void invalidate_bind_group() noexcept { bind_group = nullptr; }
    void reset() noexcept {
        module = nullptr;
        pipeline = nullptr;
        format = wgpu::TextureFormat::Undefined;
        bind_group = nullptr;
    }
};

struct BlitPipelineCache {
    wgpu::Sampler sampler;
    std::array<BlitPipelineSlot, 2> slots{};

    static constexpr size_t slot_index(bool apply_srgb) noexcept { return apply_srgb ? 1u : 0u; }
    BlitPipelineSlot& slot(bool apply_srgb) noexcept { return slots[slot_index(apply_srgb)]; }
    void invalidate_bind_groups() noexcept {
        for (auto& s : slots) s.invalidate_bind_group();
    }
    void reset() noexcept {
        sampler = nullptr;
        for (auto& s : slots) s.reset();
    }
};

StorageResolution resolve_storage_format(uint8_t f, const DeviceFeatures& d);
bool render_attachment_supported(uint8_t f, const DeviceFeatures& d);
bool blendable(uint8_t f, const DeviceFeatures& d);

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
    bool has_dummy_entry = false;
    LayoutEntry dummy_entry{};  // exact layout entry for unreferenced-texture dummy replacement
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
    uint32_t zero_dyn_mask = 0;  // dynamic-offset ranks whose entry fell back to a dummy or static_min_twin
};

// What a created bind group binds, kept to resolve buffer aliasing at dispatch (a writable storage binding
// may not overlap another binding of the same buffer): the buffer bindings, plus what rebuilds the group
// with one of them swapped for a copy.
struct BgBufInfo {
    uint32_t binding = 0;
    uint32_t buffer_id = 0;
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
    // A mesh stage dispatch (compute: writes the mesh output) or a mesh draw (render: reads it);
    // mesh_output_model.h.
    bool mesh_output = false;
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
    wgpu::BindGroupLayout expected_g0_bgl;  // explicit pipeline layout's group 0 BGL (when not remapped/auto)
    FitDummies fit;
    std::shared_ptr<const ShaderBindingAccess> access;
    bool spill_heavy = false;  // spill_isolate: its WGSL is at least spill_heavy_bytes (dispatched in its own submit)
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
        uint32_t slot = 0;  // DepthRead index, kDepthReadCount for the norm16 twin, + 1 for the float -> depth twin
        wgpu::TextureViewDescriptor desc;
        wgpu::TextureView view;
    };
    std::vector<TwinView> twin_views;
    // Depth twins (color copies of the depth plane bound where a layout entry cannot take a depth
    // view, see depth_twin below): each refreshed when depth_gen moved past its slot's gen.
    std::array<TwinSlot, kDepthReadCount> twins;  // indexed by DepthRead (Twin* kinds only)
    uint64_t depth_gen = 1;  // bumps on every write to the texture (depth plane, or a twinned colour texture's contents)
    // A 16-bit normalized texture (r16unorm & co.) is unfilterable-float to Dawn: a float (filterable) layout
    // entry reads this float copy instead (norm16_twin below), refreshed when depth_gen moved past its gen.
    TwinSlot norm_twin;
    // A float colour texture bound where a layout entry wants a depth view (a shadow map kept as r32float):
    // that entry reads this depth32float copy (float_depth_twin below), refreshed when depth_gen moved past its gen.
    TwinSlot float_depth_twin;
    // An R32Uint texture sampled as Xbox R9G9B9E5_SHAREDEXP (sky cubemap / volumetric 3D texture):
    // unpacked losslessly into an rgba16float copy (rgb9e5_twin below), refreshed when depth_gen moves.
    TwinSlot rgb9e5_twin;
    // Cross-type same-bpp bit-exact reinterpret copy (rgba8uint -> rgba8unorm, float/unorm -> uint/sint):
    // refreshed via CopyTextureToBuffer + CopyBufferToTexture when depth_gen moves.
    // Primary slot + overflow list when one texture is bound under multiple bitcast formats (e.g. r32sint + r32uint).
    TwinSlot bitcast_twin;
    uint8_t bitcast_twin_fmt = 0;
    struct ExtraBitcastTwin {
        uint8_t fmt = 0;
        TwinSlot slot;
    };
    std::vector<ExtraBitcastTwin> extra_bitcast_twins;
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
// CopyBuffer (kGpuOpcodeCopyBuffer, 57): a buffer-to-buffer DMA copy, in stream order like CopyTexture.
struct CopyBufferCmd {
    GpuCopyBufferPayload copy;
    BufferEntry dst, src;  // resolved at packet time (survives DestroyResource before submit)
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
                             ReadbackCmd, CopyTextureCmd, QueryCmd, ResolveQueryCmd, CopyBufferCmd>;
static_assert(sizeof(PassCmd) <= 128, "keep large pass commands out of line (see BeginPassBox)");
static_assert(std::variant_size_v<PassCmd> == kPassCmdKinds, "kPassCmdKinds counts the PassCmd alternatives");
// stats_json's pass_cmd_ns keys, in PassCmd order.
constexpr const char* kPassCmdNames[kPassCmdKinds] = {
    "begin_pass",     "end_pass",    "set_pipeline",    "set_vertex_buffer", "set_index_buffer",
    "draw",           "draw_indexed", "indirect",       "set_compute_pipeline", "dispatch",
    "viewport",       "scissor",     "blend_constant",  "stencil_ref",       "set_bind_group2",
    "set_bind_group1", "readback",   "copy_texture",    "query",             "resolve_query",
    "copy_buffer"};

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

// ---- Internal helper structs shared across NativeExecutor::Impl translation units ----
using ReplayCapture = std::pair<ReplayPipeline, std::vector<std::shared_ptr<const ReplayModule>>>;
struct DumpJob;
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
struct AliasTexEntry {
    wgpu::Texture tex;
    uint64_t bytes = 0;
    uint64_t last_used_frame = 0;
};
struct InterstageFsCacheEntry {
    wgpu::ShaderModule mod;
    interstage::StageIoSummary io;
};
struct DeferredPipe {
    uint16_t opcode = 0;
    std::vector<uint8_t> payload;
    std::optional<PlEntry> layout;
    ShaderRef a, b;  // vertex + fragment, or compute
    bool replay = false;  // queued by a device-loss recovery's replay: its build counts as a recompile
    bool gated = false;   // held back by the compile cap (not by its shaders)
    bool hot = false;     // requested by a live draw/dispatch while gated: build before cold pipelines (#3380)
    uint32_t hot_hits = 0;  // live draw/dispatch requests while deferred (prioritizes high-impact >=256 KiB shaders)
};
struct ReflectedLayout {
    wgpu::PipelineLayout pipeline_layout;
    std::vector<wgpu::BindGroupLayout> bgls;
    std::vector<std::vector<reflect::LayoutEntryDesc>> groups;
};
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
};
struct ValidationEntry {
    uint64_t count = 0;
    uint64_t first_packet = 0;
    uint16_t first_opcode = 0;
    std::string kind;  // scope-validation / scope-internal / uncaptured / log
    std::map<uint16_t, uint64_t> by_opcode;
};
struct DumpCounters {
    uint64_t draws = 0, draws_skipped = 0, dispatches = 0, dispatches_skipped = 0, failed = 0, pending = 0,
             over_limit = 0, scope = 0;
};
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
struct DumpStorage {
    const void* res = nullptr;
    uint32_t mip = 0, layer = 0;
    uint32_t after_pass = 0;  // the number of render passes begun before the first dispatch that wrote it
};
struct DumpRunEnd {
    uint32_t pass = 0;  // the run's last pass
    std::string label;
    std::shared_ptr<DumpJob> job;
};
struct DumpWork {
    uint32_t after = 0;
    std::string text;
    uint32_t repeat = 1;
};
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
struct JournalEntry {
    uint16_t opcode = 0;
    uint16_t flags = 0;
    uint32_t id = 0;
    std::vector<uint8_t> payload;
    bool live = true;
    bool content = false;  // a texture write (else a creation)
};
struct JournalBuffer {
    std::map<uint32_t, std::vector<uint8_t>> pages;
    uint64_t bytes = 0;
    uint16_t flags = 0;
};
struct JournalRes {
    uint64_t writes = 0;
    uint64_t frames = 0;           // distinct frames (presents) with a write
    uint64_t last_frame = ~0ull;
    uint64_t content_bytes = 0;    // journaled content (buffer pages / texture writes)
    bool dropped = false;          // content no longer journaled (budget): comes back empty
    std::vector<size_t> tex_writes;
};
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
struct ReorderBind {
    std::vector<RwAccess> acc;
    std::vector<uint32_t> binding;  // parallel to `acc`: the descriptor's binding number (kNoBinding: not a binding)
    bool known = true;
    bool refinable = false;  // a created group in the pipeline's own numbering: the shader's access can narrow its bindings
};
enum class ReorderMode : uint8_t { None, Render, Compute };
enum ReorderUnknown : size_t { kRuInvalid, kRuNoDesc, kRuViewUntraced, kRuTwinTexMissing, kRuEntryView, kRuV1Group,
                               kRuIndirectMissing, kRuCount };
enum ReorderResolved : size_t { kRrDescOnly, kRrNoInfo, kRrUnreferenced, kRrReadOnly, kRrKept, kRrCount };
struct ResolvedFragmentStage {
    wgpu::ShaderModule mod;
    const interstage::StageIoSummary* io_ptr = nullptr;
    std::optional<interstage::StageIoSummary> remapped_io;

    const interstage::StageIoSummary* effective_io() const noexcept {
        return remapped_io ? &*remapped_io : io_ptr;
    }
};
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
struct Dummy {
    wgpu::Buffer buffer;
    wgpu::Sampler sampler;
    wgpu::TextureView view;
};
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
};
struct BgTrack {
    uint64_t last_use = 0;  // present count at the last create / bind
    uint32_t layout = 0;
};
struct FrameTarget {
    wgpu::Texture texture;
    wgpu::TextureView view;  // what the stream renders into (the canvas, or the intermediate texture)
    wgpu::TextureView canvas_view;  // the canvas the frame is presented to
    wgpu::Texture canvas_texture;   // its texture (the probe reads it back); empty headless
    bool blit = false;  // view is the intermediate texture: Present blits it into canvas_view
    bool written = false;  // the render target starts each frame as transparent black
};
struct VariantPick {
    const RenderPipelineEntry* v = nullptr;
    bool block = false;
};
struct EncoderProbe {
    uint32_t passed_slot = 0, covered_slot = 0, pass = 0;
    uint64_t hash = 0;
    std::string skipped;  // non-empty: not probed, why
    wgpu::RenderPipeline pipe;
};
struct EncoderInputCap {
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
struct ProbeRead {
    wgpu::Buffer buf;  // MapRead, `slots` u64 occlusion results
    uint32_t slots = 0;
    std::vector<EncoderProbe> probes;
    std::filesystem::path dir;
};
struct InputRead {
    wgpu::Buffer buf;  // MapRead: the cap's ranges at their `at`
    uint64_t bytes = 0;
    EncoderInputCap cap;
    std::filesystem::path dir;
};
struct RemapResult {
    enum class Status { Ok, Empty, Unsupported, Invalid } status = Status::Unsupported;
    wgpu::BindGroup group;
    std::shared_ptr<const BgUsage> usage;  // its storage-capable resources (null: none)
};
struct AliasKernels {
    wgpu::ComputePipeline copy1, copy1_vec4, copy2, merge;
    std::unordered_map<uint64_t, wgpu::ComputePipeline> tex_merge;
    bool ready = false;
};
struct AliasTexMerge {
    wgpu::Texture dst, cur, base;
    wgpu::TextureFormat fmt = wgpu::TextureFormat::Undefined;
    uint32_t base_mip = 0, mip_count = 1, base_layer = 0, layer_count = 1;
};
struct KBuf {
    wgpu::Buffer buf;
    uint64_t offset, size;
};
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
struct AliasRef {
    uint32_t group;
    size_t buf;
    const BgInfo* info;
};
struct AliasCopyKey {
    uint64_t buffer, offset, size;
    bool operator==(const AliasCopyKey&) const = default;
};

}  // namespace playgta6::gpu::native_exec
