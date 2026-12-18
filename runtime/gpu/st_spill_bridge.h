#pragma once

// Phase 2 lossless over-limit write-only storage-texture spillover (`st_spill`,
// @group(3) @binding(6), #2419, #663).
//
// Shaders exceeding WebGPU's per-stage storage-texture limit (8) spill excess strictly write-only
// `texture_storage_2d` / `texture_storage_3d` bindings into a single runtime-managed atomic
// storage buffer at `@group(3) @binding(6)`:
//   `@group(3) @binding(6) var<storage, read_write> pg6_st_spill: array<atomic<u32>>;`
//
// Buffer layout inside a 256-byte-aligned spillover slice (`BufferUsage::Storage | CopyDst`),
// shared byte-for-byte with `shaders/src/binding_pack_st_spill.rs`:
//   - Header: `8 * M` u32 words at `[0 .. 8*M - 1]` (already 4-word / 16-byte aligned):
//       `header[slot * 8 + 0]` = `width`  (`0` if unbound/dummy)
//       `header[slot * 8 + 1]` = `height` (`0` if unbound/dummy)
//       `header[slot * 8 + 2]` = `depth`  (`1` for `2d`, `depth` for `3d`, `0` if unbound/dummy)
//       `header[slot * 8 + 3]` = `data_word_base`  (`u32` word index for texel `(0,0,0)`'s vec4<u32>)
//       `header[slot * 8 + 4]` = `dirty_word_base` (`u32` word index for 1-bit-per-texel dirty mask)
//       `header[slot * 8 + 5..7]` = `0u`
//   - Dirty bitmasks: contiguous `[dirty_start_word .. dirty_start_word + total_dirty_words)` right
//     after the header (each live slot 4-word aligned, `dirty_words = (texels + 31) / 32`), so all
//     slots can be cleared in a single `WriteBuffer` (small) or single compute pass (large/wrapped).
//   - Data payloads: starting at `data_start_word` (4-word aligned), each live slot occupies
//     `texels * 4` u32 words (`idx = (z * h + y) * w + x`, `off = data_word_base + idx * 4`).
//
// Execution with zero new GPU ring opcodes (both Native Dawn and Browser Wasm64):
//   - Pre-dispatch: resolve live spilled destination textures, allocate a bounded pooled slice,
//     write the `32 * M`-byte header, clear dirty bitmask words, and bind `@group(3) @binding(6)`
//     (cleanly coexisting with `ro_pack` @binding(5) and `rt_arena` @bindings(16..21)).
//   - Post-dispatch: for each live slot, run a cached scatter compute pass (`1 ST + 1 SB + 1 UB`,
//     `@workgroup_size(8, 8, 1)`) that skips clean texels (preserving 100% of unwritten texels on
//     sparse dispatches) and writes dirty texels directly into native storage-writable textures, or
//     into a lossless storage intermediate + `emit_storage_render_out` for non-storage formats.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"

namespace playgta6::gpu::st_spill {

// Contract binding location (@group(3) @binding(6)).
inline constexpr uint32_t kBindGroup = 3;
inline constexpr uint32_t kBindBuffer = 6;

// Header / payload geometry (byte-for-byte with shaders/src/binding_pack_st_spill.rs).
inline constexpr uint32_t kHeaderWordsPerSlot = 8;
inline constexpr uint32_t kWordsPerTexel = 4;
inline constexpr uint32_t kMaxEntries = 256;
inline constexpr uint32_t kDataAlignWords = 4;               // 16-byte / 4-word alignment
inline constexpr uint32_t kSliceAlignBytes = 256;            // WebGPU minStorageBufferOffsetAlignment
inline constexpr uint32_t kMinSliceBytes = 32;               // >= 1 8-word header (32 bytes)
inline constexpr uint32_t kMaxWorkgroupsPerDim = 65535;      // WebGPU default maxComputeWorkgroupsPerDimension
inline constexpr uint32_t kClearWorkgroupSize = 64;
inline constexpr uint32_t kScatterWorkgroupX = 8;
inline constexpr uint32_t kScatterWorkgroupY = 8;

// Small non-wrapped dirty bitmasks (<= 4 KiB = up to 32,768 texels) clear inline via WriteBuffer;
// larger or wrapped slices use the cached GPU clear compute pass.
inline constexpr uint64_t kInlineZeroClearThresholdBytes = 4096;

// Bounded spillover buffer pool defaults (lazily allocated on first st_spill dispatch).
inline constexpr uint64_t kDefaultMaxEntryBytes = 128ull << 20;      // 128 MiB per spilled texture
inline constexpr uint64_t kDefaultInitialSlabBytes = 4ull << 20;     // 4 MiB initial pooled slab
inline constexpr uint64_t kDefaultMaxSlabBytes = 128ull << 20;       // 128 MiB max single slab
inline constexpr uint32_t kDefaultMaxPoolSlabs = 4;                  // bounded slab count
inline constexpr uint64_t kDefaultMaxPoolBytes = 128ull << 20;       // 128 MiB total pooled cap (lossless; single 128 MiB slab still supported)

inline constexpr size_t kMaxClearBindGroups = 256;
inline constexpr size_t kMaxScatterBindGroups = 512;
inline constexpr size_t kMaxGroup3BindGroups = 512;

inline constexpr uint32_t align_up_u32(uint32_t value, uint32_t align) noexcept {
    return (value + align - 1u) & ~(align - 1u);
}

inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t align) noexcept {
    return (value + align - 1ull) & ~(align - 1ull);
}

inline constexpr uint32_t header_words_for_entries(uint32_t entry_count) noexcept {
    return entry_count * kHeaderWordsPerSlot;
}

// WGSL scalar type expected by `textureStore(dst_uav, coord, val)` for a storage format.
enum class ScatterScalarKind : uint8_t {
    Float = 0,  // bitcast<vec4<f32>>(raw)
    Uint = 1,   // raw (vec4<u32>)
    Sint = 2,   // bitcast<vec4<i32>>(raw)
};

// True when `wgpu_format` (`pso::WgpuTextureFormat`) supports `STORAGE_BINDING` write-only access
// under `features` (`pso::WgpuFeature` bitmask).
bool is_native_storage_writable_format(uint8_t wgpu_format, uint32_t features) noexcept;

// Scalar kind (`f32`, `u32`, `i32`) for `textureStore` into `wgpu_format`.
ScatterScalarKind scatter_scalar_kind(uint8_t wgpu_format) noexcept;

// Resolved live destination texture for one `st_spill` slot.
struct ResolvedTarget {
    uint32_t texture_id = 0;               // 0 = unbound / dummy / retired / incompatible
    uint32_t intermediate_texture_id = 0;  // non-zero when `needs_render_out` is true
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;  // 1 for 2D, depth for 3D, 0 if unbound
    uint32_t mip = 0;
    uint32_t base_layer = 0;
    uint8_t view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    uint8_t scatter_format = 0;  // storage-writable WgpuTextureFormat for scatter pass
    uint8_t target_format = 0;   // render-out or depth-twin target WgpuTextureFormat
    bool needs_render_out = false;
    bool depth_twin = false;     // intermediate is a depth/stencil colour twin
    bool stencil_twin = false;   // with depth_twin: twins the stencil plane
    bool depth_unorm16 = false;  // with depth_twin: guest depth plane is 16-bit unorm (D16 / D16S8)
};

// One live spilled slot to scatter after the consumer compute dispatch.
struct ScatterOp {
    uint32_t slot = 0;
    uint32_t texture_id = 0;
    uint32_t intermediate_texture_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t mip = 0;
    uint32_t base_layer = 0;
    uint32_t data_word_base = 0;    // slice-relative u32 word offset
    uint32_t dirty_word_base = 0;   // slice-relative u32 word offset
    uint32_t dirty_word_count = 0;  // (texels + 31) / 32
    uint8_t view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
    uint8_t scatter_format = 0;
    uint8_t target_format = 0;
    bool needs_render_out = false;
    bool depth_twin = false;
    bool stencil_twin = false;
    bool depth_unorm16 = false;
};

// Reusable plan scratch for one compute dispatch (zero per-dispatch heap allocations once warmed).
struct SpillPlan {
    std::vector<uint32_t> header_words;  // 8 * M u32 words
    std::vector<ScatterOp> scatters;     // live non-zero-dim scatter ops in ascending slot order
    uint32_t entry_count = 0;
    uint32_t dirty_start_word = 0;       // 8 * M (4-word aligned)
    uint32_t total_dirty_words = 0;      // contiguous dirty region word span
    uint32_t data_start_word = 0;        // dirty_start_word + total_dirty_words (4-word aligned)
    uint32_t total_words = 0;            // 4-word aligned total words (>= 8)
    uint64_t total_bytes = 0;            // total_words * 4 (16-byte aligned, >= 32)
    uint32_t live_entries = 0;
    uint32_t zero_entries = 0;

    uint64_t total_dirty_bytes() const noexcept { return static_cast<uint64_t>(total_dirty_words) * 4ull; }

    void clear() noexcept {
        header_words.clear();
        scatters.clear();
        entry_count = 0;
        dirty_start_word = 0;
        total_dirty_words = 0;
        data_start_word = 0;
        total_words = 0;
        total_bytes = 0;
        live_entries = 0;
        zero_entries = 0;
    }
};

// Builds the header words and scatter operations for `targets` into `*out` (preserving `*out`
// vector capacities for zero-alloc hot paths).
void build_spill_plan(std::span<const ResolvedTarget> targets,
                      SpillPlan* out,
                      uint64_t max_entry_bytes = kDefaultMaxEntryBytes,
                      uint64_t max_total_bytes = kDefaultMaxSlabBytes);

// A 256-byte-aligned slice inside a pooled spillover buffer.
struct Slice {
    uint32_t buffer_id = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;

    bool valid() const noexcept { return buffer_id != 0 && byte_size >= kMinSliceBytes; }
};

struct PoolConfig {
    uint64_t initial_slab_bytes = kDefaultInitialSlabBytes;
    uint64_t max_slab_bytes = kDefaultMaxSlabBytes;
    uint32_t max_slabs = kDefaultMaxPoolSlabs;
    uint64_t max_total_bytes = kDefaultMaxPoolBytes;
};

struct PoolStats {
    uint64_t buffers_created = 0;
    uint64_t buffers_retired = 0;
    uint64_t slices_allocated = 0;
    uint64_t pool_wraps = 0;
    uint64_t frame_resets = 0;
    uint64_t live_slabs = 0;
    uint64_t live_bytes = 0;
};

// Bounded ring/pool of GPU spillover buffers (`GpuBufferUsage::Storage | GpuBufferUsage::CopyDst`).
// Never allocates an unbounded buffer per dispatch; recycles cleanly on frame boundaries and
// retires replaced/released slabs into caller-owned retirement lists.
class SpillBufferPool {
public:
    explicit SpillBufferPool(PoolConfig config = {}) noexcept;

    Slice allocate_slice(uint64_t required_bytes,
                         const std::function<uint32_t()>& alloc_id,
                         const std::function<void(uint32_t id, uint64_t byte_size)>& emit_create,
                         std::vector<uint32_t>* retired_buffers,
                         bool* out_wrapped = nullptr);

    void begin_frame(const std::unordered_set<uint32_t>* pinned_buffers = nullptr) noexcept;
    void release_all(std::vector<uint32_t>* retired_buffers);

    const PoolConfig& config() const noexcept { return config_; }
    PoolStats stats() const noexcept;

private:
    struct Slab {
        uint32_t buffer_id = 0;
        uint64_t capacity = 0;
        uint64_t cursor = 0;
        uint64_t last_use_tick = 0;
    };

    uint64_t choose_slab_capacity(uint64_t min_bytes) const noexcept;
    size_t find_oldest_slab_index() const noexcept;

    PoolConfig config_{};
    std::vector<Slab> slabs_;
    size_t active_slab_ = 0;
    uint64_t total_bytes_ = 0;
    uint64_t use_tick_ = 0;
    uint64_t buffers_created_ = 0;
    uint64_t buffers_retired_ = 0;
    uint64_t slices_allocated_ = 0;
    uint64_t pool_wraps_ = 0;
    uint64_t frame_resets_ = 0;
};

// Uniform parameters for the internal dirty-bitmask clear compute shader (`clear_dirty_shader_wgsl`).
struct ClearPassParams {
    uint32_t dst_word_offset = 0;
    uint32_t word_count = 0;
    uint32_t stride = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(ClearPassParams) == 16, "ClearPassParams must stay 16 bytes");

// Uniform parameters for the internal scatter compute shader (`scatter_shader_wgsl`).
struct ScatterPassParams {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t data_word_base = 0;   // absolute u32 word offset into slab buffer
    uint32_t dirty_word_base = 0;  // absolute u32 word offset into slab buffer
    uint32_t reserved0 = 0;
    uint32_t reserved1 = 0;
    uint32_t reserved2 = 0;
};
static_assert(sizeof(ScatterPassParams) == 32, "ScatterPassParams must stay 32 bytes");

// Valid WGSL compute shader (entry point `cs_main`, workgroup_size 64) to zero dirty words:
//   @group(0) @binding(0) var<uniform> params: StSpillClearParams;
//   @group(0) @binding(1) var<storage, read_write> dst: array<u32>;
const char* clear_dirty_shader_wgsl() noexcept;

// Valid WGSL compute shader (entry point `cs_main`, workgroup_size(8, 8, 1)) to scatter dirty
// texels into `texture_storage_{2d,3d}<FMT, write>`:
//   @group(0) @binding(0) var<uniform> params: StSpillScatterParams;
//   @group(0) @binding(1) var<storage, read> spill: array<u32>;
//   @group(0) @binding(2) var dst_uav: texture_storage_{2d,3d}<FMT, write>;
std::string scatter_shader_wgsl(uint8_t dst_storage_format, uint8_t view_dimension);

uint32_t clear_dispatch_workgroups(uint32_t word_count) noexcept;

// Emits `WriteBuffer` for the `32 * M`-byte header (or 32 zero bytes when M == 0) at `slice.byte_offset`.
void emit_header_write(CommandEncoder& encoder, const Slice& slice, const SpillPlan& plan);

// Emits `WriteBuffer` of zeros for a small contiguous dirty bitmask region (<= kInlineZeroClearThresholdBytes).
void emit_inline_dirty_clear(CommandEncoder& encoder, const Slice& slice, const SpillPlan& plan);

// Emits one GPU-side dirty-bitmask zero-clear pass using existing v2 opcodes (`WriteBuffer` params
// into `params_ring`, `SetComputePipeline`, `SetBindGroup2` with dynamic offset, `DispatchCompute`).
void emit_clear_dispatch(CommandEncoder& encoder,
                         uint32_t clear_pipeline_id,
                         uint32_t clear_bind_group_id,
                         uint32_t params_ring_id,
                         uint32_t params_ring_offset,
                         uint32_t abs_dirty_word_offset,
                         uint32_t dirty_word_count);

// Emits one GPU-side dirty-bitmask scatter pass using existing v2 opcodes (`WriteBuffer` params
// into `params_ring`, `SetComputePipeline`, `SetBindGroup2` with dynamic offset, `DispatchCompute`).
void emit_scatter_dispatch(CommandEncoder& encoder,
                           uint32_t scatter_pipeline_id,
                           uint32_t scatter_bind_group_id,
                           uint32_t params_ring_id,
                           uint32_t params_ring_offset,
                           uint32_t slice_word_base,
                           const ScatterOp& op);

}  // namespace playgta6::gpu::st_spill
