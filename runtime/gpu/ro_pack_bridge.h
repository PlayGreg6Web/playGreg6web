#pragma once

// Phase 1 lossless over-limit read-only buffer mega-packing (`ro_pack`, @group(3) @binding(5),
// #2419, #663).
//
// Shaders exceeding WebGPU's per-stage uniform/storage buffer binding limits pack excess read-only
// buffers (CBVs and read-only SRVs) into a single runtime-owned storage buffer `@group(3) @binding(5)`
// (`pg6_ro_pack: array<u32>`).
//
// Buffer layout inside a 256-byte-aligned mega-buffer slice (`BufferUsage::Storage | CopyDst`):
//   - Header: `2 * N` u32 words at `[0 .. 2*N - 1]`:
//       `header[2*k + 0] = word_offset` (u32 word index relative to slice start; 4-word aligned for
//                                        copied owners, word-aligned when aliased into a containing
//                                        copy within the same set)
//       `header[2*k + 1] = word_len`    (number of valid u32 words; 0 for unbound / null / OOB)
//   - Data region starts at `data_start_word = (2 * N + 3) & ~3u` (16-byte aligned).
//   - Each unique copied span occupies `[word_offset .. word_offset + word_len - 1]`, followed by
//     padding to the next 4-word (16-byte) boundary; identical or contained spans in the same set
//     alias into the containing copy without emitting a duplicate CopyOp.
//   - Unbound / dummy / unresolved / zero-sized / OOB entries emit `(0, 0)` and require zero copies.
//
// Execution with zero new GPU ring opcodes (both Native Dawn and Browser Wasm64):
//   - The `8 * N`-byte header is written into the slice via `WriteBuffer`.
//   - Each non-zero entry is copied on the GPU from its live source buffer into the mega-buffer
//     slice via a small internal compute copy pass (`copy_shader_wgsl`) emitted strictly BEFORE
//     the consumer's compute/render pass opens (any open render pass is split first).
//   - `@group(3)` is bound with `binding 5` = `(slice.buffer_id, slice.byte_offset, slice.byte_size)`
//     (and combined with `rt_arena` bindings 16..21 in the same group-3 bind group when both are
//     active on the same pipeline).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_set>
#include <vector>

#include "gpu/cmd_encoder.h"

namespace playgta6::gpu::ro_pack {

// Contract binding location (@group(3) @binding(5)).
inline constexpr uint32_t kBindGroup = 3;
inline constexpr uint32_t kBindBuffer = 5;

// Alignment and safety bounds.
inline constexpr uint32_t kMaxEntries = 256;
inline constexpr uint32_t kDataAlignWords = 4;               // 16-byte / 4-word alignment
inline constexpr uint32_t kSliceAlignBytes = 256;            // WebGPU minStorageBufferOffsetAlignment
inline constexpr uint32_t kMinSliceBytes = 16;               // >= 4 u32 words
inline constexpr uint32_t kMaxWorkgroupsPerDim = 65535;      // WebGPU default maxComputeWorkgroupsPerDimension
inline constexpr uint32_t kCopyWorkgroupSize = 64;

inline constexpr uint32_t kDefaultMaxEntryBytes = 4u << 20;      // 4 MiB per-entry cap
inline constexpr uint64_t kDefaultInitialSlabBytes = 256ull << 10; // 256 KiB initial pooled slab
inline constexpr uint64_t kDefaultMaxSlabBytes = 16ull << 20;    // 16 MiB max single slab
inline constexpr uint32_t kDefaultMaxPoolSlabs = 8;              // bounded slab count
inline constexpr uint64_t kDefaultMaxPoolBytes = 32ull << 20;    // 32 MiB total pooled cap

inline constexpr size_t kMaxCopyBindGroups = 512;
inline constexpr size_t kMaxGroup3BindGroups = 512;

inline constexpr uint32_t align_up_u32(uint32_t value, uint32_t align) noexcept {
    return (value + align - 1u) & ~(align - 1u);
}

inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t align) noexcept {
    return (value + align - 1ull) & ~(align - 1ull);
}

// 16-byte (4-word) aligned start of the data region after `2 * entry_count` header words.
inline constexpr uint32_t data_start_word_for_entries(uint32_t entry_count) noexcept {
    return (2u * entry_count + (kDataAlignWords - 1u)) & ~(kDataAlignWords - 1u);
}

// Resolved live buffer range for one `ro_pack` entry slot.
struct ResolvedEntry {
    uint32_t buffer_id = 0;        // 0 = unbound / null / unresolved / retired
    uint64_t src_byte_offset = 0;  // byte offset inside buffer_id
    uint64_t src_byte_size = 0;    // valid readable byte length (0 = unbound/empty)
};

// One non-zero entry copy from a live source buffer into the packed mega-buffer slice.
struct CopyOp {
    uint32_t entry_index = 0;      // slot k in 0..N-1
    uint32_t src_buffer_id = 0;
    uint32_t dst_buffer_id = 0;    // populated by populate_slice_offsets()
    uint64_t src_byte_offset = 0;  // 4-byte aligned byte offset in src_buffer_id
    uint64_t dst_byte_offset = 0;  // slice.byte_offset + word_offset * 4
    uint32_t word_offset = 0;      // 4-word aligned u32 word offset relative to slice start
    uint32_t word_len = 0;         // number of u32 words (copy_bytes = word_len * 4)
};

// Reusable plan scratch for one draw/dispatch (zero per-draw heap allocations once warmed).
struct PackPlan {
    std::vector<uint32_t> header_words;  // 2 * N u32 words: [word_offset, word_len]
    std::vector<CopyOp> copies;          // non-zero copy ops in ascending slot order
    uint32_t entry_count = 0;
    uint32_t data_start_word = 0;
    uint32_t total_words = 0;            // 4-word aligned total words (>= 4)
    uint64_t total_bytes = 0;            // total_words * 4 (16-byte aligned, >= 16)
    uint32_t non_zero_entries = 0;
    uint32_t zero_entries = 0;
    // Size accounting (ro_pack_cap.h): a view copied shorter than its size is truncated (the shader
    // reads 0 past the copied length) by the per-entry or per-set cap.
    uint32_t truncated_entries = 0;
    uint64_t truncated_bytes = 0;      // view bytes past the copied length
    uint64_t copied_bytes = 0;
    uint64_t view_bytes = 0;           // sum of the views' sizes
    uint64_t max_view_bytes = 0;
    uint32_t over_default_entries = 0; // views larger than kDefaultMaxEntryBytes
    uint64_t over_default_bytes = 0;
    uint32_t direct_entries = 0;       // views bound in place to a direct alternate (ro_pack_direct.h)
    uint64_t direct_bytes = 0;         // bytes those bindings expose (not copied)
    uint32_t direct_truncated_entries = 0;  // of truncated_entries: direct views cut at one binding

    void clear() noexcept {
        header_words.clear();
        copies.clear();
        entry_count = 0;
        data_start_word = 0;
        total_words = 0;
        total_bytes = 0;
        non_zero_entries = 0;
        zero_entries = 0;
        truncated_entries = 0;
        truncated_bytes = 0;
        copied_bytes = 0;
        view_bytes = 0;
        max_view_bytes = 0;
        over_default_entries = 0;
        over_default_bytes = 0;
        direct_entries = 0;
        direct_bytes = 0;
        direct_truncated_entries = 0;
    }
};

// Builds the header words and copy operations for `entries` into `*out` (preserving `*out` vector
// capacities for zero-alloc hot paths).
void build_pack_plan(std::span<const ResolvedEntry> entries,
                     PackPlan* out,
                     uint32_t max_entry_bytes = kDefaultMaxEntryBytes,
                     uint64_t max_total_bytes = kDefaultMaxSlabBytes);

// A 256-byte-aligned slice inside a pooled mega-buffer.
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

// Bounded ring/pool of GPU mega-buffers (`GpuBufferUsage::Storage | GpuBufferUsage::CopyDst`).
// Never allocates an unbounded buffer per dispatch; recycles cleanly on frame boundaries and
// retires replaced/released slabs into caller-owned retirement lists.
class MegaBufferPool {
public:
    explicit MegaBufferPool(PoolConfig config = {}) noexcept;

    // Allocates a 256-byte-aligned slice of at least `required_bytes` (rounded up to 16 bytes for
    // the binding size and advancing the slab cursor by a 256-byte-aligned stride).
    // Returns an invalid Slice (buffer_id == 0) only if `required_bytes` exceeds `max_slab_bytes`
    // or `max_total_bytes`.
    Slice allocate_slice(uint64_t required_bytes,
                         const std::function<uint32_t()>& alloc_id,
                         const std::function<void(uint32_t id, uint64_t byte_size)>& emit_create,
                         std::vector<uint32_t>* retired_buffers,
                         bool* out_wrapped = nullptr);

    // Resets slab cursors for slabs not pinned by unexecuted command lists (null = reset all).
    void begin_frame(const std::unordered_set<uint32_t>* pinned_buffers = nullptr) noexcept;

    // Retires all pooled buffers (e.g. device reset/teardown).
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

// Uniform parameter struct for the internal GPU buffer-copy compute shader (`copy_shader_wgsl`).
struct CopyPassParams {
    uint32_t src_word_offset = 0;
    uint32_t dst_word_offset = 0;
    uint32_t word_count = 0;
    uint32_t stride = 0;
};
static_assert(sizeof(CopyPassParams) == 16, "CopyPassParams must stay 16 bytes");

// Valid WGSL compute copy shader (entry point `cs_main`, workgroup_size 64):
//   @group(0) @binding(0) var<uniform> params: RoPackCopyParams;
//   @group(0) @binding(1) var<storage, read> src: array<u32>;
//   @group(0) @binding(2) var<storage, read_write> dst: array<u32>;
const char* copy_shader_wgsl() noexcept;

// Workgroup count (clamped to WebGPU's 65535 limit; shader loops by `stride = groups * 64`).
uint32_t copy_dispatch_workgroups(uint32_t word_count) noexcept;

// Binds `slice` onto every CopyOp in `*plan` (sets `dst_buffer_id` and absolute `dst_byte_offset`).
void populate_slice_offsets(PackPlan* plan, const Slice& slice) noexcept;

// Emits `WriteBuffer` for the `8 * N`-byte header (or 16 zero bytes when N == 0) at `slice.byte_offset`.
void emit_header_write(CommandEncoder& encoder, const Slice& slice, const PackPlan& plan);

// Stages `header_words` (or `min_zero_words` zeros when empty) into `params_ring_id` via
// `alloc_ring` + `WriteBuffer`, then copies them into `(dst_buffer_id, dst_byte_offset)` in strict
// GPU command-stream order using `ro_pack_copy_pipeline` (`emit_copy_dispatch`). Returns whether it
// emitted a compute pipeline / bind group 0 (a copy dispatch); false when every copy went out as a
// CopyBuffer packet (or as a WriteBuffer), which leave the open compute pass state as it was.
bool emit_gpu_ordered_header_copy(CommandEncoder& encoder,
                                  uint32_t copy_pipeline_id,
                                  uint32_t copy_bind_group_id,
                                  uint32_t params_ring_id,
                                  uint32_t ring_capacity_bytes,
                                  uint32_t (*alloc_ring)(void* ctx, uint32_t bytes),
                                  void* alloc_ctx,
                                  uint32_t dst_buffer_id,
                                  uint64_t dst_byte_offset,
                                  std::span<const uint32_t> header_words,
                                  uint32_t min_zero_words);

// #2419: copies go out as one kGpuOpcodeCopyBuffer packet each (the consumer's copyBufferToBuffer)
// instead of the compute copy below. Off by default; on only for a consumer that implements the
// packet (wasm_boot: the bundled browser worker). The native executor keeps the compute copy.
void set_copy_buffer_packet(bool on) noexcept;
bool copy_buffer_packet() noexcept;
// Enables the packet path for one boot (the bundled browser worker implements CopyBuffer, opcode 57),
// restoring the embedding host's prior mode.
struct ScopedCopyBufferPacket {
    bool previous = copy_buffer_packet();
    ScopedCopyBufferPacket() { set_copy_buffer_packet(true); }
    ~ScopedCopyBufferPacket() { set_copy_buffer_packet(previous); }
};

// Whether `op` goes out as a CopyBuffer packet: the switch is on, the op copies something, and source
// and destination differ (copyBufferToBuffer cannot copy within one buffer).
bool copy_as_packet(const CopyOp& op) noexcept;

// One kGpuOpcodeCopyBuffer packet for `op` (word_len * 4 bytes).
void emit_copy_buffer(CommandEncoder& encoder, const CopyOp& op);

// The CopyPassParams emit_copy_dispatch uploads for `op`.
CopyPassParams copy_pass_params(const CopyOp& op);

// Emits one GPU-side entry copy using existing v2 opcodes (`WriteBuffer` params into `params_ring`,
// `SetComputePipeline`, `SetBindGroup2` with dynamic offset, `DispatchCompute`). With `write_params`
// false the WriteBuffer is left out: `params_ring_offset` already holds copy_pass_params(op).
// With copy_as_packet(op) it emits emit_copy_buffer(op) instead.
void emit_copy_dispatch(CommandEncoder& encoder,
                        uint32_t copy_pipeline_id,
                        uint32_t copy_bind_group_id,
                        uint32_t params_ring_id,
                        uint32_t params_ring_offset,
                        const CopyOp& op,
                        bool write_params = true);

}  // namespace playgta6::gpu::ro_pack
