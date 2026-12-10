// Wave 6B: Multi-command batched indirect clamp compute kernel core (#2419).
//
// In live Run #2, single-command ExecuteIndirect clamps (Draw / DrawIndexed / Dispatch) emitted
// hundreds of thousands of tiny 1-lane compute dispatches (63/64 lanes idle) plus unused nop_padded
// batch slots. This module defines the 16-byte-aligned descriptor ABI, zero-allocation 64-entry
// batch accumulator, and @workgroup_size(64) WGSL compute shader that clamps up to 64 indirect
// executions sharing (kind, src_buffer, count_buffer, dst_buffer) in a single DispatchCompute(1,1,1)
// while preserving 100% bit-for-bit clamping semantics of indirect_clamp_wgsl_for_kind(kind).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

namespace playgta6::gpu::bridge {

// Maximum entries processed by one @workgroup_size(64) batched indirect clamp dispatch.
inline constexpr uint32_t kMaxBatchedClampEntries = 64u;

// Sentinel count_word_offset when an entry does not read a GPU count buffer.
inline constexpr uint32_t kBatchedClampNoCountWord = 0xFFFFFFFFu;

// Per-entry flag bits in BatchedClampEntry::flags.
inline constexpr uint32_t kBatchedClampFlagHasCount = 1u << 0;

// Clamp limits matching indirect_clamp_wgsl() bit-for-bit.
inline constexpr uint32_t kBatchedClampMaxDrawWork = 67108864u;           // 2^26 vertices/indices * instances
inline constexpr uint32_t kBatchedClampMaxGroups = 262144u;               // 2^18 total dispatch groups
inline constexpr uint32_t kBatchedClampMaxDim = 65535u;                   // WebGPU maxComputeWorkgroupsPerDimension
inline constexpr uint32_t kBatchedClampMaxSplitGroups = 4194304u;         // 2^22 total split-dispatch groups
inline constexpr uint32_t kBatchedClampMaxRectListStartRects = 715827882u;

// Clamp kind values matching indirect_clamp_wgsl_for_kind(kind).
inline constexpr uint32_t kBatchedClampKindDraw = 0u;
inline constexpr uint32_t kBatchedClampKindDrawIndexed = 1u;
inline constexpr uint32_t kBatchedClampKindDispatch = 2u;
inline constexpr uint32_t kBatchedClampKindDispatchMesh = 3u;
inline constexpr uint32_t kBatchedClampKindDrawRectListExpanded = 4u;
inline constexpr uint32_t kBatchedClampKindDispatchSplit = 5u;
inline constexpr uint32_t kBatchedClampKindAny = 0xFFFFFFFFu;

// Group 0 binding indices for indirect_clamp_batched_wgsl_for_kind(kind).
inline constexpr uint32_t kBatchedClampBindingParams = 0u;  // var<storage, read> BatchedClampParams
inline constexpr uint32_t kBatchedClampBindingSrc = 1u;     // var<storage, read> array<u32>
inline constexpr uint32_t kBatchedClampBindingCnt = 2u;     // var<storage, read> array<u32>
inline constexpr uint32_t kBatchedClampBindingDst = 3u;     // var<storage, read_write> array<u32>
inline constexpr uint32_t kBatchedClampBindingStats = 4u;   // var<storage, read_write> array<atomic<u32>>
inline constexpr uint32_t kBatchedClampBindingCount = 5u;

// Compact 32-byte, 16-byte-aligned POD descriptor for one indirect clamp entry.
// Layout matches WGSL `struct BatchedClampEntry` identically in both storage and uniform address spaces.
struct alignas(16) BatchedClampEntry {
    uint32_t src_word_offset = 0u;                          // Source record start word in `src` (args_offset/4 + work_word)
    uint32_t dst_word_offset = 0u;                          // Destination start word in `dst`
    uint32_t count_word_offset = kBatchedClampNoCountWord;  // Count word in `cnt`, or kBatchedClampNoCountWord
    uint32_t max_count = 1u;                                // Max commands for this entry (1 for single-command clamps)
    uint32_t stride_words = 0u;                             // Source record stride in 32-bit words (ByteStride / 4)
    uint32_t index_limit = 0xFFFFFFFFu;                     // Index limit (kind=1), mesh verts/group (kind=3), split slots (kind=5)
    uint32_t group_limit = kBatchedClampMaxDim;             // Group limit per dim (kind=2) or total mesh groups (kind=3)
    uint32_t flags = 0u;                                    // Bit 0: kBatchedClampFlagHasCount
};

static_assert(sizeof(BatchedClampEntry) == 32u, "BatchedClampEntry must be 32 bytes (two 16-byte WGSL chunks)");
static_assert(alignof(BatchedClampEntry) == 16u, "BatchedClampEntry must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<BatchedClampEntry>, "BatchedClampEntry must be trivially copyable");
static_assert(std::is_standard_layout_v<BatchedClampEntry>, "BatchedClampEntry must have standard layout");
static_assert(offsetof(BatchedClampEntry, src_word_offset) == 0u);
static_assert(offsetof(BatchedClampEntry, dst_word_offset) == 4u);
static_assert(offsetof(BatchedClampEntry, count_word_offset) == 8u);
static_assert(offsetof(BatchedClampEntry, max_count) == 12u);
static_assert(offsetof(BatchedClampEntry, stride_words) == 16u);
static_assert(offsetof(BatchedClampEntry, index_limit) == 20u);
static_assert(offsetof(BatchedClampEntry, group_limit) == 24u);
static_assert(offsetof(BatchedClampEntry, flags) == 28u);

// 16-byte, 16-byte-aligned batch header placed immediately before `entries[0..entry_count)`.
struct alignas(16) BatchedClampHeader {
    uint32_t entry_count = 0u;  // Active entries in this batch (0..kMaxBatchedClampEntries)
    uint32_t kind = 0u;         // Clamp kind (0=Draw, 1=DrawIndexed, 2=Dispatch, 3=Mesh, 4=RectList, 5=Split)
    uint32_t batch_flags = 0u;  // Reserved batch-level flags (must be 0)
    uint32_t reserved = 0u;     // Padding to 16 bytes
};

static_assert(sizeof(BatchedClampHeader) == 16u, "BatchedClampHeader must be 16 bytes");
static_assert(alignof(BatchedClampHeader) == 16u, "BatchedClampHeader must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<BatchedClampHeader>, "BatchedClampHeader must be trivially copyable");
static_assert(std::is_standard_layout_v<BatchedClampHeader>, "BatchedClampHeader must have standard layout");
static_assert(offsetof(BatchedClampHeader, entry_count) == 0u);
static_assert(offsetof(BatchedClampHeader, kind) == 4u);
static_assert(offsetof(BatchedClampHeader, batch_flags) == 8u);
static_assert(offsetof(BatchedClampHeader, reserved) == 12u);

// Full fixed-capacity parameter block (2064 bytes) matching WGSL `BatchedClampParams`.
struct alignas(16) BatchedClampParams {
    BatchedClampHeader header{};
    std::array<BatchedClampEntry, kMaxBatchedClampEntries> entries{};
};

static_assert(sizeof(BatchedClampParams) == 16u + kMaxBatchedClampEntries * 32u,
              "BatchedClampParams must be 16 + 64 * 32 = 2064 bytes");
static_assert(alignof(BatchedClampParams) == 16u, "BatchedClampParams must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<BatchedClampParams>, "BatchedClampParams must be trivially copyable");
static_assert(std::is_standard_layout_v<BatchedClampParams>, "BatchedClampParams must have standard layout");
static_assert(offsetof(BatchedClampParams, header) == 0u);
static_assert(offsetof(BatchedClampParams, entries) == 16u);

// Minimum valid storage buffer binding size (header + 1 entry = 48 bytes).
inline constexpr uint32_t kBatchedClampMinParamsBytes =
    static_cast<uint32_t>(sizeof(BatchedClampHeader) + sizeof(BatchedClampEntry));

// Constructs a BatchedClampEntry with normalized count-buffer sentinel and flags.
inline constexpr BatchedClampEntry make_batched_clamp_entry(uint32_t src_word_offset,
                                                            uint32_t dst_word_offset,
                                                            uint32_t max_count,
                                                            uint32_t stride_words,
                                                            uint32_t count_word_offset = kBatchedClampNoCountWord,
                                                            bool has_count = false,
                                                            uint32_t index_limit = 0xFFFFFFFFu,
                                                            uint32_t group_limit = kBatchedClampMaxDim) noexcept {
    BatchedClampEntry e{};
    e.src_word_offset = src_word_offset;
    e.dst_word_offset = dst_word_offset;
    e.count_word_offset = has_count ? count_word_offset : kBatchedClampNoCountWord;
    e.max_count = max_count;
    e.stride_words = stride_words;
    e.index_limit = index_limit;
    e.group_limit = group_limit;
    e.flags = has_count ? kBatchedClampFlagHasCount : 0u;
    return e;
}

// Output stride in 32-bit words written per command for a given clamp kind.
inline constexpr uint32_t batched_clamp_output_words(uint32_t kind, uint32_t index_limit = 1u) noexcept {
    switch (kind) {
    case kBatchedClampKindDraw:
    case kBatchedClampKindDrawRectListExpanded:
        return 4u;
    case kBatchedClampKindDrawIndexed:
        return 5u;
    case kBatchedClampKindDispatch:
        return 3u;
    case kBatchedClampKindDispatchMesh:
        return 7u;
    case kBatchedClampKindDispatchSplit: {
        const uint32_t slots = index_limit < 1u ? 1u : (index_limit > 32u ? 32u : index_limit);
        return slots * 64u;
    }
    default:
        return 4u;
    }
}

// Batch key shared by every entry in a single batched clamp dispatch.
struct BatchedClampKey {
    uint32_t kind = 0u;
    uint32_t src_buffer = 0u;
    uint32_t count_buffer = 0u;  // 0 = no count buffer
    uint32_t dst_buffer = 0u;

    constexpr bool operator==(const BatchedClampKey& other) const noexcept = default;
    constexpr bool operator!=(const BatchedClampKey& other) const noexcept = default;
};

struct BatchedClampAccumulatorStats {
    uint64_t batches_started = 0u;
    uint64_t entries_appended = 0u;
    uint64_t rejected_full = 0u;
    uint64_t rejected_key_mismatch = 0u;
    uint64_t clears = 0u;
};

// Zero-allocation fixed-capacity accumulator that groups up to 64 consecutive clamps sharing the
// same (kind, src_buffer, count_buffer, dst_buffer) into one BatchedClampParams descriptor block.
class BatchedClampAccumulator {
public:
    static constexpr uint32_t kCapacity = kMaxBatchedClampEntries;

    bool empty() const noexcept { return count_ == 0u; }
    bool full() const noexcept { return count_ >= kCapacity; }
    uint32_t size() const noexcept { return count_; }
    static constexpr uint32_t capacity() noexcept { return kCapacity; }
    uint32_t remaining() const noexcept { return kCapacity - count_; }
    const BatchedClampKey& key() const noexcept { return key_; }
    const BatchedClampEntry& entry(uint32_t index) const noexcept { return entries_[index]; }
    const std::array<BatchedClampEntry, kMaxBatchedClampEntries>& entries() const noexcept { return entries_; }
    const BatchedClampAccumulatorStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }

    // True when an entry with `key` can join the current batch without flushing first.
    bool can_append(const BatchedClampKey& key) const noexcept {
        return count_ == 0u || (count_ < kCapacity && key_ == key);
    }

    bool can_append(uint32_t kind, uint32_t src_buffer, uint32_t count_buffer, uint32_t dst_buffer) const noexcept {
        return can_append(BatchedClampKey{kind, src_buffer, count_buffer, dst_buffer});
    }

    // Appends an entry if the accumulator is empty or matches `key` and has room (< 64 entries).
    // Returns false (without mutating existing entries) when the caller must flush first.
    bool append(const BatchedClampKey& key, const BatchedClampEntry& entry) noexcept {
        if (count_ == 0u) {
            key_ = key;
            entries_[0] = entry;
            count_ = 1u;
            ++stats_.batches_started;
            ++stats_.entries_appended;
            return true;
        }
        if (key_ != key) {
            ++stats_.rejected_key_mismatch;
            return false;
        }
        if (count_ >= kCapacity) {
            ++stats_.rejected_full;
            return false;
        }
        entries_[count_++] = entry;
        ++stats_.entries_appended;
        return true;
    }

    bool append(uint32_t kind,
                uint32_t src_buffer,
                uint32_t count_buffer,
                uint32_t dst_buffer,
                const BatchedClampEntry& entry) noexcept {
        return append(BatchedClampKey{kind, src_buffer, count_buffer, dst_buffer}, entry);
    }

    // O(1) reset after flushing the current batch (no heap work, no full-array memset).
    void clear() noexcept {
        if (count_ != 0u) {
            ++stats_.clears;
        }
        count_ = 0u;
        key_ = {};
    }

    // Compact byte size of BatchedClampHeader + active entries[0..size()).
    static constexpr size_t serialized_bytes_for(uint32_t entry_count) noexcept {
        return entry_count == 0u
                   ? 0u
                   : sizeof(BatchedClampHeader) + static_cast<size_t>(entry_count) * sizeof(BatchedClampEntry);
    }

    size_t serialized_bytes() const noexcept { return serialized_bytes_for(count_); }

    // Workgroup X count for @workgroup_size(64) dispatch (0 when empty, 1 for 1..64 entries).
    uint32_t dispatch_workgroups_x() const noexcept {
        return count_ == 0u ? 0u : (count_ + kMaxBatchedClampEntries - 1u) / kMaxBatchedClampEntries;
    }

    // Serializes BatchedClampHeader + active entries into `dst` with zero allocations.
    // Returns bytes written (serialized_bytes()), or 0 if empty / null / insufficient capacity.
    size_t write_bytes(void* dst, size_t dst_capacity, uint32_t batch_flags = 0u) const noexcept {
        const size_t bytes = serialized_bytes();
        if (bytes == 0u || dst == nullptr || dst_capacity < bytes) {
            return 0u;
        }
        BatchedClampHeader header{};
        header.entry_count = count_;
        header.kind = key_.kind;
        header.batch_flags = batch_flags;
        header.reserved = 0u;
        auto* out = static_cast<uint8_t*>(dst);
        std::memcpy(out, &header, sizeof(header));
        std::memcpy(out + sizeof(header), entries_.data(), static_cast<size_t>(count_) * sizeof(BatchedClampEntry));
        return bytes;
    }

    // Produces a full zero-padded BatchedClampParams value for uniform upload or unit testing.
    BatchedClampParams snapshot_params(uint32_t batch_flags = 0u) const noexcept {
        BatchedClampParams out{};
        out.header.entry_count = count_;
        out.header.kind = key_.kind;
        out.header.batch_flags = batch_flags;
        out.header.reserved = 0u;
        for (uint32_t i = 0u; i < count_; ++i) {
            out.entries[i] = entries_[i];
        }
        return out;
    }

private:
    BatchedClampKey key_{};
    uint32_t count_ = 0u;
    std::array<BatchedClampEntry, kMaxBatchedClampEntries> entries_{};
    BatchedClampAccumulatorStats stats_{};
};

// PG6_INDIRECT_MAX_GROUPS=<n> (diagnosis only): an indirect dispatch's clamp (kind 2, and kind 5 splits) cuts it
// to n workgroups in all instead of MAX_GROUPS / MAX_SPLIT_GROUPS. Unset: the WGSL is unchanged.
inline void apply_indirect_group_cap(std::string* wgsl, uint32_t kind) {
    if (kind != 2u && kind != 5u) return;
    const char* v = std::getenv("PG6_INDIRECT_MAX_GROUPS");
    const unsigned long n = v ? std::strtoul(v, nullptr, 10) : 0;
    if (n == 0 || n > 0xFFFFFFFFul) return;
    const char* key = kind == 2u ? "const MAX_GROUPS: u32 = " : "const MAX_SPLIT_GROUPS: u32 = ";
    const size_t at = wgsl->find(key);
    if (at == std::string::npos) return;
    const size_t end = wgsl->find(';', at);
    wgsl->replace(at, end - at, key + std::to_string(n) + "u");
    // MAX_GROUPS only cuts y and z (x stays at group_limit, 65535): cut x to it too.
    if (kind != 2u) return;
    for (const char* x : {"var x = min(rx, e.group_limit);", "var x = min(rx, p.group_limit);"}) {
        const size_t xa = wgsl->find(x);
        if (xa == std::string::npos) continue;
        const std::string lim = x[sizeof("var x = min(rx, ") - 1] == 'e' ? "e.group_limit" : "p.group_limit";
        wgsl->replace(xa, std::strlen(x), "var x = min(rx, min(" + lim + ", MAX_GROUPS));");
    }
}

// Generic batched indirect clamp compute WGSL (EXPECT_KIND = 0xFFFFFFFFu, accepts any kind).
const char* indirect_clamp_batched_wgsl() noexcept;

// Kind-specialized batched indirect clamp compute WGSL (entry point `cs_main`, @workgroup_size(64)).
// Mirrors indirect_clamp_wgsl_for_kind(kind): a batch whose header.kind != EXPECT_KIND writes all
// zeros for every entry's commands without mutating dispatch stats.
std::string indirect_clamp_batched_wgsl_for_kind(uint32_t kind);

}  // namespace playgta6::gpu::bridge
