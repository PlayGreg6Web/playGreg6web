#pragma once

// SIMD-accelerated shadow comparison, coalesced sub-range diffing, reusable scratch storage,
// and 256-byte covering storage-home lookup for guest buffer uploads (#2419).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace playgta6::gpu::upload_diff {

// A 4-byte-aligned dirty sub-range [offset, offset + length) inside a guest buffer.
// `length` is always a multiple of 4 unless `offset + length == total_buffer_size` and
// `total_buffer_size` itself is not a multiple of 4.
struct DirtySpan {
    uint64_t offset = 0;
    uint64_t length = 0;
};

// Nearby dirty dwords separated by at most this many unchanged bytes coalesce into a single
// WriteBuffer packet, avoiding packet-header amplification on dense struct updates inside
// already-dirty 4 KiB pages while preventing whole-page amplification on sparse writes.
inline constexpr uint64_t kDefaultGapMergeBytes = 256;

// Byte equality check (`memcmp == 0`) with Wasm SIMD128 (`wasm_v128_load` / `wasm_v128_xor` /
// `wasm_i8x16_bitmask`) and x86 SSE2 fast paths.
bool same_bytes_simd(const uint8_t* a, const uint8_t* b, size_t n) noexcept;

// True iff every byte in `[data, data + size)` is 0, with Wasm SIMD128 and x86 SSE2 fast paths.
bool all_zero_bytes_simd(const void* data, size_t size) noexcept;

// Streaming 64-bit content hash for internal change detection (100% lossless, never persisted).
// Produces bit-identical results across Wasm SIMD128, x86 SSE2, portable scalar, and arbitrary
// chunking (including `update_zeros()` for unmapped split-window slots). Never returns 0.
class ContentHasher {
public:
    ContentHasher() noexcept;
    void update(const void* data, size_t size) noexcept;
    void update_zeros(size_t size) noexcept;
    uint64_t finish() const noexcept;

private:
    alignas(16) uint64_t acc_[4];
    uint8_t buf_[32];
    uint32_t buf_len_ = 0;
    uint64_t total_len_ = 0;
};

// One-shot SIMD-accelerated content hash (bit-identical to ContentHasher::update + finish).
uint64_t content_hash_simd(const void* data, size_t size) noexcept;

// Portable scalar reference implementation (for unit tests verifying SIMD/scalar bit-exact parity).
uint64_t content_hash_scalar_ref(const void* data, size_t size) noexcept;

// Scans `[0, length)` comparing `old_bytes` (nullptr = all zeros) against `new_bytes` at 4-byte
// dword granularity (16-byte SIMD fast-skip over equal stretches) and appends coalesced dirty
// spans shifted by `base_offset` to `out_spans`.
// Precondition: `(base_offset & 3u) == 0u` and `base_offset + length <= total_buffer_size`.
void append_dirty_spans(uint64_t base_offset,
                        const uint8_t* old_bytes,
                        const uint8_t* new_bytes,
                        size_t length,
                        uint64_t total_buffer_size,
                        uint64_t gap_merge_bytes,
                        std::vector<DirtySpan>* out_spans);

// Thread-local scratch vectors reused across Resource::flush_shadow calls so steady-state
// flushes incur zero heap allocations while bounding retained high-water capacities.
struct FlushShadowScratch {
    std::vector<uint8_t> copy;
    std::vector<uint32_t> dirty_page_indices;
    std::vector<uint64_t> slots;
    std::vector<uint64_t> written;
    std::vector<uint8_t> differs;
    std::vector<uint8_t> run_bytes;
    std::vector<DirtySpan> dirty_spans;
    std::vector<DirtySpan> page_spans;

    void clear_for_use() noexcept;
    void trim_excess() noexcept;
};

FlushShadowScratch& thread_flush_shadow_scratch();

struct FlushShadowScratchGuard {
    FlushShadowScratch& scratch;
    explicit FlushShadowScratchGuard(FlushShadowScratch& s) noexcept : scratch(s) { scratch.clear_for_use(); }
    ~FlushShadowScratchGuard() { scratch.trim_excess(); }
    FlushShadowScratchGuard(const FlushShadowScratchGuard&) = delete;
    FlushShadowScratchGuard& operator=(const FlushShadowScratchGuard&) = delete;
};

// Max backward scan steps in `find_covering_storage_home` over `storage_relocations`.
inline constexpr size_t kCoveringStorageMaxBackScan = 128;

// Finds an existing storage relocation home in `storage_relocations` whose guest VA range
// `[entry.va, entry.va + entry.size)` completely covers `[va, va + size)` at an `alignment`-byte
// aligned sub-offset. When `require_zero_offset` is true, allows a lossless covering hit only when
// an existing entry starts at the exact same base `entry.va == va` with `entry.offset == 0` and
// `entry.size >= size` (zero sub-offset). On a hit, invokes `touch_lru(entry)` and writes the
// shared `(buffer_id, offset)` so sub-range storage bindings reuse the live home with 0 WriteBuffer bytes.
template <typename StorageMap, typename KeyT, typename TouchFn>
inline bool find_covering_storage_home(StorageMap& storage_relocations,
                                       uint64_t va,
                                       uint64_t size,
                                       uint64_t alignment,
                                       uint64_t max_entry_bytes,
                                       TouchFn&& touch_lru,
                                       uint32_t* buffer_id,
                                       uint64_t* offset,
                                       bool require_zero_offset = false) {
    if (storage_relocations.empty() || size == 0 || alignment == 0) {
        return false;
    }
    constexpr size_t kMaxBackScan = kCoveringStorageMaxBackScan;
    auto it = storage_relocations.upper_bound(KeyT{va, ~uint64_t{0}, true});
    size_t steps = 0;
    while (it != storage_relocations.begin() && steps < kMaxBackScan) {
        --it;
        ++steps;
        const uint64_t base_va = it->first.va;
        if (va < base_va) {
            continue;
        }
        if (require_zero_offset) {
            if (base_va != va) {
                break;
            }
            if (it->second.offset == 0 && size <= it->second.size) {
                touch_lru(it->second);
                *buffer_id = it->second.buffer_id;
                *offset = 0;
                return true;
            }
            continue;
        }
        const uint64_t rel = va - base_va;
        if (rel >= max_entry_bytes) {
            break;
        }
        if ((rel % alignment) == 0 && rel <= it->second.size && size <= it->second.size - rel) {
            touch_lru(it->second);
            *buffer_id = it->second.buffer_id;
            *offset = it->second.offset + rel;
            return true;
        }
    }
    return false;
}

}  // namespace playgta6::gpu::upload_diff
