#pragma once

// Why guest texture and storage-relocation uploads happen (#2419): Device::sync_bound_texture_memory
// classifies every texture upload pass by reason, and relocate_storage_buffer every relocation miss
// by whether its key was evicted before (and whether the bytes then still matched the evicted home).
// Device::present() logs one `[upload_class]` line per [ring_bytes] window with the window's deltas.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace playgta6::gpu::upload_class {

enum class TexReason : uint8_t {
    Initial,     // first upload of a texture (or a pooled host texture that was handed a new range)
    AfterEvict,  // first upload after LRU eviction destroyed the host texture
    Changed,     // the guest bytes changed since the last upload (changed bands / slices only)
    Recreate,    // the size cap re-created the host texture: every held level again
    Streaming,   // G75 streaming surface: whole surface without hashing
    kCount,
};

// Upload pass size buckets (bytes sent): < 16K, < 64K, < 256K, < 1M, < 4M, >= 4M.
inline constexpr size_t kSizeBuckets = 6;
// Presents between eviction and the next upload: <= 2, <= 8, <= 32, <= 128, more.
inline constexpr size_t kAgeBuckets = 5;

size_t size_bucket(uint64_t bytes) noexcept;
size_t age_bucket(uint64_t presents) noexcept;

// One upload pass of a texture that emitted `bytes` (thread-safe). For AfterEvict, `same_content`
// says the source hash equals the one uploaded before the eviction and `age` is presents since it.
void note_texture(TexReason reason, uint64_t bytes, bool same_content = false, uint64_t age = 0) noexcept;

// One storage relocation miss uploading `bytes`. `evicted` when the same key had a home that was
// evicted; then `same_content` (bytes unchanged since that home's last upload) and `age` apply.
void note_relocation_miss(uint64_t bytes, bool evicted, bool same_content, uint64_t age) noexcept;

// Address textures (known only by a view): evictions by the count ceiling or VRAM reclamation, hot
// keys an eviction pass kept (gpu/address_thrash_guard.h), and re-creates of an evicted key by age.
void note_address_evictions(bool count_cap, uint64_t n) noexcept;
void note_address_kept(uint64_t n) noexcept;
void note_address_recreate(uint64_t age) noexcept;

struct Totals {
    std::array<uint64_t, static_cast<size_t>(TexReason::kCount)> tex_passes{};
    std::array<uint64_t, static_cast<size_t>(TexReason::kCount)> tex_bytes{};
    std::array<uint64_t, kSizeBuckets> tex_size_passes{};
    std::array<uint64_t, kSizeBuckets> tex_size_bytes{};
    uint64_t evict_same_bytes = 0;  // AfterEvict bytes whose content matched the pre-eviction upload
    std::array<uint64_t, kAgeBuckets> evict_age_passes{};
    uint64_t reloc_new = 0, reloc_new_bytes = 0;
    uint64_t reloc_evicted = 0, reloc_evicted_bytes = 0;
    uint64_t reloc_same_bytes = 0;  // evicted-key misses whose bytes were unchanged
    std::array<uint64_t, kAgeBuckets> reloc_age{};
    uint64_t addr_evict_cap = 0, addr_evict_vram = 0, addr_kept = 0;
    std::array<uint64_t, kAgeBuckets> addr_recreate_age{};
};

Totals snapshot() noexcept;
void reset_for_test() noexcept;

// Remembers evicted relocation keys (bounded; forgets everything when full). Not thread-safe: used
// under the device's storage relocation mutex.
class EvictedKeyMemo {
public:
    struct Entry {
        uint64_t hash = 0;
        uint64_t present = 0;
    };
    void note_evicted(uint64_t key, uint64_t content_hash, uint64_t present);
    // Removes and returns the entry of `key`; false when it was never evicted (or forgotten).
    bool take(uint64_t key, Entry* out);
    size_t size() const noexcept { return keys_.size(); }

private:
    static constexpr size_t kMaxKeys = 1u << 18;
    std::unordered_map<uint64_t, Entry> keys_;
};

// Builds the `[upload_class]` line from two snapshots (empty when nothing happened in the window).
std::string window_line(const Totals& now, const Totals& prev, uint64_t presents);

}  // namespace playgta6::gpu::upload_class
