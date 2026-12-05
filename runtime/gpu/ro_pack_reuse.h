#pragma once

// Packed-set reuse and per-window counters for `ro_pack` (#2419).
//
// Every draw / dispatch of an over-limit stage packs its read-only buffers into a fresh mega-buffer
// slice: a header write plus one GPU copy per bound entry, and a graphics draw first ends the open
// render pass for those copies. Consecutive draws very often bind the same buffer ranges, so the
// same bytes are copied again and again.
//
// SetCache remembers the last few packed sets of one command list (entry keys -> slice). A set whose
// keys match a remembered one binds that slice again: no header write, no copies, no pass split.
// Within one command list the sources only change through GPU writes recorded in its own stream
// (CPU uploads and CopyBufferRegion land before the list runs). A compute dispatch drops the sets
// that read a buffer it binds writable (note_write); everything else that may write drops all of
// them: a draw whose pipeline layout has writable storage buffers, a mesh/amplification compute
// stage, relocation-home copies, and ExecuteIndirect (root constants come from GPU memory there).
// A remembered slice is also dropped when the pool reset a slab cursor or retired a slab since it
// was packed (PoolStats::reset_generation), because a later slice could overwrite its bytes.
// Root constants are keyed by value (their ring offset changes per upload).
//
// Boot option `ro_pack_reuse` (default on) switches the reuse; the counters run either way and
// count `reusable` sets when it is off, so one build measures both.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "gpu/ro_pack_bridge.h"

namespace playgta6::gpu::ro_pack {

// Process-wide switch (boot option `ro_pack_reuse`, PG6_RO_PACK_REUSE=0|1).
void set_reuse_enabled(bool enabled) noexcept;
bool reuse_enabled() noexcept;

inline constexpr uint32_t kKeyRootConstants = 1u;
inline constexpr uint32_t kKeyUnsized = 2u;

// Identity of one resolved entry: a live buffer range, or root constants by value.
struct EntryKey {
    uint32_t buffer_id = 0;
    uint32_t flags = 0;  // kKeyRootConstants: `offset` is a hash of the words; kKeyUnsized: no view size
    uint64_t offset = 0;
    uint64_t size = 0;
    bool operator==(const EntryKey&) const = default;
};

uint64_t hash_words(std::span<const uint32_t> words) noexcept;

// Size buckets of copied entries: <=256 B, <=4 KiB, <=64 KiB, <=1 MiB, <4 MiB, >=4 MiB (the cap).
inline constexpr size_t kSizeBuckets = 6;
size_t size_bucket(uint64_t bytes) noexcept;

class SetCache {
public:
    static constexpr size_t kWays = 8;

    // The slice a remembered set with exactly `keys` was packed into, when the pool has not reset
    // since (`pool_generation`). Never matches while suspended.
    bool find(std::span<const EntryKey> keys, uint64_t pool_generation, Slice* out) noexcept;
    void remember(std::span<const EntryKey> keys, uint64_t pool_generation, const Slice& slice);
    // A GPU write in the list's stream: every remembered set is stale.
    void invalidate() noexcept;
    // A GPU write to `buffer_id`: the remembered sets reading any part of it are stale.
    void note_write(uint32_t buffer_id) noexcept;
    // While suspended (ExecuteIndirect) nothing matches and nothing is remembered.
    void set_suspended(bool suspended) noexcept;
    bool suspended() const noexcept { return suspended_; }
    bool any() const noexcept { return live_ != 0; }
    // True when a remembered (unwritten) set holds `key`: copying it again re-copies unchanged data.
    bool held(const EntryKey& key) const noexcept;
    // Reusable per-prepare scratch for the current set's keys.
    std::vector<EntryKey>& key_scratch() noexcept { return key_scratch_; }

private:
    struct Way {
        std::vector<EntryKey> keys;
        Slice slice{};
        uint64_t generation = 0;
        uint64_t tick = 0;
        bool valid = false;
    };
    std::array<Way, kWays> ways_{};
    std::vector<EntryKey> key_scratch_;
    uint64_t tick_ = 0;
    uint32_t live_ = 0;
    bool suspended_ = false;
};

// Process-wide counters (relaxed atomics; command lists record on several threads).
struct Counters {
    std::atomic<uint64_t> prepares{0};
    std::atomic<uint64_t> reused{0};         // sets bound from a remembered slice (reuse on)
    std::atomic<uint64_t> reusable{0};       // sets that would have matched (reuse off)
    std::atomic<uint64_t> render_splits{0};  // render passes ended for ro_pack copies
    std::atomic<uint64_t> entries{0};        // non-zero entries of packed (not reused) sets
    std::atomic<uint64_t> copies{0};         // copy dispatches emitted
    std::atomic<uint64_t> bytes{0};          // bytes copied
    std::atomic<uint64_t> dup_entries{0};    // entries sharing an earlier slot's range in the same set
    std::atomic<uint64_t> recopies{0};       // copied ranges already copied since the last write
    std::atomic<uint64_t> recopy_bytes{0};
    std::atomic<uint64_t> unsized{0};        // storage entries with no view size (copied up to the cap)
    std::atomic<uint64_t> unsized_bytes{0};
    std::atomic<uint64_t> root_constant_entries{0};
    std::atomic<uint64_t> invalidations{0};
    std::array<std::atomic<uint64_t>, kSizeBuckets> bucket_entries{};
    std::array<std::atomic<uint64_t>, kSizeBuckets> bucket_bytes{};
};
Counters& counters() noexcept;

// One `[ro_pack]` line per call with the per-present averages since the previous call (the first
// call only arms it and returns ""). Called from Device::present() under its submit lock.
std::string report_window(uint64_t presents);

}  // namespace playgta6::gpu::ro_pack
