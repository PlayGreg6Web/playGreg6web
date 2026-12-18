#pragma once

// Size caps and per-present counters for `ro_pack` (#2419).
//
// build_pack_plan copies each packed read-only view whole, up to a per-entry cap (4 MiB) and a
// per-set cap (the pool's slab size, 16 MiB). A view larger than that is TRUNCATED: the shader's
// `pg6_ro_pack_u32` bounds check then returns 0 for every word past the copied length.
//
// The translated shader reads every packed slot through the one `pg6_ro_pack` binding (the original
// binding is removed from the module), so the runtime cannot bind a large view directly instead.
// Until the translator offers that, boot option `ro_pack_uncapped` (PG6_RO_PACK_UNCAPPED=1, default
// off) lifts both caps to kUncappedSetBytes, the WebGPU baseline maxStorageBufferBindingSize: views
// up to that size are copied whole (correct, but costly). Only a view or set past it is cut.
//
// The counters run in both modes and count, per present, the packed sets, entries and bytes copied,
// the truncated entries and the bytes they lost, and the entries over the default cap (so a capped
// run shows what the uncapped one would copy). Device::present() logs one `[ro_pack]` line per
// `[ring_bytes]` window.

#include <atomic>
#include <cstdint>
#include <string>

#include "gpu/ro_pack_bridge.h"

namespace playgta6::gpu::ro_pack {

// WebGPU baseline maxStorageBufferBindingSize: the largest slice any adapter binds.
// With ro_pack_reuse handling steady-state sets and ro_pack_direct sharing large views in place,
// a single 128 MiB pool budget still guarantees any set up to kUncappedSetBytes fits without
// truncation while saving 128 MiB of fallback slab VRAM.
inline constexpr uint64_t kUncappedSetBytes = 128ull << 20;
inline constexpr uint64_t kUncappedPoolBytes = kUncappedSetBytes;

// Process-wide switch (boot option `ro_pack_uncapped`, PG6_RO_PACK_UNCAPPED=0|1).
void set_uncapped(bool uncapped) noexcept;
bool uncapped() noexcept;

// Per-entry copy cap for build_pack_plan: kDefaultMaxEntryBytes, or kUncappedSetBytes when uncapped.
uint32_t entry_cap_bytes() noexcept;
// Per-set cap for build_pack_plan from the pool's configured slab size.
uint64_t set_cap_bytes(uint64_t configured_max_slab_bytes) noexcept;
// The pool geometry the device uses: slabs large enough for one uncapped set when uncapped.
PoolConfig effective_pool_config(PoolConfig base) noexcept;

// Process-wide counters (relaxed atomics; command lists record on several threads).
struct CapCounters {
    std::atomic<uint64_t> sets{0};
    std::atomic<uint64_t> entries{0};          // non-zero (packed) entries
    std::atomic<uint64_t> copied_bytes{0};
    std::atomic<uint64_t> truncated{0};        // entries copied shorter than their view
    std::atomic<uint64_t> truncated_bytes{0};  // view bytes past the copied length
    std::atomic<uint64_t> over_default{0};     // entries whose view exceeds kDefaultMaxEntryBytes
    std::atomic<uint64_t> over_default_bytes{0};
    std::atomic<uint64_t> max_entry_bytes{0};  // largest view in the window
    std::atomic<uint64_t> max_set_bytes{0};    // largest set (sum of views) in the window
    std::atomic<uint64_t> direct{0};           // entries bound to a direct alternate (no copy)
    std::atomic<uint64_t> direct_bytes{0};
    std::atomic<uint64_t> direct_truncated{0};  // of truncated: direct views larger than one binding
};
CapCounters& cap_counters() noexcept;

// Adds one packed set's plan to the counters.
void note_plan(const PackPlan& plan) noexcept;

// One `[ro_pack]` line with the per-present averages since the previous call (the first call only
// arms it and returns ""). Called from Device::present() under its submit lock.
std::string report_window(uint64_t presents);

// report_window() written to the host log when it produced a line.
void log_window(uint64_t presents);

}  // namespace playgta6::gpu::ro_pack
