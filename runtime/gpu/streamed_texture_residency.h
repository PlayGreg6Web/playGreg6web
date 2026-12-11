#pragma once

// Streamed / tiled texture residency helpers (#2419):
//  - Partial-page best-effort guest memory reads so resident lower mip tails upload cleanly even
//    when upper mip pages (e.g. mip 0) are not yet mapped in guest VA space.
//  - Streamability classification for address-created (Xbox slot 70 / descriptor-decoded) textures.

#include <cstddef>
#include <cstdint>
#include <functional>

namespace playgta6::gpu::streamed_residency {

struct PartialReadResult {
    bool any_readable = false;      // true iff at least one byte was readable
    bool all_readable = false;      // true iff every byte in [cpu_va, cpu_va + size) was readable
    uint64_t readable_bytes = 0;    // total bytes copied from mapped guest pages
    uint64_t unreadable_bytes = 0;  // total bytes zero-filled for unmapped guest pages
};

// Fast pre-scan with zero scratch allocation: returns true iff at least one page/slot inside
// `[cpu_va, cpu_va + size)` is currently readable in guest memory.
bool has_any_readable_guest_page(uint64_t cpu_va, size_t size);

// Copies every readable page/slot of `[cpu_va, cpu_va + size)` into `dst` and zero-fills only
// unreadable pages/slots. Unlike prefix-only reads, never aborts when leading pages (e.g.
// unstreamed mip 0) are unmapped so resident trailing mip tails are preserved verbatim.
// Returns true iff at least one byte was readable (`out->any_readable`).
bool read_guest_partial_best_effort(uint64_t cpu_va,
                                    uint8_t* dst,
                                    size_t size,
                                    PartialReadResult* out = nullptr);

// Combines `has_any_readable_guest_page` + lazy `alloc_dst(size)` + `read_guest_partial_best_effort`
// so completely unmapped textures allocate 0 scratch bytes while partially resident streamed
// textures populate `*out_data` / `*out_size` cleanly.
bool read_texture_memory_best_effort(uint64_t cpu_va,
                                     size_t size,
                                     const std::function<uint8_t*(size_t)>& alloc_dst,
                                     const uint8_t** out_data,
                                     size_t* out_size,
                                     PartialReadResult* out_result = nullptr);

// Reads `[gpu_va, gpu_va + size)` resolving each 64 KiB GPU-window page through the XMem GPU page
// table (Queue slot 31 -> physical page pool) first, falling back to `cpu_va_fallback` for pages
// mapped only in the CPU window, and zero-filling unmapped pages. Works for both native shared-zone
// pool views and Wasm64 deferred pool views.
bool read_gpu_window_best_effort(uint64_t gpu_va,
                                 uint64_t cpu_va_fallback,
                                 uint8_t* dst,
                                 size_t size,
                                 PartialReadResult* out = nullptr);

bool read_gpu_window_memory_best_effort(uint64_t gpu_va,
                                        uint64_t cpu_va_fallback,
                                        size_t size,
                                        const std::function<uint8_t*(size_t)>& alloc_dst,
                                        const uint8_t** out_data,
                                        size_t* out_size,
                                        PartialReadResult* out_result = nullptr);

// Reads/writes `[gpu_va, gpu_va + size)` through the XMem GPU page table whenever any 64 KiB page
// in the range has a Slot-31 GPU mapping, and falls back directly to `com::read_guest`/`write_guest`
// on `cpu_va` otherwise (lock-free fast path outside mapped GPU windows).
bool read_gpu_or_cpu_bytes(uint64_t gpu_va, uint64_t cpu_va, uint8_t* dst, size_t size);
bool write_gpu_or_cpu_bytes(uint64_t gpu_va, uint64_t cpu_va, const uint8_t* src, size_t size);

// Slot-70 / address-created read-only mipmapped textures back streamed world assets whose upper
// mips may arrive later via tile page remaps: marking them streamable lets `held_mip_floor` clamp
// views to resident lower mips until mip 0 is resident, and immediately returns floor 0 (100%
// lossless full resolution) once mip 0 is mapped and uploaded.
inline constexpr bool address_texture_is_streamable(uint32_t /*d3d12_layout*/,
                                                    uint32_t mip_levels,
                                                    bool uav) noexcept {
    return !uav && mip_levels > 1u;
}

}  // namespace playgta6::gpu::streamed_residency
