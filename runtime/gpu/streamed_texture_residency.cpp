#include "gpu/streamed_texture_residency.h"

#include <algorithm>
#include <array>
#include <cstring>

#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"
#include "os/xbox_scarlett.h"
#include "os/xmem_windows.h"

namespace playgta6::gpu::streamed_residency {

namespace {

namespace com = playgta6::guest::com;
namespace gw = playgta6::os::guest_window;

constexpr size_t kGuestPageBytes = 4096;
constexpr size_t kChunkBytes = 64u << 10;
constexpr size_t kProbeBatchPages = 256;

bool read_translated_window_partial(uint64_t cpu_va, uint8_t* dst, size_t size, PartialReadResult* out) {
    PartialReadResult res{};
    size_t off = 0;
    while (off < size) {
        const uint64_t cur = cpu_va + off;
        const size_t to_slot_end = static_cast<size_t>(gw::kSlotBytes - (cur & (gw::kSlotBytes - 1)));
        const size_t step = std::min(size - off, to_slot_end);
        if (com::read_guest(cur, dst + off, step)) {
            res.any_readable = true;
            res.readable_bytes += step;
        } else {
            std::memset(dst + off, 0, step);
            res.unreadable_bytes += step;
        }
        off += step;
    }
    res.all_readable = res.any_readable && res.unreadable_bytes == 0;
    if (out != nullptr) {
        *out = res;
    }
    return res.any_readable;
}

bool read_arena_partial(uint64_t cpu_va, uint8_t* dst, size_t size, PartialReadResult* out) {
    PartialReadResult res{};
    std::array<os::VirtualMemoryArena::ReadRequest, kChunkBytes / kGuestPageBytes> page_reqs{};
    size_t off = 0;
    while (off < size) {
        const uint64_t cur = cpu_va + off;
        const size_t to_chunk_end = static_cast<size_t>(kChunkBytes - (cur & (kChunkBytes - 1)));
        const size_t chunk_step = std::min(size - off, to_chunk_end);
        if (com::read_guest(cur, dst + off, chunk_step)) {
            res.any_readable = true;
            res.readable_bytes += chunk_step;
            off += chunk_step;
            continue;
        }
        // Fallback inside a partially-mapped 64 KiB chunk: read every 4 KiB page in one batched
        // arena lock acquisition and zero-fill only the unreadable pages.
        size_t req_count = 0;
        size_t sub_off = off;
        const size_t chunk_limit = off + chunk_step;
        while (sub_off < chunk_limit) {
            const uint64_t sub_va = cpu_va + sub_off;
            const size_t to_page_end = static_cast<size_t>(kGuestPageBytes - (sub_va & (kGuestPageBytes - 1)));
            const size_t step = std::min(chunk_limit - sub_off, to_page_end);
            page_reqs[req_count++] = os::VirtualMemoryArena::ReadRequest{sub_va, dst + sub_off, step, false};
            sub_off += step;
        }
        com::read_guest_many(page_reqs.data(), req_count);
        for (size_t i = 0; i < req_count; ++i) {
            if (page_reqs[i].ok) {
                res.any_readable = true;
                res.readable_bytes += page_reqs[i].len;
            } else {
                std::memset(page_reqs[i].dst, 0, page_reqs[i].len);
                res.unreadable_bytes += page_reqs[i].len;
            }
        }
        off = chunk_limit;
    }
    res.all_readable = res.any_readable && res.unreadable_bytes == 0;
    if (out != nullptr) {
        *out = res;
    }
    return res.any_readable;
}

}  // namespace

bool has_any_readable_guest_page(uint64_t cpu_va, size_t size) {
    if (cpu_va == 0 || size == 0) {
        return false;
    }
    if (gw::translated(cpu_va)) {
        size_t off = 0;
        while (off < size) {
            const uint64_t cur = cpu_va + off;
            if (gw::slot_host(cur) != nullptr) {
                return true;
            }
            const size_t to_slot_end = static_cast<size_t>(gw::kSlotBytes - (cur & (gw::kSlotBytes - 1)));
            off += std::min(size - off, to_slot_end);
        }
        return false;
    }
    // Native arena: check head and tail first in one batched arena lookup (resident mip tails sit at
    // the end of the surface, so this hits immediately in the common streamed-texture case).
    uint8_t head_byte = 0;
    uint8_t tail_byte = 0;
    os::VirtualMemoryArena::ReadRequest endpoints[2] = {
        {cpu_va, &head_byte, 1, false},
        {cpu_va + (size - 1u), &tail_byte, 1, false},
    };
    com::read_guest_many(endpoints, size > 1u ? 2u : 1u);
    if (endpoints[0].ok || (size > 1u && endpoints[1].ok)) {
        return true;
    }
    if (size <= kGuestPageBytes) {
        return false;
    }
    // Scan interior 4 KiB pages in batches of 256 so an interior-only resident range is never missed.
    std::array<uint8_t, kProbeBatchPages> scratch{};
    std::array<os::VirtualMemoryArena::ReadRequest, kProbeBatchPages> batch{};
    size_t off = static_cast<size_t>(kGuestPageBytes - (cpu_va & (kGuestPageBytes - 1)));
    while (off < size) {
        size_t n = 0;
        while (off < size && n < kProbeBatchPages) {
            batch[n] = os::VirtualMemoryArena::ReadRequest{cpu_va + off, &scratch[n], 1, false};
            ++n;
            off += kGuestPageBytes;
        }
        com::read_guest_many(batch.data(), n);
        for (size_t i = 0; i < n; ++i) {
            if (batch[i].ok) {
                return true;
            }
        }
    }
    return false;
}

bool read_guest_partial_best_effort(uint64_t cpu_va, uint8_t* dst, size_t size, PartialReadResult* out) {
    if (cpu_va == 0 || dst == nullptr || size == 0) {
        if (out != nullptr) {
            *out = PartialReadResult{};
        }
        return false;
    }
    if (com::read_guest(cpu_va, dst, size)) {
        if (out != nullptr) {
            *out = PartialReadResult{true, true, static_cast<uint64_t>(size), 0u};
        }
        return true;
    }
    if (gw::translated(cpu_va)) {
        return read_translated_window_partial(cpu_va, dst, size, out);
    }
    return read_arena_partial(cpu_va, dst, size, out);
}

bool read_texture_memory_best_effort(uint64_t cpu_va,
                                     size_t size,
                                     const std::function<uint8_t*(size_t)>& alloc_dst,
                                     const uint8_t** out_data,
                                     size_t* out_size,
                                     PartialReadResult* out_result) {
    if (out_data != nullptr) {
        *out_data = nullptr;
    }
    if (out_size != nullptr) {
        *out_size = 0;
    }
    if (out_result != nullptr) {
        *out_result = PartialReadResult{};
    }
    if (cpu_va == 0 || size == 0 || !alloc_dst) {
        return false;
    }
    if (!has_any_readable_guest_page(cpu_va, size)) {
        return false;
    }
    uint8_t* dst = alloc_dst(size);
    if (dst == nullptr) {
        return false;
    }
    PartialReadResult res{};
    if (!read_guest_partial_best_effort(cpu_va, dst, size, &res)) {
        if (out_result != nullptr) {
            *out_result = res;
        }
        return false;
    }
    if (out_data != nullptr) {
        *out_data = dst;
    }
    if (out_size != nullptr) {
        *out_size = size;
    }
    if (out_result != nullptr) {
        *out_result = res;
    }
    return true;
}

bool read_gpu_window_best_effort(uint64_t gpu_va,
                                 uint64_t cpu_va_fallback,
                                 uint8_t* dst,
                                 size_t size,
                                 PartialReadResult* out) {
    if (gpu_va == 0 || dst == nullptr || size == 0) {
        if (out != nullptr) {
            *out = PartialReadResult{};
        }
        return false;
    }
    PartialReadResult res{};
    size_t off = 0;
    while (off < size) {
        const uint64_t cur_gpu = gpu_va + off;
        const uint64_t page_off = cur_gpu & (kChunkBytes - 1);
        const size_t step = std::min(size - off, static_cast<size_t>(kChunkBytes - page_off));
        const uint64_t backing = os::xmem_windows::gpu_page_backing_va(cur_gpu);
        if (backing != 0) {
            const bool ok = com::read_guest(backing + page_off, dst + off, step) ||
                            os::scarlett::xmem_read_mapped_page(backing, static_cast<uint32_t>(page_off), dst + off,
                                                                step);
            if (ok) {
                res.any_readable = true;
                res.readable_bytes += step;
                off += step;
                continue;
            }
        }
        PartialReadResult sub{};
        if (cpu_va_fallback != 0 &&
            read_guest_partial_best_effort(cpu_va_fallback + off, dst + off, step, &sub)) {
            res.any_readable = true;
            res.readable_bytes += sub.readable_bytes;
            res.unreadable_bytes += sub.unreadable_bytes;
        } else {
            std::memset(dst + off, 0, step);
            res.unreadable_bytes += step;
        }
        off += step;
    }
    res.all_readable = res.any_readable && res.unreadable_bytes == 0;
    if (out != nullptr) {
        *out = res;
    }
    return res.any_readable;
}

bool read_gpu_window_memory_best_effort(uint64_t gpu_va,
                                        uint64_t cpu_va_fallback,
                                        size_t size,
                                        const std::function<uint8_t*(size_t)>& alloc_dst,
                                        const uint8_t** out_data,
                                        size_t* out_size,
                                        PartialReadResult* out_result) {
    if (out_data != nullptr) {
        *out_data = nullptr;
    }
    if (out_size != nullptr) {
        *out_size = 0;
    }
    if (out_result != nullptr) {
        *out_result = PartialReadResult{};
    }
    if (gpu_va == 0 || size == 0 || !alloc_dst) {
        return false;
    }
    uint8_t* dst = alloc_dst(size);
    if (dst == nullptr) {
        return false;
    }
    PartialReadResult res{};
    if (!read_gpu_window_best_effort(gpu_va, cpu_va_fallback, dst, size, &res)) {
        if (out_result != nullptr) {
            *out_result = res;
        }
        return false;
    }
    if (out_data != nullptr) {
        *out_data = dst;
    }
    if (out_size != nullptr) {
        *out_size = size;
    }
    if (out_result != nullptr) {
        *out_result = res;
    }
    return true;
}

bool read_gpu_or_cpu_bytes(uint64_t gpu_va, uint64_t cpu_va, uint8_t* dst, size_t size) {
    if (gpu_va == 0 || dst == nullptr || size == 0) {
        return false;
    }
    if (os::xmem_windows::has_gpu_page_mappings_in_range(gpu_va, size)) {
        return read_gpu_window_best_effort(gpu_va, cpu_va, dst, size);
    }
    return cpu_va != 0 && com::read_guest(cpu_va, dst, size);
}

bool write_gpu_or_cpu_bytes(uint64_t gpu_va, uint64_t cpu_va, const uint8_t* src, size_t size) {
    if (gpu_va == 0 || src == nullptr || size == 0) {
        return false;
    }
    if (!os::xmem_windows::has_gpu_page_mappings_in_range(gpu_va, size)) {
        return cpu_va != 0 && com::write_guest(cpu_va, src, size);
    }
    bool all_ok = true;
    bool wrote_backing = false;
    size_t off = 0;
    while (off < size) {
        const uint64_t cur_gpu = gpu_va + off;
        const uint64_t page_off = cur_gpu & (kChunkBytes - 1);
        const size_t step = std::min(size - off, static_cast<size_t>(kChunkBytes - page_off));
        const uint64_t backing = os::xmem_windows::gpu_page_backing_va(cur_gpu);
        if (backing != 0 && com::write_guest(backing + page_off, src + off, step)) {
            wrote_backing = true;
        } else if (cpu_va == 0 || !com::write_guest(cpu_va + off, src + off, step)) {
            all_ok = false;
        }
        off += step;
    }
    if (wrote_backing) {
        os::xmem_windows::note_physical_page_write();
    }
    return all_ok;
}

}  // namespace playgta6::gpu::streamed_residency
