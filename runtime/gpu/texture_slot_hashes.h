#pragma once

// Per-64-KiB-slot SIMD content hashes for in-window non-band-hashed textures (#2419, Wave 5 / R19 Fix 1C).
//
// Tiled console textures (layout > 0x100), mipmapped chains (mips > 1), 3D volumes, arrays, and
// cubemaps in the translated CPU window cannot use 2D linear row-band partial hashing. When a
// neighboring buffer or texture shares a 64 KiB window slot and marks that slot dirty, hashing the
// full 4-22 MiB surface would scan megabytes of unchanged bytes. Storing one 64-bit hash per
// 64 KiB slot (0.012% memory overhead, bounded to <= 8.2 KiB for a 64 MiB surface) lets us verify
// only the dirty 64 KiB slots in O(dirty_slots) with 100% bit-exact losslessness.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/texture_dirty_slots.h"
#include "gpu/upload_diff_helpers.h"
#include "os/guest_window.h"

namespace playgta6::gpu::texture_slot_hashes {

using TextureSlotSpan = texture_dirty_slots::SlotSpan;
using DirtySlotMask = texture_dirty_slots::DirtySlotMask;

struct SlotSyncProbe {
    bool any_readable = false;
    bool all_zero = true;
    bool partial_unchanged = false;
    uint64_t surface_hash = 0;
    uint64_t scanned_bytes = 0;
};

struct SlotHashTable {
    uint64_t base_va = 0;
    size_t byte_size = 0;
    uint64_t first_slot = 0;
    uint32_t slot_count = 0;
    std::vector<uint64_t> hashes;

    void clear() noexcept {
        base_va = 0;
        byte_size = 0;
        first_slot = 0;
        slot_count = 0;
        hashes.clear();
    }

    bool empty() const noexcept { return hashes.empty(); }

    bool matches_span(const TextureSlotSpan& span) const noexcept {
        return span.valid && slot_count != 0 && first_slot == span.first_slot &&
               slot_count == span.slot_count && hashes.size() == span.slot_count;
    }

    bool matches(uint64_t cpu_va, size_t size, const TextureSlotSpan& span) const noexcept {
        return matches_span(span) && base_va == cpu_va && byte_size == size;
    }

    uint64_t surface_hash() const noexcept {
        if (hashes.empty()) {
            return 0;
        }
        return upload_diff::content_hash_simd(hashes.data(), hashes.size() * sizeof(uint64_t));
    }

    // Computes the exact [offset, offset + len) byte slice inside `[0, size)` covered by relative
    // 64 KiB window slot `rel_slot` for a surface starting at `cpu_va` (handles unaligned start
    // addresses and partial tail slots with zero gaps or overlap).
    static bool slot_byte_slice(uint64_t cpu_va,
                                size_t size,
                                uint32_t slot_count_in,
                                uint32_t rel_slot,
                                size_t* out_off,
                                size_t* out_len) noexcept {
        if (size == 0 || rel_slot >= slot_count_in) {
            return false;
        }
        constexpr uint64_t kSlotBytes = os::guest_window::kSlotBytes;
        const size_t first_off = static_cast<size_t>(cpu_va & (kSlotBytes - 1u));
        if (rel_slot == 0u) {
            *out_off = 0u;
            *out_len = std::min(size, static_cast<size_t>(kSlotBytes) - first_off);
            return *out_len != 0u;
        }
        const uint64_t off64 = uint64_t{rel_slot} * kSlotBytes - first_off;
        if (off64 >= size) {
            return false;
        }
        *out_off = static_cast<size_t>(off64);
        *out_len = static_cast<size_t>(std::min<uint64_t>(size - off64, kSlotBytes));
        return *out_len != 0u;
    }

    // Hashes one relative slot from either contiguous `src` or split-window `cpu_va`.
    static uint64_t hash_slot(const uint8_t* src,
                              uint64_t cpu_va,
                              size_t off,
                              size_t len,
                              bool check_zero,
                              bool* any_readable,
                              bool* all_zero,
                              uint64_t* scanned_bytes) noexcept {
        if (src != nullptr) {
            const uint8_t* ptr = src + off;
            if (any_readable != nullptr) {
                *any_readable = true;
            }
            if (check_zero && all_zero != nullptr && *all_zero && !upload_diff::all_zero_bytes_simd(ptr, len)) {
                *all_zero = false;
            }
            if (scanned_bytes != nullptr) {
                *scanned_bytes += len;
            }
            return upload_diff::content_hash_simd(ptr, len);
        }
        const uint64_t va = cpu_va + off;
        const auto* slot_base = static_cast<const uint8_t*>(os::guest_window::slot_host(va));
        if (slot_base != nullptr) {
            const uint8_t* ptr = slot_base + static_cast<size_t>(va & (os::guest_window::kSlotBytes - 1u));
            if (any_readable != nullptr) {
                *any_readable = true;
            }
            if (check_zero && all_zero != nullptr && *all_zero && !upload_diff::all_zero_bytes_simd(ptr, len)) {
                *all_zero = false;
            }
            if (scanned_bytes != nullptr) {
                *scanned_bytes += len;
            }
            return upload_diff::content_hash_simd(ptr, len);
        }
        upload_diff::ContentHasher ch;
        ch.update_zeros(len);
        return ch.finish();
    }

    static uint64_t aligned_va_for_span(const TextureSlotSpan& span) noexcept {
        return os::guest_window::kWindowBase + (span.first_slot << os::guest_window::kSlotShift);
    }

    void populate(const uint8_t* src, size_t size, uint64_t cpu_va, const TextureSlotSpan& span) {
        clear();
        if (src == nullptr || size == 0 || !span.valid || span.slot_count == 0) {
            return;
        }
        base_va = cpu_va;
        byte_size = size;
        first_slot = span.first_slot;
        slot_count = span.slot_count;
        hashes.resize(span.slot_count, 0u);
        for (uint32_t s = 0; s < span.slot_count; ++s) {
            size_t off = 0, len = 0;
            if (slot_byte_slice(cpu_va, size, span.slot_count, s, &off, &len)) {
                hashes[s] = upload_diff::content_hash_simd(src + off, len);
            }
        }
    }

    void populate(const uint8_t* src, size_t size, const TextureSlotSpan& span) {
        populate(src, size, aligned_va_for_span(span), span);
    }

    // Hashes ONLY the 64 KiB slots set in `dirty`. Returns false iff every dirty slot's 64-bit
    // hash matches the stored `hashes[s]`; returns true on any mismatch, invalid span, or all_dirty.
    bool any_dirty_slot_changed(const uint8_t* src,
                                size_t size,
                                uint64_t cpu_va,
                                const TextureSlotSpan& span,
                                const DirtySlotMask& dirty,
                                uint64_t* out_scanned_bytes = nullptr) const noexcept {
        if (out_scanned_bytes != nullptr) {
            *out_scanned_bytes = 0u;
        }
        if (size == 0 || !matches(cpu_va, size, span) || dirty.is_all_dirty()) {
            return true;
        }
        uint64_t scanned = 0u;
        bool changed = false;
        dirty.for_each_dirty_slot([&](uint32_t s) {
            if (changed || s >= slot_count) {
                return;
            }
            size_t off = 0, len = 0;
            if (!slot_byte_slice(cpu_va, size, slot_count, s, &off, &len)) {
                return;
            }
            const uint64_t h = hash_slot(src, cpu_va, off, len, false, nullptr, nullptr, &scanned);
            if (h != hashes[s]) {
                changed = true;
            }
        });
        if (out_scanned_bytes != nullptr) {
            *out_scanned_bytes = scanned;
        }
        return changed;
    }

    bool any_dirty_slot_changed(const uint8_t* src,
                                size_t size,
                                const TextureSlotSpan& span,
                                const DirtySlotMask& dirty,
                                uint64_t* out_scanned_bytes = nullptr) const noexcept {
        return any_dirty_slot_changed(src, size, aligned_va_for_span(span), span, dirty, out_scanned_bytes);
    }
};

// Unified single-pass slot-hash inspection for `sync_bound_texture_memory` (contiguous or split-window).
// - When `can_partial` is true: hashes ONLY dirty slots. Zero heap allocations if unchanged!
//   If any dirty slot changed, copies `*prev` into `*out_table`, updates every dirty slot's hash,
//   and computes the new `surface_hash` without re-hashing clean slots.
// - Otherwise: populates `*out_table` across all slots in a single pass (also tracking `all_zero`
//   when `check_all_zero` is true) and computes `surface_hash`.
inline SlotSyncProbe inspect_with_slot_hashes(const uint8_t* src_data,
                                              uint64_t cpu_va,
                                              size_t size,
                                              const TextureSlotSpan& span,
                                              const SlotHashTable* prev,
                                              const DirtySlotMask* dirty,
                                              bool can_partial,
                                              bool check_all_zero,
                                              SlotHashTable* out_table) {
    SlotSyncProbe res{};
    if (size == 0 || !span.valid || span.slot_count == 0 || out_table == nullptr) {
        return res;
    }
    if (can_partial && !check_all_zero && prev != nullptr && dirty != nullptr && !dirty->is_all_dirty() &&
        prev->matches(cpu_va, size, span)) {
        res.any_readable = true;
        res.all_zero = false;
        bool changed = false;
        dirty->for_each_dirty_slot([&](uint32_t s) {
            if (s >= prev->slot_count) {
                return;
            }
            size_t off = 0, len = 0;
            if (!SlotHashTable::slot_byte_slice(cpu_va, size, prev->slot_count, s, &off, &len)) {
                return;
            }
            const uint64_t h = SlotHashTable::hash_slot(src_data, cpu_va, off, len, false, nullptr, nullptr,
                                                        &res.scanned_bytes);
            if (!changed && h != prev->hashes[s]) {
                changed = true;
                *out_table = *prev;
            }
            if (changed) {
                out_table->hashes[s] = h;
            }
        });
        if (!changed) {
            res.partial_unchanged = true;
            return res;
        }
        res.surface_hash = out_table->surface_hash();
        return res;
    }

    out_table->clear();
    out_table->base_va = cpu_va;
    out_table->byte_size = size;
    out_table->first_slot = span.first_slot;
    out_table->slot_count = span.slot_count;
    out_table->hashes.resize(span.slot_count, 0u);
    for (uint32_t s = 0; s < span.slot_count; ++s) {
        size_t off = 0, len = 0;
        if (!SlotHashTable::slot_byte_slice(cpu_va, size, span.slot_count, s, &off, &len)) {
            continue;
        }
        out_table->hashes[s] = SlotHashTable::hash_slot(src_data, cpu_va, off, len, check_all_zero,
                                                        &res.any_readable, &res.all_zero, &res.scanned_bytes);
    }
    if (!res.any_readable || (check_all_zero && res.all_zero)) {
        out_table->clear();
        return res;
    }
    res.surface_hash = out_table->surface_hash();
    return res;
}

}  // namespace playgta6::gpu::texture_slot_hashes
