#include "gpu/texture_dirty_slots.h"

#include <algorithm>

#include "os/guest_window.h"

namespace playgta6::gpu::texture_dirty_slots {

void DirtySlotMask::reset_for_range(uint32_t total_slots, bool mark_all_dirty) noexcept {
    slot_count = total_slots;
    inline_bits = 0;
    extra_words.clear();
    all_dirty = mark_all_dirty;
}

void DirtySlotMask::mark_all() noexcept {
    all_dirty = true;
    inline_bits = 0;
    extra_words.clear();
}

void DirtySlotMask::clear() noexcept {
    all_dirty = false;
    inline_bits = 0;
    extra_words.clear();
}

void DirtySlotMask::mark_slot(uint32_t rel_slot) {
    if (all_dirty || rel_slot >= slot_count) {
        return;
    }
    if (rel_slot < kInlineSlots) {
        inline_bits |= (uint64_t{1} << rel_slot);
        return;
    }
    const size_t idx = (rel_slot - kInlineSlots) >> 6;
    if (idx >= extra_words.size()) {
        extra_words.resize(idx + 1u, 0ull);
    }
    extra_words[idx] |= (uint64_t{1} << ((rel_slot - kInlineSlots) & 63u));
}

bool DirtySlotMask::test_slot(uint32_t rel_slot) const noexcept {
    if (rel_slot >= slot_count) {
        return false;
    }
    if (all_dirty) {
        return true;
    }
    if (rel_slot < kInlineSlots) {
        return ((inline_bits >> rel_slot) & 1ull) != 0;
    }
    const size_t idx = (rel_slot - kInlineSlots) >> 6;
    if (idx >= extra_words.size()) {
        return false;
    }
    return ((extra_words[idx] >> ((rel_slot - kInlineSlots) & 63u)) & 1ull) != 0;
}

bool DirtySlotMask::any() const noexcept {
    if (all_dirty) {
        return true;
    }
    if (inline_bits != 0) {
        return true;
    }
    for (const uint64_t w : extra_words) {
        if (w != 0) {
            return true;
        }
    }
    return false;
}

uint32_t DirtySlotMask::count_dirty() const noexcept {
    if (slot_count == 0) {
        return 0;
    }
    if (all_dirty) {
        return slot_count;
    }
    uint32_t count = static_cast<uint32_t>(std::popcount(inline_bits));
    for (const uint64_t w : extra_words) {
        count += static_cast<uint32_t>(std::popcount(w));
    }
    return std::min(count, slot_count);
}

float DirtySlotMask::fraction_dirty() const noexcept {
    if (all_dirty) {
        return 1.0f;
    }
    if (slot_count == 0) {
        return 0.0f;
    }
    return static_cast<float>(count_dirty()) / static_cast<float>(slot_count);
}

void DirtyBandMask::reset(uint32_t num_bands, bool all) noexcept {
    band_count = num_bands;
    inline_bits = 0;
    extra_words.clear();
    all_dirty = all;
}

void DirtyBandMask::mark_band(uint32_t band) {
    if (all_dirty || band >= band_count) {
        return;
    }
    if (band < kInlineBands) {
        inline_bits |= (uint64_t{1} << band);
        return;
    }
    const size_t idx = (band - kInlineBands) >> 6;
    if (idx >= extra_words.size()) {
        extra_words.resize(idx + 1u, 0ull);
    }
    extra_words[idx] |= (uint64_t{1} << ((band - kInlineBands) & 63u));
}

void DirtyBandMask::mark_range(uint32_t first_band, uint32_t last_band_inclusive) {
    if (all_dirty || band_count == 0 || first_band >= band_count) {
        return;
    }
    const uint32_t hi = std::min(last_band_inclusive, band_count - 1u);
    for (uint32_t b = first_band; b <= hi; ++b) {
        mark_band(b);
    }
}

bool DirtyBandMask::test(uint32_t band) const noexcept {
    if (band >= band_count) {
        return false;
    }
    if (all_dirty) {
        return true;
    }
    if (band < kInlineBands) {
        return ((inline_bits >> band) & 1ull) != 0;
    }
    const size_t idx = (band - kInlineBands) >> 6;
    if (idx >= extra_words.size()) {
        return false;
    }
    return ((extra_words[idx] >> ((band - kInlineBands) & 63u)) & 1ull) != 0;
}

bool DirtyBandMask::any() const noexcept {
    if (all_dirty) {
        return band_count > 0;
    }
    if (inline_bits != 0) {
        return true;
    }
    for (const uint64_t w : extra_words) {
        if (w != 0) {
            return true;
        }
    }
    return false;
}

uint32_t DirtyBandMask::count() const noexcept {
    if (band_count == 0) {
        return 0;
    }
    if (all_dirty) {
        return band_count;
    }
    uint32_t c = static_cast<uint32_t>(std::popcount(inline_bits));
    for (const uint64_t w : extra_words) {
        c += static_cast<uint32_t>(std::popcount(w));
    }
    return std::min(c, band_count);
}

SlotSpan slot_span_for_window_range(uint64_t cpu_va, uint64_t size) noexcept {
    SlotSpan out{};
    if (!os::guest_window::in_window(cpu_va) || size == 0) {
        return out;
    }
    constexpr uint64_t kSlotBytes = os::guest_window::kSlotBytes;
    const uint64_t max_va = os::guest_window::kWindowBase + os::guest_window::kWindowMaxSize - 1u;
    const uint64_t last_va = (size - 1u > max_va - cpu_va) ? max_va : (cpu_va + (size - 1u));
    const uint64_t first = (cpu_va - os::guest_window::kWindowBase) >> os::guest_window::kSlotShift;
    const uint64_t last = (last_va - os::guest_window::kWindowBase) >> os::guest_window::kSlotShift;
    if (last < first) {
        return out;
    }
    const uint64_t count = last - first + 1u;
    if (count > UINT32_MAX) {
        return out;
    }
    out.first_slot = first;
    out.slot_count = static_cast<uint32_t>(count);
    out.valid = true;
    return out;
}

void record_sorted_dirty_slots(DirtySlotMask& mask,
                               uint64_t cpu_va,
                               uint64_t size,
                               const uint64_t* sorted_slots,
                               size_t count) {
    if (sorted_slots == nullptr || count == 0) {
        return;
    }
    const SlotSpan span = slot_span_for_window_range(cpu_va, size);
    if (!span.valid || span.slot_count == 0) {
        mask.mark_all();
        return;
    }
    if (mask.slot_count != span.slot_count) {
        mask.reset_for_range(span.slot_count, /*mark_all_dirty=*/true);
        return;
    }
    if (mask.all_dirty) {
        return;
    }
    const uint64_t last_slot = span.first_slot + span.slot_count - 1u;
    const uint64_t* begin = sorted_slots;
    const uint64_t* end = sorted_slots + count;
    const uint64_t* it = std::lower_bound(begin, end, span.first_slot);
    for (; it != end && *it <= last_slot; ++it) {
        mask.mark_slot(static_cast<uint32_t>(*it - span.first_slot));
    }
}

bool collect_live_window_dirty_slots(uint64_t cpu_va, uint64_t size, DirtySlotMask* out_mask) {
    if (!os::guest_window::translated(cpu_va) || size == 0) {
        return false;
    }
    const SlotSpan span = slot_span_for_window_range(cpu_va, size);
    if (!span.valid || span.slot_count == 0) {
        return false;
    }
    if (out_mask != nullptr && out_mask->slot_count != span.slot_count) {
        out_mask->reset_for_range(span.slot_count, /*mark_all_dirty=*/false);
    }
    bool any = false;
    constexpr uint64_t kSlotBytes = os::guest_window::kSlotBytes;
    const uint64_t first_base = os::guest_window::kWindowBase + (span.first_slot << os::guest_window::kSlotShift);
    for (uint32_t rel = 0; rel < span.slot_count; ++rel) {
        if (os::guest_window::write_marked(first_base + uint64_t{rel} * kSlotBytes)) {
            any = true;
            if (out_mask != nullptr) {
                out_mask->mark_slot(rel);
            }
        }
    }
    return any;
}

bool any_window_slot_marked(uint64_t cpu_va, uint64_t size) noexcept {
    if (!os::guest_window::translated(cpu_va) || size == 0) {
        return false;
    }
    const SlotSpan span = slot_span_for_window_range(cpu_va, size);
    if (!span.valid) {
        return false;
    }
    constexpr uint64_t kSlotBytes = os::guest_window::kSlotBytes;
    const uint64_t first_base = os::guest_window::kWindowBase + (span.first_slot << os::guest_window::kSlotShift);
    for (uint32_t rel = 0; rel < span.slot_count; ++rel) {
        if (os::guest_window::write_marked(first_base + uint64_t{rel} * kSlotBytes)) {
            return true;
        }
    }
    return false;
}

void map_dirty_slots_to_bands(const DirtySlotMask& slots,
                              uint64_t cpu_va,
                              uint64_t row_stride,
                              uint32_t total_rows,
                              uint32_t band_rows,
                              DirtyBandMask* out_bands) {
    if (out_bands == nullptr || row_stride == 0 || total_rows == 0 || band_rows == 0) {
        return;
    }
    const uint32_t num_bands = (total_rows + band_rows - 1u) / band_rows;
    if (slots.is_all_dirty()) {
        out_bands->reset(num_bands, /*all=*/true);
        return;
    }
    out_bands->reset(num_bands, /*all=*/false);
    if (!slots.any()) {
        return;
    }
    constexpr uint64_t kSlotBytes = os::guest_window::kSlotBytes;
    const uint64_t surface_bytes = uint64_t{total_rows} * row_stride;
    const uint64_t first_slot_va = cpu_va & ~(kSlotBytes - 1u);
    slots.for_each_dirty_slot([&](uint32_t rel_slot) {
        const uint64_t slot_va_lo = first_slot_va + uint64_t{rel_slot} * kSlotBytes;
        const uint64_t slot_va_hi = slot_va_lo + kSlotBytes;
        if (slot_va_hi <= cpu_va) {
            return;
        }
        const uint64_t off_lo = slot_va_lo > cpu_va ? (slot_va_lo - cpu_va) : 0u;
        if (off_lo >= surface_bytes) {
            return;
        }
        const uint64_t off_hi = std::min(slot_va_hi - cpu_va, surface_bytes);
        if (off_hi <= off_lo) {
            return;
        }
        const uint32_t row_first = static_cast<uint32_t>(off_lo / row_stride);
        const uint32_t row_last = static_cast<uint32_t>((off_hi - 1u) / row_stride);
        const uint32_t band_first = row_first / band_rows;
        const uint32_t band_last = std::min(num_bands - 1u, row_last / band_rows);
        out_bands->mark_range(band_first, band_last);
    });
}

}  // namespace playgta6::gpu::texture_dirty_slots
