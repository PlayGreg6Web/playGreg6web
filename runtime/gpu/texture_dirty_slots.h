#pragma once

// Exact 64 KiB translated-window dirty-slot bitmask and slot -> 64-row band mapping
// for texture sync (#2419, R14 Fix 3).
//
// Zero heap allocations for every texture <= 4 MiB (64 inline bits * 64 KiB) and every
// 2D surface <= 4,096 block rows (64 inline band bits * 64 rows), with seamless vector
// spillover for larger surfaces (e.g. 4K Bink2 Y planes, 16 MiB atlases).

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace playgta6::gpu::texture_dirty_slots {

struct SlotSpan {
    uint64_t first_slot = 0;
    uint32_t slot_count = 0;
    bool valid = false;
};

struct DirtySlotMask {
    static constexpr uint32_t kInlineSlots = 64u;

    uint64_t inline_bits = 0;
    std::vector<uint64_t> extra_words;
    uint32_t slot_count = 0;
    bool all_dirty = true;

    void reset_for_range(uint32_t total_slots, bool mark_all_dirty = true) noexcept;
    void mark_all() noexcept;
    void clear() noexcept;
    void mark_slot(uint32_t rel_slot);
    bool test_slot(uint32_t rel_slot) const noexcept;
    bool any() const noexcept;
    bool is_all_dirty() const noexcept { return all_dirty; }
    uint32_t count_dirty() const noexcept;
    float fraction_dirty() const noexcept;

    template <typename Fn>
    void for_each_dirty_slot(Fn&& fn) const {
        if (slot_count == 0) {
            return;
        }
        if (all_dirty) {
            for (uint32_t s = 0; s < slot_count; ++s) {
                fn(s);
            }
            return;
        }
        uint64_t w = inline_bits;
        while (w != 0) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
            if (bit < slot_count) {
                fn(bit);
            }
            w &= (w - 1u);
        }
        for (size_t wi = 0; wi < extra_words.size(); ++wi) {
            uint64_t ew = extra_words[wi];
            const uint32_t base = kInlineSlots + static_cast<uint32_t>(wi) * 64u;
            while (ew != 0) {
                const uint32_t bit = base + static_cast<uint32_t>(std::countr_zero(ew));
                if (bit < slot_count) {
                    fn(bit);
                }
                ew &= (ew - 1u);
            }
        }
    }
};

struct DirtyBandMask {
    static constexpr uint32_t kInlineBands = 64u;

    uint64_t inline_bits = 0;
    std::vector<uint64_t> extra_words;
    uint32_t band_count = 0;
    bool all_dirty = false;

    void reset(uint32_t num_bands, bool all = false) noexcept;
    void mark_band(uint32_t band);
    void mark_range(uint32_t first_band, uint32_t last_band_inclusive);
    bool test(uint32_t band) const noexcept;
    bool any() const noexcept;
    uint32_t count() const noexcept;
};

// Computes the [first_slot, first_slot + slot_count) range in the translated CPU window
// covering `[cpu_va, cpu_va + size)`.
SlotSpan slot_span_for_window_range(uint64_t cpu_va, uint64_t size) noexcept;

// Records only the dirty window slots from a sorted array `sorted_slots[0..count)` that
// overlap `[cpu_va, cpu_va + size)` into `mask`.
void record_sorted_dirty_slots(DirtySlotMask& mask,
                               uint64_t cpu_va,
                               uint64_t size,
                               const uint64_t* sorted_slots,
                               size_t count);

// Reads live window write marks (`os::guest_window::write_marked`) without clearing them
// and ORs every marked relative slot into `*out_mask`. Returns true iff any live slot was marked.
bool collect_live_window_dirty_slots(uint64_t cpu_va, uint64_t size, DirtySlotMask* out_mask);

// True iff any window slot overlapping `[cpu_va, cpu_va + size)` is currently marked written.
bool any_window_slot_marked(uint64_t cpu_va, uint64_t size) noexcept;

// Maps the set bits in `slots` (relative to `cpu_va`'s 64 KiB window slots) to the overlapping
// 2D band indices (each band covers `band_rows` block rows of `row_stride` bytes).
void map_dirty_slots_to_bands(const DirtySlotMask& slots,
                              uint64_t cpu_va,
                              uint64_t row_stride,
                              uint32_t total_rows,
                              uint32_t band_rows,
                              DirtyBandMask* out_bands);

}  // namespace playgta6::gpu::texture_dirty_slots
