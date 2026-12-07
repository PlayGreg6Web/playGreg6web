#pragma once

// Direct linear band hashing, split-window in-place inspection, and zero-sync-scratch
// dirty-band emission for texture uploads (#2419, R14 Fixes 1 & 5).
//
// Eliminates full-surface SyncScratch copies on single-subresource linear and console-linear
// textures by computing dirty band runs and emitting WriteTexture packets directly from
// guest memory while holding the short arena ReadHold, and hashes split-window textures
// segment-by-segment in place before allocating or copying scratch.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/texture_dirty_slots.h"
#include "gpu/texture_sync_scratch.h"

namespace playgta6::gpu::texture_band_upload {

struct BandHashResult {
    uint64_t surface_hash = 0;
    uint64_t scanned_bytes = 0;
    bool any_band_changed = true;  // false iff slot-scoped partial rehash matched every touched band
};

struct SplitWindowSurfaceProbe {
    bool any_readable = false;
    bool all_zero = true;
    uint64_t hash = 0;
    uint64_t scanned_bytes = 0;
};

struct SplitWindowBandProbe {
    bool any_readable = false;
    bool all_zero = true;
    bool any_band_changed = true;
    uint64_t surface_hash = 0;
    uint64_t scanned_bytes = 0;
};

struct LinearEmitDesc {
    uint32_t resource_id = 0;
    uint32_t mip_level = 0;
    uint32_t array_slice = 0;
    uint32_t copy_w = 0;
    uint32_t copy_h = 0;
    uint32_t copy_d = 1;
    uint32_t rows = 0;
    uint32_t block_height = 1;
    uint32_t row_pitch = 0;
    uint32_t src_row_bytes = 0;
    bool needs_row_pad = false;
    bool band_is_z = false;
};

struct EmitResult {
    uint32_t runs_emitted = 0;
    uint64_t total_bytes = 0;
};

// Hashes 2D linear/console-linear bands over contiguous `src_data`.
// When `prev_bands` matches `num_bands` and `dirty_bands` is provided with `!all_dirty`,
// only bands marked in `dirty_bands` are re-hashed (reusing cached hashes for untouched bands).
// Sets `any_band_changed = false` if every touched band matched its cached hash.
BandHashResult hash_contiguous_linear_bands(const uint8_t* src_data,
                                            uint32_t total_rows,
                                            uint32_t band_rows,
                                            uint64_t row_stride,
                                            const std::vector<uint64_t>* prev_bands,
                                            const texture_dirty_slots::DirtyBandMask* dirty_bands,
                                            std::vector<uint64_t>* out_bands);

// Inspects a split-window guest range `[cpu_va, cpu_va + size)` segment-by-segment (64 KiB slots)
// in place with zero copies or scratch allocations. Produces a hash bit-identical to
// `upload_diff::content_hash_simd` over `read_guest_partial_best_effort` output (unmapped slots
// contribute zeros).
SplitWindowSurfaceProbe inspect_split_window_surface(uint64_t cpu_va, size_t size, bool compute_hash = true);

// Inspects a split-window 2D linear/console-linear texture band-by-band in place with zero copies.
// Supports slot-scoped partial band re-hashing when `prev_bands` + `dirty_bands` are provided
// and `check_all_zero` is false.
SplitWindowBandProbe inspect_split_window_linear_bands(uint64_t cpu_va,
                                                       uint32_t total_rows,
                                                       uint32_t band_rows,
                                                       uint64_t row_stride,
                                                       const std::vector<uint64_t>* prev_bands,
                                                       const texture_dirty_slots::DirtyBandMask* dirty_bands,
                                                       bool check_all_zero,
                                                       std::vector<uint64_t>* out_bands);

// Pads `total_rows` tightly-packed rows of `src_row_bytes` into `dst_row_pitch` using `pad_scratch`.
uint8_t* pad_rows_into_scratch(const uint8_t* src_base,
                               size_t total_rows,
                               size_t src_row_bytes,
                               size_t dst_row_pitch,
                               texture_sync_scratch::Lease& pad_scratch);

// Emits a single dirty band run (`[first, first + count)`) directly from `src_data` into
// `encoder.write_texture()`, padding only this run's rows into `pad_scratch` when `needs_row_pad`.
// Pure in-memory encoder append: never acquires arena locks or performs OS I/O.
EmitResult emit_linear_run(CommandEncoder& encoder,
                           const LinearEmitDesc& desc,
                           const uint8_t* src_data,
                           size_t src_size,
                           uint32_t first,
                           uint32_t count,
                           texture_sync_scratch::Lease& pad_scratch);

// Emits a single 2D dirty band run (`[first, first + count)`) for a split-window linear surface
// by reading only that band's guest bytes into `pad_scratch` (expanding rows in place when
// `needs_row_pad`) and calling `encoder.write_texture()`.
EmitResult emit_split_window_linear_run(CommandEncoder& encoder,
                                        const LinearEmitDesc& desc,
                                        uint64_t cpu_va,
                                        uint32_t first,
                                        uint32_t count,
                                        texture_sync_scratch::Lease& pad_scratch,
                                        uint64_t* out_copied_bytes = nullptr);

}  // namespace playgta6::gpu::texture_band_upload
