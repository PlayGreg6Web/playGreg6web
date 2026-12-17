#include "gpu/texture_band_upload.h"

#include <algorithm>
#include <cstring>

#include "gpu/streamed_texture_residency.h"
#include "gpu/upload_diff_helpers.h"
#include "os/guest_window.h"

namespace playgta6::gpu::texture_band_upload {

namespace {

namespace gw = playgta6::os::guest_window;

void hash_window_range_in_place(uint64_t cpu_va,
                                size_t size,
                                bool check_zero,
                                upload_diff::ContentHasher* hasher,
                                bool* any_readable,
                                bool* all_zero,
                                uint64_t* scanned_bytes) {
    size_t off = 0;
    while (off < size) {
        const uint64_t cur = cpu_va + off;
        const size_t slot_off = static_cast<size_t>(cur & (gw::kSlotBytes - 1u));
        const size_t step = std::min(size - off, static_cast<size_t>(gw::kSlotBytes) - slot_off);
        const auto* slot_base = static_cast<const uint8_t*>(gw::slot_host(cur));
        if (slot_base != nullptr) {
            const uint8_t* ptr = slot_base + slot_off;
            *any_readable = true;
            if (check_zero && *all_zero && !upload_diff::all_zero_bytes_simd(ptr, step)) {
                *all_zero = false;
            }
            if (hasher != nullptr) {
                hasher->update(ptr, step);
            }
            *scanned_bytes += step;
        } else if (hasher != nullptr) {
            hasher->update_zeros(step);
        }
        off += step;
    }
}

}  // namespace

BandHashResult hash_contiguous_linear_bands(const uint8_t* src_data,
                                            uint32_t total_rows,
                                            uint32_t band_rows,
                                            uint64_t row_stride,
                                            const std::vector<uint64_t>* prev_bands,
                                            const texture_dirty_slots::DirtyBandMask* dirty_bands,
                                            std::vector<uint64_t>* out_bands) {
    BandHashResult res{};
    if (src_data == nullptr || total_rows == 0 || band_rows == 0 || row_stride == 0 || out_bands == nullptr) {
        return res;
    }
    const uint32_t num_bands = (total_rows + band_rows - 1u) / band_rows;
    const bool partial = prev_bands != nullptr && prev_bands->size() == num_bands && dirty_bands != nullptr &&
                         !dirty_bands->all_dirty;
    if (partial) {
        res.any_band_changed = false;
        *out_bands = *prev_bands;
        for (uint32_t b = 0; b < num_bands; ++b) {
            if (!dirty_bands->test(b)) {
                continue;
            }
            const uint32_t r = b * band_rows;
            const uint32_t n = std::min(band_rows, total_rows - r);
            const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(row_stride);
            const uint64_t bh = upload_diff::content_hash_simd(
                src_data + static_cast<size_t>(r) * static_cast<size_t>(row_stride), bytes);
            res.scanned_bytes += bytes;
            if (bh != (*out_bands)[b]) {
                (*out_bands)[b] = bh;
                res.any_band_changed = true;
            }
        }
        if (res.any_band_changed) {
            res.surface_hash =
                upload_diff::content_hash_simd(out_bands->data(), out_bands->size() * sizeof(uint64_t));
        }
        return res;
    }

    out_bands->clear();
    out_bands->reserve(num_bands);
    for (uint32_t r = 0; r < total_rows; r += band_rows) {
        const uint32_t n = std::min(band_rows, total_rows - r);
        const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(row_stride);
        out_bands->push_back(upload_diff::content_hash_simd(
            src_data + static_cast<size_t>(r) * static_cast<size_t>(row_stride), bytes));
        res.scanned_bytes += bytes;
    }
    res.surface_hash = upload_diff::content_hash_simd(out_bands->data(), out_bands->size() * sizeof(uint64_t));
    res.any_band_changed = true;
    return res;
}

SplitWindowSurfaceProbe inspect_split_window_surface(uint64_t cpu_va, size_t size, bool compute_hash) {
    SplitWindowSurfaceProbe res{};
    if (cpu_va == 0 || size == 0 || !gw::translated(cpu_va)) {
        return res;
    }
    upload_diff::ContentHasher hasher;
    hash_window_range_in_place(cpu_va, size, /*check_zero=*/true, compute_hash ? &hasher : nullptr,
                               &res.any_readable, &res.all_zero, &res.scanned_bytes);
    if (res.any_readable && compute_hash) {
        res.hash = hasher.finish();
    }
    return res;
}

SplitWindowBandProbe inspect_split_window_linear_bands(uint64_t cpu_va,
                                                       uint32_t total_rows,
                                                       uint32_t band_rows,
                                                       uint64_t row_stride,
                                                       const std::vector<uint64_t>* prev_bands,
                                                       const texture_dirty_slots::DirtyBandMask* dirty_bands,
                                                       bool check_all_zero,
                                                       std::vector<uint64_t>* out_bands) {
    SplitWindowBandProbe res{};
    if (cpu_va == 0 || total_rows == 0 || band_rows == 0 || row_stride == 0 || out_bands == nullptr ||
        !gw::translated(cpu_va)) {
        return res;
    }
    const uint32_t num_bands = (total_rows + band_rows - 1u) / band_rows;
    const size_t total_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(row_stride);
    const bool partial = !check_all_zero && prev_bands != nullptr && prev_bands->size() == num_bands &&
                         dirty_bands != nullptr && !dirty_bands->all_dirty;
    if (partial) {
        res.any_band_changed = false;
        res.all_zero = false;
        *out_bands = *prev_bands;
        for (uint32_t b = 0; b < num_bands; ++b) {
            if (!dirty_bands->test(b)) {
                continue;
            }
            const uint32_t r = b * band_rows;
            const uint32_t n = std::min(band_rows, total_rows - r);
            const size_t band_off = static_cast<size_t>(r) * static_cast<size_t>(row_stride);
            const size_t band_bytes = static_cast<size_t>(n) * static_cast<size_t>(row_stride);
            upload_diff::ContentHasher hasher;
            bool band_zero = true;
            hash_window_range_in_place(cpu_va + band_off, band_bytes, /*check_zero=*/false, &hasher,
                                       &res.any_readable, &band_zero, &res.scanned_bytes);
            const uint64_t bh = hasher.finish();
            if (bh != (*out_bands)[b]) {
                (*out_bands)[b] = bh;
                res.any_band_changed = true;
            }
        }
        if (!res.any_readable) {
            res.any_readable = streamed_residency::has_any_readable_guest_page(cpu_va, total_bytes);
        }
        if (res.any_readable && res.any_band_changed) {
            res.surface_hash =
                upload_diff::content_hash_simd(out_bands->data(), out_bands->size() * sizeof(uint64_t));
        }
        return res;
    }

    out_bands->clear();
    out_bands->reserve(num_bands);
    for (uint32_t r = 0; r < total_rows; r += band_rows) {
        const uint32_t n = std::min(band_rows, total_rows - r);
        const size_t band_off = static_cast<size_t>(r) * static_cast<size_t>(row_stride);
        const size_t band_bytes = static_cast<size_t>(n) * static_cast<size_t>(row_stride);
        upload_diff::ContentHasher hasher;
        hash_window_range_in_place(cpu_va + band_off, band_bytes, check_all_zero, &hasher, &res.any_readable,
                                   &res.all_zero, &res.scanned_bytes);
        out_bands->push_back(hasher.finish());
    }
    if (res.any_readable) {
        res.surface_hash = upload_diff::content_hash_simd(out_bands->data(), out_bands->size() * sizeof(uint64_t));
    }
    res.any_band_changed = true;
    return res;
}

uint8_t* pad_rows_into_scratch(const uint8_t* src_base,
                               size_t total_rows,
                               size_t src_row_bytes,
                               size_t dst_row_pitch,
                               texture_sync_scratch::Lease& pad_scratch) {
    const size_t padded_bytes = total_rows * dst_row_pitch;
    const size_t pad_tail = dst_row_pitch - src_row_bytes;
    uint8_t* scratch = pad_scratch.ensure(padded_bytes);
    uint8_t* dst = scratch;
    for (size_t r = 0; r < total_rows; ++r) {
        std::memcpy(dst, src_base, src_row_bytes);
        if (pad_tail > 0) {
            std::memset(dst + src_row_bytes, 0, pad_tail);
        }
        src_base += src_row_bytes;
        dst += dst_row_pitch;
    }
    return scratch;
}

EmitResult emit_linear_run(CommandEncoder& encoder,
                           const LinearEmitDesc& desc,
                           const uint8_t* src_data,
                           size_t src_size,
                           uint32_t first,
                           uint32_t count,
                           texture_sync_scratch::Lease& pad_scratch) {
    EmitResult res{};
    if (src_data == nullptr || count == 0 || desc.rows == 0 || desc.row_pitch == 0) {
        return res;
    }
    const uint8_t* data = nullptr;
    uint32_t len = 0;
    if (desc.band_is_z) {
        if (desc.needs_row_pad) {
            const size_t total_rows = size_t{desc.rows} * count;
            const size_t padded_bytes = total_rows * desc.row_pitch;
            const uint8_t* src_base = src_data + size_t{first} * desc.rows * desc.src_row_bytes;
            data = pad_rows_into_scratch(src_base, total_rows, desc.src_row_bytes, desc.row_pitch, pad_scratch);
            len = static_cast<uint32_t>(padded_bytes);
        } else {
            const size_t slice_bytes = size_t{desc.rows} * desc.row_pitch;
            data = src_data + size_t{first} * slice_bytes;
            len = static_cast<uint32_t>(size_t{count} * slice_bytes);
        }
        encoder.write_texture(desc.resource_id, desc.mip_level, 0u, 0u, first, desc.copy_w, desc.copy_h, count,
                              desc.row_pitch, desc.rows, data, len);
    } else {
        const uint32_t bh = desc.block_height != 0 ? desc.block_height : (desc.copy_h / desc.rows);
        if (desc.needs_row_pad) {
            const size_t total_rows = size_t{count} * desc.copy_d;
            const size_t padded_bytes = total_rows * desc.row_pitch;
            const uint8_t* src_base = src_data + size_t{first} * desc.src_row_bytes;
            data = pad_rows_into_scratch(src_base, total_rows, desc.src_row_bytes, desc.row_pitch, pad_scratch);
            len = static_cast<uint32_t>(padded_bytes);
        } else {
            const size_t off = size_t{first} * desc.row_pitch;
            data = src_data + off;
            const size_t avail = off < src_size ? (src_size - off) : 0u;
            len = static_cast<uint32_t>(std::min(avail, size_t{count} * desc.row_pitch));
        }
        encoder.write_texture(desc.resource_id, desc.mip_level, 0u, first * bh, desc.array_slice, desc.copy_w,
                              count * bh, desc.copy_d, desc.row_pitch, count, data, len);
    }
    res.runs_emitted = 1u;
    res.total_bytes = len;
    return res;
}

EmitResult emit_split_window_linear_run(CommandEncoder& encoder,
                                        const LinearEmitDesc& desc,
                                        uint64_t cpu_va,
                                        uint32_t first,
                                        uint32_t count,
                                        texture_sync_scratch::Lease& pad_scratch,
                                        uint64_t* out_copied_bytes) {
    EmitResult res{};
    if (cpu_va == 0 || count == 0 || desc.rows == 0 || desc.row_pitch == 0 || desc.band_is_z || desc.copy_d != 1u) {
        return res;
    }
    const size_t active_src_row = desc.needs_row_pad ? size_t{desc.src_row_bytes} : size_t{desc.row_pitch};
    const size_t read_bytes = size_t{count} * active_src_row;
    const size_t padded_bytes = size_t{count} * desc.row_pitch;
    uint8_t* buf = pad_scratch.ensure(padded_bytes);
    const uint64_t run_va = cpu_va + uint64_t{first} * active_src_row;
    streamed_residency::PartialReadResult pr{};
    streamed_residency::read_guest_partial_best_effort(run_va, buf, read_bytes, &pr);
    if (out_copied_bytes != nullptr) {
        *out_copied_bytes += read_bytes;
    }
    if (desc.needs_row_pad && desc.row_pitch > desc.src_row_bytes) {
        const size_t pad_tail = desc.row_pitch - desc.src_row_bytes;
        // Expand tightly packed rows in-place from bottom row to top row (overlap-safe).
        for (size_t r = count; r-- > 0;) {
            uint8_t* dst_row = buf + r * desc.row_pitch;
            const uint8_t* src_row = buf + r * desc.src_row_bytes;
            if (dst_row != src_row) {
                std::memmove(dst_row, src_row, desc.src_row_bytes);
            }
            std::memset(dst_row + desc.src_row_bytes, 0, pad_tail);
        }
    }
    const uint32_t bh = desc.block_height != 0 ? desc.block_height : (desc.copy_h / desc.rows);
    const uint32_t len = static_cast<uint32_t>(padded_bytes);
    encoder.write_texture(desc.resource_id, desc.mip_level, 0u, first * bh, desc.array_slice, desc.copy_w, count * bh,
                          1u, desc.row_pitch, count, buf, len);
    res.runs_emitted = 1u;
    res.total_bytes = len;
    return res;
}

}  // namespace playgta6::gpu::texture_band_upload
