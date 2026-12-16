// Two binding-validity rules Dawn enforces on a bind group / dispatch, as pure models (no GPU):
//  1. A texture view bound to a layout entry must have the entry's viewDimension (2d / 2d-array / cube /
//     cube-array); the title's view of a cube-array BC texture meets 2d entries.
//  2. A writable storage buffer binding must not overlap any other binding of the same buffer in one
//     dispatch (same or different bind group); the read-only side is bound through a copy instead.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace playgta6::gpu::native_exec {

// View dimension codes: 0 default, 1 1d, 2 2d, 3 2d-array, 4 cube, 5 cube-array, 6 3d.
enum class ViewFit : uint8_t {
    Same,       // the view already has the entry's dimension (or the entry does not constrain it)
    Coerced,    // dim / layer range rewritten to the entry's dimension
    Unfixable,  // the texture cannot give that dimension (a cube entry over fewer than 6 layers, a 3d texture
                // meeting a 2d entry, ...)
};

struct EntryViewFit {
    ViewFit fit = ViewFit::Same;
    uint8_t dim = 0;
    uint32_t base_layer = 0;
    uint32_t layer_count = 0;  // 0 = all remaining
};

// tex_dim: 0 1d, 1 2d, 2 3d. tex_layers: array layers of a 2d texture. view_dim / base_layer / layer_count:
// the title's view (view_dim 0 = the texture's default: 2d-array when it has layers). entry_dim: the layout's.
inline EntryViewFit fit_view_to_entry(uint8_t tex_dim, uint32_t tex_layers, uint8_t view_dim, uint32_t base_layer,
                                      uint32_t layer_count, uint8_t entry_dim) {
    EntryViewFit r;
    r.dim = view_dim;
    r.base_layer = base_layer;
    r.layer_count = layer_count;
    // No view of a 3d texture is 2d / 2d-array / cube, and no view of a 1d / 2d texture is 3d (a title SRV of a
    // volume meeting a texture_2d WGSL binding): the entry gets its dummy, the group stays valid.
    if (tex_dim == 2 && entry_dim >= 2 && entry_dim <= 5) { r.fit = ViewFit::Unfixable; return r; }
    if (tex_dim != 2 && entry_dim == 6) { r.fit = ViewFit::Unfixable; return r; }
    if (entry_dim < 2 || entry_dim > 5 || tex_dim != 1) return r;  // 1d entries and textures: untouched
    const uint8_t eff = view_dim ? view_dim : (tex_layers > 1 ? 3 : 2);
    if (eff == entry_dim) return r;
    const uint32_t avail = tex_layers > base_layer ? tex_layers - base_layer : 0;
    const uint32_t want = layer_count ? std::min(layer_count, avail) : avail;
    r.fit = ViewFit::Coerced;
    r.dim = entry_dim;
    switch (entry_dim) {
        case 2:
            if (avail < 1) { r.fit = ViewFit::Unfixable; return r; }
            r.layer_count = 1;
            break;
        case 3:
            if (avail < 1) { r.fit = ViewFit::Unfixable; return r; }
            r.layer_count = want;
            break;
        case 4:
            if (avail < 6) { r.fit = ViewFit::Unfixable; return r; }
            r.layer_count = 6;
            break;
        case 5:
            if (avail < 6) { r.fit = ViewFit::Unfixable; return r; }
            r.layer_count = (want >= 6 ? want : avail) / 6 * 6;
            break;
    }
    return r;
}

// Whether a single-sample 2D texture bound to a sampled Cube (4) or CubeArray (5) layout entry
// cannot create a valid WebGPU cube view directly (fewer than 6 available layers, or non-square
// extent width != height) and must instead bind through a 6-layer square Cube twin copying
// available slices (clamped) across all mip levels.
inline bool needs_cube_twin(uint8_t tex_dim, uint32_t width, uint32_t height, uint32_t tex_layers,
                            uint32_t sample_count, uint32_t base_layer, uint8_t entry_dim) {
    if (tex_dim != 1 || sample_count != 1 || (entry_dim != 4 && entry_dim != 5)) return false;
    if (width == 0 || height == 0) return false;
    const uint32_t avail = tex_layers > base_layer ? tex_layers - base_layer : 0;
    if (avail == 0) return false;
    return avail < 6 || width != height;
}

// A view's subresource range must lie inside the texture it is created on (Dawn: "Texture view array layer
// range (baseArrayLayer, arrayLayerCount) exceeds the texture's array layer count", the same for mips). A
// title's T# / SRV range can be longer than the host texture: an array T# whose last slice is past the
// resource, a mip chain the host created shorter. The view covers what the texture has (the GFX10 sampler
// clamps the slice / level to the view's range, WebGPU clamps to the view's count: the same texels for every
// index that exists). A range that starts past the texture has no such view and is left as it is.
enum class RangeFit : uint8_t {
    Same,       // inside the texture
    Clamped,    // the mip and / or layer count cut to what the texture has
    Unfixable,  // the base mip / layer is past the texture, or a cube view over fewer than 6 layers
};

struct ViewRangeFit {
    RangeFit fit = RangeFit::Same;
    bool mips_clamped = false, layers_clamped = false;
    uint32_t base_mip = 0, mip_count = 0;      // 0 = all remaining
    uint32_t base_layer = 0, layer_count = 0;  // 0 = all remaining
};

// tex_dim: 0 1d, 1 2d, 2 3d (a 3d texture has one array layer: its depth is not layers). tex_layers / tex_mips:
// the host texture's. view_dim: the view's code (0 default ... 6 3d, see ViewFit above).
inline ViewRangeFit fit_view_range(uint8_t tex_dim, uint32_t tex_layers, uint32_t tex_mips, uint8_t view_dim,
                                   uint32_t base_mip, uint32_t mip_count, uint32_t base_layer, uint32_t layer_count) {
    ViewRangeFit r;
    r.base_mip = base_mip;
    r.mip_count = mip_count;
    r.base_layer = base_layer;
    r.layer_count = layer_count;
    const uint32_t mips = std::max(1u, tex_mips);
    const uint32_t layers = tex_dim == 2 ? 1u : std::max(1u, tex_layers);
    if (base_mip >= mips || base_layer >= layers) {
        r.fit = RangeFit::Unfixable;
        return r;
    }
    if (mip_count && uint64_t{base_mip} + mip_count > mips) {
        r.mip_count = mips - base_mip;
        r.mips_clamped = true;
    }
    if (layer_count && uint64_t{base_layer} + layer_count > layers) {
        const uint32_t avail = layers - base_layer;
        if (view_dim == 4 || (view_dim == 5 && avail < 6)) {  // a cube needs 6 layers
            r.fit = RangeFit::Unfixable;
            return r;
        }
        r.layer_count = view_dim == 5 ? avail / 6 * 6 : avail;
        r.layers_clamped = true;
    }
    if (r.mips_clamped || r.layers_clamped) r.fit = RangeFit::Clamped;
    return r;
}

// One buffer binding of a dispatch (offset already includes any dynamic offset; size is explicit).
struct AliasBinding {
    uint64_t buffer = 0;  // identity of the buffer
    uint32_t group = 0, binding = 0;
    uint64_t offset = 0, size = 0;
    bool writable = false;
    bool never_written = false;  // declared read_write in layout, but shader never writes through it
};

struct AliasPlan {
    std::vector<size_t> copy;  // indexes of read-only (or never-written) bindings to bind through a cacheable copy
    std::vector<size_t> twin;  // indexes of writable bindings bound through a scratch copy that is merged back
    uint32_t unfixable = 0;    // overlapping pairs the plan cannot separate
};

inline bool ranges_overlap(const AliasBinding& a, const AliasBinding& b) {
    return a.offset < b.offset + b.size && b.offset < a.offset + a.size;
}

// Dawn rejects a dispatch whose writable storage binding shares a buffer with any read-only binding
// (even on disjoint byte ranges: WebGPU tracks buffer usage scopes for the whole buffer) or overlaps
// another writable binding of the same buffer.
//  - a read-only binding sharing a buffer with a writable one is bound through a copy of its range
//    (or, when the writer is much smaller, the writer runs on a scratch copy instead);
//  - a declared-writable binding that the shader never writes (`never_written`) overlapping another
//    writable binding or forced off a larger read-only binding uses a cacheable read-only copy
//    (`copy`, no copy2 / diff-merge) instead of a twin writer;
//  - of several overlapping writable bindings the first stays on the buffer and every later one that overlaps
//    a binding staying on the buffer is bound through a scratch copy whose changed words are merged back
//    after the dispatch (`twin`).
// A small writable range overlapping (or sharing a buffer with) a much larger read-only one: the writer is the
// cheap side to run on a scratch copy (copy2 + diff-merge = ~5-6x w_size vs copy1 = 2x ro_size, so w_size * 4 <=
// ro_size is strictly cheaper than copying the reader).
inline bool prefer_writer_twin(uint64_t ro_size, uint64_t w_size) {
    return ro_size >= 65536 && w_size != 0 && w_size <= ro_size / 4;
}

inline AliasPlan plan_alias_copies(const std::vector<AliasBinding>& v) {
    AliasPlan p;
    std::vector<bool> forced(v.size(), false);
    for (size_t i = 0; i < v.size(); ++i) {
        for (size_t j = i + 1; j < v.size(); ++j) {
            const AliasBinding &a = v[i], &b = v[j];
            if (a.buffer != b.buffer || a.writable == b.writable) continue;
            const size_t ro = a.writable ? j : i, w = a.writable ? i : j;
            if (prefer_writer_twin(v[ro].size, v[w].size)) forced[w] = true;
        }
    }
    // Prefer keeping actually-written bindings direct over `never_written` ones when two writable bindings
    // overlap, so the `never_written` side gets a cheap cacheable copy instead of an expensive twin merge.
    std::vector<size_t> w_order;
    w_order.reserve(v.size());
    for (size_t j = 0; j < v.size(); ++j) if (v[j].writable && !v[j].never_written) w_order.push_back(j);
    for (size_t j = 0; j < v.size(); ++j) if (v[j].writable && v[j].never_written) w_order.push_back(j);
    std::vector<size_t> direct;
    for (size_t j : w_order) {
        bool hit = forced[j];
        for (size_t d : direct)
            if (v[d].buffer == v[j].buffer && ranges_overlap(v[d], v[j])) hit = true;
        if (hit) {
            if (v[j].never_written) p.copy.push_back(j);
            else p.twin.push_back(j);
        } else {
            direct.push_back(j);
        }
    }
    // Only read-only bindings sharing a buffer with a writer that STAYS on the original buffer (`direct`)
    // need a read-only copy: if every writer on that buffer was moved onto scratch, no conflict remains.
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].writable) continue;
        for (size_t d : direct) {
            if (v[d].buffer == v[i].buffer) {
                p.copy.push_back(i);
                break;
            }
        }
    }
    std::sort(p.copy.begin(), p.copy.end());
    std::sort(p.twin.begin(), p.twin.end());
    return p;
}

// Several read-only bindings of one dispatch copied from the same buffer (the translator often binds a few SRVs of
// one big buffer next to the UAV that writes it): one copy can serve them all. All of them read the buffer as it is
// before the dispatch and none of them writes, so binding a sub-range of one copy gives every binding the same bytes
// as its own copy. A binding joins a copy when its range overlaps or touches the copy's (so the copy never spans a
// gap nobody reads), starts a multiple of `align` bytes after the copy, and has the same write-overlap class
// (when `overlaps_write` is given) so clean disjoint RO slices are never poisoned by write-overlapping ones.
struct SharedCopy {
    uint64_t buffer = 0, offset = 0, size = 0;  // the range copied
    std::vector<size_t> members;                // indexes into the bindings, in offset order
    std::vector<uint64_t> at;                   // each member's offset inside the copy (a multiple of align)
};

inline std::vector<SharedCopy> plan_shared_copies(const std::vector<AliasBinding>& v, const std::vector<size_t>& copy,
                                                  uint64_t align,
                                                  const std::vector<uint8_t>* overlaps_write = nullptr) {
    std::vector<size_t> order = copy;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (v[a].buffer != v[b].buffer) return v[a].buffer < v[b].buffer;
        if (v[a].offset != v[b].offset) return v[a].offset < v[b].offset;
        return a < b;
    });
    std::vector<SharedCopy> out;
    std::vector<uint8_t> out_dirty;
    if (align == 0) align = 1;
    for (size_t i : order) {
        const AliasBinding& b = v[i];
        const uint8_t dirty = (overlaps_write && i < overlaps_write->size()) ? (*overlaps_write)[i] : 0u;
        SharedCopy* hit = nullptr;
        for (size_t oi = 0; oi < out.size(); ++oi) {  // the open copies of this buffer (few per dispatch)
            SharedCopy& s = out[oi];
            if (s.buffer == b.buffer && out_dirty[oi] == dirty && b.offset >= s.offset &&
                b.offset <= s.offset + s.size && (b.offset - s.offset) % align == 0) {
                hit = &s;
                break;
            }
        }
        if (!hit) {
            out.push_back({b.buffer, b.offset, 0, {}, {}});
            out_dirty.push_back(dirty);
            hit = &out.back();
        }
        hit->members.push_back(i);
        hit->at.push_back(b.offset - hit->offset);
        hit->size = std::max(hit->size, b.offset + b.size - hit->offset);
    }
    return out;
}

// Per-binding flag: 1 when binding `i` overlaps any actually-written binding (`writable && !never_written`)
// on the same buffer. Feeding this into `plan_shared_copies` keeps clean disjoint RO slices separate from
// write-overlapping ones so the clean slices remain cacheable in `AliasScratchContentCache`.
inline std::vector<uint8_t> compute_alias_write_overlaps(const std::vector<AliasBinding>& v) {
    std::vector<uint8_t> out(v.size(), 0u);
    for (size_t i = 0; i < v.size(); ++i) {
        for (const AliasBinding& w : v) {
            if (!w.writable || w.never_written || w.buffer != v[i].buffer) continue;
            if (ranges_overlap(v[i], w)) {
                out[i] = 1u;
                break;
            }
        }
    }
    return out;
}

// Finds the conflicting writable range on `buffer` for a SharedCopy `[off, off + size)` (preferring an
// actually-written overlapping range, else the first writable range on `buffer`). Returns true if an
// actually-written binding overlaps `[off, off + size)`.
inline bool find_alias_writer_range(const std::vector<AliasBinding>& v, uint64_t buffer, uint64_t off, uint64_t size,
                                    uint64_t* rw_off, uint64_t* rw_size) noexcept {
    bool overlap = false;
    bool have_any = false;
    uint64_t first_off = 0, first_size = 0;
    for (const AliasBinding& ab : v) {
        if (!ab.writable || ab.buffer != buffer) continue;
        if (!have_any) {
            first_off = ab.offset;
            first_size = ab.size;
            have_any = true;
        }
        if (!ab.never_written && ab.offset < off + size && off < ab.offset + ab.size) {
            if (rw_off) *rw_off = ab.offset;
            if (rw_size) *rw_size = ab.size;
            overlap = true;
            break;
        }
    }
    if (!overlap) {
        if (rw_off) *rw_off = first_off;
        if (rw_size) *rw_size = first_size;
    }
    return overlap;
}

// One texture binding of a dispatch (a subresource range of a texture, used as sampled / read-only storage
// or as a writable storage texture).
struct AliasTexBinding {
    uint64_t texture = 0;
    uint32_t group = 0, binding = 0;
    uint32_t base_mip = 0, mip_count = 1, base_layer = 0, layer_count = 1;
    bool writable = false;
    bool never_written = false;  // declared writable in layout, but shader only calls textureLoad/textureDimensions
};

struct TexAliasPlan {
    std::vector<size_t> copy;  // non-writable (or never-written) bindings to bind through a read-only twin texture
    std::vector<size_t> twin;  // later overlapping writable bindings to bind through a writable twin + diff-merge back
    uint32_t unfixable = 0;
};

inline bool tex_ranges_overlap(const AliasTexBinding& a, const AliasTexBinding& b) {
    return a.texture == b.texture && a.base_mip < b.base_mip + b.mip_count && b.base_mip < a.base_mip + a.mip_count &&
           a.base_layer < b.base_layer + b.layer_count && b.base_layer < a.base_layer + a.layer_count;
}

inline TexAliasPlan plan_texture_alias(const std::vector<AliasTexBinding>& v) {
    TexAliasPlan p;
    std::vector<bool> in_copy(v.size(), false);
    auto mark_copy = [&](size_t idx) {
        if (!in_copy[idx]) {
            in_copy[idx] = true;
            p.copy.push_back(idx);
        }
    };
    for (size_t i = 0; i < v.size(); ++i) {
        for (size_t j = i + 1; j < v.size(); ++j) {
            const AliasTexBinding &a = v[i], &b = v[j];
            if ((!a.writable && !b.writable) || !tex_ranges_overlap(a, b)) continue;
            if (!a.writable || !b.writable) {
                mark_copy(a.writable ? j : i);
                continue;
            }
            // Both bindings are declared writable storage textures overlapping the same subresource:
            // if either never writes (textureLoad-only), give it a cheap read-only twin copy.
            if (a.never_written && !b.never_written) mark_copy(i);
            else if (!a.never_written && b.never_written) mark_copy(j);
            else if (a.never_written && b.never_written && !in_copy[i]) mark_copy(j);
        }
    }
    // Remaining overlapping writable bindings: the first stays on the texture and every later
    // overlapping writer runs on a writable twin whose changed texels are merged back after dispatch.
    std::vector<bool> stays_on_src(v.size(), false);
    for (size_t i = 0; i < v.size(); ++i) {
        if (!v[i].writable || in_copy[i]) continue;
        bool overlaps_kept = false;
        for (size_t k = 0; k < i; ++k) {
            if (stays_on_src[k] && tex_ranges_overlap(v[i], v[k])) {
                overlaps_kept = true;
                break;
            }
        }
        if (overlaps_kept) p.twin.push_back(i);
        else stays_on_src[i] = true;
    }
    std::sort(p.copy.begin(), p.copy.end());
    std::sort(p.twin.begin(), p.twin.end());
    return p;
}

}  // namespace playgta6::gpu::native_exec
