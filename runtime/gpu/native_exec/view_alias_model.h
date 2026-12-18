// Two binding-validity rules Dawn enforces on a bind group / dispatch, as pure models (no GPU):
//  1. A texture view bound to a layout entry must have the entry's viewDimension (2d / 2d-array / cube /
//     cube-array); the title's view of a cube-array BC texture meets 2d entries.
//  2. A writable storage buffer binding must not overlap any other binding of the same buffer in one
//     dispatch (same or different bind group); the read-only side is bound through a copy instead.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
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

// =================================================================================================
// Zero-copy same-range alias-merged compute pipeline specialization (Wave 13)
// =================================================================================================
// When a compute shader binds the EXACT SAME `(buffer, offset, size)` both as a direct `read_write`
// storage buffer (e.g. `uav_buf0_`) and as one or more `read` (or duplicate `read_write`) storage
// buffers of the identical WGSL element type (e.g. `sbuf0_ : array<u32>` aliasing a 24 MiB arena),
// Dawn forbids binding the same WGPUBuffer twice in one dispatch, which otherwise forces a full
// 24 MiB GPU copy on every single dispatch (~20+ GiB/frame). On real RDNA2 hardware both descriptors
// address the exact same physical memory simultaneously with no pre-dispatch copy; specializing a
// cached compute pipeline variant that redirects `sbuf0_` to `uav_buf0_` and binds a 256 B dummy to
// the unused slot eliminates 100% of the copy bytes while matching hardware semantics exactly.

struct AliasMergeCandidate {
    size_t binding_index = 0;            // index into `AliasBinding` vector (from plan.copy or plan.twin)
    uint32_t src_group = 0;
    uint32_t src_binding = 0;
    bool from_twin = false;              // true = from plan.twin (writable), false = from plan.copy
    // Candidate direct writable bindings on the exact same `(buffer, offset, size)`:
    // storing all candidates lets the WGSL rewriter match exact element type (e.g. `array<u32>`
    // matching `array<u32>` instead of `array<atomic<u32>>`).
    std::vector<std::pair<uint32_t, uint32_t>> dst_candidates;
};

inline std::vector<AliasMergeCandidate> plan_alias_merge_candidates(const std::vector<AliasBinding>& v,
                                                                    const AliasPlan& plan) {
    std::vector<AliasMergeCandidate> out;
    if (plan.copy.empty() && plan.twin.empty()) return out;
    std::vector<uint8_t> not_direct(v.size(), 0u);
    for (size_t c : plan.copy) if (c < v.size()) not_direct[c] = 1u;
    for (size_t t : plan.twin) if (t < v.size()) not_direct[t] = 1u;
    std::vector<size_t> direct;
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].writable && !not_direct[i]) direct.push_back(i);
    }
    if (direct.empty()) return out;
    auto consider = [&](size_t idx, bool from_twin) {
        if (idx >= v.size() || v[idx].buffer == 0 || v[idx].size == 0) return;
        const AliasBinding& s = v[idx];
        AliasMergeCandidate cand;
        cand.binding_index = idx;
        cand.src_group = s.group;
        cand.src_binding = s.binding;
        cand.from_twin = from_twin;
        for (size_t d : direct) {
            const AliasBinding& w = v[d];
            if (w.buffer == s.buffer && w.offset == s.offset && w.size == s.size &&
                !(w.group == s.group && w.binding == s.binding)) {
                cand.dst_candidates.emplace_back(w.group, w.binding);
            }
        }
        if (!cand.dst_candidates.empty()) {
            std::sort(cand.dst_candidates.begin(), cand.dst_candidates.end());
            cand.dst_candidates.erase(std::unique(cand.dst_candidates.begin(), cand.dst_candidates.end()),
                                      cand.dst_candidates.end());
            out.push_back(std::move(cand));
        }
    };
    for (size_t c : plan.copy) consider(c, false);
    for (size_t t : plan.twin) consider(t, true);
    std::sort(out.begin(), out.end(), [](const AliasMergeCandidate& a, const AliasMergeCandidate& b) {
        if (a.src_group != b.src_group) return a.src_group < b.src_group;
        return a.src_binding < b.src_binding;
    });
    return out;
}

struct WgslAliasRewriteResult {
    bool ok = false;
    std::string wgsl;
    std::string entry_point;
    // Indices into the input `candidates` vector that were safely merged into a direct writable binding.
    std::vector<size_t> merged_candidates;
};

namespace detail {

enum class WgslTokKind : uint8_t { Ident, Number, Symbol };

struct WgslTok {
    WgslTokKind kind = WgslTokKind::Symbol;
    size_t start = 0;
    size_t end = 0;
};

inline bool wgsl_ident_start(unsigned char c) noexcept {
    return std::isalpha(c) != 0 || c == '_';
}

inline bool wgsl_ident_cont(unsigned char c) noexcept {
    return std::isalnum(c) != 0 || c == '_';
}

inline std::vector<WgslTok> tokenize_wgsl(std::string_view s) {
    std::vector<WgslTok> toks;
    toks.reserve(s.size() / 4 + 16);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isspace(c)) {
            ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '/') {
            i += 2;
            while (i < n && s[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '*') {
            i += 2;
            uint32_t depth = 1;
            while (i < n && depth > 0) {
                if (i + 1 < n && s[i] == '/' && s[i + 1] == '*') {
                    ++depth;
                    i += 2;
                } else if (i + 1 < n && s[i] == '*' && s[i + 1] == '/') {
                    --depth;
                    i += 2;
                } else {
                    ++i;
                }
            }
            continue;
        }
        if (wgsl_ident_start(c)) {
            const size_t st = i++;
            while (i < n && wgsl_ident_cont(static_cast<unsigned char>(s[i]))) ++i;
            toks.push_back({WgslTokKind::Ident, st, i});
            continue;
        }
        if (std::isdigit(c)) {
            const size_t st = i++;
            while (i < n && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_')) ++i;
            toks.push_back({WgslTokKind::Number, st, i});
            continue;
        }
        toks.push_back({WgslTokKind::Symbol, i, i + 1});
        ++i;
    }
    return toks;
}

inline bool parse_u32_literal(std::string_view sv, uint32_t* out) noexcept {
    if (sv.empty()) return false;
    if (sv.back() == 'u' || sv.back() == 'i' || sv.back() == 'U' || sv.back() == 'I') sv.remove_suffix(1);
    if (sv.empty()) return false;
    uint64_t v = 0;
    if (sv.size() > 2 && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X')) {
        sv.remove_prefix(2);
        if (sv.empty()) return false;
        for (char ch : sv) {
            uint32_t d = 0;
            if (ch >= '0' && ch <= '9') d = static_cast<uint32_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') d = 10u + static_cast<uint32_t>(ch - 'a');
            else if (ch >= 'A' && ch <= 'F') d = 10u + static_cast<uint32_t>(ch - 'A');
            else return false;
            v = (v << 4) | d;
            if (v > 0xFFFFFFFFull) return false;
        }
    } else {
        for (char ch : sv) {
            if (ch < '0' || ch > '9') return false;
            v = v * 10u + static_cast<uint64_t>(ch - '0');
            if (v > 0xFFFFFFFFull) return false;
        }
    }
    *out = static_cast<uint32_t>(v);
    return true;
}

struct StorageVarDecl {
    uint32_t group = 0;
    uint32_t binding = 0;
    bool is_read_write = false;
    std::string name;
    std::string norm_type;
    size_t decl_start = 0;
    size_t decl_end = 0;
    size_t name_tok_idx = 0;
};

inline bool is_plain_to_atomic_array_match(std::string_view src_norm, std::string_view dst_norm) noexcept {
    return (src_norm == "array<u32>" && dst_norm == "array<atomic<u32>>") ||
           (src_norm == "array<i32>" && dst_norm == "array<atomic<i32>>");
}

}  // namespace detail

// Rewrites module-scope WGSL storage buffer aliases so each safe candidate in `candidates` reads/writes
// directly through a compatible `read_write` storage buffer bound to the exact same byte range.
// Strict safety invariants:
//  - exact normalized WGSL type match (`array<u32>` == `array<u32>`), preferred over atomic fallback;
//  - OR read-only or read_write `array<u32>` / `array<i32>` merged into `read_write`
//    `array<atomic<u32>>` / `array<atomic<i32>>` by rewriting `arrayLength(&src)` -> `arrayLength(&dst)`,
//    indexed reads `src[<balanced-expr>]` -> `atomicLoad(&dst[<balanced-expr>])`, and (for `read_write`
//    sources only) standalone plain assignments `src[<balanced-expr>] = <rhs>;` ->
//    `atomicStore(&dst[<balanced-expr>], <rhs>);` (safely rejecting compound ops `+=`, `<<=`, `++`,
//    `&src[idx]`, and any other syntactic use);
//  - destination must be `var<storage, read_write>`;
//  - no lexical shadowing of `src` or `dst` names anywhere in the module;
//  - `src` is never passed by pointer `&src` except inside `arrayLength(&src)`;
//  - member accesses `.src` are never rewritten.
inline WgslAliasRewriteResult rewrite_wgsl_alias_merge(std::string_view src,
                                                       const std::vector<AliasMergeCandidate>& candidates) {
    WgslAliasRewriteResult res;
    if (src.empty() || candidates.empty()) return res;
    const std::vector<detail::WgslTok> toks = detail::tokenize_wgsl(src);
    const size_t nt = toks.size();
    auto tok_sv = [&](size_t i) -> std::string_view { return src.substr(toks[i].start, toks[i].end - toks[i].start); };
    auto tok_is = [&](size_t i, std::string_view lit) -> bool { return i < nt && tok_sv(i) == lit; };

    std::unordered_map<uint64_t, detail::StorageVarDecl> decls;
    auto gb_key = [](uint32_t g, uint32_t b) -> uint64_t { return (uint64_t{g} << 32) | b; };

    int brace_depth = 0;
    size_t i = 0;
    while (i < nt) {
        const std::string_view sv = tok_sv(i);
        if (sv == "{") { ++brace_depth; ++i; continue; }
        if (sv == "}") { if (brace_depth > 0) --brace_depth; ++i; continue; }
        if (brace_depth != 0 || sv != "@") { ++i; continue; }

        // Parse a sequence of top-level attributes starting at `i`.
        const size_t attr_start_byte = toks[i].start;
        bool has_group = false, has_binding = false, has_compute = false;
        uint32_t g_val = 0, b_val = 0;
        size_t j = i;
        while (j < nt && tok_is(j, "@")) {
            ++j;
            if (j >= nt || toks[j].kind != detail::WgslTokKind::Ident) break;
            const std::string_view aname = tok_sv(j++);
            if (aname == "compute") has_compute = true;
            if (j < nt && tok_is(j, "(")) {
                size_t p = j + 1;
                int pd = 1;
                if ((aname == "group" || aname == "binding") && p < nt && toks[p].kind == detail::WgslTokKind::Number) {
                    uint32_t num = 0;
                    if (detail::parse_u32_literal(tok_sv(p), &num)) {
                        if (aname == "group") { has_group = true; g_val = num; }
                        else { has_binding = true; b_val = num; }
                    }
                }
                while (p < nt && pd > 0) {
                    if (tok_is(p, "(")) ++pd;
                    else if (tok_is(p, ")")) --pd;
                    ++p;
                }
                j = p;
            }
        }
        if (has_compute && j < nt && tok_is(j, "fn") && j + 1 < nt && toks[j + 1].kind == detail::WgslTokKind::Ident) {
            if (res.entry_point.empty()) res.entry_point = std::string(tok_sv(j + 1));
            i = j + 2;
            continue;
        }
        if (has_group && has_binding && j < nt && tok_is(j, "var") && j + 1 < nt && tok_is(j + 1, "<")) {
            size_t k = j + 2;
            bool is_storage = false, is_rw = false;
            int ad = 1;
            while (k < nt && ad > 0) {
                if (tok_is(k, "<")) ++ad;
                else if (tok_is(k, ">")) --ad;
                else if (ad == 1 && tok_is(k, "storage")) is_storage = true;
                else if (ad == 1 && tok_is(k, "read_write")) is_rw = true;
                ++k;
            }
            if (is_storage && k + 2 < nt && toks[k].kind == detail::WgslTokKind::Ident && tok_is(k + 1, ":")) {
                const size_t name_idx = k;
                std::string name(tok_sv(k));
                size_t t = k + 2;
                std::string norm_type;
                while (t < nt && !tok_is(t, ";")) {
                    norm_type.append(tok_sv(t));
                    ++t;
                }
                if (t < nt && tok_is(t, ";") && !norm_type.empty()) {
                    detail::StorageVarDecl d;
                    d.group = g_val;
                    d.binding = b_val;
                    d.is_read_write = is_rw;
                    d.name = std::move(name);
                    d.norm_type = std::move(norm_type);
                    d.decl_start = attr_start_byte;
                    d.decl_end = toks[t].end;
                    d.name_tok_idx = name_idx;
                    decls[gb_key(g_val, b_val)] = std::move(d);
                    i = t + 1;
                    continue;
                }
            }
        }
        i = std::max(i + 1, j);
    }

    if (res.entry_point.empty() || decls.empty()) return res;

    // Match each candidate to a compatible `read_write` destination declaration.
    struct ActiveMerge {
        size_t cand_idx = 0;
        const detail::StorageVarDecl* src_decl = nullptr;
        const detail::StorageVarDecl* dst_decl = nullptr;
        bool atomic_access = false;
        bool allow_atomic_store = false;
    };
    struct RenameTarget {
        std::string dst;
        bool atomic_access = false;
        bool allow_atomic_store = false;
    };
    std::unordered_set<uint64_t> cand_src_keys;
    cand_src_keys.reserve(candidates.size());
    for (const AliasMergeCandidate& c : candidates) cand_src_keys.insert(gb_key(c.src_group, c.src_binding));

    std::vector<ActiveMerge> active;
    std::unordered_set<uint64_t> used_as_dst;
    std::unordered_map<std::string, RenameTarget> rename_map;
    std::unordered_set<std::string> ro_rename_names;
    std::unordered_set<std::string> protected_names;
    std::unordered_set<size_t> decl_name_toks;
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
        const AliasMergeCandidate& c = candidates[ci];
        const auto sit = decls.find(gb_key(c.src_group, c.src_binding));
        if (sit == decls.end()) continue;
        const detail::StorageVarDecl& sd = sit->second;
        if (c.from_twin && !sd.is_read_write) continue;
        const detail::StorageVarDecl* chosen = nullptr;
        bool chosen_atomic = false;
        // Prefer exact normalized type match first (cheaper plain load/store than atomicLoad/atomicStore).
        for (const auto& [dg, db] : c.dst_candidates) {
            const uint64_t dk = gb_key(dg, db);
            if (cand_src_keys.count(dk)) continue;
            const auto dit = decls.find(dk);
            if (dit == decls.end()) continue;
            const detail::StorageVarDecl& dd = dit->second;
            if (!dd.is_read_write || dd.name == sd.name || dd.norm_type != sd.norm_type) continue;
            chosen = &dd;
            break;
        }
        // Fallback for both read-only and read_write `array<u32|i32>` -> `read_write` `array<atomic<u32|i32>>`.
        if (!chosen) {
            for (const auto& [dg, db] : c.dst_candidates) {
                const uint64_t dk = gb_key(dg, db);
                if (cand_src_keys.count(dk)) continue;
                const auto dit = decls.find(dk);
                if (dit == decls.end()) continue;
                const detail::StorageVarDecl& dd = dit->second;
                if (!dd.is_read_write || dd.name == sd.name) continue;
                if (!detail::is_plain_to_atomic_array_match(sd.norm_type, dd.norm_type)) continue;
                chosen = &dd;
                chosen_atomic = true;
                break;
            }
        }
        if (!chosen) continue;
        if (rename_map.count(sd.name)) continue;
        const bool allow_store = chosen_atomic && sd.is_read_write;
        active.push_back({ci, &sd, chosen, chosen_atomic, allow_store});
        used_as_dst.insert(gb_key(chosen->group, chosen->binding));
        rename_map.emplace(sd.name, RenameTarget{chosen->name, chosen_atomic, allow_store});
        if (!sd.is_read_write) ro_rename_names.insert(sd.name);
        protected_names.insert(sd.name);
        protected_names.insert(chosen->name);
        decl_name_toks.insert(sd.name_tok_idx);
        decl_name_toks.insert(chosen->name_tok_idx);
    }
    if (active.empty()) return res;
    // Never merge a declaration that is also a destination.
    for (const ActiveMerge& m : active) {
        if (used_as_dst.count(gb_key(m.src_decl->group, m.src_decl->binding))) return res;
    }

    auto is_unary_amp = [&](size_t amp_idx) -> bool {
        if (amp_idx == 0) return true;
        const detail::WgslTok& prev = toks[amp_idx - 1];
        if (prev.kind == detail::WgslTokKind::Number) return false;
        const std::string_view psv = tok_sv(amp_idx - 1);
        if (prev.kind == detail::WgslTokKind::Ident) return psv == "return";
        return psv != ")" && psv != "]";
    };
    auto is_array_length_arg = [&](size_t ident_idx) -> bool {
        if (ident_idx == 0 || !tok_is(ident_idx - 1, "&")) return false;
        size_t lp = ident_idx - 1;
        size_t rp = ident_idx + 1;
        while (lp > 0 && rp < nt && tok_is(lp - 1, "(") && tok_is(rp, ")")) {
            --lp;
            ++rp;
        }
        return lp > 0 && tok_is(lp - 1, "arrayLength");
    };
    auto find_matching_bracket = [&](size_t open_idx) -> size_t {
        if (open_idx >= nt || !tok_is(open_idx, "[")) return nt;
        size_t cur = open_idx + 1;
        int bd = 1;
        while (cur < nt && bd > 0) {
            if (tok_is(cur, "[")) ++bd;
            else if (tok_is(cur, "]")) --bd;
            if (bd == 0) return cur;
            ++cur;
        }
        return nt;
    };
    auto is_plain_assign_after = [&](size_t close_idx) -> bool {
        return close_idx + 1 < nt && tok_is(close_idx + 1, "=") && !(close_idx + 2 < nt && tok_is(close_idx + 2, "="));
    };
    auto is_unsupported_mutator_after = [&](size_t close_idx) -> bool {
        if (close_idx + 1 >= nt) return false;
        const std::string_view t1 = tok_sv(close_idx + 1);
        if (t1 == ".") return true;
        if (close_idx + 2 < nt) {
            const std::string_view t2 = tok_sv(close_idx + 2);
            if (t2 == "=" && (t1 == "+" || t1 == "-" || t1 == "*" || t1 == "/" || t1 == "%" || t1 == "&" ||
                              t1 == "|" || t1 == "^")) {
                return true;
            }
            if ((t1 == "+" && t2 == "+") || (t1 == "-" && t2 == "-")) return true;
        }
        if (close_idx + 3 < nt && tok_is(close_idx + 3, "=")) {
            const std::string_view t2 = tok_sv(close_idx + 2);
            if ((t1 == "<" && t2 == "<") || (t1 == ">" && t2 == ">")) return true;
        }
        return false;
    };
    auto find_assign_stmt_semi = [&](size_t rhs_start) -> size_t {
        size_t cur = rhs_start;
        int pd = 0, bd = 0, cd = 0;
        while (cur < nt) {
            const std::string_view s = tok_sv(cur);
            if (pd == 0 && bd == 0 && cd == 0) {
                if (s == ";") return cur > rhs_start ? cur : nt;
                if (s == "{" || s == "}" || s == ")" || s == "]") return nt;
                if (s == "=") {
                    const bool prev_cmp =
                        cur > rhs_start && (tok_is(cur - 1, "=") || tok_is(cur - 1, "!") || tok_is(cur - 1, "<") ||
                                            tok_is(cur - 1, ">"));
                    const bool next_eq = cur + 1 < nt && tok_is(cur + 1, "=");
                    if (!prev_cmp && !next_eq) return nt;
                }
            }
            if (s == "(") ++pd;
            else if (s == ")") { if (--pd < 0) return nt; }
            else if (s == "[") ++bd;
            else if (s == "]") { if (--bd < 0) return nt; }
            else if (s == "{") ++cd;
            else if (s == "}") { if (--cd < 0) return nt; }
            ++cur;
        }
        return nt;
    };

    // Shadowing, address-of, and atomic-load/atomic-store syntax safety pass across all tokens.
    int paren_depth = 0;
    bool in_fn_params = false;
    bool in_struct_body = false;
    int struct_brace_depth = 0;
    std::unordered_set<size_t> struct_field_toks;
    std::unordered_map<size_t, std::pair<size_t, size_t>> atomic_stores;  // ident_tok -> {close_bracket_tok, semi_tok}
    for (size_t t = 0; t < nt; ++t) {
        const std::string_view sv = tok_sv(t);
        if (tok_is(t, "fn")) {
            // Find opening `(` of parameter list.
            if (t + 2 < nt && tok_is(t + 2, "(")) {
                in_fn_params = true;
                paren_depth = 0;
            }
        } else if (tok_is(t, "struct") && t + 2 < nt && tok_is(t + 2, "{")) {
            in_struct_body = true;
            struct_brace_depth = 0;
        }
        if (in_struct_body) {
            if (sv == "{") ++struct_brace_depth;
            else if (sv == "}") {
                if (struct_brace_depth > 0) --struct_brace_depth;
                if (struct_brace_depth == 0) in_struct_body = false;
            }
        }
        if (sv == "(") { ++paren_depth; }
        else if (sv == ")") {
            if (paren_depth > 0) --paren_depth;
            if (in_fn_params && paren_depth == 0) in_fn_params = false;
        }
        if (toks[t].kind != detail::WgslTokKind::Ident) continue;
        const std::string id(sv);
        if (!protected_names.count(id)) continue;
        if (decl_name_toks.count(t)) continue;
        if (t > 0 && tok_is(t - 1, ".")) continue;  // struct/vector member access, not storage var
        if (in_struct_body && struct_brace_depth == 1 && t + 1 < nt && tok_is(t + 1, ":")) {
            struct_field_toks.insert(t);
            continue;  // struct member declaration, not a storage variable use
        }
        // Reject shadowing by another declaration.
        if (t > 0) {
            const std::string_view prev = tok_sv(t - 1);
            if (prev == "let" || prev == "var" || prev == "const" || prev == "override" || prev == "fn" ||
                prev == "struct" || prev == "alias") {
                return res;
            }
            // Reject `var<...> name` local declarations.
            if (prev == ">") {
                size_t back = t - 1;
                int ad = 1;
                while (back > 0 && ad > 0) {
                    --back;
                    if (tok_is(back, ">")) ++ad;
                    else if (tok_is(back, "<")) --ad;
                }
                if (back > 0 && tok_is(back - 1, "var")) return res;
            }
        }
        // Reject function parameter shadowing: `name :` (with or without leading `@attr(...)`) inside fn param list.
        if (in_fn_params && paren_depth == 1 && t + 1 < nt && tok_is(t + 1, ":")) {
            return res;
        }
        const bool unary_amp = t > 0 && tok_is(t - 1, "&") && is_unary_amp(t - 1);
        const auto rit = rename_map.find(id);
        const bool guard_amp = ro_rename_names.count(id) != 0 || (rit != rename_map.end() && rit->second.atomic_access);
        // Reject `&src_name` (or `&(src_name...)`) for read-only -> read_write or atomic-mapped merges
        // outside `arrayLength((&src_name))` to prevent pointer type/access mismatches.
        if (guard_amp) {
            if (unary_amp) {
                if (!is_array_length_arg(t)) return res;
            } else if (t > 0 && tok_is(t - 1, "(")) {
                size_t lp = t;
                while (lp > 0 && tok_is(lp - 1, "(")) --lp;
                if (lp > 0 && tok_is(lp - 1, "&") && is_unary_amp(lp - 1)) return res;
            }
        }
        // For atomic-mapped merges (`array<u32|i32>` -> `array<atomic<u32|i32>>`), every use of `src`
        // MUST be `arrayLength(&src)`, an indexed read `src[<balanced-expr>]`, or (for `read_write`
        // sources) a standalone plain assignment statement `src[<balanced-expr>] = <rhs>;`.
        if (rit != rename_map.end() && rit->second.atomic_access && !unary_amp) {
            if (t + 1 >= nt || !tok_is(t + 1, "[")) return res;
            const size_t close = find_matching_bracket(t + 1);
            if (close >= nt || close == t + 2) return res;
            if (is_unsupported_mutator_after(close)) return res;
            if (is_plain_assign_after(close)) {
                if (!rit->second.allow_atomic_store) return res;
                if (t == 0 || !(tok_is(t - 1, ";") || tok_is(t - 1, "{") || tok_is(t - 1, "}"))) return res;
                const size_t semi = find_assign_stmt_semi(close + 2);
                if (semi >= nt) return res;
                atomic_stores.emplace(t, std::make_pair(close, semi));
            }
        }
    }

    // Collect sorted non-overlapping byte replacements: removed src decls + identifier / atomicLoad / atomicStore rewrites.
    struct Edit {
        size_t start = 0;
        size_t end = 0;
        std::string repl;
    };
    std::vector<Edit> edits;
    edits.reserve(active.size() * 8);
    std::vector<std::pair<size_t, size_t>> removed_spans;
    for (const ActiveMerge& m : active) {
        edits.push_back({m.src_decl->decl_start, m.src_decl->decl_end, "/* pg6 alias-merged */"});
        removed_spans.emplace_back(m.src_decl->decl_start, m.src_decl->decl_end);
        res.merged_candidates.push_back(m.cand_idx);
    }
    auto in_removed = [&](size_t pos) {
        for (const auto& [s, e] : removed_spans) if (pos >= s && pos < e) return true;
        return false;
    };
    for (size_t t = 0; t < nt; ++t) {
        if (toks[t].kind != detail::WgslTokKind::Ident) continue;
        if (in_removed(toks[t].start)) continue;
        if (struct_field_toks.count(t)) continue;
        if (t > 0 && tok_is(t - 1, ".")) continue;  // never rewrite struct/vector member accesses
        const auto rit = rename_map.find(std::string(tok_sv(t)));
        if (rit == rename_map.end()) continue;
        const bool unary_amp = t > 0 && tok_is(t - 1, "&") && is_unary_amp(t - 1);
        if (!rit->second.atomic_access || unary_amp) {
            edits.push_back({toks[t].start, toks[t].end, rit->second.dst});
        } else if (auto sit = atomic_stores.find(t); sit != atomic_stores.end()) {
            const size_t close = sit->second.first;
            const size_t semi = sit->second.second;
            edits.push_back({toks[t].start, toks[t].end, "atomicStore(&" + rit->second.dst});
            edits.push_back({toks[close].end, toks[close + 1].end, ", "});
            edits.push_back({toks[semi].start, toks[semi].start, ")"});
        } else {
            const size_t close = find_matching_bracket(t + 1);
            if (close >= nt) return WgslAliasRewriteResult{};
            edits.push_back({toks[t].start, toks[t].end, "atomicLoad(&" + rit->second.dst});
            edits.push_back({toks[close].end, toks[close].end, ")"});
        }
    }
    std::stable_sort(edits.begin(), edits.end(), [](const Edit& a, const Edit& b) {
        return a.start != b.start ? a.start < b.start : a.end < b.end;
    });
    res.wgsl.reserve(src.size() + edits.size() * 16 + 64);
    size_t cursor = 0;
    for (const Edit& ed : edits) {
        if (ed.start < cursor) return WgslAliasRewriteResult{};
        res.wgsl.append(src.data() + cursor, ed.start - cursor);
        res.wgsl.append(ed.repl);
        cursor = ed.end;
    }
    res.wgsl.append(src.data() + cursor, src.size() - cursor);
    res.ok = true;
    return res;
}

}  // namespace playgta6::gpu::native_exec
