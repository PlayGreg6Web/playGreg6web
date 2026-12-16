#pragma once

// Lossless Xbox DI_PT_RECTLIST (topology 17) CPU vertex expansion for both non-indexed
// (DrawInstanced) and indexed (DrawIndexedInstanced / ExecuteIndirect DrawIndexed) draws.
// Each rectangle's 3 input vertices (v0, v1, v2) expand to 2 triangles (v0, v1, v2, v2, v3, v0)
// where the implied 4th corner is v3 = v0 + v2 - v1 for every per-vertex input attribute.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace playgta6::gpu::rect_list {

enum class RectComp : uint8_t { F32, F16, Unorm8, Snorm8, Unorm16, Snorm16, U32, S32 };

struct RectFormat {
    RectComp comp = RectComp::F32;
    uint32_t count = 0;
};

inline bool rect_format(uint32_t dxgi, RectFormat* out) noexcept {
    switch (dxgi) {
        case 2: *out = {RectComp::F32, 4}; return true;   // R32G32B32A32_FLOAT
        case 6: *out = {RectComp::F32, 3}; return true;   // R32G32B32_FLOAT
        case 16: *out = {RectComp::F32, 2}; return true;  // R32G32_FLOAT
        case 41: *out = {RectComp::F32, 1}; return true;  // R32_FLOAT
        case 10: *out = {RectComp::F16, 4}; return true;  // R16G16B16A16_FLOAT
        case 34: *out = {RectComp::F16, 2}; return true;  // R16G16_FLOAT
        case 54: *out = {RectComp::F16, 1}; return true;  // R16_FLOAT
        case 28: case 87: case 88: *out = {RectComp::Unorm8, 4}; return true;  // R8G8B8A8 / B8G8R8A8 / B8G8R8X8_UNORM
        case 49: *out = {RectComp::Unorm8, 2}; return true;  // R8G8_UNORM
        case 61: *out = {RectComp::Unorm8, 1}; return true;  // R8_UNORM
        case 31: *out = {RectComp::Snorm8, 4}; return true;  // R8G8B8A8_SNORM
        case 51: *out = {RectComp::Snorm8, 2}; return true;  // R8G8_SNORM
        case 11: *out = {RectComp::Unorm16, 4}; return true;  // R16G16B16A16_UNORM
        case 35: *out = {RectComp::Unorm16, 2}; return true;  // R16G16_UNORM
        case 13: *out = {RectComp::Snorm16, 4}; return true;  // R16G16B16A16_SNORM
        case 37: *out = {RectComp::Snorm16, 2}; return true;  // R16G16_SNORM
        case 3: *out = {RectComp::U32, 4}; return true;   // R32G32B32A32_UINT
        case 7: *out = {RectComp::U32, 3}; return true;
        case 17: *out = {RectComp::U32, 2}; return true;
        case 42: *out = {RectComp::U32, 1}; return true;
        case 4: *out = {RectComp::S32, 4}; return true;   // R32G32B32A32_SINT
        case 8: *out = {RectComp::S32, 3}; return true;
        case 18: *out = {RectComp::S32, 2}; return true;
        case 43: *out = {RectComp::S32, 1}; return true;
        default: return false;
    }
}

inline uint32_t rect_comp_bytes(RectComp c) noexcept {
    switch (c) {
        case RectComp::F32: case RectComp::U32: case RectComp::S32: return 4;
        case RectComp::F16: case RectComp::Unorm16: case RectComp::Snorm16: return 2;
        default: return 1;
    }
}

inline float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    float v;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(man), -24);
    } else if (exp == 31) {
        v = man != 0 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        v = std::ldexp(static_cast<float>(man | 0x400), static_cast<int>(exp) - 25);
    }
    return sign ? -v : v;
}

inline uint16_t float_to_half(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFF;
    if (((x >> 23) & 0xFF) == 0xFF) {
        return sign | 0x7C00 | (man != 0 ? 0x200 : 0);
    }
    if (exp >= 31) {
        return sign | 0x7C00;
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        man |= 0x800000;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t m = man >> shift;
        if ((man >> (shift - 1)) & 1) {
            ++m;
        }
        return sign | static_cast<uint16_t>(m);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    if (man & 0x1000) {
        ++h;
    }
    return sign | static_cast<uint16_t>(h);
}

// One component of the implied corner: d = a + c - b.
inline void rect_corner_component(RectComp k, const uint8_t* a, const uint8_t* b, const uint8_t* c, uint8_t* d) noexcept {
    auto rd = [](const uint8_t* p, auto t) {
        decltype(t) v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    switch (k) {
        case RectComp::F32: {
            const float v = rd(a, 0.0f) + rd(c, 0.0f) - rd(b, 0.0f);
            std::memcpy(d, &v, 4);
            break;
        }
        case RectComp::F16: {
            const uint16_t v = float_to_half(half_to_float(rd(a, uint16_t{})) + half_to_float(rd(c, uint16_t{})) -
                                             half_to_float(rd(b, uint16_t{})));
            std::memcpy(d, &v, 2);
            break;
        }
        case RectComp::Unorm8: {
            const int v = int{*a} + int{*c} - int{*b};
            *d = static_cast<uint8_t>(std::clamp(v, 0, 255));
            break;
        }
        case RectComp::Snorm8: {
            const int v = int{static_cast<int8_t>(*a)} + int{static_cast<int8_t>(*c)} - int{static_cast<int8_t>(*b)};
            *d = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(v, -127, 127)));
            break;
        }
        case RectComp::Unorm16: {
            const int v = int{rd(a, uint16_t{})} + int{rd(c, uint16_t{})} - int{rd(b, uint16_t{})};
            const uint16_t o = static_cast<uint16_t>(std::clamp(v, 0, 65535));
            std::memcpy(d, &o, 2);
            break;
        }
        case RectComp::Snorm16: {
            const int v = int{rd(a, int16_t{})} + int{rd(c, int16_t{})} - int{rd(b, int16_t{})};
            const int16_t o = static_cast<int16_t>(std::clamp(v, -32767, 32767));
            std::memcpy(d, &o, 2);
            break;
        }
        case RectComp::U32:
        case RectComp::S32: {
            const uint32_t v = rd(a, uint32_t{}) + rd(c, uint32_t{}) - rd(b, uint32_t{});
            std::memcpy(d, &v, 4);
            break;
        }
    }
}

inline void emit_expanded_rect(const uint8_t* v0, const uint8_t* v1, const uint8_t* v2, uint32_t stride,
                               const std::vector<std::pair<uint32_t, uint32_t>>& elements, uint8_t* v3_ptr,
                               uint8_t* out_rect) noexcept {
    std::memcpy(v3_ptr, v0, stride);
    for (const auto& [offset, fmt] : elements) {
        RectFormat rf{};
        rect_format(fmt, &rf);
        const uint32_t cb = rect_comp_bytes(rf.comp);
        for (uint32_t c = 0; c < rf.count; ++c) {
            const uint32_t at = offset + c * cb;
            rect_corner_component(rf.comp, v0 + at, v1 + at, v2 + at, v3_ptr + at);
        }
    }
    uint8_t* o = out_rect;
    for (const uint8_t* v : {v0, v1, v2, v2, static_cast<const uint8_t*>(v3_ptr), v0}) {
        std::memcpy(o, v, stride);
        o += stride;
    }
}

// Expands `rects` linear (non-indexed) rectangles from `in_vertices` (rects * 3 * stride bytes)
// into `out_bytes` (rects * 6 * stride bytes).
inline void expand_linear_rects(const uint8_t* in_vertices, uint32_t rects, uint32_t stride,
                                const std::vector<std::pair<uint32_t, uint32_t>>& elements,
                                std::vector<uint8_t>* out_bytes, std::vector<uint8_t>* v3_heap) {
    out_bytes->resize(static_cast<size_t>(uint64_t{rects} * 6u * stride));
    uint8_t v3_stack[256];
    uint8_t* v3_ptr = v3_stack;
    if (stride > sizeof(v3_stack)) {
        v3_heap->resize(stride);
        v3_ptr = v3_heap->data();
    }
    for (uint32_t r = 0; r < rects; ++r) {
        const uint8_t* v0 = in_vertices + size_t{r} * 3u * stride;
        const uint8_t* v1 = v0 + stride;
        const uint8_t* v2 = v1 + stride;
        emit_expanded_rect(v0, v1, v2, stride, elements, v3_ptr, out_bytes->data() + size_t{r} * 6u * stride);
    }
}

// Scans `idx_count` indices of width `ib_index_bytes` (2 or 4) to find the tight referenced
// vertex index range [min_v, max_v] within [0, max_verts). Returns false if no valid index exists.
inline bool scan_index_vertex_range(const uint8_t* ib_bytes, uint32_t ib_index_bytes, uint32_t idx_count,
                                    int32_t base_vertex, uint32_t max_verts, uint64_t* out_min_v,
                                    uint64_t* out_max_v) noexcept {
    uint64_t min_v = UINT64_MAX;
    uint64_t max_v = 0;
    for (uint32_t i = 0; i < idx_count; ++i) {
        uint32_t raw_idx = 0;
        if (ib_index_bytes == 2u) {
            uint16_t v16 = 0;
            std::memcpy(&v16, ib_bytes + size_t{i} * 2u, 2u);
            raw_idx = v16;
        } else {
            std::memcpy(&raw_idx, ib_bytes + size_t{i} * 4u, 4u);
        }
        const int64_t vidx = static_cast<int64_t>(raw_idx) + static_cast<int64_t>(base_vertex);
        if (vidx >= 0 && static_cast<uint64_t>(vidx) < max_verts) {
            min_v = std::min(min_v, static_cast<uint64_t>(vidx));
            max_v = std::max(max_v, static_cast<uint64_t>(vidx));
        }
    }
    if (min_v > max_v) {
        return false;
    }
    *out_min_v = min_v;
    *out_max_v = max_v;
    return true;
}

// Expands `rects` indexed rectangles using `ib_bytes` (rects * 3 indices of `ib_index_bytes` = 2 or 4)
// and `vb_bytes` (`vb_size` bytes, `stride` bytes per vertex, `base_vertex` offset) into `out_bytes`
// (rects * 6 * stride bytes). Out-of-bounds vertex indices safely read zeros.
inline void expand_indexed_rects(const uint8_t* ib_bytes, uint32_t ib_index_bytes, const uint8_t* vb_bytes,
                                 uint32_t vb_size, int32_t base_vertex, uint32_t rects, uint32_t stride,
                                 const std::vector<std::pair<uint32_t, uint32_t>>& elements,
                                 std::vector<uint8_t>* out_bytes, std::vector<uint8_t>* v3_heap) {
    out_bytes->resize(static_cast<size_t>(uint64_t{rects} * 6u * stride));
    uint8_t v3_stack[256];
    uint8_t zero_stack[256] = {};
    uint8_t* v3_ptr = v3_stack;
    const uint8_t* zero_ptr = zero_stack;
    std::vector<uint8_t> zero_heap;
    if (stride > sizeof(v3_stack)) {
        v3_heap->resize(stride);
        v3_ptr = v3_heap->data();
        zero_heap.assign(stride, 0u);
        zero_ptr = zero_heap.data();
    }
    const uint32_t max_verts = stride != 0u ? (vb_size / stride) : 0u;
    auto fetch = [&](uint32_t idx_pos) -> const uint8_t* {
        uint32_t raw_idx = 0u;
        if (ib_index_bytes == 2u) {
            uint16_t v16 = 0u;
            std::memcpy(&v16, ib_bytes + size_t{idx_pos} * 2u, 2u);
            raw_idx = v16;
        } else {
            std::memcpy(&raw_idx, ib_bytes + size_t{idx_pos} * 4u, 4u);
        }
        const int64_t vidx = static_cast<int64_t>(raw_idx) + static_cast<int64_t>(base_vertex);
        if (vidx < 0 || static_cast<uint64_t>(vidx) >= max_verts) {
            return zero_ptr;
        }
        return vb_bytes + static_cast<size_t>(vidx) * stride;
    };
    for (uint32_t r = 0; r < rects; ++r) {
        const uint8_t* v0 = fetch(r * 3u + 0u);
        const uint8_t* v1 = fetch(r * 3u + 1u);
        const uint8_t* v2 = fetch(r * 3u + 2u);
        emit_expanded_rect(v0, v1, v2, stride, elements, v3_ptr, out_bytes->data() + size_t{r} * 6u * stride);
    }
}

}  // namespace playgta6::gpu::rect_list
