#include "gpu/upload_diff_helpers.h"

#include <algorithm>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace playgta6::gpu::upload_diff {

namespace {

inline uint64_t load_u64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void push_or_coalesce(std::vector<DirtySpan>* out, uint64_t begin, uint64_t end,
                             uint64_t gap_merge_bytes) {
    if (end <= begin) {
        return;
    }
    if (!out->empty()) {
        DirtySpan& prev = out->back();
        const uint64_t prev_end = prev.offset + prev.length;
        if (begin <= prev_end || begin - prev_end <= gap_merge_bytes) {
            if (end > prev_end) {
                prev.length = end - prev.offset;
            }
            return;
        }
    }
    out->push_back(DirtySpan{begin, end - begin});
}

inline bool chunk16_equal(const uint8_t* old_bytes, const uint8_t* new_bytes, size_t off) noexcept {
#if defined(__wasm_simd128__)
    const v128_t zero = wasm_i8x16_const_splat(0);
    const v128_t b = wasm_v128_load(new_bytes + off);
    const v128_t diff = old_bytes != nullptr ? wasm_v128_xor(wasm_v128_load(old_bytes + off), b) : b;
    return wasm_i8x16_bitmask(wasm_i8x16_eq(diff, zero)) == 0xFFFF;
#elif defined(__SSE2__) || defined(_M_X64)
    const __m128i zero = _mm_setzero_si128();
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(new_bytes + off));
    const __m128i diff =
        old_bytes != nullptr
            ? _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(old_bytes + off)), b)
            : b;
    return _mm_movemask_epi8(_mm_cmpeq_epi8(diff, zero)) == 0xFFFF;
#else
    if (old_bytes == nullptr) {
        return (load_u64(new_bytes + off) | load_u64(new_bytes + off + 8)) == 0;
    }
    return ((load_u64(old_bytes + off) ^ load_u64(new_bytes + off)) |
            (load_u64(old_bytes + off + 8) ^ load_u64(new_bytes + off + 8))) == 0;
#endif
}

inline bool dword_equal(const uint8_t* old_bytes, const uint8_t* new_bytes, size_t off) noexcept {
    const uint32_t nw = load_u32(new_bytes + off);
    return old_bytes != nullptr ? (load_u32(old_bytes + off) == nw) : (nw == 0u);
}

#if defined(__EMSCRIPTEN__) && !defined(__wasm_simd128__)
__attribute__((target("simd128"))) bool same_bytes_emscripten_fallback(const uint8_t* a, const uint8_t* b,
                                                                       size_t n) noexcept {
    typedef uint64_t u64x2 __attribute__((vector_size(16)));
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        u64x2 x[4];
        u64x2 y[4];
        std::memcpy(x, a + i, 64);
        std::memcpy(y, b + i, 64);
        const u64x2 d = (x[0] ^ y[0]) | (x[1] ^ y[1]) | (x[2] ^ y[2]) | (x[3] ^ y[3]);
        if ((d[0] | d[1]) != 0) {
            return false;
        }
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

__attribute__((target("simd128"))) bool all_zero_bytes_emscripten_fallback(const uint8_t* p, size_t size) noexcept {
    typedef uint64_t u64x2 __attribute__((vector_size(16)));
    size_t i = 0;
    for (; i + 64 <= size; i += 64) {
        u64x2 x[4];
        std::memcpy(x, p + i, 64);
        const u64x2 acc = x[0] | x[1] | x[2] | x[3];
        if ((acc[0] | acc[1]) != 0) {
            return false;
        }
    }
    for (; i + 8 <= size; i += 8) {
        if (load_u64(p + i) != 0) {
            return false;
        }
    }
    for (; i < size; ++i) {
        if (p[i] != 0) {
            return false;
        }
    }
    return true;
}
#endif

}  // namespace

bool same_bytes_simd(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
    if (n == 0 || a == b) {
        return true;
    }
#if defined(__wasm_simd128__)
    const v128_t zero = wasm_i8x16_const_splat(0);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const v128_t d0 = wasm_v128_xor(wasm_v128_load(a + i), wasm_v128_load(b + i));
        const v128_t d1 = wasm_v128_xor(wasm_v128_load(a + i + 16), wasm_v128_load(b + i + 16));
        const v128_t d2 = wasm_v128_xor(wasm_v128_load(a + i + 32), wasm_v128_load(b + i + 32));
        const v128_t d3 = wasm_v128_xor(wasm_v128_load(a + i + 48), wasm_v128_load(b + i + 48));
        const v128_t acc = wasm_v128_or(wasm_v128_or(d0, d1), wasm_v128_or(d2, d3));
        if (wasm_i8x16_bitmask(wasm_i8x16_eq(acc, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i + 16 <= n; i += 16) {
        const v128_t d = wasm_v128_xor(wasm_v128_load(a + i), wasm_v128_load(b + i));
        if (wasm_i8x16_bitmask(wasm_i8x16_eq(d, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i + 8 <= n; i += 8) {
        if (load_u64(a + i) != load_u64(b + i)) {
            return false;
        }
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
#elif defined(__EMSCRIPTEN__)
    return same_bytes_emscripten_fallback(a, b, n);
#elif defined(__SSE2__) || defined(_M_X64)
    const __m128i zero = _mm_setzero_si128();
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m128i d0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        const __m128i d1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 16)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 16)));
        const __m128i d2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 32)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 32)));
        const __m128i d3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 48)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 48)));
        const __m128i acc = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i + 16 <= n; i += 16) {
        const __m128i d = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(d, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i + 8 <= n; i += 8) {
        if (load_u64(a + i) != load_u64(b + i)) {
            return false;
        }
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
#else
    return std::memcmp(a, b, n) == 0;
#endif
}

bool all_zero_bytes_simd(const void* data, size_t size) noexcept {
    if (size == 0) {
        return true;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
#if defined(__wasm_simd128__)
    const v128_t zero = wasm_i8x16_const_splat(0);
    for (; i + 128 <= size; i += 128) {
        v128_t acc = wasm_v128_load(p + i);
        acc = wasm_v128_or(acc, wasm_v128_load(p + i + 16));
        acc = wasm_v128_or(acc, wasm_v128_load(p + i + 32));
        acc = wasm_v128_or(acc, wasm_v128_load(p + i + 48));
        acc = wasm_v128_or(acc, wasm_v128_load(p + i + 64));
        acc = wasm_v128_or(acc, wasm_v128_load(p + i + 80));
        acc = wasm_v128_or(acc, wasm_v128_load(p + i + 96));
        acc = wasm_v128_or(acc, wasm_v128_load(p + i + 112));
        if (wasm_i8x16_bitmask(wasm_i8x16_eq(acc, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i + 16 <= size; i += 16) {
        if (wasm_i8x16_bitmask(wasm_i8x16_eq(wasm_v128_load(p + i), zero)) != 0xFFFF) {
            return false;
        }
    }
#elif defined(__EMSCRIPTEN__)
    return all_zero_bytes_emscripten_fallback(p, size);
#elif defined(__SSE2__) || defined(_M_X64)
    const __m128i zero = _mm_setzero_si128();
    for (; i + 128 <= size; i += 128) {
        __m128i acc = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
        for (size_t k = 16; k < 128; k += 16) {
            acc = _mm_or_si128(acc, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + k)));
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(acc, zero)) != 0xFFFF) {
            return false;
        }
    }
    for (; i + 16 <= size; i += 16) {
        if (_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i)), zero)) != 0xFFFF) {
            return false;
        }
    }
#endif
    for (; i + 64 <= size; i += 64) {
        uint64_t acc = 0;
        for (size_t k = 0; k < 64; k += 8) {
            acc |= load_u64(p + i + k);
        }
        if (acc != 0) {
            return false;
        }
    }
    for (; i + 8 <= size; i += 8) {
        if (load_u64(p + i) != 0) {
            return false;
        }
    }
    for (; i < size; ++i) {
        if (p[i] != 0) {
            return false;
        }
    }
    return true;
}

void append_dirty_spans(uint64_t base_offset,
                        const uint8_t* old_bytes,
                        const uint8_t* new_bytes,
                        size_t length,
                        uint64_t total_buffer_size,
                        uint64_t gap_merge_bytes,
                        std::vector<DirtySpan>* out_spans) {
    if (length == 0 || new_bytes == nullptr || out_spans == nullptr) {
        return;
    }
    const size_t aligned_len = length & ~size_t{3};
    size_t i = 0;
    while (i + 16 <= aligned_len) {
        if (chunk16_equal(old_bytes, new_bytes, i)) {
            i += 16;
            continue;
        }
        // Narrow down within this 16-byte chunk at 4-byte dword granularity.
        for (size_t k = 0; k < 16; k += 4) {
            if (!dword_equal(old_bytes, new_bytes, i + k)) {
                const uint64_t span_begin = base_offset + i + k;
                const uint64_t span_end = std::min(total_buffer_size, span_begin + 4u);
                push_or_coalesce(out_spans, span_begin, span_end, gap_merge_bytes);
            }
        }
        i += 16;
    }
    for (; i + 4 <= aligned_len; i += 4) {
        if (!dword_equal(old_bytes, new_bytes, i)) {
            const uint64_t span_begin = base_offset + i;
            const uint64_t span_end = std::min(total_buffer_size, span_begin + 4u);
            push_or_coalesce(out_spans, span_begin, span_end, gap_merge_bytes);
        }
    }
    if (aligned_len < length) {
        bool tail_diff = false;
        for (size_t k = aligned_len; k < length; ++k) {
            const uint8_t ov = old_bytes != nullptr ? old_bytes[k] : 0u;
            if (ov != new_bytes[k]) {
                tail_diff = true;
                break;
            }
        }
        if (tail_diff) {
            const uint64_t span_begin = base_offset + aligned_len;
            const uint64_t span_end = std::min(total_buffer_size, base_offset + length);
            push_or_coalesce(out_spans, span_begin, span_end, gap_merge_bytes);
        }
    }
}

void FlushShadowScratch::clear_for_use() noexcept {
    copy.clear();
    dirty_page_indices.clear();
    slots.clear();
    written.clear();
    differs.clear();
    run_bytes.clear();
    dirty_spans.clear();
    page_spans.clear();
}

void FlushShadowScratch::trim_excess() noexcept {
    constexpr size_t kMaxRetainedCopyBytes = size_t{4u} << 20;
    constexpr size_t kMaxRetainedRunBytes = size_t{1u} << 20;
    constexpr size_t kMaxRetainedMetaEntries = size_t{1u} << 16;

    if (copy.capacity() > kMaxRetainedCopyBytes) {
        std::vector<uint8_t>().swap(copy);
    } else {
        copy.clear();
    }
    if (run_bytes.capacity() > kMaxRetainedRunBytes) {
        std::vector<uint8_t>().swap(run_bytes);
    } else {
        run_bytes.clear();
    }
    if (dirty_page_indices.capacity() > kMaxRetainedMetaEntries) {
        std::vector<uint32_t>().swap(dirty_page_indices);
    } else {
        dirty_page_indices.clear();
    }
    if (slots.capacity() > kMaxRetainedMetaEntries) {
        std::vector<uint64_t>().swap(slots);
    } else {
        slots.clear();
    }
    if (written.capacity() > kMaxRetainedMetaEntries) {
        std::vector<uint64_t>().swap(written);
    } else {
        written.clear();
    }
    if (differs.capacity() > kMaxRetainedMetaEntries) {
        std::vector<uint8_t>().swap(differs);
    } else {
        differs.clear();
    }
    if (dirty_spans.capacity() > kMaxRetainedMetaEntries) {
        std::vector<DirtySpan>().swap(dirty_spans);
    } else {
        dirty_spans.clear();
    }
    if (page_spans.capacity() > kMaxRetainedMetaEntries) {
        std::vector<DirtySpan>().swap(page_spans);
    } else {
        page_spans.clear();
    }
}

FlushShadowScratch& thread_flush_shadow_scratch() {
    thread_local FlushShadowScratch scratch;
    return scratch;
}

}  // namespace playgta6::gpu::upload_diff
