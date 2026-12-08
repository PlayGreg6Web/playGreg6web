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

namespace {

inline constexpr uint64_t kHashPrime1 = 0x9E3779B185EBCA87ull;
inline constexpr uint64_t kHashPrime2 = 0xC2B2AE3D27D4EB4Full;
inline constexpr uint64_t kHashPrime3 = 0x165667B19E3779F9ull;
inline constexpr uint64_t kHashPrime4 = 0x85EBCA77C2B2AE63ull;

inline constexpr uint64_t kSecret0 = 0xB492B66FBE98F273ull;
inline constexpr uint64_t kSecret1 = 0x9AE16A3B2F90404Full;
inline constexpr uint64_t kSecret2 = 0xC3A5C85C97CB3127ull;
inline constexpr uint64_t kSecret3 = 0x9E3779B97F4A7C15ull;

inline uint64_t rotl64(uint64_t v, int r) noexcept {
    return (v << r) | (v >> (64 - r));
}

inline uint64_t avalanche64(uint64_t h) noexcept {
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33;
    return h;
}

inline void hash_stripes_scalar(uint64_t acc[4], const uint8_t* p, size_t stripe_count) noexcept {
    uint64_t a0 = acc[0];
    uint64_t a1 = acc[1];
    uint64_t a2 = acc[2];
    uint64_t a3 = acc[3];
    for (size_t s = 0; s < stripe_count; ++s, p += 32) {
        const uint64_t w0 = load_u64(p);
        const uint64_t w1 = load_u64(p + 8);
        const uint64_t w2 = load_u64(p + 16);
        const uint64_t w3 = load_u64(p + 24);
        const uint64_t dk0 = w0 ^ kSecret0;
        const uint64_t dk1 = w1 ^ kSecret1;
        const uint64_t dk2 = w2 ^ kSecret2;
        const uint64_t dk3 = w3 ^ kSecret3;
        const uint64_t p0 = static_cast<uint64_t>(static_cast<uint32_t>(dk0)) * static_cast<uint64_t>(dk0 >> 32);
        const uint64_t p1 = static_cast<uint64_t>(static_cast<uint32_t>(dk1)) * static_cast<uint64_t>(dk1 >> 32);
        const uint64_t p2 = static_cast<uint64_t>(static_cast<uint32_t>(dk2)) * static_cast<uint64_t>(dk2 >> 32);
        const uint64_t p3 = static_cast<uint64_t>(static_cast<uint32_t>(dk3)) * static_cast<uint64_t>(dk3 >> 32);
        a0 = rotl64(a0, 7) + w1 + p0;
        a1 = rotl64(a1, 7) + w0 + p1;
        a2 = rotl64(a2, 7) + w3 + p2;
        a3 = rotl64(a3, 7) + w2 + p3;
    }
    acc[0] = a0;
    acc[1] = a1;
    acc[2] = a2;
    acc[3] = a3;
}

inline void hash_stripes_simd(uint64_t acc[4], const uint8_t* p, size_t stripe_count) noexcept {
    if (stripe_count == 0) {
        return;
    }
#if defined(__wasm_simd128__)
    const v128_t sec0 = wasm_u64x2_make(kSecret0, kSecret1);
    const v128_t sec1 = wasm_u64x2_make(kSecret2, kSecret3);
    v128_t v0 = wasm_v128_load(acc);
    v128_t v1 = wasm_v128_load(acc + 2);
    for (size_t s = 0; s < stripe_count; ++s, p += 32) {
        const v128_t x0 = wasm_v128_load(p);
        const v128_t x1 = wasm_v128_load(p + 16);
        const v128_t dk0 = wasm_v128_xor(x0, sec0);
        const v128_t dk1 = wasm_v128_xor(x1, sec1);
        // Deinterleave 32-bit low/high halves of all four 64-bit lanes and use native
        // widening u32x4 -> u64x2 extmul (2x pmuludq on x86-64 V8 instead of emulated i64x2.mul).
        const v128_t lo = wasm_i32x4_shuffle(dk0, dk1, 0, 2, 4, 6);
        const v128_t hi = wasm_i32x4_shuffle(dk0, dk1, 1, 3, 5, 7);
        const v128_t p0 = wasm_u64x2_extmul_low_u32x4(lo, hi);
        const v128_t p1 = wasm_u64x2_extmul_high_u32x4(lo, hi);
        const v128_t sw0 = wasm_i64x2_shuffle(x0, x0, 1, 0);
        const v128_t sw1 = wasm_i64x2_shuffle(x1, x1, 1, 0);
        const v128_t r0 = wasm_v128_or(wasm_i64x2_shl(v0, 7), wasm_u64x2_shr(v0, 57));
        const v128_t r1 = wasm_v128_or(wasm_i64x2_shl(v1, 7), wasm_u64x2_shr(v1, 57));
        v0 = wasm_i64x2_add(wasm_i64x2_add(r0, sw0), p0);
        v1 = wasm_i64x2_add(wasm_i64x2_add(r1, sw1), p1);
    }
    wasm_v128_store(acc, v0);
    wasm_v128_store(acc + 2, v1);
#elif defined(__SSE2__) || defined(_M_X64)
    const __m128i sec0 = _mm_set_epi64x(static_cast<long long>(kSecret1), static_cast<long long>(kSecret0));
    const __m128i sec1 = _mm_set_epi64x(static_cast<long long>(kSecret3), static_cast<long long>(kSecret2));
    __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc));
    __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + 2));
    for (size_t s = 0; s < stripe_count; ++s, p += 32) {
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
        const __m128i dk0 = _mm_xor_si128(x0, sec0);
        const __m128i dk1 = _mm_xor_si128(x1, sec1);
        const __m128i p0 = _mm_mul_epu32(dk0, _mm_srli_epi64(dk0, 32));
        const __m128i p1 = _mm_mul_epu32(dk1, _mm_srli_epi64(dk1, 32));
        const __m128i sw0 = _mm_shuffle_epi32(x0, _MM_SHUFFLE(1, 0, 3, 2));
        const __m128i sw1 = _mm_shuffle_epi32(x1, _MM_SHUFFLE(1, 0, 3, 2));
        const __m128i r0 = _mm_or_si128(_mm_slli_epi64(v0, 7), _mm_srli_epi64(v0, 57));
        const __m128i r1 = _mm_or_si128(_mm_slli_epi64(v1, 7), _mm_srli_epi64(v1, 57));
        v0 = _mm_add_epi64(_mm_add_epi64(r0, sw0), p0);
        v1 = _mm_add_epi64(_mm_add_epi64(r1, sw1), p1);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(acc), v0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(acc + 2), v1);
#else
    hash_stripes_scalar(acc, p, stripe_count);
#endif
}

inline uint64_t finalize_hash_state(const uint64_t acc[4], const uint8_t* tail, size_t tail_len,
                                    uint64_t total_len) noexcept {
    uint64_t h = avalanche64(acc[0] ^ kHashPrime1) ^
                 rotl64(avalanche64(acc[1] ^ kHashPrime2), 13) ^
                 rotl64(avalanche64(acc[2] ^ kHashPrime3), 29) ^
                 rotl64(avalanche64(acc[3] ^ kHashPrime4), 47);
    h ^= total_len * kHashPrime1;
    size_t i = 0;
    for (; i + 8 <= tail_len; i += 8) {
        h = rotl64(h ^ avalanche64(load_u64(tail + i) ^ kHashPrime2), 27) * kHashPrime1 + kHashPrime3;
    }
    for (; i < tail_len; ++i) {
        h = rotl64(h ^ (static_cast<uint64_t>(tail[i]) * kHashPrime4), 11) * kHashPrime1 + 1u;
    }
    h = avalanche64(h ^ (total_len >> 32));
    return h != 0 ? h : 1u;
}

}  // namespace

ContentHasher::ContentHasher() noexcept
    : acc_{kHashPrime1 + kHashPrime2, kHashPrime2, kHashPrime3, 0u - kHashPrime1}, buf_{} {}

void ContentHasher::update(const void* data, size_t size) noexcept {
    if (size == 0 || data == nullptr) {
        return;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    total_len_ += size;
    if (buf_len_ > 0) {
        const size_t need = 32u - buf_len_;
        if (size < need) {
            std::memcpy(buf_ + buf_len_, p, size);
            buf_len_ += static_cast<uint32_t>(size);
            return;
        }
        std::memcpy(buf_ + buf_len_, p, need);
        hash_stripes_simd(acc_, buf_, 1u);
        p += need;
        size -= need;
        buf_len_ = 0;
    }
    const size_t stripes = size >> 5;
    if (stripes > 0) {
        hash_stripes_simd(acc_, p, stripes);
        p += stripes << 5;
        size &= 31u;
    }
    if (size > 0) {
        std::memcpy(buf_, p, size);
        buf_len_ = static_cast<uint32_t>(size);
    }
}

void ContentHasher::update_zeros(size_t size) noexcept {
    alignas(16) static constexpr uint8_t kZeroBlock[4096] = {};
    while (size > 0) {
        const size_t step = std::min(size, sizeof(kZeroBlock));
        update(kZeroBlock, step);
        size -= step;
    }
}

uint64_t ContentHasher::finish() const noexcept {
    return finalize_hash_state(acc_, buf_, buf_len_, total_len_);
}

uint64_t content_hash_simd(const void* data, size_t size) noexcept {
    alignas(16) uint64_t acc[4] = {
        kHashPrime1 + kHashPrime2,
        kHashPrime2,
        kHashPrime3,
        0u - kHashPrime1,
    };
    const auto* p = static_cast<const uint8_t*>(data);
    const size_t stripes = (p != nullptr) ? (size >> 5) : 0u;
    if (stripes > 0) {
        hash_stripes_simd(acc, p, stripes);
        p += stripes << 5;
    }
    const size_t tail = (p != nullptr) ? (size & 31u) : 0u;
    return finalize_hash_state(acc, p, tail, static_cast<uint64_t>(p != nullptr ? size : 0u));
}

uint64_t content_hash_scalar_ref(const void* data, size_t size) noexcept {
    alignas(16) uint64_t acc[4] = {
        kHashPrime1 + kHashPrime2,
        kHashPrime2,
        kHashPrime3,
        0u - kHashPrime1,
    };
    const auto* p = static_cast<const uint8_t*>(data);
    const size_t stripes = (p != nullptr) ? (size >> 5) : 0u;
    if (stripes > 0) {
        hash_stripes_scalar(acc, p, stripes);
        p += stripes << 5;
    }
    const size_t tail = (p != nullptr) ? (size & 31u) : 0u;
    return finalize_hash_state(acc, p, tail, static_cast<uint64_t>(p != nullptr ? size : 0u));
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
