// Comprehensive bit-exactness, edge-case, throughput, HTTPFS coalescing, and worker-concurrency
// tests for the fast 2-level Huffman LUT Inflater and DirectStorage streaming path (#2419, #663).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "guest/com_bridge.h"
#include "guest/guest_runtime.h"
#include "os/httpfs_mailbox.h"
#include "os/runtime_thread_counter.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"
#include "wasm_boot.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_dstorage_inflater_fast.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace com = playgta6::guest::com;
namespace ga = playgta6::os::scarlett::guest_api;
namespace os = playgta6::os;
namespace win32 = playgta6::os::win32;

// ---------------------------------------------------------------------------
// Minimal RFC 1950 / RFC 1951 bit writer and canonical Huffman encoder
// (builds valid stored, fixed, and dynamic blocks including 11..15-bit codes)
// ---------------------------------------------------------------------------

constexpr uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                   31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                   2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t kDistBase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                    33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                    1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                    6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
constexpr uint8_t kClOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

uint32_t ref_adler32(const uint8_t* data, size_t len) {
    uint32_t a = 1u;
    uint32_t b = 0u;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

uint32_t reverse_bits(uint32_t code, int nbits) {
    uint32_t r = 0;
    for (int i = 0; i < nbits; ++i) {
        r = (r << 1) | ((code >> i) & 1u);
    }
    return r;
}

struct CanonicalCodes {
    std::vector<uint32_t> rev_code;
    std::vector<uint8_t> len;

    static CanonicalCodes from_lengths(const std::vector<uint8_t>& lengths) {
        CanonicalCodes c;
        c.len = lengths;
        c.rev_code.assign(lengths.size(), 0u);
        uint32_t bl_count[16]{};
        for (uint8_t l : lengths) {
            if (l > 0 && l <= 15) {
                ++bl_count[l];
            }
        }
        uint32_t next_code[16]{};
        uint32_t code = 0u;
        for (int bits = 1; bits <= 15; ++bits) {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }
        for (size_t sym = 0; sym < lengths.size(); ++sym) {
            const uint8_t l = lengths[sym];
            if (l != 0) {
                c.rev_code[sym] = reverse_bits(next_code[l]++, l);
            }
        }
        return c;
    }
};

struct BitWriter {
    std::vector<uint8_t> out;
    uint64_t buf = 0;
    int cnt = 0;

    void put_bits(uint32_t val, int nbits) {
        if (nbits == 0) {
            return;
        }
        buf |= (static_cast<uint64_t>(val) & ((uint64_t{1} << nbits) - 1u)) << cnt;
        cnt += nbits;
        while (cnt >= 8) {
            out.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf >>= 8;
            cnt -= 8;
        }
    }

    void align_byte() {
        if (cnt > 0) {
            out.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf = 0;
            cnt = 0;
        }
    }

    void put_bytes(const uint8_t* p, size_t n) {
        align_byte();
        out.insert(out.end(), p, p + n);
    }

    void put_sym(const CanonicalCodes& c, uint32_t sym) {
        put_bits(c.rev_code[sym], c.len[sym]);
    }
};

CanonicalCodes fixed_lit_codes() {
    std::vector<uint8_t> lens(288);
    for (int i = 0; i < 144; ++i) lens[i] = 8;
    for (int i = 144; i < 256; ++i) lens[i] = 9;
    for (int i = 256; i < 280; ++i) lens[i] = 7;
    for (int i = 280; i < 288; ++i) lens[i] = 8;
    return CanonicalCodes::from_lengths(lens);
}

CanonicalCodes fixed_dist_codes() {
    std::vector<uint8_t> lens(30, 5);
    return CanonicalCodes::from_lengths(lens);
}

struct Token {
    bool is_match = false;
    uint8_t lit = 0;
    uint16_t length = 0;
    uint16_t distance = 0;

    static Token literal(uint8_t b) {
        Token t;
        t.lit = b;
        return t;
    }
    static Token match(uint16_t len, uint16_t dist) {
        Token t;
        t.is_match = true;
        t.length = len;
        t.distance = dist;
        return t;
    }
};

int find_len_sym(uint16_t length, uint32_t& extra_val, int& extra_bits) {
    for (int i = 28; i >= 0; --i) {
        if (length >= kLenBase[i]) {
            extra_val = static_cast<uint32_t>(length - kLenBase[i]);
            extra_bits = kLenExtra[i];
            return 257 + i;
        }
    }
    extra_val = 0;
    extra_bits = 0;
    return 257;
}

int find_dist_sym(uint16_t dist, uint32_t& extra_val, int& extra_bits) {
    for (int i = 29; i >= 0; --i) {
        if (dist >= kDistBase[i]) {
            extra_val = static_cast<uint32_t>(dist - kDistBase[i]);
            extra_bits = kDistExtra[i];
            return i;
        }
    }
    extra_val = 0;
    extra_bits = 0;
    return 0;
}

std::vector<uint8_t> apply_tokens(const std::vector<Token>& tokens) {
    std::vector<uint8_t> out;
    for (const Token& t : tokens) {
        if (!t.is_match) {
            out.push_back(t.lit);
        } else {
            const size_t base = out.size() - t.distance;
            for (uint16_t i = 0; i < t.length; ++i) {
                out.push_back(out[base + i]);
            }
        }
    }
    return out;
}

void write_stored_block(BitWriter& bw, const uint8_t* data, size_t len, bool final_block) {
    size_t pos = 0;
    do {
        const size_t chunk = std::min<size_t>(len - pos, 65535u);
        const bool is_last = final_block && (pos + chunk == len);
        bw.put_bits(is_last ? 1u : 0u, 1);
        bw.put_bits(0u, 2);  // BTYPE = 00 (stored)
        bw.align_byte();
        const uint16_t n = static_cast<uint16_t>(chunk);
        const uint16_t nn = static_cast<uint16_t>(~n);
        bw.out.push_back(static_cast<uint8_t>(n & 0xFFu));
        bw.out.push_back(static_cast<uint8_t>((n >> 8) & 0xFFu));
        bw.out.push_back(static_cast<uint8_t>(nn & 0xFFu));
        bw.out.push_back(static_cast<uint8_t>((nn >> 8) & 0xFFu));
        bw.out.insert(bw.out.end(), data + pos, data + pos + chunk);
        pos += chunk;
    } while (pos < len);
}

void write_fixed_block(BitWriter& bw, const std::vector<Token>& tokens, bool final_block) {
    static const CanonicalCodes lit = fixed_lit_codes();
    static const CanonicalCodes dist = fixed_dist_codes();
    bw.put_bits(final_block ? 1u : 0u, 1);
    bw.put_bits(1u, 2);  // BTYPE = 01 (fixed)
    for (const Token& t : tokens) {
        if (!t.is_match) {
            bw.put_sym(lit, t.lit);
        } else {
            uint32_t lval = 0;
            int lbits = 0;
            const int lsym = find_len_sym(t.length, lval, lbits);
            bw.put_sym(lit, static_cast<uint32_t>(lsym));
            bw.put_bits(lval, lbits);
            uint32_t dval = 0;
            int dbits = 0;
            const int dsym = find_dist_sym(t.distance, dval, dbits);
            bw.put_sym(dist, static_cast<uint32_t>(dsym));
            bw.put_bits(dval, dbits);
        }
    }
    bw.put_sym(lit, 256u);
}

void write_dynamic_block(BitWriter& bw,
                         const std::vector<uint8_t>& lit_lens,
                         const std::vector<uint8_t>& dist_lens,
                         const std::vector<Token>& tokens,
                         bool final_block) {
    const size_t hlit = lit_lens.size();
    const size_t hdist = dist_lens.size();
    bw.put_bits(final_block ? 1u : 0u, 1);
    bw.put_bits(2u, 2);  // BTYPE = 10 (dynamic)
    bw.put_bits(static_cast<uint32_t>(hlit - 257u), 5);
    bw.put_bits(static_cast<uint32_t>(hdist - 1u), 5);
    bw.put_bits(19u - 4u, 4);  // HCLEN = 19 (emit all 19 code-length codes)

    // Use a simple valid 19-symbol code-length tree:
    // symbols 0..15 -> 4 bits (16 codes? wait: 16*2^-4 = 1.0, need room for 16..18 if used).
    // Since we emit literal lengths 0..15 directly without RLE 16..18, 0..15 at 4 bits each is exact!
    std::vector<uint8_t> cl_lens(19u, 0u);
    for (int i = 0; i < 16; ++i) {
        cl_lens[static_cast<size_t>(i)] = 4u;
    }
    for (int i = 0; i < 19; ++i) {
        bw.put_bits(cl_lens[kClOrder[i]], 3);
    }
    const CanonicalCodes cl_codes = CanonicalCodes::from_lengths(cl_lens);
    for (uint8_t l : lit_lens) {
        bw.put_sym(cl_codes, l);
    }
    for (uint8_t l : dist_lens) {
        bw.put_sym(cl_codes, l);
    }

    const CanonicalCodes lit = CanonicalCodes::from_lengths(lit_lens);
    const CanonicalCodes dist = CanonicalCodes::from_lengths(dist_lens);
    for (const Token& t : tokens) {
        if (!t.is_match) {
            bw.put_sym(lit, t.lit);
        } else {
            uint32_t lval = 0;
            int lbits = 0;
            const int lsym = find_len_sym(t.length, lval, lbits);
            bw.put_sym(lit, static_cast<uint32_t>(lsym));
            bw.put_bits(lval, lbits);
            uint32_t dval = 0;
            int dbits = 0;
            const int dsym = find_dist_sym(t.distance, dval, dbits);
            bw.put_sym(dist, static_cast<uint32_t>(dsym));
            bw.put_bits(dval, dbits);
        }
    }
    bw.put_sym(lit, 256u);
}

std::vector<uint8_t> wrap_zlib(const std::vector<uint8_t>& raw_deflate, const std::vector<uint8_t>& expected_out) {
    std::vector<uint8_t> z;
    z.reserve(raw_deflate.size() + 6u);
    z.push_back(0x78u);
    z.push_back(0x9Cu);
    z.insert(z.end(), raw_deflate.begin(), raw_deflate.end());
    const uint32_t adler = ref_adler32(expected_out.data(), expected_out.size());
    z.push_back(static_cast<uint8_t>((adler >> 24) & 0xFFu));
    z.push_back(static_cast<uint8_t>((adler >> 16) & 0xFFu));
    z.push_back(static_cast<uint8_t>((adler >> 8) & 0xFFu));
    z.push_back(static_cast<uint8_t>(adler & 0xFFu));
    return z;
}

void verify_inflate_exact(const std::vector<uint8_t>& stream,
                          const std::vector<uint8_t>& expected,
                          bool is_zlib) {
    // 1. Exact-fit output buffer (0 bytes slack).
    std::vector<uint8_t> out(expected.size());
    size_t produced = 12345u;
    const ga::InflateStatus st =
        ga::inflate_stream(stream.data(), stream.size(), out.data(), out.size(), &produced);
    CHECK(st == ga::InflateStatus::Ok);
    CHECK(produced == expected.size());
    if (!expected.empty()) {
        CHECK(std::memcmp(out.data(), expected.data(), expected.size()) == 0);
    }

    // 2. Oversized output buffer (exercises fast loop right up to the end).
    std::vector<uint8_t> big(expected.size() + 512u, 0xA5u);
    produced = 0;
    const ga::InflateStatus st2 =
        ga::inflate_stream(stream.data(), stream.size(), big.data(), big.size(), &produced);
    CHECK(st2 == ga::InflateStatus::Ok);
    CHECK(produced == expected.size());
    if (!expected.empty()) {
        CHECK(std::memcmp(big.data(), expected.data(), expected.size()) == 0);
    }

    // 3. Output buffer 1 byte too small -> OutputTooSmall.
    if (!expected.empty()) {
        std::vector<uint8_t> small_out(expected.size() - 1u);
        produced = 0;
        const ga::InflateStatus st3 =
            ga::inflate_stream(stream.data(), stream.size(), small_out.data(), small_out.size(), &produced);
        CHECK(st3 == ga::InflateStatus::OutputTooSmall);
    }

    // 4. Corrupted Adler-32 trailer -> ChecksumMismatch.
    if (is_zlib && stream.size() >= 6u) {
        for (size_t byte_from_end = 1u; byte_from_end <= 4u; ++byte_from_end) {
            std::vector<uint8_t> bad = stream;
            bad[bad.size() - byte_from_end] ^= 0x40u;
            produced = 0;
            const ga::InflateStatus st_bad =
                ga::inflate_stream(bad.data(), bad.size(), out.data(), out.size(), &produced);
            CHECK(st_bad == ga::InflateStatus::ChecksumMismatch);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Inflater bit-exactness tests across all block types, distances, lengths,
//    2nd-level subtables (11..15-bit codes), errors, and truncation.
// ---------------------------------------------------------------------------

void test_inflater_empty_and_stored() {
    // Empty stored, empty fixed, empty dynamic (zlib and raw DEFLATE).
    const std::vector<uint8_t> empty;
    {
        BitWriter bw;
        write_stored_block(bw, nullptr, 0, true);
        bw.align_byte();
        verify_inflate_exact(bw.out, empty, false);
        verify_inflate_exact(wrap_zlib(bw.out, empty), empty, true);
    }
    {
        BitWriter bw;
        write_fixed_block(bw, {}, true);
        bw.align_byte();
        verify_inflate_exact(bw.out, empty, false);
        verify_inflate_exact(wrap_zlib(bw.out, empty), empty, true);
    }
    // Multi-block stored > 65535 bytes (high-entropy incompressible payload).
    {
        std::vector<uint8_t> raw(150000u);
        uint32_t x = 0x12345678u;
        for (size_t i = 0; i < raw.size(); ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            raw[i] = static_cast<uint8_t>(x & 0xFFu);
        }
        BitWriter bw;
        write_stored_block(bw, raw.data(), raw.size(), true);
        bw.align_byte();
        verify_inflate_exact(wrap_zlib(bw.out, raw), raw, true);
    }
}

void test_inflater_all_distances_and_lengths_fixed() {
    // Seed 33 KiB of unique pseudo-random history so every distance up to 32768 is valid.
    std::vector<Token> tokens;
    tokens.reserve(60000u);
    uint32_t state = 0x9E3779B9u;
    for (int i = 0; i < 33000; ++i) {
        state = state * 1664525u + 1013904223u;
        tokens.push_back(Token::literal(static_cast<uint8_t>(state >> 24)));
    }

    // Exercise EVERY critical match distance (overlapping RLE 1..7, boundary 8..9, large 16..32768)
    // paired with EVERY critical length (3..17, 32, 64, 128, 257, 258 max DEFLATE length).
    const uint16_t kDistances[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 31, 32, 256, 4096, 16384, 32768};
    const uint16_t kLengths[] = {3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 31, 32, 63, 64, 127, 128, 257, 258};
    for (uint16_t dist : kDistances) {
        for (uint16_t len : kLengths) {
            tokens.push_back(Token::match(len, dist));
            // Sprinkle 1..5 literals between matches to hit the 1/2/3/4-literal fast-burst paths.
            const int lits = static_cast<int>((dist + len) % 5u) + 1;
            for (int k = 0; k < lits; ++k) {
                state = state * 1664525u + 1013904223u;
                tokens.push_back(Token::literal(static_cast<uint8_t>(state >> 24)));
            }
        }
    }

    // Also place overlapping small-distance matches right at the very tail (< 272 bytes from end)
    // to verify exact tail-loop handling with zero buffer overshoot.
    for (uint16_t dist = 1; dist <= 9; ++dist) {
        tokens.push_back(Token::match(19, dist));
    }

    const std::vector<uint8_t> expected = apply_tokens(tokens);
    BitWriter bw;
    write_fixed_block(bw, tokens, true);
    bw.align_byte();
    verify_inflate_exact(bw.out, expected, false);
    verify_inflate_exact(wrap_zlib(bw.out, expected), expected, true);
}

void test_inflater_dynamic_level2_subtables_15bit() {
    // Construct a valid canonical LitLen table (286 symbols) with codes spanning lengths 1..15
    // so BOTH primary (<= 10 bits) AND Level-2 subtables (11..15 bits) are heavily exercised
    // for literals, lengths, and EOB!
    // Kraft sum check:
    //   len 2:  2 codes -> 2/4 = 0.5
    //   len 3:  1 code  -> 1/8 = 0.125
    //   len 4:  1 code  -> 1/16 = 0.0625
    //   len 5:  2 codes -> 2/32 = 0.0625
    //   len 8:  16 codes -> 16/256 = 0.0625
    //   len 10: 64 codes -> 64/1024 = 0.0625
    //   len 11: 64 codes -> 64/2048 = 0.03125
    //   len 12: 64 codes -> 64/4096 = 0.015625
    //   len 13: 32 codes -> 32/8192 = 0.00390625
    //   len 14: 24 codes -> 24/16384 = 0.00146484375
    //   len 15: 16 codes -> 16/32768 = 0.00048828125
    // Total Kraft sum = 0.9277... <= 1.0 (valid canonical tree, 286 symbols, codes up to 15 bits!).
    std::vector<uint8_t> lit_lens(286u, 0u);
    lit_lens[0] = 2;
    lit_lens[1] = 2;
    lit_lens[2] = 3;
    lit_lens[3] = 4;
    lit_lens[4] = 5;
    lit_lens[5] = 5;
    for (size_t i = 6; i < 22; ++i) lit_lens[i] = 8;
    for (size_t i = 22; i < 86; ++i) lit_lens[i] = 10;
    for (size_t i = 86; i < 150; ++i) lit_lens[i] = 11;   // Level-2 (sub_bits >= 1)
    for (size_t i = 150; i < 214; ++i) lit_lens[i] = 12;  // Level-2 (sub_bits >= 2)
    for (size_t i = 214; i < 246; ++i) lit_lens[i] = 13;  // Level-2 (sub_bits >= 3)
    for (size_t i = 246; i < 256; ++i) lit_lens[i] = 14;  // Level-2 (sub_bits >= 4)
    lit_lens[256] = 15;                                   // EOB is 15 bits (Level-2!)
    for (size_t i = 257; i < 271; ++i) lit_lens[i] = 14;  // Lengths 3..30 are 14 bits (Level-2!)
    for (size_t i = 271; i < 286; ++i) lit_lens[i] = 15;  // Lengths 31..258 are 15 bits (Level-2!)

    // Construct a valid canonical Dist table (30 symbols) with codes spanning lengths 2..15
    // so DistTable Level-2 subtables (10..15 bits, primary=9) are heavily exercised too!
    // Kraft sum: 1/4 + 1/8 + 1/16 + 1/32 + 1/64 + 1/128 + 1/256 + 2/512 (= 0.5) +
    //            4/1024 + 4/2048 + 4/4096 + 4/8192 + 3/16384 + 2/32768 (~0.5074 <= 1.0).
    std::vector<uint8_t> dist_lens(30u, 0u);
    dist_lens[0] = 2;
    dist_lens[1] = 3;
    dist_lens[2] = 4;
    dist_lens[3] = 5;
    dist_lens[4] = 6;
    dist_lens[5] = 7;
    dist_lens[6] = 8;
    dist_lens[7] = 9;
    dist_lens[8] = 9;
    for (size_t i = 9; i < 13; ++i) dist_lens[i] = 10;   // Level-2
    for (size_t i = 13; i < 17; ++i) dist_lens[i] = 11;  // Level-2
    for (size_t i = 17; i < 21; ++i) dist_lens[i] = 12;  // Level-2
    for (size_t i = 21; i < 25; ++i) dist_lens[i] = 13;  // Level-2
    for (size_t i = 25; i < 28; ++i) dist_lens[i] = 14;  // Level-2
    dist_lens[28] = 15;                                  // Level-2 (dist 16385..24576, 13 extra bits!)
    dist_lens[29] = 15;                                  // Level-2 (dist 24577..32768, 13 extra bits!)

    std::vector<Token> tokens;
    tokens.reserve(50000u);
    // Emit all 256 byte values repeatedly (covering 2-bit through 14-bit literals) to fill 33 KiB history.
    for (int round = 0; round < 130; ++round) {
        for (int b = 0; b < 256; ++b) {
            tokens.push_back(Token::literal(static_cast<uint8_t>((b + round * 17) & 0xFF)));
        }
    }
    // Emit worst-case 48-bit matches (15-bit litlen + 5-bit lextra + 15-bit dist + 13-bit dextra)
    // preceded by 0, 1, 2, 3, and 4 primary literals!
    for (int pre_lits = 0; pre_lits <= 4; ++pre_lits) {
        for (uint16_t dist : {uint16_t{1}, uint16_t{2}, uint16_t{3}, uint16_t{4}, uint16_t{5},
                              uint16_t{6}, uint16_t{7}, uint16_t{8}, uint16_t{17}, uint16_t{129},
                              uint16_t{1025}, uint16_t{8193}, uint16_t{20000}, uint16_t{32768}}) {
            for (int k = 0; k < pre_lits; ++k) {
                tokens.push_back(Token::literal(static_cast<uint8_t>(k & 1)));  // 2-bit primary literal
            }
            tokens.push_back(Token::match(258, dist));  // 15-bit length code!
            for (int k = 0; k < pre_lits; ++k) {
                tokens.push_back(Token::literal(static_cast<uint8_t>(250 + k)));  // 14-bit subtable literal!
            }
            tokens.push_back(Token::match(37, dist));  // 15-bit length + extra bits!
        }
    }
    // End with 14-bit literals + 15-bit match + 15-bit EOB right in the tail loop.
    tokens.push_back(Token::literal(255));
    tokens.push_back(Token::match(11, 32768));

    const std::vector<uint8_t> expected = apply_tokens(tokens);
    BitWriter bw;
    write_dynamic_block(bw, lit_lens, dist_lens, tokens, true);
    bw.align_byte();
    verify_inflate_exact(bw.out, expected, false);
    verify_inflate_exact(wrap_zlib(bw.out, expected), expected, true);
}

void test_inflater_multiblock_and_all_byte_truncations() {
    // Mix stored + fixed + dynamic (with 0-distance-code literal-only block) + dynamic (with matches).
    std::vector<uint8_t> stored_part(513u);
    for (size_t i = 0; i < stored_part.size(); ++i) {
        stored_part[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }

    std::vector<Token> fixed_tokens;
    for (int i = 0; i < 64; ++i) fixed_tokens.push_back(Token::literal(static_cast<uint8_t>(i)));
    fixed_tokens.push_back(Token::match(40, 7));
    fixed_tokens.push_back(Token::match(32, 1));
    fixed_tokens.push_back(Token::match(50, 3));

    // Dynamic block with 0 distance codes (ndist=1, dist_lens={0}), pure literals.
    std::vector<uint8_t> lit_only_lens(257u, 9u);
    lit_only_lens[256] = 1u;  // EOB = 1 bit, literals 0..255 = 9 bits (Kraft sum = 0.5 + 256/512 = 1.0)
    std::vector<uint8_t> zero_dist_lens(1u, 0u);
    std::vector<Token> lit_only_tokens;
    for (int i = 0; i < 120; ++i) {
        lit_only_tokens.push_back(Token::literal(static_cast<uint8_t>((i * 11u) & 0xFFu)));
    }

    // Dynamic block with incomplete 1-code distance table (dist_lens = {1}, only dist=1 valid).
    std::vector<uint8_t> lit_rle_lens(286u, 0u);
    lit_rle_lens[65] = 2;   // 'A'
    lit_rle_lens[256] = 2;  // EOB
    lit_rle_lens[285] = 1;  // length 258
    std::vector<uint8_t> one_dist_lens(1u, 1u);  // only distance 1
    std::vector<Token> rle_tokens = {Token::literal('A'), Token::match(258, 1), Token::match(258, 1)};

    BitWriter bw;
    write_stored_block(bw, stored_part.data(), stored_part.size(), false);
    write_fixed_block(bw, fixed_tokens, false);
    write_dynamic_block(bw, lit_only_lens, zero_dist_lens, lit_only_tokens, false);
    write_dynamic_block(bw, lit_rle_lens, one_dist_lens, rle_tokens, true);
    bw.align_byte();

    std::vector<uint8_t> expected = stored_part;
    auto append_tokens = [&](const std::vector<Token>& toks) {
        for (const Token& t : toks) {
            if (!t.is_match) {
                expected.push_back(t.lit);
            } else {
                const size_t base = expected.size() - t.distance;
                for (uint16_t i = 0; i < t.length; ++i) {
                    expected.push_back(expected[base + i]);
                }
            }
        }
    };
    append_tokens(fixed_tokens);
    append_tokens(lit_only_tokens);
    append_tokens(rle_tokens);

    const std::vector<uint8_t> z = wrap_zlib(bw.out, expected);
    verify_inflate_exact(z, expected, true);

    // Truncate at EVERY single byte length [0 .. z.size() - 1]: must NEVER succeed or crash.
    std::vector<uint8_t> scratch(expected.size() + 64u);
    for (size_t trunc_len = 0u; trunc_len < z.size(); ++trunc_len) {
        size_t produced = 0;
        const ga::InflateStatus st =
            ga::inflate_stream(z.data(), trunc_len, scratch.data(), scratch.size(), &produced);
        CHECK(st == ga::InflateStatus::Truncated);
    }

    // Error cases: preset dict, invalid symbol 286 in fixed block, distance > out, invalid dist code.
    {
        const uint8_t fdict[6] = {0x78u, 0xBBu, 0x03u, 0x00u, 0x00u, 0x01u};
        size_t n = 0;
        CHECK(ga::inflate_stream(fdict, sizeof(fdict), scratch.data(), scratch.size(), &n) ==
              ga::InflateStatus::BadHeader);
    }
    {
        // Fixed block containing invalid litlen symbol 286 (8-bit code 0b11000110 -> reversed 0b01100011).
        BitWriter bad_bw;
        bad_bw.put_bits(1u, 1);  // final
        bad_bw.put_bits(1u, 2);  // fixed
        const CanonicalCodes flit = fixed_lit_codes();
        bad_bw.put_sym(flit, 286u);
        // Pad enough bytes so this triggers inside the fast loop AND in a short stream!
        for (int i = 0; i < 32; ++i) bad_bw.put_bits(0u, 8);
        bad_bw.align_byte();
        size_t n = 0;
        CHECK(ga::inflate_stream(bad_bw.out.data(), bad_bw.out.size(), scratch.data(), scratch.size(), &n) ==
              ga::InflateStatus::BadData);
    }
    {
        // Distance exceeding out inside fast loop (padded input, large output buffer).
        BitWriter bad_bw;
        bad_bw.put_bits(1u, 1);
        bad_bw.put_bits(1u, 2);
        const CanonicalCodes flit = fixed_lit_codes();
        const CanonicalCodes fdist = fixed_dist_codes();
        bad_bw.put_sym(flit, 'X');
        bad_bw.put_sym(flit, 257u);  // length 3
        bad_bw.put_sym(fdist, 1u);   // distance 2 (> out == 1)
        for (int i = 0; i < 32; ++i) bad_bw.put_bits(0u, 8);
        bad_bw.align_byte();
        size_t n = 0;
        CHECK(ga::inflate_stream(bad_bw.out.data(), bad_bw.out.size(), scratch.data(), scratch.size(), &n) ==
              ga::InflateStatus::BadData);
    }
}

void test_inflater_throughput_benchmark() {
    // Realistic 4 MiB mixed literal + LZ77 match dynamic-Huffman zlib stream.
    constexpr size_t kTargetBytes = 4u * 1024u * 1024u;
    std::vector<Token> tokens;
    tokens.reserve(kTargetBytes / 4u);
    size_t produced_est = 0;
    uint32_t state = 0x51A7F3C1u;

    // Seed 32 KiB dictionary window.
    for (int i = 0; i < 32768; ++i) {
        state = state * 1664525u + 1013904223u;
        tokens.push_back(Token::literal(static_cast<uint8_t>((state >> 24) & 0x3Fu)));
        ++produced_est;
    }
    while (produced_est + 64u < kTargetBytes) {
        // Mix of 2..6 literals and 8..48-byte matches (typical game archive distribution).
        const int nlits = static_cast<int>((state >> 20) & 3u) + 2;
        for (int k = 0; k < nlits; ++k) {
            state = state * 1664525u + 1013904223u;
            tokens.push_back(Token::literal(static_cast<uint8_t>((state >> 24) & 0x3Fu)));
            ++produced_est;
        }
        state = state * 1664525u + 1013904223u;
        const uint16_t mlen = static_cast<uint16_t>(8u + ((state >> 16) % 41u));
        const uint16_t mdist = static_cast<uint16_t>(16u + (state % 16384u));
        tokens.push_back(Token::match(mlen, mdist));
        produced_est += mlen;
    }

    const std::vector<uint8_t> expected = apply_tokens(tokens);
    BitWriter bw;
    write_fixed_block(bw, tokens, true);
    bw.align_byte();
    const std::vector<uint8_t> z = wrap_zlib(bw.out, expected);

    std::vector<uint8_t> out(expected.size());
    size_t produced = 0;
    // Warmup + bit-exact check.
    CHECK(ga::inflate_stream(z.data(), z.size(), out.data(), out.size(), &produced) == ga::InflateStatus::Ok);
    CHECK(produced == expected.size());
    CHECK(std::memcmp(out.data(), expected.data(), expected.size()) == 0);

    constexpr int kIters = 8;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        const ga::InflateStatus st = ga::inflate_stream(z.data(), z.size(), out.data(), out.size(), &produced);
        CHECK(st == ga::InflateStatus::Ok && produced == expected.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double total_mib = (static_cast<double>(expected.size()) * kIters) / (1024.0 * 1024.0);
    const double mib_per_sec = secs > 0.0 ? (total_mib / secs) : 0.0;
    std::printf("[bench] inflate_stream: %.1f MiB in %.2f ms (%.1f MiB/s)\n",
                total_mib, secs * 1000.0, mib_per_sec);
}

// ---------------------------------------------------------------------------
// 2. HTTPFS batch coalescing (128 reqs / 16 MiB) + bounded staging + concurrency
// ---------------------------------------------------------------------------

uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<uint64_t> args) {
    uint64_t vtable = 0;
    CHECK(com::read_guest(obj, &vtable, sizeof(vtable)));
    uint64_t fn = 0;
    CHECK(com::read_guest(vtable + static_cast<uint64_t>(slot) * 8u, &fn, sizeof(fn)));
    playgta6::GuestState st{};
    st.gpr[playgta6::GuestReg::Rcx] = obj;
    const size_t kRegs[] = {playgta6::GuestReg::Rdx, playgta6::GuestReg::R8, playgta6::GuestReg::R9};
    uint64_t stack_buf[12] = {};
    const uint64_t rsp = com::guest_alloc(sizeof(stack_buf));
    st.gpr[playgta6::GuestReg::Rsp] = rsp;
    size_t idx = 0;
    for (uint64_t a : args) {
        if (idx < 3) {
            st.gpr[kRegs[idx]] = a;
        } else {
            stack_buf[5 + (idx - 3)] = a;
        }
        ++idx;
    }
    CHECK(com::write_guest(rsp, stack_buf, sizeof(stack_buf)));
    __playgta6_indirect_call(&st, fn);
    com::guest_free(rsp);
    return st.gpr[playgta6::GuestReg::Rax];
}

bool wait_status(uint64_t status_obj, uint32_t slot) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((vcall(status_obj, 3, {slot}) & 0xFFu) == 0u &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return (vcall(status_obj, 3, {slot}) & 0xFFu) != 0u;
}

void test_httpfs_batch_coalescing_and_worker_concurrency() {
    // Verify wasm_boot.h worker bounds and Chrome safety defaults.
    CHECK(playgta6::boot::kDefaultDStorageWorkerThreads == 4u);
#ifdef __EMSCRIPTEN__
    CHECK(playgta6::boot::kMaxDStorageWorkerThreads == 8u);
#else
    CHECK(playgta6::boot::kMaxDStorageWorkerThreads == 16u);
#endif
    CHECK(playgta6::boot::clamp_dstorage_worker_threads(6u) == 6u);

    os::VirtualMemoryArena arena;
    win32::set_vmem_arena(&arena);
    com::reset_com_bridge();
    ga::reset_xbox_scarlett_guest();
    os::scarlett::reset_dstorage_for_testing();
    win32::set_httpfs_client(nullptr);

    constexpr size_t kMiB = 1024u * 1024u;
    constexpr size_t kArchiveBytes = 14u * kMiB;
    std::vector<uint8_t> archive(kArchiveBytes);
    for (size_t i = 0; i < kArchiveBytes; ++i) {
        archive[i] = static_cast<uint8_t>((i * 37u + (i >> 9) * 13u + 5u) & 0xFFu);
    }

    std::mutex mu;
    std::condition_variable cv;
    int in_flight = 0;
    int max_in_flight = 0;
    int arrived = 0;
    int read_calls = 0;
    int barrier_target = 1;
    size_t max_read_len = 0;

    auto reset_probe = [&](int target) {
        std::lock_guard<std::mutex> lock(mu);
        in_flight = 0;
        max_in_flight = 0;
        arrived = 0;
        read_calls = 0;
        barrier_target = target;
        max_read_len = 0;
    };

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = playgta6::boot::kDefaultWin32HttpfsBridgeChunkBytes;  // 4 MiB
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/fast_coalesce.ttpf" ? 61 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 61) return -1;
        {
            std::unique_lock<std::mutex> lock(mu);
            ++in_flight;
            ++arrived;
            ++read_calls;
            if (len > max_read_len) {
                max_read_len = len;
            }
            if (in_flight > max_in_flight) {
                max_in_flight = in_flight;
            }
            cv.notify_all();
            if (barrier_target > 1) {
                // Generous: the barrier releases the instant the last worker arrives. A short timeout let the first
                // arrivals give up (and drop out of in_flight) when a loaded CI runner started the helper threads late.
                cv.wait_for(lock, std::chrono::seconds(20),
                            [&] { return arrived >= barrier_target; });
            }
        }
        const size_t n = offset >= archive.size() ? 0u : std::min<size_t>(len, archive.size() - offset);
        if (n > 0u) {
            std::memcpy(dst, archive.data() + offset, n);
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            --in_flight;
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 61; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    const uint64_t factory_out = com::guest_alloc(8);
    const uint64_t iid_factory = com::guest_alloc(sizeof(ga::kIidDStorageFactory));
    const uint64_t iid_file = com::guest_alloc(sizeof(ga::kIidDStorageFile));
    const uint64_t iid_queue = com::guest_alloc(sizeof(ga::kIidDStorageQueue));
    const uint64_t iid_status = com::guest_alloc(sizeof(ga::kIidDStorageStatusArray));
    CHECK(com::write_guest(iid_factory, &ga::kIidDStorageFactory, sizeof(ga::kIidDStorageFactory)));
    CHECK(com::write_guest(iid_file, &ga::kIidDStorageFile, sizeof(ga::kIidDStorageFile)));
    CHECK(com::write_guest(iid_queue, &ga::kIidDStorageQueue, sizeof(ga::kIidDStorageQueue)));
    CHECK(com::write_guest(iid_status, &ga::kIidDStorageStatusArray, sizeof(ga::kIidDStorageStatusArray)));

    {
        playgta6::GuestState st{};
        st.gpr[playgta6::GuestReg::Rcx] = iid_factory;
        st.gpr[playgta6::GuestReg::Rdx] = factory_out;
        pg6_gthunk_dstorage_get_factory(&st);
        CHECK(static_cast<int32_t>(st.gpr[playgta6::GuestReg::Rax]) == 0);
    }
    uint64_t factory = 0;
    CHECK(com::read_guest(factory_out, &factory, 8) && factory != 0);

    const std::u16string path_w = u"G:\\data\\fast_coalesce.ttpf";
    const uint64_t path_va = com::guest_alloc((path_w.size() + 1u) * 2u);
    CHECK(com::write_guest(path_va, path_w.data(), (path_w.size() + 1u) * 2u));
    const uint64_t file_out = com::guest_alloc(8);
    CHECK(static_cast<int32_t>(vcall(factory, 4, {path_va, iid_file, file_out})) == 0);
    uint64_t file = 0;
    CHECK(com::read_guest(file_out, &file, 8) && file != 0);

    ga::DStorageQueueDesc qdesc{};
    qdesc.source_type = 0;
    qdesc.capacity = 256;
    qdesc.device = 1;
    const uint64_t qdesc_va = com::guest_alloc(sizeof(qdesc));
    CHECK(com::write_guest(qdesc_va, &qdesc, sizeof(qdesc)));
    const uint64_t queue_out = com::guest_alloc(8);
    CHECK(static_cast<int32_t>(vcall(factory, 10, {qdesc_va, iid_queue, queue_out})) == 0);
    uint64_t queue = 0;
    CHECK(com::read_guest(queue_out, &queue, 8) && queue != 0);

    const uint64_t status_out = com::guest_alloc(8);
    CHECK(static_cast<int32_t>(vcall(factory, 5, {8, 0, iid_status, status_out})) == 0);
    uint64_t status = 0;
    CHECK(com::read_guest(status_out, &status, 8) && status != 0);

    auto enqueue_plain = [&](uint64_t offset, uint32_t size, uint64_t dst) {
        ga::DStorageRequest req{};
        req.source = file;
        req.source_offset = offset;
        req.source_size = size;
        req.destination = dst;
        req.destination_size = size;
        const uint64_t req_va = com::guest_alloc(sizeof(req));
        CHECK(com::write_guest(req_va, &req, sizeof(req)));
        vcall(queue, 3, {req_va});
        com::guest_free(req_va);
    };

    // 2a. HTTPFS 128-request batch window: submit 100 interleaved 4 KiB requests across 400 KiB
    //     (evens first, then odds). With the raised 128-request HTTPFS cap, all 100 land in ONE
    //     slice and sort/coalesce into a SINGLE 400 KiB read instead of 2 fragmented reads!
    ga::set_dstorage_worker_threads(1u);
    {
        constexpr size_t kReqs = 100u;
        constexpr uint32_t kChunk = 4096u;
        const uint64_t dst = com::guest_alloc(kReqs * kChunk);
        reset_probe(1);
        for (size_t i = 0; i < kReqs; i += 2u) {
            enqueue_plain(i * kChunk, kChunk, dst + i * kChunk);
        }
        for (size_t i = 1; i < kReqs; i += 2u) {
            enqueue_plain(i * kChunk, kChunk, dst + i * kChunk);
        }
        vcall(queue, 4, {status, 0});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 0));
        CHECK(static_cast<int32_t>(vcall(status, 4, {0})) == 0);
        CHECK(read_calls == 1);
        CHECK(max_read_len == kReqs * kChunk);
        std::vector<uint8_t> got(kReqs * kChunk);
        CHECK(com::read_guest(dst, got.data(), got.size()));
        CHECK(std::memcmp(got.data(), archive.data(), got.size()) == 0);
        com::guest_free(dst);
    }

    // 2b. HTTPFS 16 MiB batch source-byte window with bounded 4 MiB staging spans:
    //     submit 6 x 2 MiB requests (= 12 MiB > old 8 MiB cap, <= 16 MiB HTTPFS cap) with 6 workers.
    //     All 6 execute concurrently in ONE slice (max_in_flight == 6) while every read stays <= 4 MiB!
    ga::set_dstorage_worker_threads(4u);
    ga::set_dstorage_burst_worker_threads(6u, /*runtime_thread_ceiling=*/12u);
    {
        constexpr size_t kSpans = 6u;
        constexpr uint32_t kSpanBytes = 2u * kMiB;
        // 2 MiB + 320 KiB stride: separated by > 256 KiB (and > max_span 4 MiB if merged anyway!).
        constexpr uint64_t kStride = 2u * kMiB + 320u * 1024u;
        uint64_t dsts[kSpans]{};
        for (size_t i = 0; i < kSpans; ++i) {
            dsts[i] = com::guest_alloc(kSpanBytes);
        }
        reset_probe(6);
        for (size_t i = 0; i < kSpans; ++i) {
            enqueue_plain(static_cast<uint64_t>(i) * kStride, kSpanBytes, dsts[i]);
        }
        vcall(queue, 4, {status, 1});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 1));
        CHECK(static_cast<int32_t>(vcall(status, 4, {1})) == 0);
        CHECK(max_in_flight == 6);
        CHECK(ga::dstorage_active_worker_count() == 6u);
        CHECK(max_read_len <= 4u * kMiB);  // staging memory stays strictly bounded to 4 MiB!
        std::vector<uint8_t> got(kSpanBytes);
        for (size_t i = 0; i < kSpans; ++i) {
            CHECK(com::read_guest(dsts[i], got.data(), kSpanBytes));
            CHECK(std::memcmp(got.data(), archive.data() + static_cast<size_t>(i) * kStride, kSpanBytes) == 0);
            com::guest_free(dsts[i]);
        }
    }

    // 2c. Explicit set_dstorage_batch_limits(32, 4 MiB) overrides HTTPFS defaults, and (0, 0) restores them.
    {
        ga::set_dstorage_worker_threads(1u);
        ga::set_dstorage_batch_limits(32u, 4u * kMiB);
        constexpr size_t kReqs = 64u;
        constexpr uint32_t kChunk = 4096u;
        const uint64_t dst = com::guest_alloc(kReqs * kChunk);
        reset_probe(1);
        for (size_t i = 0; i < kReqs; i += 2u) {
            enqueue_plain(i * kChunk, kChunk, dst + i * kChunk);
        }
        for (size_t i = 1; i < kReqs; i += 2u) {
            enqueue_plain(i * kChunk, kChunk, dst + i * kChunk);
        }
        vcall(queue, 4, {status, 2});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 2));
        CHECK(read_calls == 2);  // split into 2 x 32-request slices!

        // Restore HTTPFS adaptive limits via (0, 0) -> back to 1 coalesced read.
        ga::set_dstorage_batch_limits(0u, 0u);
        reset_probe(1);
        for (size_t i = 0; i < kReqs; i += 2u) {
            enqueue_plain(i * kChunk, kChunk, dst + i * kChunk);
        }
        for (size_t i = 1; i < kReqs; i += 2u) {
            enqueue_plain(i * kChunk, kChunk, dst + i * kChunk);
        }
        vcall(queue, 4, {status, 3});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 3));
        CHECK(read_calls == 1);
        com::guest_free(dst);
    }

    // 2d. 512 KiB coalescing gap verification (explicit on native, automatic on __EMSCRIPTEN__).
    {
        constexpr uint32_t kChunk = 4096u;
        const uint64_t dst0 = com::guest_alloc(kChunk);
        const uint64_t dst1 = com::guest_alloc(kChunk);
#ifndef __EMSCRIPTEN__
        ga::set_dstorage_coalescing(512u * 1024u, 4u * kMiB);
#endif
        reset_probe(1);
        enqueue_plain(0u, kChunk, dst0);
        enqueue_plain(kChunk + 400u * 1024u, kChunk, dst1);  // 400 KiB gap <= 512 KiB
        vcall(queue, 4, {status, 4});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 4));
        CHECK(read_calls == 1);

        reset_probe(1);
        enqueue_plain(0u, kChunk, dst0);
        enqueue_plain(kChunk + 600u * 1024u, kChunk, dst1);  // 600 KiB gap > 512 KiB
        vcall(queue, 4, {status, 5});
        vcall(queue, 6, {});
        CHECK(wait_status(status, 5));
        CHECK(read_calls == 2);
        com::guest_free(dst0);
        com::guest_free(dst1);
    }

    // 2e. Chrome 64-pthread total-thread safety ceiling: when live total Wasm threads reach 62
    //     (matching Chrome Iter 8!), 4 base workers CAN still burst to 6 (total = 64 <= 64),
    //     and when live total Wasm threads are already 64, burst stays strictly at <= 4!
    {
        // Reset cleanly so active workers start fresh at 0.
        vcall(queue, 8, {});
        vcall(status, 2, {});
        vcall(queue, 2, {});
        vcall(file, 3, {});
        vcall(file, 2, {});
        vcall(factory, 2, {});
        ga::reset_xbox_scarlett_guest();
        CHECK(ga::dstorage_active_worker_count() == 0u);

        {
            playgta6::GuestState st{};
            st.gpr[playgta6::GuestReg::Rcx] = iid_factory;
            st.gpr[playgta6::GuestReg::Rdx] = factory_out;
            pg6_gthunk_dstorage_get_factory(&st);
            CHECK(static_cast<int32_t>(st.gpr[playgta6::GuestReg::Rax]) == 0);
        }
        CHECK(com::read_guest(factory_out, &factory, 8) && factory != 0);
        CHECK(static_cast<int32_t>(vcall(factory, 4, {path_va, iid_file, file_out})) == 0);
        CHECK(com::read_guest(file_out, &file, 8) && file != 0);
        CHECK(static_cast<int32_t>(vcall(factory, 10, {qdesc_va, iid_queue, queue_out})) == 0);
        CHECK(com::read_guest(queue_out, &queue, 8) && queue != 0);
        CHECK(static_cast<int32_t>(vcall(factory, 5, {8, 0, iid_status, status_out})) == 0);
        CHECK(com::read_guest(status_out, &status, 8) && status != 0);

        ga::set_dstorage_worker_threads(4u);
        ga::set_dstorage_burst_worker_threads(6u, /*runtime_thread_ceiling=*/0u);
        ga::set_dstorage_coalescing(64u * 1024u, 4u * kMiB);

        constexpr uint32_t kReqLen = 4096u;
        constexpr uint64_t kStride = 128u * 1024u;
        uint64_t dsts[6]{};
        for (int i = 0; i < 6; ++i) {
            dsts[i] = com::guest_alloc(kReqLen);
        }

        // Simulate 57 other live Wasm threads (1 main + 57 guards + 4 base DStorage = 62, Iter 8!).
        // Burst ceiling is 64 -> headroom = 2 -> bursts 4 -> 6 workers (total = 64 <= 64)!
        {
            std::array<os::ScopedRuntimeWasmThread, 57> guards;
            reset_probe(6);
            for (int i = 0; i < 6; ++i) {
                enqueue_plain(static_cast<uint64_t>(i) * kStride, kReqLen, dsts[i]);
            }
            vcall(queue, 4, {status, 0});
            vcall(queue, 6, {});
            CHECK(wait_status(status, 0));
            CHECK(max_in_flight == 6);
            CHECK(ga::dstorage_active_worker_count() == 6u);
            CHECK(os::exact_wasm_equivalent_threads(0u) <= 64u);
            (void)guards;
        }

        // Wait for excess burst workers (5..6) to fast-retire back to <= 4.
        bool retired = false;
        for (int i = 0; i < 120; ++i) {
            if (ga::dstorage_active_worker_count() <= 4u) {
                retired = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(retired);

        // Simulate 59 other live Wasm threads (1 main + 59 guards + 4 base DStorage = 64 -> 0 headroom!).
        // Must NOT burst beyond base 4!
        {
            std::array<os::ScopedRuntimeWasmThread, 59> guards;
            reset_probe(4);
            for (int i = 0; i < 6; ++i) {
                enqueue_plain(static_cast<uint64_t>(i) * kStride, kReqLen, dsts[i]);
            }
            vcall(queue, 4, {status, 1});
            vcall(queue, 6, {});
            CHECK(wait_status(status, 1));
            CHECK(ga::dstorage_active_worker_count() <= 4u);
            CHECK(max_in_flight <= 4);
            CHECK(os::exact_wasm_equivalent_threads(0u) <= 64u);
            (void)guards;
        }

        for (int i = 0; i < 6; ++i) {
            com::guest_free(dsts[i]);
        }
    }

    vcall(queue, 8, {});
    vcall(status, 2, {});
    vcall(queue, 2, {});
    vcall(file, 3, {});
    vcall(file, 2, {});
    vcall(factory, 2, {});
    com::guest_free(status_out);
    com::guest_free(queue_out);
    com::guest_free(qdesc_va);
    com::guest_free(file_out);
    com::guest_free(path_va);
    com::guest_free(iid_status);
    com::guest_free(iid_queue);
    com::guest_free(iid_file);
    com::guest_free(iid_factory);
    com::guest_free(factory_out);
    win32::set_httpfs_client(nullptr);
    ga::reset_xbox_scarlett_guest();
    os::scarlett::reset_dstorage_for_testing();
    com::reset_com_bridge();
    win32::set_vmem_arena(nullptr);
}

}  // namespace

int main() {
    test_inflater_empty_and_stored();
    test_inflater_all_distances_and_lengths_fixed();
    test_inflater_dynamic_level2_subtables_15bit();
    test_inflater_multiblock_and_all_byte_truncations();
    test_inflater_throughput_benchmark();
    test_httpfs_batch_coalescing_and_worker_concurrency();

    if (g_failures != 0) {
        std::fprintf(stderr, "%d test(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test_dstorage_inflater_fast: ok\n");
    return 0;
}
