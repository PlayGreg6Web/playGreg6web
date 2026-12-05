#include "gpu/storage_block_diff.h"

#include <algorithm>
#include <cstring>

namespace playgta6::gpu::storage_block_diff {

namespace {

uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDull;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ull;
    x ^= x >> 33;
    return x;
}

uint64_t hash_block(const uint8_t* p, size_t n) {
    // Two lanes so the multiplies overlap; the length is mixed in (a shorter last block differs).
    uint64_t a = 0x9E3779B97F4A7C15ull ^ n;
    uint64_t b = 0xC2B2AE3D27D4EB4Full;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        a = (a ^ mix(w0)) * 0x9E3779B97F4A7C15ull;
        b = (b ^ mix(w1)) * 0xC2B2AE3D27D4EB4Full;
    }
    if (i < n) {
        uint64_t w[2] = {0, 0};
        std::memcpy(w, p + i, n - i);
        a = (a ^ mix(w[0])) * 0x9E3779B97F4A7C15ull;
        b = (b ^ mix(w[1] + 1)) * 0xC2B2AE3D27D4EB4Full;
    }
    return mix(a ^ (b + 0x165667B19E3779F9ull));
}

// Writes [begin, end) of `src`; `end == size` with size % 4 != 0 pads the tail to 4.
uint64_t write_run(CommandEncoder& encoder, uint32_t buffer_id, uint64_t home_offset, const uint8_t* src,
                   uint64_t size, uint64_t begin, uint64_t end, uint64_t max_packet_bytes) {
    const uint64_t body_end = end == size ? end & ~uint64_t{3} : end;
    for (uint64_t off = begin; off < body_end; off += max_packet_bytes) {
        const uint64_t n = std::min(max_packet_bytes, body_end - off);
        encoder.write_buffer(buffer_id, static_cast<uint32_t>(home_offset + off), src + off, static_cast<uint32_t>(n));
    }
    if (body_end < end) {
        uint8_t tail[4] = {0, 0, 0, 0};
        std::memcpy(tail, src + body_end, static_cast<size_t>(end - body_end));
        encoder.write_buffer(buffer_id, static_cast<uint32_t>(home_offset + body_end), tail, sizeof(tail));
        return body_end - begin + sizeof(tail);
    }
    return end - begin;
}

}  // namespace

void hash_blocks(const uint8_t* data, uint64_t size, std::vector<uint64_t>* out) {
    const size_t blocks = static_cast<size_t>((size + kBlockBytes - 1) / kBlockBytes);
    out->resize(blocks);
    for (size_t b = 0; b < blocks; ++b) {
        const uint64_t off = uint64_t{b} * kBlockBytes;
        (*out)[b] = hash_block(data + off, static_cast<size_t>(std::min(kBlockBytes, size - off)));
    }
}

uint64_t encode_changed(CommandEncoder& encoder, uint32_t buffer_id, uint64_t home_offset, const uint8_t* src,
                        uint64_t size, const std::vector<uint64_t>& prev, const std::vector<uint64_t>& cur,
                        uint64_t max_packet_bytes) {
    if (size == 0 || max_packet_bytes < 4) {
        return 0;
    }
    max_packet_bytes &= ~uint64_t{3};
    if (prev.size() != cur.size()) {
        return write_run(encoder, buffer_id, home_offset, src, size, 0, size, max_packet_bytes);
    }
    uint64_t written = 0;
    size_t b = 0;
    while (b < cur.size()) {
        if (prev[b] == cur[b]) {
            ++b;
            continue;
        }
        size_t e = b + 1;
        while (e < cur.size() && prev[e] != cur[e]) {
            ++e;
        }
        const uint64_t begin = uint64_t{b} * kBlockBytes;
        const uint64_t end = std::min(size, uint64_t{e} * kBlockBytes);
        written += write_run(encoder, buffer_id, home_offset, src, size, begin, end, max_packet_bytes);
        b = e;
    }
    return written;
}

}  // namespace playgta6::gpu::storage_block_diff
