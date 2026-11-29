// Native executor: dispatch watch (#663 hang diagnosis; --watch-gpu-va cs:0x<hash>). Every dispatch of a
// watched compute shader is logged with its arguments (direct: requested and clamped workgroup counts;
// indirect: the argument buffer, offset and the three counts the GPU reads, after the clamp pass) and every
// buffer its bound groups give it (buffer id, size, entry offset, dynamic offset), plus the contents of each
// bound range read back right before the dispatch. The pass ends at the dispatch, the copies go into the
// same encoder, everything encoded so far is submitted and the read-back is waited for, so the line of the
// dispatch that hangs the GPU is printed before that dispatch is submitted. Diagnosis only: it drains the GPU
// once per watched dispatch. Pure logic here (spec parsing, copy ranges, formatting), no GPU.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace playgta6::gpu::native_exec {

// Bytes read back per bound range (from its start), and dwords printed of one.
inline constexpr uint64_t kDispatchWatchCopyCap = 4096;
inline constexpr size_t kDispatchWatchPrintWords = 128;

// Takes the `cs:0x<hash>` entries out of a --watch-gpu-va spec: their hashes go to `hashes`, every other
// entry stays in `rest` (comma-separated, for gpu::va_watch::configure). False + message on a malformed hash.
inline bool take_dispatch_watch(std::string_view spec, std::string* rest, std::vector<uint64_t>* hashes,
                                std::string* error) {
    rest->clear();
    size_t at = 0;
    while (at <= spec.size()) {
        size_t comma = spec.find(',', at);
        if (comma == std::string_view::npos) comma = spec.size();
        std::string_view item = spec.substr(at, comma - at);
        while (!item.empty() && item.front() == ' ') item.remove_prefix(1);
        while (!item.empty() && item.back() == ' ') item.remove_suffix(1);
        at = comma + 1;
        if (item.empty()) continue;
        if (item.substr(0, 3) != "cs:") {
            if (!rest->empty()) *rest += ',';
            rest->append(item);
            continue;
        }
        const std::string h(item.substr(3));
        char* end = nullptr;
        const unsigned long long v = h.empty() ? 0 : std::strtoull(h.c_str(), &end, 16);
        if (h.empty() || *end != '\0' || v == 0) {
            if (error) *error = "bad shader hash in '" + std::string(item) + "' (want cs:0x<16 hex>)";
            return false;
        }
        hashes->push_back(v);
    }
    return true;
}

// The bound range's start: the entry's offset plus its dynamic offset (dyn_rank -1 = static, or a rank the
// SetBindGroup did not give).
inline uint64_t watch_bound_offset(uint64_t entry_offset, int dyn_rank, const std::vector<uint32_t>& dynamic) {
    if (dyn_rank < 0 || static_cast<size_t>(dyn_rank) >= dynamic.size()) return entry_offset;
    return entry_offset + dynamic[static_cast<size_t>(dyn_rank)];
}

// The copy of [offset, offset + size) of a buffer of `buffer_size` bytes that CopyBufferToBuffer accepts:
// at most `cap` bytes, inside the buffer, offset and size multiples of 4 (the offset is rounded down).
// False when nothing can be copied.
struct WatchCopy {
    uint64_t offset = 0;
    uint64_t size = 0;
};
inline bool watch_copy_range(uint64_t buffer_size, uint64_t offset, uint64_t size, uint64_t cap, WatchCopy* out) {
    const uint64_t start = offset & ~uint64_t{3};
    if (start >= buffer_size || size == 0) return false;
    uint64_t want = size + (offset - start);
    if (want > cap) want = cap;
    if (want > buffer_size - start) want = buffer_size - start;
    want &= ~uint64_t{3};
    if (want == 0) return false;
    out->offset = start;
    out->size = want;
    return true;
}

inline uint64_t watch_fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

// " w=<hex> <hex> ..." of the first `max_words` little-endian dwords, then "..." when more follow.
inline std::string watch_words(const uint8_t* p, size_t bytes, size_t max_words) {
    std::string s = " w=";
    const size_t n = bytes / 4;
    char buf[12];
    for (size_t i = 0; i < n && i < max_words; ++i) {
        const uint32_t w = uint32_t{p[i * 4]} | uint32_t{p[i * 4 + 1]} << 8 | uint32_t{p[i * 4 + 2]} << 16 |
                           uint32_t{p[i * 4 + 3]} << 24;
        std::snprintf(buf, sizeof buf, i ? " %x" : "%x", w);
        s += buf;
    }
    if (n > max_words) s += " ...";
    return s;
}

}  // namespace playgta6::gpu::native_exec
