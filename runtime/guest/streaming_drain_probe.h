#pragma once
// Streaming-drain diagnostics (#663, #1960): the title's "drain all streaming" function
// (main executable sub_141E10090) loops until a set of streaming counters is zero. It copies a 0x2c48
// byte block at `*(0x14764B240) + 0x13a80` and, for the category index it was given (< 0x31), sums five
// u64 counters of that category's 0xC0-byte entry (entries start 0x48 into the block; counters at
// +0x00/+0x18/+0x30/+0x48/+0x60); for "all" (index -1) it sums five u64 at block +0x24f0 + k*0x18.
// This reads those counters with checked guest reads at report time, so a fault or stall report says
// what the loop was still waiting on, and lists which guest threads are inside the function.
// Addresses and offsets only; no game data. Link-time VAs; the caller rebases them.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace playgta6::guest {

constexpr uint64_t kDrainLinkBase = 0x140000000ull;
constexpr uint64_t kDrainSingletonVa = 0x14764B240ull;  // global holding a pointer to the streaming owner
constexpr uint64_t kDrainBlockOffset = 0x13a80;
constexpr size_t kDrainBlockBytes = 0x2c48;
constexpr size_t kDrainEntriesOffset = 0x48;
constexpr size_t kDrainEntryStride = 0xC0;
constexpr size_t kDrainEntryCount = 0x31;
constexpr size_t kDrainCountersPerEntry = 5;
constexpr size_t kDrainCounterStride = 0x18;
constexpr size_t kDrainAllOffset = 0x24f0;
constexpr uint64_t kDrainFunctionVa = 0x141E10090ull;
constexpr uint64_t kDrainFunctionBytes = 0x17c;  // up to its ret at 0x141E1020B

struct DrainEntry {
    uint32_t index = 0;
    uint64_t counters[kDrainCountersPerEntry] = {};
};

struct StreamingDrainState {
    bool available = false;  // singleton pointer and block were readable
    uint64_t owner = 0;
    std::vector<DrainEntry> pending;  // categories with a non-zero counter sum
    uint64_t all[kDrainCountersPerEntry] = {};
    uint64_t all_sum = 0;
};

using DrainRead = std::function<bool(uint64_t va, void* dst, size_t len)>;

inline uint64_t drain_le64(const uint8_t* p) {
    if constexpr (std::endian::native == std::endian::little) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    } else {
        uint64_t v = 0;
        for (int i = 7; i >= 0; --i) {
            v = (v << 8) | p[i];
        }
        return v;
    }
}

namespace drain_detail {

inline void append_u64(std::string& out, uint64_t v) {
    char tmp[24];
    size_t n = 0;
    do {
        tmp[n++] = static_cast<char>('0' + (v % 10));
        v /= 10;
    } while (v != 0);
    while (n > 0) {
        out.push_back(tmp[--n]);
    }
}

inline void append_hex(std::string& out, uint64_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.append("0x", 2);
    char tmp[16];
    size_t n = 0;
    do {
        tmp[n++] = kHex[v & 0xFu];
        v >>= 4;
    } while (v != 0);
    while (n > 0) {
        out.push_back(tmp[--n]);
    }
}

}  // namespace drain_detail

// `singleton` = rebased address of the global. Never faults: every access goes through `read`.
// Templated on the callable so lambda callers avoid std::function type-erasure allocations, while
// still accepting DrainRead directly.
template <typename ReadFn>
inline StreamingDrainState read_streaming_drain(const ReadFn& read, uint64_t singleton) {
    StreamingDrainState out;
    if constexpr (std::is_same_v<std::decay_t<ReadFn>, DrainRead>) {
        if (!read) {
            return out;
        }
    }
    uint8_t ptr[8];
    if (!read(singleton, ptr, sizeof ptr)) {
        return out;
    }
    out.owner = drain_le64(ptr);
    if (out.owner == 0 || out.owner + kDrainBlockOffset < out.owner) {
        return out;
    }
    uint8_t block[kDrainBlockBytes];
    if (!read(out.owner + kDrainBlockOffset, block, sizeof(block))) {
        return out;
    }
    out.available = true;
    for (size_t e = 0; e < kDrainEntryCount; ++e) {
        const uint8_t* const entry_base = block + kDrainEntriesOffset + e * kDrainEntryStride;
        DrainEntry d;
        d.index = static_cast<uint32_t>(e);
        uint64_t sum = 0;
        for (size_t k = 0; k < kDrainCountersPerEntry; ++k) {
            const uint64_t v = drain_le64(entry_base + k * kDrainCounterStride);
            d.counters[k] = v;
            sum += v;
        }
        if (sum != 0) {
            out.pending.push_back(d);
        }
    }
    const uint8_t* const all_base = block + kDrainAllOffset;
    for (size_t k = 0; k < kDrainCountersPerEntry; ++k) {
        const uint64_t v = drain_le64(all_base + k * kDrainCounterStride);
        out.all[k] = v;
        out.all_sum += v;
    }
    return out;
}

// True when `rip` or any of `frame_functions` (function entries of the thread's stack-scan frames) lies
// inside the drain function at `function_va` (rebased).
inline bool thread_in_drain(uint64_t rip, const std::vector<uint64_t>& frame_functions, uint64_t function_va) {
    auto inside = [function_va](uint64_t a) noexcept {
        return a >= function_va && (a - function_va) < kDrainFunctionBytes;
    };
    if (inside(rip)) {
        return true;
    }
    for (const uint64_t f : frame_functions) {
        if (inside(f)) {
            return true;
        }
    }
    return false;
}

inline std::string streaming_drain_json(const StreamingDrainState& s, const std::vector<uint32_t>& threads_in_drain) {
    std::string o;
    o.reserve(160 + (s.available ? s.pending.size() * 72 : 0) + threads_in_drain.size() * 12);
    o.append("{\"available\": ");
    o.append(s.available ? "true" : "false");
    o.append(", \"owner\": \"");
    drain_detail::append_hex(o, s.owner);
    o.push_back('"');
    if (s.available) {
        o.append(", \"all_sum\": ");
        drain_detail::append_u64(o, s.all_sum);
        o.append(", \"all\": [");
        for (size_t k = 0; k < kDrainCountersPerEntry; ++k) {
            if (k != 0) {
                o.append(", ", 2);
            }
            drain_detail::append_u64(o, s.all[k]);
        }
        o.append("], \"pending_categories\": [");
        for (size_t i = 0; i < s.pending.size(); ++i) {
            o.append(i == 0 ? "{\"index\": " : ", {\"index\": ");
            drain_detail::append_u64(o, s.pending[i].index);
            o.append(", \"counters\": [");
            for (size_t k = 0; k < kDrainCountersPerEntry; ++k) {
                if (k != 0) {
                    o.append(", ", 2);
                }
                drain_detail::append_u64(o, s.pending[i].counters[k]);
            }
            o.append("]}", 2);
        }
        o.push_back(']');
    }
    o.append(", \"threads_in_drain\": [");
    for (size_t i = 0; i < threads_in_drain.size(); ++i) {
        if (i != 0) {
            o.append(", ", 2);
        }
        drain_detail::append_u64(o, threads_in_drain[i]);
    }
    o.append("]}", 2);
    return o;
}

}  // namespace playgta6::guest
