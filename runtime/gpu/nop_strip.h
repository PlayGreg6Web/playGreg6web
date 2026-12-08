#pragma once

// Zero-copy-fast-path stripping of unused `nop_padded` reservation slots before ring emission (#2419, Track B3).
//
// Indirect-clamp batching reserves fixed-size `nop_padded(...)` slots in `CommandEncoder` and patches
// them when subsequent ExecuteIndirect calls join the batch. Any unjoined slots remain as padded
// `GpuOpcode::Nop` packets in the recorded command list. Because `ro_pack_reuse::Segments` stores
// byte offsets into `CommandEncoder`, stripping happens downstream inside `Device::emit_locked()`
// AFTER segment slicing — preserving segment offsets while keeping unused Nop slots off the ring.
//
// Explicit zero-payload `GpuOpcode::Nop` markers (`payload_bytes == 0`) are preserved by default so
// diagnostic/test markers pass through intact; only padded reservation slots (`payload_bytes > 0`)
// are stripped unless `strip_zero_payload` is requested.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::nop_strip {

inline constexpr size_t kMaxRetainedScratchBytes = size_t{1} << 20;

struct StripStats {
    uint64_t packets_stripped = 0;
    uint64_t bytes_stripped = 0;
};

inline bool is_strippable_nop(const GpuPacketHeader& h, bool strip_zero_payload) noexcept {
    return h.opcode == static_cast<uint16_t>(GpuOpcode::Nop) && (strip_zero_payload || h.payload_bytes > 0u);
}

// Appends `bytes[0, n)` into `out`, omitting any strippable `GpuOpcode::Nop` packets at or after
// `scan_from` (bytes in `[0, scan_from)` are assumed already verified non-Nop and copied verbatim).
// Any malformed trailing fragment is copied verbatim so packet-stream diagnostics remain exact.
inline StripStats append_without_nops(const uint8_t* bytes,
                                      size_t n,
                                      std::vector<uint8_t>& out,
                                      bool strip_zero_payload = false,
                                      size_t scan_from = 0) {
    StripStats stats{};
    if (bytes == nullptr || n == 0u) {
        return stats;
    }
    size_t off = scan_from < n ? scan_from : n;
    size_t run_start = 0;
    while (off + sizeof(GpuPacketHeader) <= n) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes + off, sizeof(h));
        if (static_cast<size_t>(h.payload_bytes) > n - off - sizeof(GpuPacketHeader)) {
            break;  // malformed tail: preserve verbatim
        }
        const size_t next = off + sizeof(GpuPacketHeader) + static_cast<size_t>(h.payload_bytes);
        if (is_strippable_nop(h, strip_zero_payload)) {
            if (off > run_start) {
                out.insert(out.end(), bytes + run_start, bytes + off);
            }
            ++stats.packets_stripped;
            stats.bytes_stripped += next - off;
            run_start = next;
        }
        off = next;
    }
    if (n > run_start) {
        out.insert(out.end(), bytes + run_start, bytes + n);
    }
    return stats;
}

// Emits `bytes[0, n)` to `sink(ptr, len)` with strippable Nop packets removed.
// Fast path: when no strippable Nop exists at or after `scan_from`, calls `sink(bytes, n)` once
// with zero copies and zero allocations.
// Strip path: compacts non-Nop runs into `scratch` and calls `sink` once (if non-empty).
template <typename Sink>
inline StripStats emit_without_nops(const uint8_t* bytes,
                                    size_t n,
                                    std::vector<uint8_t>& scratch,
                                    Sink&& sink,
                                    bool strip_zero_payload = false,
                                    size_t scan_from = 0) {
    if (bytes == nullptr || n == 0u) {
        return {};
    }
    size_t off = scan_from < n ? scan_from : n;
    size_t first_nop = n;
    while (off + sizeof(GpuPacketHeader) <= n) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes + off, sizeof(h));
        if (static_cast<size_t>(h.payload_bytes) > n - off - sizeof(GpuPacketHeader)) {
            break;
        }
        if (is_strippable_nop(h, strip_zero_payload)) {
            first_nop = off;
            break;
        }
        off += sizeof(GpuPacketHeader) + static_cast<size_t>(h.payload_bytes);
    }
    if (first_nop == n) {
        sink(bytes, n);
        return {};
    }
    scratch.clear();
    if (scratch.capacity() < n) {
        scratch.reserve(n);
    }
    const StripStats stats = append_without_nops(bytes, n, scratch, strip_zero_payload, first_nop);
    if (!scratch.empty()) {
        sink(scratch.data(), scratch.size());
    }
    if (scratch.capacity() > kMaxRetainedScratchBytes) {
        std::vector<uint8_t>().swap(scratch);
    }
    return stats;
}

}  // namespace playgta6::gpu::nop_strip
