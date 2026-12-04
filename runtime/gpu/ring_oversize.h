#pragma once

// Packets too large for the browser packet ring (#2419).
//
// The loader streams GPU packets to the WebGPU worker through a SAB ring of 1-4 MiB. A single
// packet larger than the ring (other than WriteBuffer, which the loader splits in order) makes the
// loader send the rest of that batch by postMessage, outside ring order: a later ring batch can then
// reach the worker first (a DestroyResource overtaking the SetBindGroup2s before it). The runtime
// keeps every packet at or below kRingSafePacketBytes (the smallest ring the loader allocates by
// default); WriteTexture splits itself. Anything still over it is counted here, with a one-time log
// line, and reported as "ring_oversize" in the boot report and the browser GPU diagnostics.

#include <cstddef>
#include <cstdint>
#include <string>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::ring_oversize {

inline constexpr size_t kRingSafePacketBytes = size_t{1} << 20;

struct Stats {
    uint64_t packets = 0;     // packets encoded over kRingSafePacketBytes
    uint64_t max_bytes = 0;   // largest such packet (header included)
    uint32_t last_opcode = 0; // opcode of the last such packet
};

void note(uint16_t opcode, size_t total_bytes) noexcept;

// Called by CommandEncoder for every variable-size packet: `total_bytes` includes the header.
inline void check(GpuOpcode opcode, size_t total_bytes) noexcept {
    if (total_bytes > kRingSafePacketBytes && opcode != GpuOpcode::WriteBuffer) [[unlikely]] {
        note(static_cast<uint16_t>(opcode), total_bytes);
    }
}

Stats stats() noexcept;
// {"packets":N,"max_bytes":B,"last_opcode":K,"limit_bytes":L}
std::string json();
void reset_for_test() noexcept;

}  // namespace playgta6::gpu::ring_oversize
