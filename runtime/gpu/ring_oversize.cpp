#include "gpu/ring_oversize.h"

#include <atomic>

#include "os/os_shim.h"

namespace playgta6::gpu::ring_oversize {

namespace {
std::atomic<uint64_t> g_packets{0};
std::atomic<uint64_t> g_max_bytes{0};
std::atomic<uint32_t> g_last_opcode{0};
std::atomic<bool> g_warned{false};
}  // namespace

void note(uint16_t opcode, size_t total_bytes) noexcept {
    g_packets.fetch_add(1, std::memory_order_relaxed);
    g_last_opcode.store(opcode, std::memory_order_relaxed);
    uint64_t prev = g_max_bytes.load(std::memory_order_relaxed);
    while (prev < total_bytes &&
           !g_max_bytes.compare_exchange_weak(prev, total_bytes, std::memory_order_relaxed)) {
    }
    if (!g_warned.exchange(true, std::memory_order_relaxed)) {
        os::log("gpu: WARNING packet opcode " + std::to_string(opcode) + " of " + std::to_string(total_bytes) +
                " bytes is over the ring-safe " + std::to_string(kRingSafePacketBytes) +
                " bytes; the loader may send it outside ring order (#2419). Counted as ring_oversize "
                "(logged once).");
    }
}

Stats stats() noexcept {
    return Stats{g_packets.load(std::memory_order_relaxed), g_max_bytes.load(std::memory_order_relaxed),
                 g_last_opcode.load(std::memory_order_relaxed)};
}

std::string json() {
    const Stats s = stats();
    return "{\"packets\":" + std::to_string(s.packets) + ",\"max_bytes\":" + std::to_string(s.max_bytes) +
           ",\"last_opcode\":" + std::to_string(s.last_opcode) +
           ",\"limit_bytes\":" + std::to_string(kRingSafePacketBytes) + "}";
}

void reset_for_test() noexcept {
    g_packets.store(0, std::memory_order_relaxed);
    g_max_bytes.store(0, std::memory_order_relaxed);
    g_last_opcode.store(0, std::memory_order_relaxed);
    g_warned.store(false, std::memory_order_relaxed);
}

}  // namespace playgta6::gpu::ring_oversize
