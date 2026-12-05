#pragma once

// Where the bytes in the GPU packet ring come from (#2419): per-opcode packet and byte totals of
// every batch handed to the ring sink, and per call site totals of WriteBuffer / WriteTexture data
// (std::source_location of the CommandEncoder caller). Device::present() logs one `[ring_bytes]`
// line per window of wall time with the window's deltas.
//
// Redundancy sampling: in 2 of every kSampleCycle presents the call-site hook also hashes the data
// and counts bytes that repeat the last write to the same (buffer, offset, size) destination and
// bytes whose content the same site already sent in the sample (to any destination).

#include <array>
#include <cstddef>
#include <cstdint>
#include <source_location>
#include <string>

namespace playgta6::gpu::ring_bytes {

inline constexpr size_t kOpcodeSlots = 64;  // GpuOpcode values and the extension opcodes are < 64
inline constexpr size_t kSiteSlots = 256;
inline constexpr uint64_t kSampleCycle = 32;

struct OpTotals {
    uint64_t packets = 0;
    uint64_t bytes = 0;  // header + payload
};

// Not thread-safe: fed and read under the device's submit lock.
class OpcodeCounters {
public:
    // Walks a stream of complete packets; a truncated tail counts as opcode slot 0's bytes.
    void note_stream(const uint8_t* bytes, size_t n) noexcept;
    const OpTotals& op(size_t opcode) const noexcept { return ops_[opcode < kOpcodeSlots ? opcode : 0]; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }

private:
    std::array<OpTotals, kOpcodeSlots> ops_{};
    uint64_t total_bytes_ = 0;
};

struct SiteTotals {
    const char* file = nullptr;  // basename of the caller's source file
    uint32_t line = 0;
    uint16_t opcode = 0;
    uint64_t packets = 0;
    uint64_t bytes = 0;          // data bytes
    uint64_t sampled_bytes = 0;  // data bytes seen in redundancy samples
    uint64_t repeat_dst_bytes = 0;
    uint64_t repeat_content_bytes = 0;
};

// One WriteBuffer / WriteTexture record by `loc` (thread-safe). `dst_id` / `dst_offset` and
// `data` are only read while a redundancy sample is active.
void note_site(const std::source_location& loc, uint16_t opcode, uint32_t dst_id, uint64_t dst_offset,
               const void* data, uint32_t data_bytes) noexcept;
// Fills `out` with every site seen so far (cumulative); returns the count.
size_t snapshot_sites(std::array<SiteTotals, kSiteSlots>& out) noexcept;
// Called once per present with the new present count: starts / ends redundancy samples.
void on_present(uint64_t presents) noexcept;
// Test hook: forgets all sites and sample state.
void reset_for_test() noexcept;

// Builds the per-window log line from cumulative totals (not thread-safe; under the submit lock).
class WindowReporter {
public:
    explicit WindowReporter(uint64_t window_ms = 10000) : window_ms_(window_ms) {}
    // Returns a `[ring_bytes]` line when `now_ms` closed a window (first call only arms it).
    std::string on_present(uint64_t presents, uint64_t now_ms, const OpcodeCounters& ops);

private:
    uint64_t window_ms_;
    bool armed_ = false;
    uint64_t start_ms_ = 0;
    uint64_t start_presents_ = 0;
    std::array<OpTotals, kOpcodeSlots> prev_ops_{};
    uint64_t prev_total_ = 0;
    std::array<SiteTotals, kSiteSlots> prev_sites_{};
    size_t prev_site_count_ = 0;
};

const char* opcode_name(size_t opcode) noexcept;

}  // namespace playgta6::gpu::ring_bytes
