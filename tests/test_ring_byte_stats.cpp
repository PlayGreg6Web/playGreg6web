// Ring byte accounting (#2419, gpu/ring_byte_stats.h): per-opcode totals at the sink, per call site
// totals through CommandEncoder, redundancy samples, and the per-window log line.
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>

#include "gpu/cmd_encoder.h"
#include "gpu/ring_byte_stats.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6;
using namespace playgta6::gpu;

const ring_bytes::SiteTotals* find_site(const std::array<ring_bytes::SiteTotals, ring_bytes::kSiteSlots>& sites,
                                        size_t n, uint16_t opcode) {
    for (size_t i = 0; i < n; ++i) {
        if (sites[i].opcode == opcode) {
            return &sites[i];
        }
    }
    return nullptr;
}

void test_opcode_totals_walk_packets() {
    CommandEncoder enc;
    const uint32_t words[4] = {1, 2, 3, 4};
    enc.write_buffer(7, 0, words, sizeof(words));
    enc.dispatch_compute(1, 1, 1);
    enc.dispatch_compute(2, 1, 1);
    ring_bytes::OpcodeCounters ops;
    ops.note_stream(enc.data(), enc.size());
    CHECK(ops.total_bytes() == enc.size());
    CHECK(ops.op(static_cast<size_t>(GpuOpcode::WriteBuffer)).packets == 1);
    CHECK(ops.op(static_cast<size_t>(GpuOpcode::WriteBuffer)).bytes ==
          sizeof(GpuPacketHeader) + sizeof(GpuWriteBufferPayload) + sizeof(words));
    CHECK(ops.op(static_cast<size_t>(GpuOpcode::DispatchCompute)).packets == 2);
    // A truncated tail is counted, not walked.
    ops.note_stream(enc.data(), 3);
    CHECK(ops.op(0).bytes == 3);
    CHECK(ops.op(0).packets == 0);
}

void test_sites_by_caller_and_split_texture_counted_once() {
    ring_bytes::reset_for_test();
    CommandEncoder enc;
    const uint32_t words[2] = {5, 6};
    for (int i = 0; i < 3; ++i) {
        enc.write_buffer(1, 0, words, sizeof(words));  // one call site
    }
    enc.write_buffer(1, 8, words, sizeof(words));  // another
    // Bigger than one packet: split into bands, still one site and its data bytes once.
    static std::array<uint8_t, CommandEncoder::kMaxWriteTextureDataBytes * 2> texels{};
    const uint32_t row = 4096;
    const uint32_t rows = static_cast<uint32_t>(texels.size() / row);
    enc.write_texture(3, 0, 0, 0, 0, row / 4, rows, 1, row, rows, texels.data(), static_cast<uint32_t>(texels.size()));

    std::array<ring_bytes::SiteTotals, ring_bytes::kSiteSlots> sites{};
    const size_t n = ring_bytes::snapshot_sites(sites);
    CHECK(n == 3);
    size_t wb_sites = 0;
    uint64_t wb_packets = 0;
    for (size_t i = 0; i < n; ++i) {
        if (sites[i].opcode == static_cast<uint16_t>(GpuOpcode::WriteBuffer)) {
            ++wb_sites;
            wb_packets += sites[i].packets;
            CHECK(std::string(sites[i].file) == "test_ring_byte_stats.cpp");
        }
    }
    CHECK(wb_sites == 2);
    CHECK(wb_packets == 4);
    const auto* wt = find_site(sites, n, static_cast<uint16_t>(GpuOpcode::WriteTexture));
    CHECK(wt != nullptr && wt->bytes == texels.size() && wt->packets == 2);
}

void test_redundancy_sample() {
    ring_bytes::reset_for_test();
    const uint32_t a[4] = {1, 2, 3, 4};
    const uint32_t b[4] = {9, 9, 9, 9};
    auto write = [](uint32_t offset, const uint32_t* w) {
        CommandEncoder enc;
        enc.write_buffer(2, offset, w, 16);
    };
    write(0, a);  // outside a sample: not hashed
    ring_bytes::on_present(ring_bytes::kSampleCycle - 2);  // record
    write(0, a);
    write(16, b);
    ring_bytes::on_present(ring_bytes::kSampleCycle - 1);  // record + count
    write(0, a);   // same bytes, same destination
    write(16, a);  // content seen before, new destination content
    write(32, b);  // content seen before at another destination
    write(48, b);  // and again
    ring_bytes::on_present(ring_bytes::kSampleCycle);  // off
    write(0, a);

    std::array<ring_bytes::SiteTotals, ring_bytes::kSiteSlots> sites{};
    const size_t n = ring_bytes::snapshot_sites(sites);
    CHECK(n == 1);
    CHECK(sites[0].packets == 8);
    CHECK(sites[0].sampled_bytes == 4 * 16);
    CHECK(sites[0].repeat_dst_bytes == 16);
    CHECK(sites[0].repeat_content_bytes == 4 * 16);
}

void test_window_line() {
    ring_bytes::reset_for_test();
    ring_bytes::OpcodeCounters ops;
    ring_bytes::WindowReporter window(1000);
    CHECK(window.on_present(10, 5000, ops).empty());  // arms
    CommandEncoder enc;
    const uint32_t words[64] = {};
    enc.write_buffer(1, 0, words, sizeof(words));
    enc.dispatch_compute(1, 1, 1);
    ops.note_stream(enc.data(), enc.size());
    CHECK(window.on_present(11, 5500, ops).empty());  // window still open
    const std::string line = window.on_present(12, 6000, ops);
    CHECK(line.rfind("[ring_bytes] presents 10-12 (2) 1.0s:", 0) == 0);
    CHECK(line.find(" WriteBuffer ") != std::string::npos);
    CHECK(line.find(" DispatchCompute ") != std::string::npos);
    CHECK(line.find("test_ring_byte_stats.cpp:") != std::string::npos);
    // The next window only reports what changed since.
    const std::string next = window.on_present(13, 7000, ops);
    CHECK(next.find("WriteBuffer") == std::string::npos);
}

}  // namespace

int main() {
    test_opcode_totals_walk_packets();
    test_sites_by_caller_and_split_texture_counted_once();
    test_redundancy_sample();
    test_window_line();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("ring_byte_stats tests passed");
    return 0;
}
