// Packets over the browser ring-safe size are counted (#2419): gpu/ring_oversize.h.
#include <cstdio>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/ring_oversize.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_ring_oversize.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace ro = playgta6::gpu::ring_oversize;

constexpr size_t kHeader = sizeof(GpuPacketHeader);
constexpr size_t kLimit = ro::kRingSafePacketBytes;

void test_small_and_exact_limit_not_counted() {
    ro::reset_for_test();
    gpu::CommandEncoder enc;
    std::vector<uint8_t> tail(kLimit - kHeader - 8u, 0xAB);
    const uint64_t head = 1;
    enc.emit_packet(GpuOpcode::CreateBindGroup2, &head, sizeof(head), tail.data(),
                    static_cast<uint32_t>(tail.size()));
    CHECK(enc.size() == kLimit);
    enc.nop_padded(64);
    CHECK(ro::stats().packets == 0);
}

void test_oversize_packets_counted() {
    ro::reset_for_test();
    gpu::CommandEncoder enc;
    const std::string code(kLimit + 100u, 'x');
    enc.create_shader_module(7u, GpuShaderStage::Fragment, code);
    std::vector<uint8_t> tail(kLimit, 0x11);
    const uint32_t head = 3;
    enc.emit_packet(GpuOpcode::CreateBindGroup2, &head, sizeof(head), tail.data(),
                    static_cast<uint32_t>(tail.size()));
    enc.nop_padded(static_cast<uint32_t>(kLimit));
    const ro::Stats s = ro::stats();
    CHECK(s.packets == 3);
    CHECK(s.last_opcode == static_cast<uint32_t>(GpuOpcode::Nop));
    CHECK(s.max_bytes == kHeader + sizeof(GpuCreateShaderModulePayload) + code.size());
    const std::string j = ro::json();
    CHECK(j.find("\"packets\":3") != std::string::npos);
    CHECK(j.find("\"limit_bytes\":" + std::to_string(kLimit)) != std::string::npos);
}

void test_write_buffer_exempt() {
    // The loader splits oversized WriteBuffer packets in ring order itself.
    ro::reset_for_test();
    gpu::CommandEncoder enc;
    std::vector<uint8_t> data(2 * kLimit, 0x22);
    enc.write_buffer(1u, 0u, data.data(), static_cast<uint32_t>(data.size()));
    CHECK(ro::stats().packets == 0);
}

}  // namespace

int main() {
    test_small_and_exact_limit_not_counted();
    test_oversize_packets_counted();
    test_write_buffer_exempt();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_ring_oversize: ok\n");
    return 0;
}
