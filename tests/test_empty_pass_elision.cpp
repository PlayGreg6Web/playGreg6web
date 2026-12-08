// Empty render pass elision (#2419, gpu/empty_pass_elision.h): a pass that loads every attachment and
// draws nothing becomes Nop packets in place; anything that needs the pass keeps it.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/empty_pass_elision.h"
#include "gpu/ring_packet_stats.h"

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

GpuBeginRenderPassPayload load_pass() {
    GpuBeginRenderPassPayload p{};
    p.color_count = 1;
    p.color[0].texture_id = 7;
    p.color[0].load_op = static_cast<uint8_t>(GpuLoadOp::Load);
    p.color[0].store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    p.depth_stencil.texture_id = 8;
    p.depth_stencil.depth_load_op = static_cast<uint8_t>(GpuLoadOp::Load);
    p.depth_stencil.depth_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    p.depth_stencil.stencil_load_op = static_cast<uint8_t>(GpuLoadOp::Load);
    p.depth_stencil.stencil_store_op = static_cast<uint8_t>(GpuStoreOp::Store);
    return p;
}

std::vector<uint16_t> opcodes(const CommandEncoder& enc) {
    std::vector<uint16_t> out;
    for (size_t at = 0; at + sizeof(GpuPacketHeader) <= enc.size();) {
        GpuPacketHeader h{};
        std::memcpy(&h, enc.data() + at, sizeof(h));
        out.push_back(h.opcode);
        at += sizeof(h) + h.payload_bytes;
    }
    return out;
}

uint16_t op(GpuOpcode o) { return static_cast<uint16_t>(o); }

// Begins `pass` and records the pass-scoped state and resource packets a skipped draw leaves behind.
size_t record_drawless_pass(CommandEncoder& enc, const GpuBeginRenderPassPayload& pass) {
    const size_t at = enc.size();
    enc.emit_pod(GpuOpcode::BeginRenderPass, pass);
    enc.set_pipeline(5);
    const GpuCreateBindGroup2Payload g{40, 3, 1u, 0u};
    GpuBindGroupEntry2 e{};
    e.resource_id = 9;
    enc.emit_pod_with_tail(GpuOpcode::CreateBindGroup2, g, &e, sizeof(e));
    const GpuSetBindGroup2Payload set{0, 40, 0u, 0u};
    enc.emit_pod(GpuOpcode::SetBindGroup2, set);
    const uint32_t word = 0xA5A5A5A5u;
    enc.write_buffer(11, 0, &word, sizeof(word));
    const GpuSetViewportPayload vp{0, 0, 64, 64, 0, 1};
    enc.emit_pod(GpuOpcode::SetViewport, vp);
    return at;
}

void test_drawless_load_pass_becomes_nops() {
    CommandEncoder enc;
    enc.set_pipeline(1);  // before the pass: untouched
    const size_t at = record_drawless_pass(enc, load_pass());
    const size_t size = enc.size();
    CHECK(empty_pass_elision::try_elide(enc, at));
    CHECK(enc.size() == size);  // nothing moves
    const std::vector<uint16_t> ops = opcodes(enc);
    const std::vector<uint16_t> want{op(GpuOpcode::SetPipeline),  op(GpuOpcode::Nop),         op(GpuOpcode::Nop),
                                     op(GpuOpcode::CreateBindGroup2), op(GpuOpcode::Nop), op(GpuOpcode::WriteBuffer),
                                     op(GpuOpcode::Nop)};
    CHECK(ops == want);

    // The worker sees no render pass, and the resource packets keep their payloads.
    ring_packets::StreamStats s;
    s.note_stream(enc.data(), enc.size());
    CHECK(s.totals().render_passes == 0);
    CHECK(s.totals().packets[op(GpuOpcode::CreateBindGroup2)] == 1);
    CHECK(s.totals().packets[op(GpuOpcode::WriteBuffer)] == 1);
    uint32_t word = 0;
    std::memcpy(&word, enc.data() + size - sizeof(GpuPacketHeader) - sizeof(GpuSetViewportPayload) - sizeof(word),
                sizeof(word));
    CHECK(word == 0xA5A5A5A5u);
}

void test_begin_alone_is_elided() {
    CommandEncoder enc;
    enc.emit_pod(GpuOpcode::BeginRenderPass, load_pass());
    CHECK(empty_pass_elision::try_elide(enc, 0));
    CHECK(opcodes(enc) == std::vector<uint16_t>{op(GpuOpcode::Nop)});
}

void test_pass_with_draw_stays() {
    const GpuOpcode draws[] = {GpuOpcode::Draw, GpuOpcode::DrawIndexed, GpuOpcode::DrawIndirect,
                               GpuOpcode::DrawIndexedIndirect};
    for (const GpuOpcode d : draws) {
        CommandEncoder enc;
        const size_t at = record_drawless_pass(enc, load_pass());
        const GpuDrawPayload draw{3, 1, 0, 0};
        enc.emit_pod(d, draw);
        const std::vector<uint16_t> before = opcodes(enc);
        CHECK(!empty_pass_elision::try_elide(enc, at));
        CHECK(opcodes(enc) == before);
    }
}

void test_other_packets_keep_the_pass() {
    const uint16_t blockers[] = {op(GpuOpcode::DispatchCompute), op(GpuOpcode::SetComputePipeline),
                                 op(GpuOpcode::ReadbackTexture), op(kGpuOpcodeCopyBuffer), op(kGpuOpcodeQuery),
                                 op(kGpuOpcodeCopyTexture), op(GpuOpcode::BeginRenderPass), 63};
    for (const uint16_t b : blockers) {
        CommandEncoder enc;
        const size_t at = record_drawless_pass(enc, load_pass());
        const uint32_t payload[4] = {};
        enc.emit_packet(static_cast<GpuOpcode>(b), payload, sizeof(payload));
        const std::vector<uint16_t> before = opcodes(enc);
        CHECK(!empty_pass_elision::try_elide(enc, at));
        CHECK(opcodes(enc) == before);
    }
}

void test_clears_keep_the_pass() {
    GpuBeginRenderPassPayload color = load_pass();
    color.color[0].load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    GpuBeginRenderPassPayload depth = load_pass();
    depth.depth_stencil.depth_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    GpuBeginRenderPassPayload stencil = load_pass();
    stencil.depth_stencil.stencil_load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    for (const GpuBeginRenderPassPayload& p : {color, depth, stencil}) {
        CommandEncoder enc;
        const size_t at = record_drawless_pass(enc, p);
        CHECK(!empty_pass_elision::try_elide(enc, at));
        CHECK(opcodes(enc)[0] == op(GpuOpcode::BeginRenderPass));
    }

    // Clear ops on slots that are not attachments (beyond color_count, no texture) do not count.
    GpuBeginRenderPassPayload unused = load_pass();
    unused.color[1].load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    unused.color[2].texture_id = 0;
    unused.color[2].load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    unused.color_count = 3;
    unused.color[1].texture_id = 0;
    CommandEncoder enc;
    CHECK(empty_pass_elision::try_elide(enc, record_drawless_pass(enc, unused)));
    // Read-only depth (Undefined ops) is a load.
    GpuBeginRenderPassPayload ro = load_pass();
    ro.depth_stencil.depth_load_op = static_cast<uint8_t>(GpuLoadOp::Undefined);
    ro.depth_stencil.stencil_load_op = static_cast<uint8_t>(GpuLoadOp::Undefined);
    CommandEncoder enc2;
    CHECK(empty_pass_elision::try_elide(enc2, record_drawless_pass(enc2, ro)));
}

void test_bad_offsets_are_refused() {
    CommandEncoder enc;
    enc.set_pipeline(1);
    const size_t at = record_drawless_pass(enc, load_pass());
    const std::vector<uint16_t> before = opcodes(enc);
    CHECK(!empty_pass_elision::try_elide(enc, 0));  // not a BeginRenderPass
    CHECK(!empty_pass_elision::try_elide(enc, at + 4));
    CHECK(!empty_pass_elision::try_elide(enc, enc.size()));
    CHECK(!empty_pass_elision::try_elide(enc, enc.size() + 64));
    CHECK(opcodes(enc) == before);
}

}  // namespace

int main() {
    test_drawless_load_pass_becomes_nops();
    test_begin_alone_is_elided();
    test_pass_with_draw_stays();
    test_other_packets_keep_the_pass();
    test_clears_keep_the_pass();
    test_bad_offsets_are_refused();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("empty_pass_elision tests passed");
    return 0;
}
