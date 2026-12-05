// Ring packet accounting (#2419, gpu/ring_packet_stats.h): per-opcode packet counts, repeated state
// inside a pass / compute run, compute run splits, bind group churn and WriteBuffer adjacency.
#include <cstdint>
#include <cstdio>
#include <string>

#include "gpu/cmd_encoder.h"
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

size_t op(GpuOpcode o) { return static_cast<size_t>(o); }

void set_bind(CommandEncoder& enc, uint32_t group, uint32_t id) {
    const GpuSetBindGroup2Payload set{group, id, 0u, 0u};
    enc.emit_pod(GpuOpcode::SetBindGroup2, set);
}

void create_bind(CommandEncoder& enc, uint32_t id, uint32_t layout, uint32_t resource) {
    const GpuCreateBindGroup2Payload g{id, layout, 1u, 0u};
    GpuBindGroupEntry2 e{};
    e.resource_id = resource;
    enc.emit_pod_with_tail(GpuOpcode::CreateBindGroup2, g, &e, sizeof(e));
}

void begin_pass(CommandEncoder& enc) {
    const GpuBeginRenderPassPayload p{};
    enc.emit_pod(GpuOpcode::BeginRenderPass, p);
}

void test_render_pass_state_repeats_reset_at_pass_boundary() {
    CommandEncoder enc;
    begin_pass(enc);
    enc.set_pipeline(5);
    set_bind(enc, 0, 10);
    const GpuSetViewportPayload vp{0, 0, 64, 64, 0, 1};
    enc.emit_pod(GpuOpcode::SetViewport, vp);
    enc.draw(3);
    enc.set_pipeline(5);   // repeat
    set_bind(enc, 0, 10);  // repeat, same pipeline
    enc.emit_pod(GpuOpcode::SetViewport, vp);  // repeat
    enc.set_pipeline(6);
    set_bind(enc, 0, 10);  // repeat, but after a pipeline change
    set_bind(enc, 1, 10);  // other group: not a repeat
    enc.set_vertex_buffer(0, 3);
    enc.set_vertex_buffer(1, 3);  // other slot
    enc.set_vertex_buffer(0, 3);  // repeat
    enc.draw(3);
    enc.emit_empty(GpuOpcode::EndRenderPass);
    begin_pass(enc);
    enc.set_pipeline(6);  // new pass: not a repeat
    set_bind(enc, 0, 10);
    enc.emit_empty(GpuOpcode::EndRenderPass);  // no draw: empty pass

    ring_packets::StreamStats s;
    s.note_stream(enc.data(), enc.size());
    const ring_packets::Totals& t = s.totals();
    CHECK(t.packets[op(GpuOpcode::SetPipeline)] == 4);
    CHECK(t.repeated[op(GpuOpcode::SetPipeline)] == 1);
    CHECK(t.repeated[op(GpuOpcode::SetBindGroup2)] == 2);
    CHECK(t.repeated_bind_same_pipeline == 1);
    CHECK(t.repeated[op(GpuOpcode::SetViewport)] == 1);
    CHECK(t.repeated[op(GpuOpcode::SetVertexBuffer)] == 1);
    CHECK(t.render_passes == 2);
    CHECK(t.empty_render_passes == 1);
}

void test_compute_runs_and_splits() {
    CommandEncoder enc;
    enc.set_compute_pipeline(1);
    set_bind(enc, 0, 7);
    enc.dispatch_compute(1);
    enc.set_compute_pipeline(1);  // repeat in the run
    enc.dispatch_compute(1);
    const uint32_t w = 1;
    enc.write_buffer(9, 0, &w, sizeof(w));  // ends the run
    enc.set_compute_pipeline(1);            // new scope: not a repeat
    enc.dispatch_compute(1);
    begin_pass(enc);  // a render pass clears the pending split
    enc.emit_empty(GpuOpcode::EndRenderPass);
    enc.dispatch_compute(1);

    ring_packets::StreamStats s;
    s.note_stream(enc.data(), enc.size());
    const ring_packets::Totals& t = s.totals();
    CHECK(t.compute_runs == 3);
    CHECK(t.compute_split_by[op(GpuOpcode::WriteBuffer)] == 1);
    CHECK(t.compute_split_by[op(GpuOpcode::EndRenderPass)] == 0);
    CHECK(t.repeated[op(GpuOpcode::SetComputePipeline)] == 1);
}

void test_bind_group_churn() {
    CommandEncoder enc;
    create_bind(enc, 100, 1, 50);
    create_bind(enc, 101, 1, 50);  // same content
    create_bind(enc, 102, 1, 51);
    set_bind(enc, 0, 100);
    set_bind(enc, 0, 102);
    set_bind(enc, 0, 102);
    enc.destroy_resource(100);  // set once
    enc.destroy_resource(102);  // set twice
    enc.present();
    create_bind(enc, 103, 1, 50);  // new present: content not a duplicate
    enc.present();
    enc.destroy_resource(101);  // created in an earlier present

    ring_packets::StreamStats s;
    s.note_stream(enc.data(), enc.size());
    const ring_packets::Totals& t = s.totals();
    CHECK(t.bind_group_creates == 4);
    CHECK(t.bind_group_dup_content == 1);
    CHECK(t.bind_group_create_destroy == 2);
    CHECK(t.bind_group_set_once == 1);
    CHECK(t.presents == 2);
}

void test_write_buffer_adjacency() {
    CommandEncoder enc;
    uint8_t data[512] = {};
    enc.write_buffer(1, 0, data, 16);
    enc.write_buffer(1, 16, data, 16);   // contiguous
    enc.write_buffer(1, 64, data, 16);   // same buffer, gap
    enc.write_buffer(2, 80, data, 512);  // other buffer, large
    enc.dispatch_compute(1);
    enc.write_buffer(2, 592, data, 16);  // not adjacent: a dispatch in between

    ring_packets::StreamStats s;
    s.note_stream(enc.data(), enc.size());
    const ring_packets::Totals& t = s.totals();
    CHECK(t.write_buffers == 5);
    CHECK(t.write_buffer_small == 4);
    CHECK(t.write_buffer_same_dst_adjacent == 2);
    CHECK(t.write_buffer_contiguous == 1);
}

void test_window_line() {
    ring_packets::StreamStats s;
    ring_packets::WindowReporter r;
    CHECK(r.report(0, s.totals()).empty());
    CommandEncoder enc;
    enc.dispatch_compute(1);
    enc.dispatch_compute(1);
    enc.present();
    s.note_stream(enc.data(), enc.size());
    const std::string line = r.report(1, s.totals());
    CHECK(line.find("[ring_packets] presents 0-1 (1): 3 packets/present") == 0);
    CHECK(line.find("DispatchCompute 2") != std::string::npos);
}

}  // namespace

int main() {
    test_render_pass_state_repeats_reset_at_pass_boundary();
    test_compute_runs_and_splits();
    test_bind_group_churn();
    test_write_buffer_adjacency();
    test_window_line();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("ring_packet_stats tests passed");
    return 0;
}
