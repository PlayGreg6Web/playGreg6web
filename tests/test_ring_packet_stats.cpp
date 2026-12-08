// Ring packet accounting (#2419, gpu/ring_packet_stats.h): per-opcode packet counts, repeated state
// inside a pass / compute run, compute run splits, bind group churn and WriteBuffer adjacency.
#include <cstdint>
#include <cstdio>
#include <string>

#include "gpu/cmd_encoder.h"
#include "gpu/deferred_id_bitset.h"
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

void test_dispatches_by_source() {
    ring_packets::clear_pipeline_sources();
    ring_packets::register_pipeline_source(7u, ring_packets::DispatchSource::IndirectClamp);
    ring_packets::register_pipeline_source(8u, ring_packets::DispatchSource::MeshStage);
    ring_packets::register_pipeline_source(0u, ring_packets::DispatchSource::BufferCopy);  // ignored
    CHECK(ring_packets::pipeline_source(7u) == ring_packets::DispatchSource::IndirectClamp);
    CHECK(ring_packets::pipeline_source(99u) == ring_packets::DispatchSource::Guest);

    ring_packets::StreamStats s;
    ring_packets::WindowReporter r;
    CHECK(r.report(0, s.totals()).empty());
    CommandEncoder enc;
    enc.dispatch_compute(1);  // no pipeline seen yet: the title's
    enc.set_compute_pipeline(7u);
    enc.dispatch_compute(1);
    enc.set_compute_pipeline(42u);
    enc.dispatch_compute(1);
    enc.indirect(GpuOpcode::DispatchIndirect, 5u, 0u);
    enc.set_compute_pipeline(8u);
    enc.indirect(GpuOpcode::DispatchIndirect, 5u, 12u);
    begin_pass(enc);  // the source is the pipeline, kept across passes
    enc.emit_empty(GpuOpcode::EndRenderPass);
    enc.dispatch_compute(1);
    enc.present();
    s.note_stream(enc.data(), enc.size());
    const auto& by = s.totals().dispatches_by_source;
    CHECK(by[static_cast<size_t>(ring_packets::DispatchSource::Guest)] == 3);
    CHECK(by[static_cast<size_t>(ring_packets::DispatchSource::IndirectClamp)] == 1);
    CHECK(by[static_cast<size_t>(ring_packets::DispatchSource::MeshStage)] == 2);
    const std::string line = r.report(1, s.totals());
    CHECK(line.find("; dispatches by source: guest 3 mesh 2 clamp 1") != std::string::npos);

    // A window without dispatches prints no source list.
    CommandEncoder idle;
    idle.present();
    s.note_stream(idle.data(), idle.size());
    CHECK(r.report(2, s.totals()).find("dispatches by source") == std::string::npos);
    ring_packets::clear_pipeline_sources();
}

void test_bind_group_table_growth_tombstones_and_high_ids() {
    ring_packets::StreamStats s;
    CommandEncoder enc;

    // Frame 1: exceed initial 1024-slot capacity to exercise growth/rehash for both tables,
    // including high IDs (>= 65536) and varying payload sizes for 8-byte chunk + tail hashing.
    constexpr uint32_t kCount = 1500;
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t id = 70000u + i;
        // Every 3rd bind group repeats content of group 0; others have distinct resources.
        const uint32_t res = (i > 0 && i % 3 == 0) ? 1000u : (1000u + i);
        create_bind(enc, id, 1u, res);
    }
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t id = 70000u + i;
        if (i % 4 == 1) {
            set_bind(enc, 0, id);  // set once
        } else if (i % 4 == 2) {
            set_bind(enc, 0, id);
            set_bind(enc, 0, id);  // set twice
        }
    }
    for (uint32_t i = 0; i < kCount; ++i) {
        enc.destroy_resource(70000u + i);
    }
    // Duplicate destroy of an already-tombstoned id must be a no-op.
    enc.destroy_resource(70001u);

    // Same-ID recreate after tombstone in the same present: first set once, then set twice.
    create_bind(enc, 500u, 2u, 9001u);
    set_bind(enc, 0, 500u);
    enc.destroy_resource(500u);  // create+destroy, set once
    create_bind(enc, 500u, 2u, 9002u);
    set_bind(enc, 0, 500u);
    set_bind(enc, 0, 500u);
    enc.destroy_resource(500u);  // create+destroy, set twice (not set_once)
    enc.present();

    // Frame 2: generation increment clears prior frame state in O(1); old IDs / contents do not match.
    create_bind(enc, 70000u, 1u, 1000u);  // same content as frame 1, not a duplicate in frame 2
    enc.destroy_resource(70001u);         // from frame 1, not created in frame 2
    enc.present();

    s.note_stream(enc.data(), enc.size());
    const ring_packets::Totals& t = s.totals();
    // kCount = 1500: indices 3, 6, ..., 1497 -> 499 duplicates of index 0.
    // i % 4 == 1 -> 375 set_once from loop + 1 from id 500 = 376.
    CHECK(t.bind_group_creates == kCount + 3u);
    CHECK(t.bind_group_dup_content == 499u);
    CHECK(t.bind_group_create_destroy == kCount + 2u);
    CHECK(t.bind_group_set_once == 376u);
    CHECK(t.presents == 2u);
}

void test_deferred_id_bitset() {
    DeferredIdBitset bits;
    CHECK(bits.empty());
    CHECK(bits.size() == 0);
    CHECK(bits.overflow_count() == 0);
    CHECK(!bits.maybe_contains(0));
    CHECK(!bits.maybe_contains(1));
    CHECK(!bits.maybe_contains(DeferredIdBitset::kDirectLimit - 1u));
    CHECK(!bits.maybe_contains(DeferredIdBitset::kDirectLimit));
    CHECK(!bits.maybe_contains(0xFFFFFFFFu));

    // Direct IDs across word boundaries and at the upper direct limit (65535).
    const uint32_t direct_ids[] = {0u, 1u, 63u, 64u, 65u, 66u, 127u, 128u, 1000u, 65535u};
    for (uint32_t id : direct_ids) {
        bits.insert(id);
    }
    CHECK(!bits.empty());
    CHECK(bits.size() == 10);
    CHECK(bits.overflow_count() == 0);
    for (uint32_t id : direct_ids) {
        CHECK(bits.maybe_contains(id));
    }
    CHECK(!bits.maybe_contains(2u));
    CHECK(!bits.maybe_contains(62u));
    CHECK(!bits.maybe_contains(67u));
    CHECK(!bits.maybe_contains(126u));
    CHECK(!bits.maybe_contains(129u));
    CHECK(!bits.maybe_contains(999u));
    CHECK(!bits.maybe_contains(65534u));
    CHECK(!bits.maybe_contains(65536u));

    // Multi-ID bit preservation within the same 64-bit word (word 1: IDs 64..127).
    bits.erase(65u);
    CHECK(!bits.maybe_contains(65u));
    CHECK(bits.maybe_contains(64u));
    CHECK(bits.maybe_contains(66u));
    CHECK(bits.maybe_contains(127u));
    CHECK(bits.size() == 9);

    // Duplicate insert and duplicate/missing erase on direct IDs.
    bits.insert(64u);
    CHECK(bits.size() == 9);
    bits.erase(64u);
    CHECK(!bits.maybe_contains(64u));
    CHECK(bits.size() == 8);
    bits.erase(64u);
    bits.erase(54321u);
    CHECK(bits.size() == 8);

    // Boundary 65535 vs 65536 + high overflow IDs.
    const uint32_t high_ids[] = {65536u, 70000u, 1000000u, 0xFFFF0000u, 0xFFFFFFFFu};
    for (uint32_t id : high_ids) {
        bits.insert(id);
    }
    CHECK(bits.overflow_count() == 5);
    CHECK(bits.size() == 13);
    CHECK(bits.maybe_contains(65535u));
    for (uint32_t id : high_ids) {
        CHECK(bits.maybe_contains(id));
    }

    // Overflow filter rejects nearly all absent high IDs even while overflow entries are live.
    uint32_t rejected = 0;
    for (uint32_t probe = 200000u; probe < 201000u; ++probe) {
        if (!bits.maybe_contains(probe)) {
            ++rejected;
        }
    }
    CHECK(rejected > 950u);

    // Duplicate insert and duplicate/missing erase on overflow IDs.
    bits.insert(65536u);
    CHECK(bits.overflow_count() == 5);
    CHECK(bits.size() == 13);
    bits.erase(65536u);
    CHECK(bits.overflow_count() == 4);
    CHECK(bits.size() == 12);
    bits.erase(65536u);
    bits.erase(999999u);
    CHECK(bits.overflow_count() == 4);
    CHECK(bits.size() == 12);

    // Erasing all remaining overflow IDs drops overflow_count to 0 and rejects all high IDs.
    bits.erase(70000u);
    bits.erase(1000000u);
    bits.erase(0xFFFF0000u);
    bits.erase(0xFFFFFFFFu);
    CHECK(bits.overflow_count() == 0);
    for (uint32_t id : high_ids) {
        CHECK(!bits.maybe_contains(id));
    }
    CHECK(bits.maybe_contains(65535u));

    // Clear resets both direct and overflow state and allows clean reuse.
    bits.insert(77777u);
    bits.clear();
    CHECK(bits.empty());
    CHECK(bits.size() == 0);
    CHECK(bits.overflow_count() == 0);
    CHECK(!bits.maybe_contains(65535u));
    CHECK(!bits.maybe_contains(77777u));
    bits.insert(42u);
    bits.insert(88888u);
    CHECK(bits.size() == 2);
    CHECK(bits.maybe_contains(42u));
    CHECK(bits.maybe_contains(88888u));
}

}  // namespace

int main() {
    test_render_pass_state_repeats_reset_at_pass_boundary();
    test_compute_runs_and_splits();
    test_bind_group_churn();
    test_write_buffer_adjacency();
    test_window_line();
    test_dispatches_by_source();
    test_bind_group_table_growth_tombstones_and_high_ids();
    test_deferred_id_bitset();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("ring_packet_stats tests passed");
    return 0;
}
