#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/cube_array_heap.h"
#include "gpu/dyn_index_join.h"
#include "gpu/pipeline_pending_table.h"
#include "gpu/pipeline_prewarm.h"
#include "gpu/pipeline_prewarm_host.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/shader_pack_index.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_pipeline_prewarm.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

// Waits for a condition the host thread drives (not a fixed sleep, so slow or loaded CI machines only
// make the test slower, never flaky). The bound is generous; hitting it means the condition truly never held.
template <class Pred>
bool wait_for_condition(Pred pred, std::chrono::milliseconds bound = std::chrono::seconds(20)) {
    const auto deadline = std::chrono::steady_clock::now() + bound;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

using namespace playgta6;
using namespace playgta6::gpu;

struct E {
    uint32_t kind;
    uint64_t k0;
    uint64_t k1;
};

std::vector<uint8_t> make_list(const std::vector<E>& es) {
    PipelinePrewarm src;
    for (const E& e : es) src.note_title_pipeline(e.kind, e.k0, e.k1);
    return src.save_warm_list();
}

void test_roundtrip_and_order() {
    auto bytes = make_list({{0, 10, 11}, {1, 20, 0}, {0, 12, 13}});
    CHECK(bytes.size() == kPrewarmListHeaderBytes + 3 * kPrewarmListEntryBytes);
    PipelinePrewarm q;
    std::string err;
    uint32_t added = 0;
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), &err, &added));
    CHECK(added == 3);
    PrewarmTask t[8];
    CHECK(q.take(t, 8) == 3);
    CHECK(t[0].key0 == 10 && t[1].key0 == 20 && t[1].kind == kPrewarmKindCompute && t[2].key0 == 12);
}

void test_in_flight_cap_and_progress() {
    auto bytes = make_list({{0, 1, 0}, {0, 2, 0}, {0, 3, 0}});
    PipelinePrewarm q;
    q.set_max_in_flight(2);
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr));
    PrewarmTask t[8];
    CHECK(q.take(t, 8) == 2);
    CHECK(q.take(t, 8) == 0);
    PrewarmProgress p = q.progress();
    CHECK(p.total == 3 && p.queued == 1 && p.in_flight == 2);
    CHECK(q.complete(1, true, 5000));
    CHECK(!q.complete(1, true, 1));
    CHECK(q.complete(2, false, 9000));
    CHECK(!q.complete(99, true, 1));
    p = q.progress();
    CHECK(p.done == 1 && p.failed == 1 && p.longest_ns == 9000 && p.total_ns == 14000);
    CHECK(q.take(t, 8) == 1 && t[0].key0 == 3);
}

void test_title_beats_queue() {
    auto bytes = make_list({{0, 1, 0}, {0, 2, 0}});
    PipelinePrewarm q;
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr));
    CHECK(q.note_title_pipeline(kPrewarmKindGraphics, 1, 0));
    CHECK(!q.note_title_pipeline(kPrewarmKindGraphics, 1, 0));
    PrewarmTask t[4];
    CHECK(q.take(t, 4) == 1 && t[0].key0 == 2);
    PrewarmProgress p = q.progress();
    CHECK(p.skipped == 1 && p.observed == 1);
    // The saved list: the reached entry, then the one this run only had in flight (kept for the next run).
    CHECK(q.save_warm_list().size() == kPrewarmListHeaderBytes + 2 * kPrewarmListEntryBytes);
}

void test_pack_filter() {
    auto pack = std::make_shared<ShaderPackIndex>();
    (*pack)[1] = PackStage::Vertex;
    (*pack)[2] = PackStage::Fragment;
    auto bytes = make_list({{0, 1, 2}, {0, 1, 99}, {1, 77, 0}});
    PipelinePrewarm q;
    q.set_pack_index(pack);
    uint32_t added = 0;
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr, &added));
    CHECK(added == 1);
    CHECK(q.progress().skipped == 2);
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr, &added) && added == 0);
}

ShaderPackIndex make_pack() {
    ShaderPackIndex p;
    for (uint64_t k : {900ull, 5ull, 77ull, 31ull, 1000000007ull}) p[k] = PackStage::Vertex;
    return p;
}

// Ids depend only on the key, not on whether the prewarm thread or the title reaches a module first.
void test_module_ids_order_independent() {
    const ShaderPackIndex pack = make_pack();
    PackModuleTable on_demand(pack), warmed(pack);
    std::vector<uint32_t> a, b;
    std::vector<uint32_t> created;
    const auto mk = [&](uint32_t id) { created.push_back(id); };
    const uint64_t title_order[] = {77, 5, 900, 31};
    for (uint64_t k : title_order) a.push_back(on_demand.get_or_create(k, mk));
    // prewarm builds in a different order first, the title then reaches the same keys
    for (uint64_t k : {31ull, 900ull, 1000000007ull, 5ull}) warmed.get_or_create(k, mk);
    for (uint64_t k : title_order) b.push_back(warmed.get_or_create(k, mk));
    CHECK(a == b);
    CHECK(a[0] == kPackModuleIdBase + 2 && a[1] == kPackModuleIdBase + 0);  // rank in ascending key order
    CHECK(on_demand.get_or_create(12345, mk) == 0);                         // not a pack key
    CHECK(warmed.created() == 5);
}

void test_module_concurrent_single_build() {
    const ShaderPackIndex pack = make_pack();
    PackModuleTable t(pack);
    std::atomic<int> builds{0};
    std::vector<uint32_t> got(8);
    std::vector<std::thread> th;
    for (int i = 0; i < 8; ++i) {
        th.emplace_back([&, i] {
            got[i] = t.get_or_create(77, [&](uint32_t) { ++builds; std::this_thread::yield(); });
        });
    }
    for (auto& x : th) x.join();
    CHECK(builds.load() == 1);
    for (uint32_t g : got) CHECK(g == got[0] && g != 0);
}

void test_malformed() {
    PipelinePrewarm q;
    std::string err;
    uint8_t tiny[4] = {};
    CHECK(!q.load_warm_list(tiny, sizeof(tiny), &err));
    auto bytes = make_list({{0, 1, 0}});
    auto bad = bytes;
    bad[0] = 'X';
    CHECK(!q.load_warm_list(bad.data(), bad.size(), &err));
    CHECK(!q.load_warm_list(bytes.data(), bytes.size() - 1, &err));
    bad = bytes;
    bad[kPrewarmListHeaderBytes] = 7;  // kind
    CHECK(!q.load_warm_list(bad.data(), bad.size(), &err));
    CHECK(q.progress().total == 0);
    CHECK(!q.note_title_pipeline(0, 0, 0));
}
void test_file_roundtrip_and_ordering() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("pg6_prewarm_host_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(dir);
    const std::string path = (dir / "sub" / "title.pg6w").string();

    // Nothing observed: nothing written (a short run never erases a list).
    CHECK(!write_warm_list_file(path, PipelinePrewarm().save_warm_list()));
    CHECK(!fs::exists(path));

    auto bytes = make_list({{0, 30, 31}, {1, 10, 0}, {0, 20, 0}});
    CHECK(write_warm_list_file(path, bytes));
    CHECK(!fs::exists(path + ".tmp"));
    std::vector<uint8_t> back;
    CHECK(read_warm_list_file(path, &back));
    CHECK(back == bytes);

    // Load through the host: first-use order survives the file.
    pipeline_prewarm().reset();
    std::string msg;
    CHECK(prewarm_host_configure(path, &msg) == 3);
    PrewarmTask t[3];
    CHECK(pipeline_prewarm().take(t, 3) == 3);
    CHECK(t[0].key0 == 30 && t[0].key1 == 31 && t[0].kind == 0);
    CHECK(t[1].key0 == 10 && t[1].kind == 1);
    CHECK(t[2].key0 == 20);

    // Counters: two built, the title uses one of them; the third is still in flight.
    CHECK(pipeline_prewarm().complete(t[0].id, true, 5));
    CHECK(pipeline_prewarm().complete(t[1].id, true, 5));
    pipeline_prewarm().note_title_pipeline(0, 30, 31);
    PrewarmUse u = pipeline_prewarm().use_stats();
    CHECK(u.prewarmed == 2 && u.hit == 1 && u.wasted == 1);
    // The title uses a pipeline while it is still being built: counts as a hit.
    pipeline_prewarm().note_title_pipeline(0, 20, 0);
    CHECK(pipeline_prewarm().complete(t[2].id, true, 5));
    u = pipeline_prewarm().use_stats();
    CHECK(u.prewarmed == 3 && u.hit == 2 && u.wasted == 1);
    CHECK(prewarm_host_save());
    CHECK(prewarm_host_report_json().find("\"hit_before_use\": 2") != std::string::npos);
    CHECK(prewarm_host_report_json().find("\"failed_by_cause\": {\"desc\": 0, \"legacy_layout\": 0") != std::string::npos);

    // Corrupt file: ignored, queue stays empty.
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "PG6Wgarbage";
    }
    pipeline_prewarm().reset();
    CHECK(prewarm_host_configure(path, &msg) == 0);
    CHECK(msg.find("ignored") != std::string::npos);
    PrewarmTask none[1];
    CHECK(pipeline_prewarm().take(none, 1) == 0);
    // Missing file and "off" are quiet no-ops.
    CHECK(prewarm_host_configure((dir / "absent.pg6w").string(), &msg) == 0);
    CHECK(prewarm_host_configure("off", &msg) == 0);
    CHECK(!prewarm_host_save());

    // Background builder: drains the queue through the callback in list order.
    pipeline_prewarm().reset();
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    CHECK(prewarm_host_configure(path, &msg) == 3);
    std::vector<uint64_t> built;
    prewarm_host_start({[] { return true; }, [&built](uint32_t, uint64_t k0, uint64_t) {
                            built.push_back(k0);
                            return true;
                        }});
    prewarm_host_wait();
    CHECK((built == std::vector<uint64_t>{30, 10, 20}));
    CHECK(pipeline_prewarm().progress().done == 3);
    CHECK(pipeline_prewarm().use_stats().wasted == 3);

    prewarm_host_configure("off", &msg);
    pipeline_prewarm().reset();
    fs::remove_all(dir);
}

std::vector<uint8_t> blob(uint8_t seed, size_t n = 40) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(seed + i);
    return v;
}

// Version 2 carries full pipeline descriptions; a list without any is still written as version 1, and
// old module-only lists load unchanged.
void test_full_list_roundtrip_and_v1_compat() {
    PipelinePrewarm src;
    src.note_title_pipeline(kPrewarmKindGraphics, 10, 11);       // module-only: redundant with the full ones
    src.note_title_pipeline_full(kPrewarmKindGraphics, 10, 11, blob(1));
    src.note_title_pipeline_full(kPrewarmKindGraphics, 10, 11, blob(2));  // another state of the same shaders
    CHECK(!src.note_title_pipeline_full(kPrewarmKindGraphics, 10, 11, blob(2)));  // same pipeline again
    src.note_title_pipeline(kPrewarmKindCompute, 20, 0);          // no full entry: stays module-only
    src.note_title_pipeline_full(kPrewarmKindCompute, 30, 0, blob(3, 7));
    CHECK(src.progress().observed == 5);
    const std::vector<uint8_t> bytes = src.save_warm_list();
    CHECK(bytes[4] == kPrewarmListVersionPipelines);
    CHECK(bytes.size() == kPrewarmListHeaderBytes + 4 * kPrewarmListEntryBytes + 40 + 40 + 7);  // entry 10/11 module-only elided

    PipelinePrewarm q;
    std::string err;
    uint32_t added = 0;
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), &err, &added));
    CHECK(added == 4);
    PrewarmTask t[8];
    CHECK(q.take(t, 8) == 4);
    CHECK(t[0].key0 == 10 && t[1].key0 == 10 && t[2].key0 == 20 && t[3].key0 == 30);
    CHECK(q.detail_of(t[0].id) != nullptr && *q.detail_of(t[0].id) == blob(1));
    CHECK(*q.detail_of(t[1].id) == blob(2));
    CHECK(q.detail_of(t[2].id) == nullptr);  // module-only entry
    CHECK(*q.detail_of(t[3].id) == blob(3, 7));
    CHECK(q.detail_of(99) == nullptr);
    // Loading again adds nothing; the order and details survive a second save only through observation.
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr, &added) && added == 0);

    // A list with no detail stays version 1 (readable by older builds).
    PipelinePrewarm plain;
    plain.note_title_pipeline(0, 1, 2);
    const std::vector<uint8_t> v1 = plain.save_warm_list();
    CHECK(v1[4] == kPrewarmListVersionModules && v1.size() == kPrewarmListHeaderBytes + kPrewarmListEntryBytes);
    PipelinePrewarm r;
    CHECK(r.load_warm_list(v1.data(), v1.size(), nullptr, &added) && added == 1);
    CHECK(r.take(t, 8) == 1 && r.detail_of(t[0].id) == nullptr);

    // Truncated or oversized detail is refused and leaves the queue unchanged.
    PipelinePrewarm bad;
    CHECK(!bad.load_warm_list(bytes.data(), bytes.size() - 1, &err));
    std::vector<uint8_t> huge = bytes;
    huge[kPrewarmListHeaderBytes + 7] = 0x7f;  // detail_len of the first entry: far past the end
    CHECK(!bad.load_warm_list(huge.data(), huge.size(), &err));
    CHECK(bad.progress().total == 0);
    std::vector<uint8_t> v3 = bytes;
    v3[4] = 3;
    CHECK(!bad.load_warm_list(v3.data(), v3.size(), &err));
}

// pipelines_prewarmed / hit_before_use / wasted count full pipelines apart from modules.
void test_full_pipeline_counters() {
    PipelinePrewarm src;
    for (uint8_t i = 1; i <= 3; ++i) src.note_title_pipeline_full(kPrewarmKindGraphics, 5, 6, blob(i));
    src.note_title_pipeline(kPrewarmKindCompute, 7, 0);
    const std::vector<uint8_t> bytes = src.save_warm_list();

    PipelinePrewarm q;
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr));
    PrewarmTask t[8];
    CHECK(q.take(t, 8) == 4);
    CHECK(q.complete(t[0].id, true, 10));  // pipeline 1: built, then reached by the title (hit)
    CHECK(q.complete(t[1].id, true, 10));  // pipeline 2: built, never reached (wasted)
    CHECK(q.complete_lost(t[2].id));       // pipeline 3: the title created it first
    CHECK(!q.complete_lost(t[2].id));
    CHECK(q.complete(t[3].id, true, 10));  // module-only compute entry: built
    CHECK(q.note_task_used(t[0].id));      // the title reached the prewarmed pipeline
    CHECK(!q.note_task_used(t[0].id));
    const PrewarmUse u = q.use_stats();
    CHECK(u.pipelines_prewarmed == 2 && u.pipelines_hit == 1 && u.pipelines_wasted == 1);
    CHECK(u.prewarmed == 1 && u.hit == 0 && u.wasted == 1);
    CHECK(q.progress().skipped == 1);
    // The reached pipeline enters the next run's list even though the title did not create it; the built
    // but never reached entries (pipeline 2, the module-only compute entry) stay in it too.
    CHECK(q.progress().observed == 1);
    const std::vector<uint8_t> next = q.save_warm_list();
    PipelinePrewarm r;
    uint32_t added = 0;
    CHECK(r.load_warm_list(next.data(), next.size(), nullptr, &added) && added == 3);
}

void test_desc_codec() {
    PrewarmPipelineDesc d;
    d.kind = kPrewarmKindGraphics;
    d.pack_key0 = 0x1111;
    d.pack_key1 = 0x2222;
    std::memset(&d.graphics, 0, sizeof(d.graphics));
    d.graphics.vs_shader = 0xA1;
    d.graphics.ps_shader = 0xB2;
    d.graphics.color_target_count = 1;
    d.graphics.vertex_buffer_count = 1;
    d.graphics.vertex_attribute_count = 1;
    d.graphics.vertex_attributes[0].offset = 12;
    d.has_layout = true;
    d.layout.content_id = 0x99;
    bridge::GroupLayoutDesc g;
    g.content_id = 0x77;
    bridge::LayoutBinding b;
    b.entry.binding = 3;
    b.entry.visibility = 2;
    b.entry.binding_array_size = 4;
    b.entry.min_binding_size = 64;
    b.join.binding = 3;
    b.join.shader_register = 5;
    b.join.register_class = d3d12_state::DescriptorRangeType::Uav;
    b.join.root_constants = true;
    b.join.cb_mask = 0xff;
    b.join.inline_sampler = true;
    b.join.sampler.max_anisotropy = 8;
    g.bindings.push_back(b);
    g.bindings.push_back(bridge::LayoutBinding{});
    d.layout.groups.push_back(g);
    d.layout.groups.push_back(bridge::GroupLayoutDesc{});

    const std::vector<uint8_t> bytes = encode_prewarm_pipeline_desc(d);
    PrewarmPipelineDesc back;
    CHECK(decode_prewarm_pipeline_desc(bytes.data(), bytes.size(), &back));
    CHECK(back.kind == d.kind && back.pack_key0 == 0x1111 && back.pack_key1 == 0x2222);
    CHECK(std::memcmp(&back.graphics, &d.graphics, sizeof(d.graphics)) == 0);
    CHECK(back.has_layout && back.layout.content_id == 0x99 && back.layout.groups.size() == 2);
    CHECK(back.layout.groups[0].content_id == 0x77 && back.layout.groups[0].bindings.size() == 2);
    const bridge::LayoutBinding& bb = back.layout.groups[0].bindings[0];
    CHECK(std::memcmp(&bb.entry, &b.entry, sizeof(b.entry)) == 0);
    CHECK(d3d12_state::same_join(bb.join, b.join));
    CHECK(back.layout.groups[1].bindings.empty());
    CHECK(encode_prewarm_pipeline_desc(back) == bytes);  // stable: identical descriptions hash identically

    // Compute, with layout "auto".
    PrewarmPipelineDesc c;
    c.kind = kPrewarmKindCompute;
    c.pack_key0 = 0x3333;
    c.compute.cs_shader = 0xC5;
    c.compute.root_signature_id = 9;
    const std::vector<uint8_t> cb = encode_prewarm_pipeline_desc(c);
    PrewarmPipelineDesc cback;
    CHECK(decode_prewarm_pipeline_desc(cb.data(), cb.size(), &cback));
    CHECK(cback.kind == kPrewarmKindCompute && cback.compute.cs_shader == 0xC5 && !cback.has_layout);

    // Truncation at any point, trailing bytes and a foreign version are refused.
    for (size_t n = 0; n < bytes.size(); n += 7) {
        PrewarmPipelineDesc x;
        CHECK(!decode_prewarm_pipeline_desc(bytes.data(), n, &x));
    }
    std::vector<uint8_t> extra = bytes;
    extra.push_back(0);
    PrewarmPipelineDesc x;
    CHECK(!decode_prewarm_pipeline_desc(extra.data(), extra.size(), &x));
    std::vector<uint8_t> v = bytes;
    v[0] = 9;
    CHECK(!decode_prewarm_pipeline_desc(v.data(), v.size(), &x));
    CHECK(!decode_prewarm_pipeline_desc(nullptr, 0, &x));

    // Pack module ids map back to their key.
    const ShaderPackIndex pack = make_pack();
    PackModuleTable t(pack);
    CHECK(t.key_of(t.id_of(77)) == 77 && t.key_of(t.id_of(1000000007ull)) == 1000000007ull);
    CHECK(t.key_of(5) == 0 && t.key_of(kPackModuleIdBase + 5) == 0);
}

// The host thread hands detailed entries to build_pipeline (with their detail and task id) and module-only
// ones to build; a lost race is counted as skipped, not as built.
void test_host_builds_pipelines() {
    PipelinePrewarm src;
    src.note_title_pipeline_full(kPrewarmKindGraphics, 40, 41, blob(1));
    src.note_title_pipeline_full(kPrewarmKindGraphics, 42, 43, blob(2));
    src.note_title_pipeline_full(kPrewarmKindGraphics, 44, 45, blob(3));
    src.note_title_pipeline(kPrewarmKindCompute, 46, 0);
    const std::vector<uint8_t> bytes = src.save_warm_list();
    pipeline_prewarm().reset();
    CHECK(pipeline_prewarm().load_warm_list(bytes.data(), bytes.size(), nullptr));

    std::vector<uint64_t> modules;
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> pipelines;
    prewarm_host_start(
        {[] { return true; },
         [&modules](uint32_t, uint64_t k0, uint64_t) {
             modules.push_back(k0);
             return true;
         },
         [&pipelines](uint32_t task, uint32_t, uint64_t k0, uint64_t, const std::vector<uint8_t>& detail) {
             CHECK(task != 0);
             pipelines.emplace_back(k0, detail);
             if (k0 == 42) return PrewarmBuild::Lost;
             if (k0 == 44) return PrewarmBuild::Failed;
             return PrewarmBuild::Built;
         }});
    prewarm_host_wait();
    CHECK(modules == std::vector<uint64_t>{46});
    CHECK(pipelines.size() == 3 && pipelines[0].first == 40 && pipelines[0].second == blob(1));
    CHECK(pipelines[1].second == blob(2) && pipelines[2].second == blob(3));
    const PrewarmProgress p = pipeline_prewarm().progress();
    CHECK(p.done == 2 && p.skipped == 1 && p.failed == 1);
    const PrewarmUse u = pipeline_prewarm().use_stats();
    CHECK(u.pipelines_prewarmed == 1 && u.pipelines_wasted == 1 && u.wasted == 1);
    const std::string json = prewarm_host_report_json();
    CHECK(json.find("\"pipelines_prewarmed\": 1") != std::string::npos);
    CHECK(json.find("\"pipelines_wasted\": 1") != std::string::npos);
    CHECK(json.find("\"pipelines_hit_before_use\": 0") != std::string::npos);
    pipeline_prewarm().reset();
}

void test_priority_lane_and_promotion() {
    PipelinePrewarm src;
    src.note_title_pipeline(kPrewarmKindGraphics, 10, 11);
    src.note_title_pipeline(kPrewarmKindGraphics, 20, 21);
    src.note_title_pipeline_full(kPrewarmKindGraphics, 30, 31, blob(3));
    src.note_title_pipeline(kPrewarmKindCompute, 40, 0);
    const std::vector<uint8_t> bytes = src.save_warm_list();

    PipelinePrewarm q;
    q.set_max_in_flight(8);
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr));
    CHECK(q.progress().queued == 4);

    // Promote an already-queued full pipeline (30/31) ahead of 10/11 and 20/21.
    CHECK(q.enqueue_priority(kPrewarmKindGraphics, 30, 31, blob(3)));
    // Re-promoting while still queued succeeds without double-counting.
    CHECK(q.enqueue_priority(kPrewarmKindGraphics, 30, 31, blob(3)));
    // Insert a brand-new priority pipeline not in the warm list.
    CHECK(q.enqueue_priority(kPrewarmKindCompute, 99, 0, blob(9, 12)));
    CHECK(q.progress().total == 5 && q.progress().queued == 5);
    CHECK(q.diagnostics().priority_queued == 2);

    // Invalid inputs and already-observed pipelines are rejected.
    CHECK(!q.enqueue_priority(kPrewarmKindGraphics, 0, 1));
    CHECK(!q.enqueue_priority(9, 50, 0));
    CHECK(q.note_title_pipeline(kPrewarmKindCompute, 88, 0));
    CHECK(!q.enqueue_priority(kPrewarmKindCompute, 88, 0));

    // Take drains priority lane first (30, 99), then normal queue (10, 20, 40), without duplicating 30.
    PrewarmTask t[8];
    CHECK(q.take(t, 8) == 5);
    CHECK(t[0].key0 == 30 && t[1].key0 == 99 && t[2].key0 == 10 && t[3].key0 == 20 && t[4].key0 == 40);
    CHECK(q.detail_of(t[0].id) != nullptr && *q.detail_of(t[0].id) == blob(3));
    CHECK(q.detail_of(t[1].id) != nullptr && *q.detail_of(t[1].id) == blob(9, 12));
    CHECK(q.take(t, 8) == 0);
    CHECK(q.progress().queued == 0 && q.progress().in_flight == 5);

    // Cannot promote a task that is already InFlight or Done.
    CHECK(!q.enqueue_priority(kPrewarmKindGraphics, 30, 31, blob(3)));
    CHECK(q.complete(t[0].id, true, 1000));
    CHECK(!q.enqueue_priority(kPrewarmKindGraphics, 30, 31, blob(3)));

    // Pack filter is respected for brand-new priority entries.
    auto pack = std::make_shared<ShaderPackIndex>();
    (*pack)[500] = PackStage::Compute;
    q.set_pack_index(pack);
    CHECK(!q.enqueue_priority(kPrewarmKindCompute, 501, 0));
    CHECK(q.enqueue_priority(kPrewarmKindCompute, 500, 0));
}

void test_diagnostics_histogram_and_counters() {
    auto pack = std::make_shared<ShaderPackIndex>();
    for (uint64_t k = 1; k <= 7; ++k) (*pack)[k] = PackStage::Compute;

    // 7 resolvable + 2 unresolvable entries.
    auto bytes = make_list({{1, 1, 0}, {1, 2, 0}, {1, 3, 0}, {1, 4, 0}, {1, 5, 0}, {1, 6, 0}, {1, 7, 0},
                            {1, 900, 0}, {1, 901, 0}});
    pipeline_prewarm().reset();
    pipeline_prewarm().set_pack_index(pack);
    pipeline_prewarm().set_max_in_flight(8);
    uint32_t added = 0;
    CHECK(pipeline_prewarm().load_warm_list(bytes.data(), bytes.size(), nullptr, &added));
    CHECK(added == 7);
    CHECK(pipeline_prewarm().diagnostics().pack_skipped == 2);

    // Title retires one queued entry before take().
    CHECK(pipeline_prewarm().note_title_pipeline(kPrewarmKindCompute, 7, 0));
    CHECK(pipeline_prewarm().diagnostics().retired_queued == 1);

    // Promote one entry into priority lane.
    CHECK(pipeline_prewarm().enqueue_priority(kPrewarmKindCompute, 6, 0));

    PrewarmTask t[8];
    CHECK(pipeline_prewarm().take(t, 8) == 6);
    CHECK(t[0].key0 == 6);
    // Complete 5 tasks across all 5 latency buckets, and lose the race on the 6th.
    const uint64_t durs[5] = {500'000ull, 1'000'000ull, 10'000'000ull, 50'000'000ull, 250'000'000ull};
    for (int i = 0; i < 5; ++i) {
        CHECK(pipeline_prewarm().complete(t[i].id, true, durs[i]));
    }
    CHECK(pipeline_prewarm().complete_lost(t[5].id));

    const PrewarmDiagnostics d = pipeline_prewarm().diagnostics();
    CHECK(d.races_lost == 1);
    CHECK(d.retired_queued == 1);
    CHECK(d.pack_skipped == 2);
    CHECK(d.priority_queued == 1);
    CHECK(d.builds_completed == 5);
    CHECK(d.longest_build_ns == 250'000'000ull);
    CHECK(d.avg_build_ns == (500'000ull + 1'000'000ull + 10'000'000ull + 50'000'000ull + 250'000'000ull) / 5ull);
    for (int i = 0; i < 5; ++i) CHECK(d.latency_buckets[i] == 1);

    const std::string json = prewarm_host_report_json();
    CHECK(json.find("\"queued_total\": 9") != std::string::npos);
    CHECK(json.find("\"longest_build_ms\": 250") != std::string::npos);
    CHECK(json.find("\"races_lost\": 1") != std::string::npos);
    CHECK(json.find("\"retired_queued\": 1") != std::string::npos);
    CHECK(json.find("\"pack_skipped\": 2") != std::string::npos);
    CHECK(json.find("\"priority_queued\": 1") != std::string::npos);

    pipeline_prewarm().set_pack_index(nullptr);
    pipeline_prewarm().reset();
}

void test_duplicate_note_title_pipeline_full() {
    PipelinePrewarm q;
    CHECK(q.note_title_pipeline_full(kPrewarmKindGraphics, 100, 101, blob(5, 64)));
    for (int i = 0; i < 10; ++i) {
        CHECK(!q.note_title_pipeline_full(kPrewarmKindGraphics, 100, 101, blob(5, 64)));
    }
    CHECK(q.progress().observed == 1);
    // Different detail for the same shader pair is distinct.
    CHECK(q.note_title_pipeline_full(kPrewarmKindGraphics, 100, 101, blob(6, 64)));
    CHECK(q.progress().observed == 2);
}

void test_host_stop_mid_queue_leaves_queued() {
    auto bytes = make_list({{1, 1, 0}, {1, 2, 0}, {1, 3, 0}, {1, 4, 0}, {1, 5, 0}, {1, 6, 0}, {1, 7, 0}, {1, 8, 0}});
    pipeline_prewarm().reset();
    pipeline_prewarm().set_max_in_flight(8);
    CHECK(pipeline_prewarm().load_warm_list(bytes.data(), bytes.size(), nullptr));

    std::mutex m;
    std::condition_variable cv;
    bool task1_started = false;
    bool allow_finish = false;
    std::atomic<int> built_count{0};

    prewarm_host_start({[] { return true; },
                        [&](uint32_t, uint64_t, uint64_t) {
                            const int idx = built_count.fetch_add(1);
                            if (idx == 0) {
                                std::unique_lock<std::mutex> lk(m);
                                task1_started = true;
                                cv.notify_all();
                                cv.wait(lk, [&] { return allow_finish; });
                            }
                            return true;
                        }});

    {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return task1_started; });
    }
    // Only the active task is InFlight; the other 7 remain Queued.
    PrewarmProgress mid = pipeline_prewarm().progress();
    CHECK(mid.in_flight == 1 && mid.queued == 7);

    // Title can retire task 2 directly while task 1 is building.
    CHECK(pipeline_prewarm().note_title_pipeline(kPrewarmKindCompute, 2, 0));
    mid = pipeline_prewarm().progress();
    CHECK(mid.in_flight == 1 && mid.queued == 6 && mid.skipped == 1);
    CHECK(pipeline_prewarm().diagnostics().retired_queued == 1);

    // Stop while task 1 is active, then unblock task 1 so the worker exits cleanly.
    // The stop request itself is not observable from outside, so wait until the stopper thread is actually
    // running (a loaded machine can take far longer than a fixed sleep to schedule it), then give it a margin
    // to set the stop flag before task 1 is released; otherwise the worker would go on and build task 2+.
    std::atomic<bool> stopper_running{false};
    std::thread stopper([&] {
        stopper_running = true;
        prewarm_host_stop();
    });
    CHECK(wait_for_condition([&] { return stopper_running.load(); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    {
        std::lock_guard<std::mutex> lk(m);
        allow_finish = true;
    }
    cv.notify_all();
    stopper.join();

    const PrewarmProgress after = pipeline_prewarm().progress();
    CHECK(built_count.load() == 1);
    CHECK(after.in_flight == 0);
    CHECK(after.done == 1 && after.skipped == 1 && after.queued == 6);

    // Remaining 6 tasks are still claimable (not stranded in InFlight).
    PrewarmTask rest[8];
    CHECK(pipeline_prewarm().take(rest, 8) == 6);
    CHECK(rest[0].key0 == 3 && rest[5].key0 == 8);
    pipeline_prewarm().reset();
}

// may_build gate: while it says no (the live pump has title work), nothing is taken or built; once it
// opens the queue drains, and the wait shows up as yield_ms. Stop while gated ends the thread.
void test_host_may_build_gate() {
    auto bytes = make_list({{1, 1, 0}, {1, 2, 0}, {1, 3, 0}});
    pipeline_prewarm().reset();
    CHECK(pipeline_prewarm().load_warm_list(bytes.data(), bytes.size(), nullptr));
    std::atomic<bool> open{false};
    std::atomic<int> asked{0};
    std::atomic<int> built{0};
    PrewarmBuilder b;
    b.ready = [] { return true; };
    b.build = [&](uint32_t, uint64_t, uint64_t) {
        ++built;
        return true;
    };
    b.may_build = [&] {
        ++asked;
        return open.load();
    };
    prewarm_host_start(b);
    CHECK(wait_for_condition([&] { return asked.load() > 1; }));  // the gate is polled repeatedly while closed
    CHECK(built.load() == 0);
    PrewarmProgress p = pipeline_prewarm().progress();
    CHECK(p.queued == 3 && p.in_flight == 0);
    open = true;
    prewarm_host_wait();
    CHECK(built.load() == 3);
    CHECK(pipeline_prewarm().progress().done == 3);
    CHECK(prewarm_host_report_json().find("\"yield_ms\": 0}") == std::string::npos);

    // Gated forever: stop still returns and leaves the queue intact.
    pipeline_prewarm().reset();
    CHECK(pipeline_prewarm().load_warm_list(bytes.data(), bytes.size(), nullptr));
    built = 0;
    open = false;
    const int asked_before = asked.load();
    prewarm_host_start(b);
    CHECK(wait_for_condition([&] { return asked.load() > asked_before; }));  // the thread is up and gated
    prewarm_host_stop();
    CHECK(built.load() == 0);
    CHECK(pipeline_prewarm().progress().queued == 3);
    pipeline_prewarm().reset();
}

// The title reaching a list entry moves the entries right after it to the priority lane (it asks for
// those next), ahead of the unreached head of the speculative queue.
void test_lookahead_priority_ordering() {
    std::vector<E> es;
    for (uint64_t k = 1; k <= 100; ++k) es.push_back({kPrewarmKindGraphics, k, k + 1000});
    const std::vector<uint8_t> bytes = make_list(es);

    PipelinePrewarm q;
    q.set_max_in_flight(200);
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), nullptr));
    // A pipeline the list does not know promotes nothing.
    CHECK(q.note_title_pipeline(kPrewarmKindGraphics, 5000, 6000));
    CHECK(q.diagnostics().priority_queued == 0);

    // The title reaches entry 10: the entries after it (up to kPrewarmLookahead of them) jump ahead of 1..9.
    CHECK(q.note_title_pipeline(kPrewarmKindGraphics, 10, 1010));
    CHECK(q.diagnostics().priority_queued == kPrewarmLookahead);
    // Reaching it again promotes nothing; the next entry's window overlaps, so only one entry is new.
    CHECK(!q.note_title_pipeline(kPrewarmKindGraphics, 10, 1010));
    CHECK(q.note_title_pipeline(kPrewarmKindGraphics, 11, 1011));
    CHECK(q.diagnostics().priority_queued == kPrewarmLookahead + 1);
    PrewarmTask t[8];
    CHECK(q.take(t, 3) == 3);
    CHECK(t[0].key0 == 12 && t[1].key0 == 13 && t[2].key0 == 14);  // 10 and 11 were retired by the title
    // The rest of the lane (15..59, list order), then the unreached head of the queue (1..9, 60..100).
    PrewarmTask rest[160];
    const size_t n = q.take(rest, 160);
    CHECK(n == 100 - 2 - 3);
    CHECK(rest[0].key0 == 15 && rest[44].key0 == 59);
    CHECK(rest[45].key0 == 1 && rest[53].key0 == 9 && rest[54].key0 == 60 && rest[n - 1].key0 == 100);

    // An entry built ahead and then used promotes the same way; the window never passes the list end.
    PipelinePrewarm r;
    r.set_max_in_flight(16);
    CHECK(r.load_warm_list(bytes.data(), bytes.size(), nullptr));
    PrewarmTask a[1];
    CHECK(r.take(a, 1) == 1 && a[0].key0 == 1);
    CHECK(r.complete(a[0].id, true, 5));
    CHECK(r.note_task_used(a[0].id));
    CHECK(r.diagnostics().priority_queued == kPrewarmLookahead);
    CHECK(r.note_title_pipeline(kPrewarmKindGraphics, 100, 1100));
    CHECK(r.diagnostics().priority_queued == kPrewarmLookahead);  // nothing after the last entry
}

// Layout record / replay: a layout with a runtime-owned group is described as the layout it extends plus
// that group's shape. Plain layouts keep the version 1 blob (older lists and builds still read them).
void test_desc_codec_runtime_groups() {
    PrewarmPipelineDesc d;
    d.kind = kPrewarmKindGraphics;
    d.pack_key0 = 0x11;
    d.pack_key1 = 0x22;
    d.has_layout = true;
    d.layout.content_id = 0x5A;
    d.layout.groups.push_back(bridge::GroupLayoutDesc{0x1, {bridge::LayoutBinding{}}});
    const std::vector<uint8_t> plain = encode_prewarm_pipeline_desc(d);
    CHECK(plain[0] == kPrewarmDescVersion);

    // Mesh extension.
    d.layout.mesh = true;
    d.layout.mesh_visibility = 1;
    d.layout.mesh_binding_type = 3;
    const std::vector<uint8_t> mesh = encode_prewarm_pipeline_desc(d);
    CHECK(mesh[0] == kPrewarmDescVersionRuntimeGroups && mesh.size() > plain.size());
    PrewarmPipelineDesc back;
    CHECK(decode_prewarm_pipeline_desc(mesh.data(), mesh.size(), &back));
    CHECK(back.layout.mesh && back.layout.mesh_visibility == 1 && back.layout.mesh_binding_type == 3);
    CHECK(!back.layout.rt_arena && back.layout.rt_address_sources.empty() && back.layout.groups.size() == 1);
    CHECK(encode_prewarm_pipeline_desc(back) == mesh);

    // RT arena group with address sources.
    d.layout.mesh = false;
    d.layout.rt_arena = true;
    rt_residency::AddressSource a;
    a.kind = rt_residency::SourceKind::RootConstants;
    a.index = 2;
    a.dword = 5;
    a.extent = 0x10000;
    a.bvh_root = true;
    d.layout.rt_address_sources = {rt_residency::AddressSource{}, a};
    const std::vector<uint8_t> rt = encode_prewarm_pipeline_desc(d);
    PrewarmPipelineDesc rt_back;
    CHECK(decode_prewarm_pipeline_desc(rt.data(), rt.size(), &rt_back));
    CHECK(rt_back.layout.rt_arena && !rt_back.layout.mesh && rt_back.layout.rt_address_sources.size() == 2);
    const rt_residency::AddressSource& b = rt_back.layout.rt_address_sources[1];
    CHECK(b.kind == a.kind && b.index == 2 && b.dword == 5 && b.extent == 0x10000 && b.bvh_root);
    CHECK(encode_prewarm_pipeline_desc(rt_back) == rt);
    CHECK(rt != mesh);  // distinct layouts are distinct warm-list entries

    // Truncation anywhere, trailing bytes, a trailer with no flags or unknown flags, and a version 2 blob
    // without a layout are refused.
    for (size_t n = 0; n < rt.size(); ++n) {
        PrewarmPipelineDesc x;
        CHECK(!decode_prewarm_pipeline_desc(rt.data(), n, &x));
    }
    PrewarmPipelineDesc x;
    std::vector<uint8_t> extra = rt;
    extra.push_back(0);
    CHECK(!decode_prewarm_pipeline_desc(extra.data(), extra.size(), &x));
    const size_t flags_at = plain.size();  // the trailer starts where the version 1 blob ended
    std::vector<uint8_t> no_flags = mesh;
    no_flags[flags_at] = 0;
    CHECK(!decode_prewarm_pipeline_desc(no_flags.data(), no_flags.size(), &x));
    std::vector<uint8_t> bad_flags = mesh;
    bad_flags[flags_at] = 4;
    CHECK(!decode_prewarm_pipeline_desc(bad_flags.data(), bad_flags.size(), &x));
    PrewarmPipelineDesc none;
    none.kind = kPrewarmKindCompute;
    none.pack_key0 = 1;
    std::vector<uint8_t> v2 = encode_prewarm_pipeline_desc(none);
    v2[0] = kPrewarmDescVersionRuntimeGroups;
    CHECK(!decode_prewarm_pipeline_desc(v2.data(), v2.size(), &x));
    // A source count the blob cannot hold.
    std::vector<uint8_t> lie = rt;
    lie[flags_at + 4] = 0xFF;
    lie[flags_at + 5] = 0xFF;
    CHECK(!decode_prewarm_pipeline_desc(lie.data(), lie.size(), &x));

    // Version 3: bindings with CB root-constant index_offset roundtrip with and without runtime groups.
    PrewarmPipelineDesc cb_idx = d;
    cb_idx.layout.mesh = false;
    cb_idx.layout.rt_arena = false;
    cb_idx.layout.rt_address_sources.clear();
    cb_idx.layout.groups[0].bindings[0].join.heap = d3d12_state::HeapAccess::Resource;
    cb_idx.layout.groups[0].bindings[0].join.heap_index_source = d3d12_state::HeapIndexSource::CbTable;
    cb_idx.layout.groups[0].bindings[0].join.cb_index_parameter = 2;
    cb_idx.layout.groups[0].bindings[0].join.cb_index_dword = 1;
    cb_idx.layout.groups[0].bindings[0].join.cb_index_stride = 336;
    const std::vector<uint8_t> v3 = encode_prewarm_pipeline_desc(cb_idx);
    CHECK(v3[0] == kPrewarmDescVersionCbIndexOffset);
    PrewarmPipelineDesc v3_back;
    CHECK(decode_prewarm_pipeline_desc(v3.data(), v3.size(), &v3_back));
    const auto& j3 = v3_back.layout.groups[0].bindings[0].join;
    CHECK(j3.cb_index_parameter == 2 && j3.cb_index_dword == 1 && j3.cb_index_stride == 336);
    CHECK(!v3_back.layout.mesh && !v3_back.layout.rt_arena);
    CHECK(encode_prewarm_pipeline_desc(v3_back) == v3);
    for (size_t n = 0; n < v3.size(); ++n) {
        PrewarmPipelineDesc trunc;
        CHECK(!decode_prewarm_pipeline_desc(v3.data(), n, &trunc));
    }
    // Version 3 combined with runtime groups (rt_arena) also roundtrips cleanly.
    cb_idx.layout.rt_arena = true;
    cb_idx.layout.rt_address_sources = {a};
    const std::vector<uint8_t> v3_rt = encode_prewarm_pipeline_desc(cb_idx);
    CHECK(v3_rt[0] == kPrewarmDescVersionCbIndexOffset);
    PrewarmPipelineDesc v3_rt_back;
    CHECK(decode_prewarm_pipeline_desc(v3_rt.data(), v3_rt.size(), &v3_rt_back));
    CHECK(v3_rt_back.layout.rt_arena && v3_rt_back.layout.rt_address_sources.size() == 1);
    CHECK(v3_rt_back.layout.groups[0].bindings[0].join.cb_index_stride == 336);
    CHECK(encode_prewarm_pipeline_desc(v3_rt_back) == v3_rt);
}

// While the pump is busy (may_build false) the builder lets one build through per busy_interval_ms when
// may_build_busy says the compile capacity is free; a build is never started while that says no.
void test_host_busy_build_rate_limit() {
    auto bytes = make_list({{1, 1, 0}, {1, 2, 0}, {1, 3, 0}, {1, 4, 0}});
    pipeline_prewarm().reset();
    CHECK(pipeline_prewarm().load_warm_list(bytes.data(), bytes.size(), nullptr));
    std::atomic<bool> compile_idle{false};
    std::mutex mu;
    std::vector<std::chrono::steady_clock::time_point> at;
    PrewarmBuilder b;
    b.ready = [] { return true; };
    b.build = [&](uint32_t, uint64_t, uint64_t) {
        std::lock_guard<std::mutex> lock(mu);
        at.push_back(std::chrono::steady_clock::now());
        return true;
    };
    b.may_build = [] { return false; };  // the pump never idles
    std::atomic<int> busy_asked{0};
    b.may_build_busy = [&] {
        ++busy_asked;
        return compile_idle.load();
    };
    b.busy_interval_ms = 40;
    prewarm_host_start(b);
    // The busy gate has been consulted (once the interval elapsed) and said no.
    CHECK(wait_for_condition([&] { return busy_asked.load() > 1; }));
    {
        std::lock_guard<std::mutex> lock(mu);
        CHECK(at.empty());  // compile workers busy: nothing is built
    }
    compile_idle = true;
    prewarm_host_wait();
    CHECK(at.size() == 4);
    for (size_t i = 1; i < at.size(); ++i) {
        const auto gap = std::chrono::duration_cast<std::chrono::milliseconds>(at[i] - at[i - 1]).count();
        CHECK(gap >= 35);
    }
    CHECK(pipeline_prewarm().progress().done == 4);
    CHECK(prewarm_host_report_json().find("\"busy_builds\": 4,") != std::string::npos);
    pipeline_prewarm().reset();

    // Without may_build_busy a busy pump never gets a build (the old behaviour).
    CHECK(pipeline_prewarm().load_warm_list(bytes.data(), bytes.size(), nullptr));
    b.may_build_busy = nullptr;
    std::atomic<int> idle_asked{0};
    b.may_build = [&] {
        ++idle_asked;
        return false;
    };
    prewarm_host_start(b);
    CHECK(wait_for_condition([&] { return idle_asked.load() > 1; }));
    prewarm_host_stop();
    CHECK(pipeline_prewarm().progress().queued == 4);
    pipeline_prewarm().reset();
}

void test_v2_save_load_stress_256() {
    namespace fs = std::filesystem;
    PipelinePrewarm src;
    for (uint32_t i = 1; i <= 256; ++i) {
        if ((i % 4) == 0) {
            CHECK(src.note_title_pipeline(kPrewarmKindCompute, i * 10ull, 0));
        } else {
            // Also record redundant module-only entry for half the full entries.
            if ((i % 2) == 1) {
                CHECK(src.note_title_pipeline(kPrewarmKindGraphics, i * 10ull, i * 10ull + 1));
            }
            CHECK(src.note_title_pipeline_full(kPrewarmKindGraphics, i * 10ull, i * 10ull + 1,
                                               blob(static_cast<uint8_t>(i & 0xff), 16 + (i % 96))));
        }
    }
    const std::vector<uint8_t> bytes = src.save_warm_list();
    CHECK(bytes[4] == kPrewarmListVersionPipelines);

    // Roundtrip through fast one-shot file read/write too.
    const fs::path dir = fs::temp_directory_path() / ("pg6_prewarm_stress_256_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(dir);
    const std::string path = (dir / "stress.pg6w").string();
    CHECK(write_warm_list_file(path, bytes));
    std::vector<uint8_t> disk_bytes;
    CHECK(read_warm_list_file(path, &disk_bytes));
    CHECK(disk_bytes == bytes);
    fs::remove_all(dir);

    PipelinePrewarm dst;
    dst.set_max_in_flight(16);
    std::string err;
    uint32_t added = 0;
    CHECK(dst.load_warm_list(disk_bytes.data(), disk_bytes.size(), &err, &added));
    CHECK(added == 256);
    CHECK(dst.progress().total == 256 && dst.progress().queued == 256);

    uint32_t taken_total = 0;
    uint32_t expected_full_hits = 0;
    uint32_t expected_full_wasted = 0;
    uint32_t expected_mod_hits = 0;
    uint32_t expected_mod_wasted = 0;
    PrewarmTask batch[16];
    while (size_t n = dst.take(batch, 16)) {
        for (size_t j = 0; j < n; ++j) {
            ++taken_total;
            const uint32_t i = taken_total;
            CHECK(batch[j].key0 == i * 10ull);
            const PrewarmDetail d = dst.detail_of(batch[j].id);
            const bool is_mod = (i % 4) == 0;
            if (is_mod) {
                CHECK(d == nullptr);
            } else {
                CHECK(d != nullptr && *d == blob(static_cast<uint8_t>(i & 0xff), 16 + (i % 96)));
            }
            CHECK(dst.complete(batch[j].id, true, uint64_t{i} * 100'000ull));
            if ((i % 3) == 0) {
                CHECK(dst.note_task_used(batch[j].id));
                if (is_mod) {
                    ++expected_mod_hits;
                } else {
                    ++expected_full_hits;
                }
            } else {
                if (is_mod) {
                    ++expected_mod_wasted;
                } else {
                    ++expected_full_wasted;
                }
            }
        }
    }
    CHECK(taken_total == 256);
    const PrewarmProgress p = dst.progress();
    CHECK(p.queued == 0 && p.in_flight == 0 && p.done == 256 && p.failed == 0 && p.skipped == 0);
    const PrewarmUse u = dst.use_stats();
    CHECK(u.hit == expected_mod_hits && u.wasted == expected_mod_wasted &&
          u.prewarmed == expected_mod_hits + expected_mod_wasted);
    CHECK(u.pipelines_hit == expected_full_hits && u.pipelines_wasted == expected_full_wasted &&
          u.pipelines_prewarmed == expected_full_hits + expected_full_wasted);
    CHECK(dst.diagnostics().builds_completed == 256);
}

void test_shader_pack_v3_inspection() {
    auto put32 = [](std::vector<uint8_t>& b, size_t at, uint32_t v) {
        for (unsigned i = 0; i != 4; ++i) b[at+i] = static_cast<uint8_t>(v >> (8*i));
    };
    auto put64 = [](std::vector<uint8_t>& b, size_t at, uint64_t v) {
        for (unsigned i = 0; i != 8; ++i) b[at+i] = static_cast<uint8_t>(v >> (8*i));
    };
    std::vector<uint8_t> b(16 + 2*24 + 4);
    std::memcpy(b.data(), "WGPK", 4); put32(b, 4, 3); put32(b, 8, 2);
    put64(b, 16, 1); b[24] = 1; put32(b, 28, 1); put64(b, 32, 64); b[64] = 'x';
    put64(b, 40, 2); b[48] = 2; b[49] = 1; b[50] = 1; put32(b, 52, 3); put64(b, 56, 65);
    std::memcpy(b.data()+65, "bad", 3);
    std::vector<V3InspectionEntry> out; std::string err;
    CHECK(inspect_shader_pack_v3(b.data(), b.size(), &out, &err));
    CHECK(out.size() == 2 && out[0].text == "x" && out[1].text == "bad");
    CHECK(out[1].status == V3RecordStatus::Rejected && out[1].reason == 1);
    // Optional cross-language fixture emitted by the Rust v3 inspection writer.
    if (const char* path = std::getenv("WGPK_V3_FIXTURE")) {
        std::ifstream file(path, std::ios::binary);
        std::vector<uint8_t> artifact((std::istreambuf_iterator<char>(file)), {});
        CHECK(file.is_open());
        CHECK(inspect_shader_pack_v3(artifact.data(), artifact.size(), &out, &err));
        CHECK(out.size() == 2 && out[0].hash == 1 && out[0].text == "x" &&
              out[1].hash == 2 && out[1].text == "bad" && out[1].status == V3RecordStatus::Rejected);
    }
    ShaderPackIndex idx;
    CHECK(!parse_shader_pack_index(b.data(), b.size(), &idx, &err));
    auto bad = [&](size_t offset, uint8_t value) {
        auto changed = b; changed[offset] = value;
        CHECK(!inspect_shader_pack_v3(changed.data(), changed.size(), &out, &err));
        CHECK(out.empty());
    };
    bad(12, 1); bad(24, 0); bad(25, 2); bad(26, 1); bad(50, 2);
    bad(40, 1); // duplicate hash
    bad(56, 64); // overlap
    bad(64, 0xff); // malformed UTF-8
    bad(52, 0); // empty diagnostic
    { auto invalid = b; put64(invalid, 56, UINT64_MAX);
      CHECK(!inspect_shader_pack_v3(invalid.data(), invalid.size(), &out, &err)); }
    { auto invalid = b; put32(invalid, 52, 4097);
      CHECK(!inspect_shader_pack_v3(invalid.data(), invalid.size(), &out, &err)); }
    { auto invalid = b; put32(invalid, 28, 0); put64(invalid, 32, 66);
      CHECK(!inspect_shader_pack_v3(invalid.data(), invalid.size(), &out, &err)); }
    { auto boundary = b; put32(boundary, 28, 0); put64(boundary, 32, 65);
      CHECK(inspect_shader_pack_v3(boundary.data(), boundary.size(), &out, &err)); }
    CHECK(!inspect_shader_pack_v3(b.data(), 63, &out, &err));
    for (uint32_t version : {1u, 2u}) {
        const size_t eb = version == 1 ? 20 : 24;
        std::vector<uint8_t> legacy(16+eb+1);
        std::memcpy(legacy.data(), "WGPK", 4); put32(legacy, 4, version); put32(legacy, 8, 1);
        put64(legacy, 16, 1); legacy[24] = 1;
        if (version == 1) { put32(legacy, 28, 16+eb); put32(legacy, 32, 1); }
        else { put32(legacy, 28, 1); put64(legacy, 32, 16+eb); }
        CHECK(parse_shader_pack_index(legacy.data(), legacy.size(), &idx, &err));
        for (size_t off = 25; off <= 27; ++off) {
            legacy[off] = 1;
            CHECK(!parse_shader_pack_index(legacy.data(), legacy.size(), &idx, &err));
            CHECK(idx.empty());
            legacy[off] = 0;
        }
    }
}

void test_shader_pack_index_v1_v2_and_pack_module_table_stress() {
    // 1. Direct hex & shift formatting parity.
    CHECK(pack_key_code(0ull) == "0x0000000000000000");
    CHECK(pack_key_code(0x0123456789abcdefull) == "0x0123456789abcdef");
    CHECK(pack_key_code(UINT64_MAX) == "0xffffffffffffffff");
    CHECK(pack_key_code(0xdeadbeef00000001ull, 0u) == "0xdeadbeef00000001");
    CHECK(pack_key_code(0xdeadbeef00000001ull, 1u) == "wgpk:0xdeadbeef00000001;group0_binding_shift=1");
    CHECK(pack_key_code(0x00000000000000ffull, 1024u) == "wgpk:0x00000000000000ff;group0_binding_shift=1024");

    // 2. WGPK v1 & v2 TOC parsing (large pack + edge-case rejections).
    auto append_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
        const size_t n = v.size();
        v.resize(n + 4);
        std::memcpy(v.data() + n, &x, 4);
    };
    auto append_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
        const size_t n = v.size();
        v.resize(n + 8);
        std::memcpy(v.data() + n, &x, 8);
    };
    constexpr uint32_t kCount = 512;
    for (uint32_t ver : {1u, 2u}) {
        const size_t eb = shader_pack_entry_bytes(ver);
        const uint64_t toc_bytes = kShaderPackHeaderBytes + uint64_t{kCount} * eb;
        std::vector<uint8_t> toc;
        toc.insert(toc.end(), {'W', 'G', 'P', 'K'});
        append_u32(toc, ver);
        append_u32(toc, kCount);
        append_u32(toc, 0u);
        uint64_t offset = ver == 2u ? (uint64_t{5} << 32) : toc_bytes;
        for (uint32_t i = 0; i < kCount; ++i) {
            const uint64_t h = 0x1000000000000000ull + uint64_t{i} * 0x9e3779b97f4a7c15ull;
            const uint8_t stage = static_cast<uint8_t>(1u + (i % 3u));
            const uint32_t len = (i == 0) ? 0u : (16u + (i & 31u));
            append_u64(toc, h);
            toc.push_back(stage);
            toc.push_back(0);
            toc.push_back(0);
            toc.push_back(0);
            if (ver == 1u) {
                append_u32(toc, static_cast<uint32_t>(len == 0 ? 0 : offset));
                append_u32(toc, len);
            } else {
                append_u32(toc, len);
                append_u64(toc, len == 0 ? 0 : offset);
            }
            offset += len;
        }
        ShaderPackIndex idx;
        std::string err;
        CHECK(parse_shader_pack_index_toc(toc.data(), toc.size(), offset, &idx, &err));
        CHECK(idx.size() == kCount);
        for (uint32_t i = 0; i < kCount; ++i) {
            const uint64_t h = 0x1000000000000000ull + uint64_t{i} * 0x9e3779b97f4a7c15ull;
            auto it = idx.find(h);
            CHECK(it != idx.end() && it->second == static_cast<PackStage>(1u + (i % 3u)));
        }
        // Payload exceeding total_file_size is rejected cleanly.
        CHECK(!parse_shader_pack_index_toc(toc.data(), toc.size(), offset - 1, &idx, &err));
        CHECK(idx.empty());
    }

    // 3. PackModuleTable flat open-addressed lookup + 8-thread concurrent get_or_create fast path.
    {
        ShaderPackIndex empty;
        PackModuleTable empty_tbl(empty);
        CHECK(empty_tbl.id_of(1) == 0 && empty_tbl.key_of(kPackModuleIdBase) == 0 && empty_tbl.created() == 0);
    }
    ShaderPackIndex pack;
    std::vector<uint64_t> keys;
    keys.reserve(kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint64_t k = 0x2000000000000000ull ^ (uint64_t{i + 1} * 0xbf58476d1ce4e5b9ull);
        pack.emplace(k, PackStage::Compute);
        keys.push_back(k);
    }
    PackModuleTable tbl(pack);
    for (uint64_t k : keys) {
        const uint32_t id = tbl.id_of(k);
        CHECK(id >= kPackModuleIdBase && tbl.key_of(id) == k);
    }
    CHECK(tbl.id_of(0xdeadc0deull) == 0);
    CHECK(tbl.key_of(kPackModuleIdBase - 1) == 0);
    CHECK(tbl.key_of(kPackModuleIdBase + kCount) == 0);

    std::vector<std::atomic<uint32_t>> builds(kCount);
    for (auto& b : builds) b.store(0, std::memory_order_relaxed);
    std::atomic<int> mismatch{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            for (int round = 0; round < 4; ++round) {
                for (uint32_t i = 0; i < kCount; ++i) {
                    const uint64_t k = keys[(i + static_cast<uint32_t>(t * 31)) % kCount];
                    const uint32_t expected_id = tbl.id_of(k);
                    const uint32_t got = tbl.get_or_create(k, [&](uint32_t id) {
                        const uint32_t rank = id - kPackModuleIdBase;
                        builds[rank].fetch_add(1, std::memory_order_relaxed);
                    });
                    if (got != expected_id) {
                        mismatch.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(mismatch.load() == 0);
    CHECK(tbl.created() == kCount);
    for (uint32_t i = 0; i < kCount; ++i) {
        CHECK(builds[i].load() == 1);
    }
}

}  // namespace

// A run that ends early (or never reaches part of the list) must not shrink the saved list: the entries
// it did not reach are kept after the ones it observed, a module-only entry a full pipeline supersedes
// and failed builds are not.
void test_save_keeps_unreached_entries() {
    PipelinePrewarm first;
    first.note_title_pipeline_full(kPrewarmKindGraphics, 10, 11, blob(1));
    first.note_title_pipeline_full(kPrewarmKindCompute, 20, 0, blob(2));
    first.note_title_pipeline_full(kPrewarmKindGraphics, 30, 31, blob(3));
    first.note_title_pipeline(kPrewarmKindCompute, 40, 0);
    first.note_title_pipeline(kPrewarmKindCompute, 50, 0);
    const std::vector<uint8_t> list1 = first.save_warm_list();

    PipelinePrewarm second;
    std::string err;
    CHECK(second.load_warm_list(list1.data(), list1.size(), &err));
    // The second run reaches only 20 (full), 40 (module-only) and a new pipeline 60.
    CHECK(second.note_title_pipeline_full(kPrewarmKindCompute, 20, 0, blob(2)));
    CHECK(second.note_title_pipeline(kPrewarmKindCompute, 40, 0));
    CHECK(second.note_title_pipeline_full(kPrewarmKindCompute, 60, 0, blob(6)));
    PrewarmTask t[8];
    CHECK(second.take(t, 8) == 3);                // 10/11, 30/31 and 50 are still in the queue
    CHECK(second.complete(t[0].id, true, 1000));  // 10/11 built ahead, never used: kept
    // 30/31 and 50 are in flight at exit: kept

    const std::vector<uint8_t> list2 = second.save_warm_list();
    PipelinePrewarm third;
    CHECK(third.load_warm_list(list2.data(), list2.size(), &err));
    CHECK(third.progress().total == 6);  // 20, 40, 60 observed + 10/11, 30/31, 50 unreached
    PrewarmTask all[8];
    CHECK(third.take(all, 8) == 4);  // all six are queued; the in-flight cap hands out four
    CHECK(second.diagnostics().kept_unreached == 3);
    // Observed entries come first (first-use order), unreached ones after.
    CHECK(list2[kPrewarmListHeaderBytes] == kPrewarmKindCompute);
    // A failed build is not kept.
    PipelinePrewarm failed;
    CHECK(failed.load_warm_list(list1.data(), list1.size(), &err));
    PrewarmTask ft[1];
    CHECK(failed.take(ft, 1) == 1);
    CHECK(failed.complete(ft[0].id, false, 1));
    const std::vector<uint8_t> list3 = failed.save_warm_list();
    PipelinePrewarm fourth;
    CHECK(fourth.load_warm_list(list3.data(), list3.size(), &err));
    CHECK(fourth.progress().total == 4);
    // A module-only entry superseded by a full pipeline of the same shaders is dropped.
    PipelinePrewarm sup;
    sup.note_title_pipeline(kPrewarmKindCompute, 70, 0);
    const std::vector<uint8_t> mod = sup.save_warm_list();
    PipelinePrewarm run;
    CHECK(run.load_warm_list(mod.data(), mod.size(), &err));
    run.note_title_pipeline_full(kPrewarmKindCompute, 70, 0, blob(7));
    const std::vector<uint8_t> merged = run.save_warm_list();
    PipelinePrewarm check;
    CHECK(check.load_warm_list(merged.data(), merged.size(), &err));
    CHECK(check.progress().total == 1);
}

// Boot report: how the warm list handled the pipelines of a shader.
void test_provenance_of() {
    PipelinePrewarm src;
    src.note_title_pipeline_full(kPrewarmKindGraphics, 10, 11, blob(1));  // built ahead
    src.note_title_pipeline_full(kPrewarmKindGraphics, 20, 21, blob(2));  // the title is first
    src.note_title_pipeline_full(kPrewarmKindGraphics, 30, 31, blob(3));  // never reached
    src.note_title_pipeline(kPrewarmKindCompute, 40, 0);                  // module-only
    src.note_title_pipeline_full(kPrewarmKindCompute, 50, 0, blob(5));    // build fails
    const std::vector<uint8_t> list = src.save_warm_list();

    PipelinePrewarm q;
    std::string err;
    CHECK(q.load_warm_list(list.data(), list.size(), &err));
    PrewarmTask t[8];
    q.set_max_in_flight(8);
    CHECK(q.note_title_pipeline_full(kPrewarmKindGraphics, 20, 21, blob(2)));  // the title gets there first
    const size_t n = q.take(t, 8);
    CHECK(n == 4);
    for (size_t i = 0; i < n; ++i) {
        if (t[i].key0 == 10) CHECK(q.complete(t[i].id, true, 1));
        if (t[i].key0 == 50) CHECK(q.complete(t[i].id, false, 1));
    }
    CHECK(q.note_title_pipeline_full(kPrewarmKindGraphics, 80, 81, blob(8)));  // not in the list
    CHECK(q.provenance_of(10) == PrewarmProvenance::Prewarmed);
    CHECK(q.provenance_of(11) == PrewarmProvenance::Prewarmed);
    CHECK(q.provenance_of(20) == PrewarmProvenance::TitleFirst);
    CHECK(q.provenance_of(30) == PrewarmProvenance::QueuedUnbuilt);
    CHECK(q.provenance_of(40) == PrewarmProvenance::ModuleOnly);
    CHECK(q.provenance_of(50) == PrewarmProvenance::Failed);
    CHECK(q.provenance_of(80) == PrewarmProvenance::RuntimeNew);
    CHECK(q.provenance_of(99) == PrewarmProvenance::Unknown);

    CHECK(q.provenance_of(0) == PrewarmProvenance::Unknown);  // hash 0 names no shader
    q.note_unrecorded(PrewarmUnrecorded::Layout, 90, 91);
    CHECK(q.provenance_of(90) == PrewarmProvenance::LayoutNotReplayable);
    CHECK(q.provenance_of(91) == PrewarmProvenance::LayoutNotReplayable);

    PipelinePrewarm idle;
    CHECK(idle.load_warm_list(list.data(), list.size(), &err));
    CHECK(idle.provenance_of(30) == PrewarmProvenance::QueuedUnbuilt);
    idle.note_unrecorded(PrewarmUnrecorded::NoPackKey);
    idle.note_unrecorded(PrewarmUnrecorded::Layout);
    idle.note_unrecorded(PrewarmUnrecorded::Layout);
    CHECK(idle.diagnostics().unrecorded_no_key == 1 && idle.diagnostics().unrecorded_layout == 2);

    // A no-key pipeline with its cause: counted in unrecorded_no_key and per cause, identities kept distinct.
    idle.note_no_key(PrewarmNoKey::MeshDraw, 0xAA);
    idle.note_no_key(PrewarmNoKey::MeshDraw, 0xAA);
    idle.note_no_key(PrewarmNoKey::Runtime, 0xBB);
    idle.note_no_key(PrewarmNoKey::NoModule, 0);
    const PrewarmDiagnostics nk = idle.diagnostics();
    CHECK(nk.unrecorded_no_key == 5);
    CHECK(nk.no_key_by_cause[0] == 1 && nk.no_key_by_cause[1] == 2 && nk.no_key_by_cause[2] == 1);
    CHECK((idle.no_key_identities() == std::vector<uint64_t>{0xAA, 0xBB}));
    for (uint64_t i = 0; i < 2 * kNoKeyIdentities; ++i) idle.note_no_key(PrewarmNoKey::Runtime, 0x1000 + i);
    CHECK(idle.no_key_identities().size() == kNoKeyIdentities);

    // Failed builds by cause: counted per cause and named in the report.
    idle.note_fail_cause(PrewarmFailCause::LegacyLayout);
    idle.note_fail_cause(PrewarmFailCause::LegacyLayout);
    idle.note_fail_cause(PrewarmFailCause::Create);
    const PrewarmDiagnostics fc = idle.diagnostics();
    CHECK(fc.fail_by_cause[static_cast<size_t>(PrewarmFailCause::LegacyLayout)] == 2);
    CHECK(fc.fail_by_cause[static_cast<size_t>(PrewarmFailCause::Create)] == 1);
    CHECK(fc.fail_by_cause[static_cast<size_t>(PrewarmFailCause::Desc)] == 0);
    CHECK(std::string(prewarm_fail_cause_name(PrewarmFailCause::Pack)) == "pack");
    idle.reset();
    CHECK(idle.diagnostics().fail_by_cause[static_cast<size_t>(PrewarmFailCause::Create)] == 0);
}

void test_pending_table() {
    PipelinePendingTable t;
    t.record(0xA, false, 5);
    t.record(0xA, true, 9);
    t.record(0xA, false, 7);
    t.record(0xB, false, 3);
    CHECK(t.total() == 4 && t.tracked() == 2);
    const auto top = t.top(8);
    CHECK(top.size() == 2 && top[0].first == 0xA && top[0].second.draws == 2 && top[0].second.dispatches == 1);
    CHECK(top[0].second.first_present == 5 && top[0].second.last_present == 9);
    const std::string j = t.json(1, [](uint64_t h) { return std::string(h == 0xA ? "module_only" : "runtime_new"); });
    CHECK(j.find("\"hash\": \"0x000000000000000a\"") != std::string::npos);
    CHECK(j.find("0x000000000000000b") == std::string::npos);  // top 1 only
    CHECK(j.find("\"module_only\": 3") != std::string::npos && j.find("\"runtime_new\": 1") != std::string::npos);
    for (uint64_t h = 0x100; h < 0x100 + PipelinePendingTable::kMaxHashes; ++h) t.record(h, false, 1);
    CHECK(t.tracked() == PipelinePendingTable::kMaxHashes);  // the rest goes to "other"
    CHECK(t.json(1, [](uint64_t) { return std::string("x"); }).find("\"other\": 2") != std::string::npos);
}

void test_desc_codec_v4_group3_and_extended_bindings() {
    // Intern a real joined index chain so encoding/decoding tests content-addressed re-interning.
    dyn_index::JoinedChain chain{};
    chain.sampler_heap = false;
    chain.program.cbv_refs = 1;
    chain.program.insns = {
        {dyn_index::Op::Sgpr, 0},
        {dyn_index::Op::Cbv, 0},
        {dyn_index::Op::Const, 5},
        {dyn_index::Op::Shl, 0},
    };
    chain.sgprs = {{1, 3}};
    chain.cbvs = {{d3d12_state::HeapIndexSource::CbRootDescriptor, 0, 0, 0}};
    const uint32_t chain_id = dyn_index::intern_joined_chain(chain);
    CHECK(chain_id != 0);

    PrewarmPipelineDesc d;
    d.kind = kPrewarmKindCompute;
    d.pack_key0 = 0x72800001ull;
    d.has_layout = true;
    d.layout.content_id = 0xAA55;

    // Group 0: cube_array_lut + cube_array texture + extended ShaderBinding fields.
    bridge::GroupLayoutDesc g0;
    g0.content_id = 0x1001;
    {
        bridge::LayoutBinding b{};
        b.entry.binding = 0;
        b.entry.visibility = GpuShaderStageBits::Compute;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        b.entry.view_dimension = cube_array_heap::kCubeArrayLutViewDimTag;
        b.join.binding = 0;
        b.join.register_class = d3d12_state::DescriptorRangeType::Srv;
        b.join.shader_register = d3d12_state::kNoIndex;
        b.join.register_space = d3d12_state::kNoIndex;
        g0.bindings.push_back(b);
    }
    {
        bridge::LayoutBinding b{};
        b.entry.binding = 1;
        b.entry.visibility = GpuShaderStageBits::Compute;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
        b.entry.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
        b.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::CubeArray);
        b.entry.storage_format = cube_array_heap::kCubeArrayHeapStorageFormatTag;
        b.join.binding = 1;
        b.join.register_class = d3d12_state::DescriptorRangeType::Srv;
        b.join.heap = d3d12_state::HeapAccess::Resource;
        b.join.index_chain = chain_id;
        g0.bindings.push_back(b);
    }
    {
        bridge::LayoutBinding b{};
        b.entry.binding = 2;
        b.entry.visibility = GpuShaderStageBits::Compute;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        b.join.binding = 2;
        b.join.register_class = d3d12_state::DescriptorRangeType::Cbv;
        b.join.root_constants = true;
        b.join.root_constants_dword_offset = 4;
        b.join.unresolved_reason = 3;
        g0.bindings.push_back(b);
    }
    {
        bridge::LayoutBinding b{};
        b.entry.binding = 3;
        b.entry.visibility = GpuShaderStageBits::Compute;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        b.join.binding = 3;
        b.join.register_class = d3d12_state::DescriptorRangeType::Srv;
        b.join.allow_any_readonly_buffer = true;
        b.join.root_len_phase = true;
        b.join.heap = d3d12_state::HeapAccess::Resource;
        b.join.heap_index_source = d3d12_state::HeapIndexSource::CbTable;
        b.join.cb_outer_source = d3d12_state::HeapIndexSource::CbRootDescriptor;
        b.join.cb_outer_parameter = 2;
        b.join.cb_outer_table_slot = 5;
        b.join.cb_outer_byte_offset = 32;
        b.join.cb_outer_bit_offset = 8;
        b.join.cb_outer_mask = 0xFFFFu;
        b.join.cb_outer_stride = 16;
        b.join.cb_outer_index_parameter = 1;
        b.join.cb_outer_index_dword = 2;
        b.join.cb_outer_index_stride = 4;
        g0.bindings.push_back(b);
    }
    d.layout.groups.push_back(g0);

    // First verify standalone v4 binding fields without any runtime group 3 flags.
    const std::vector<uint8_t> v4_plain = encode_prewarm_pipeline_desc(d);
    CHECK(v4_plain[0] == kPrewarmDescVersionFullGroup3);
    PrewarmPipelineDesc v4_plain_back;
    CHECK(decode_prewarm_pipeline_desc(v4_plain.data(), v4_plain.size(), &v4_plain_back));
    CHECK(!v4_plain_back.layout.ro_pack && !v4_plain_back.layout.st_spill && !v4_plain_back.layout.dyn_heap &&
          !v4_plain_back.layout.rt_arena && !v4_plain_back.layout.mesh);
    CHECK(v4_plain_back.layout.groups.size() == 1 && v4_plain_back.layout.groups[0].bindings.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(std::memcmp(&d.layout.groups[0].bindings[i].entry, &v4_plain_back.layout.groups[0].bindings[i].entry,
                          sizeof(GpuBindGroupLayoutEntry)) == 0);
        CHECK(d3d12_state::same_join(d.layout.groups[0].bindings[i].join,
                                     v4_plain_back.layout.groups[0].bindings[i].join));
    }
    CHECK(encode_prewarm_pipeline_desc(v4_plain_back) == v4_plain);

    // Now add ALL runtime group 3 features: rt_arena + ro_pack (+ direct alternates) + st_spill + dyn_heap + mesh.
    d.layout.rt_arena = true;
    rt_residency::AddressSource addr{};
    addr.kind = rt_residency::SourceKind::RootConstants;
    addr.index = 1;
    addr.dword = 2;
    addr.extent = 0x4000;
    addr.bvh_root = true;
    d.layout.rt_address_sources = {addr};

    d.layout.ro_pack = true;
    d.layout.ro_pack_visibility = GpuShaderStageBits::Compute;
    d.layout.ro_pack_direct = 2;
    {
        bridge::LayoutBinding rb{};
        rb.entry.binding = 0;
        rb.entry.visibility = GpuShaderStageBits::Compute;
        rb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        rb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        rb.join.binding = 0;
        rb.join.register_class = d3d12_state::DescriptorRangeType::Srv;
        rb.join.table_parameter = 3;
        rb.join.table_slot = 7;
        rb.join.allow_any_readonly_buffer = true;
        d.layout.ro_pack_entries.push_back(rb);
    }

    d.layout.st_spill = true;
    d.layout.st_spill_visibility = GpuShaderStageBits::Compute;
    {
        bridge::LayoutBinding sb{};
        sb.entry.binding = 0;
        sb.entry.visibility = GpuShaderStageBits::Compute;
        sb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
        sb.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
        sb.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
        sb.entry.storage_format = 18;  // rgba8unorm
        sb.join.binding = 0;
        sb.join.register_class = d3d12_state::DescriptorRangeType::Uav;
        sb.join.table_parameter = 4;
        sb.join.table_slot = 2;
        d.layout.st_spill_entries.push_back(sb);
    }

    d.layout.dyn_heap = true;
    d.layout.dyn_heap_extra_arenas = 2;
    d.layout.dyn_heap_arena1 = true;

    d.layout.mesh = true;
    d.layout.mesh_visibility = GpuShaderStageBits::Compute;
    d.layout.mesh_binding_type = static_cast<uint8_t>(GpuBufferBindingType::Storage);

    const std::vector<uint8_t> full = encode_prewarm_pipeline_desc(d);
    CHECK(full[0] == kPrewarmDescVersionFullGroup3);
    PrewarmPipelineDesc back;
    CHECK(decode_prewarm_pipeline_desc(full.data(), full.size(), &back));
    CHECK(back.layout.rt_arena && back.layout.rt_address_sources.size() == 1);
    CHECK(back.layout.ro_pack && back.layout.ro_pack_visibility == GpuShaderStageBits::Compute &&
          back.layout.ro_pack_direct == 2 && back.layout.ro_pack_entries.size() == 1);
    CHECK(d3d12_state::same_join(d.layout.ro_pack_entries[0].join, back.layout.ro_pack_entries[0].join));
    CHECK(back.layout.st_spill && back.layout.st_spill_visibility == GpuShaderStageBits::Compute &&
          back.layout.st_spill_entries.size() == 1);
    CHECK(d3d12_state::same_join(d.layout.st_spill_entries[0].join, back.layout.st_spill_entries[0].join));
    CHECK(back.layout.dyn_heap && back.layout.dyn_heap_extra_arenas == 2 && back.layout.dyn_heap_arena1);
    CHECK(back.layout.mesh && back.layout.mesh_visibility == GpuShaderStageBits::Compute &&
          back.layout.mesh_binding_type == static_cast<uint8_t>(GpuBufferBindingType::Storage));
    CHECK(encode_prewarm_pipeline_desc(back) == full);

    // Every truncation and trailing byte must fail cleanly.
    for (size_t n = 0; n < full.size(); ++n) {
        PrewarmPipelineDesc x;
        CHECK(!decode_prewarm_pipeline_desc(full.data(), n, &x));
    }
    {
        std::vector<uint8_t> extra = full;
        extra.push_back(0);
        PrewarmPipelineDesc x;
        CHECK(!decode_prewarm_pipeline_desc(extra.data(), extra.size(), &x));
    }
    // Out-of-range dyn_heap_extra_arenas (last byte of `full`) must be rejected.
    {
        std::vector<uint8_t> bad_dyn = full;
        bad_dyn.back() = 4;
        PrewarmPipelineDesc x;
        CHECK(!decode_prewarm_pipeline_desc(bad_dyn.data(), bad_dyn.size(), &x));
    }
    // Version 4 without a layout must be rejected.
    {
        PrewarmPipelineDesc none;
        none.kind = kPrewarmKindCompute;
        none.pack_key0 = 1;
        std::vector<uint8_t> bad_v4 = encode_prewarm_pipeline_desc(none);
        bad_v4[0] = kPrewarmDescVersionFullGroup3;
        PrewarmPipelineDesc x;
        CHECK(!decode_prewarm_pipeline_desc(bad_v4.data(), bad_v4.size(), &x));
    }
}

void test_state_bridge_prewarm_rt_ro_pack_st_spill_dyn_heap_cube_lut() {
    namespace d3d = d3d12_state;
    constexpr uint64_t kCsId = 0x728A0001ull;
    constexpr uint32_t kCsModule = 19;
    constexpr uint64_t kPackKey = 0x728B0001ull;

    // Build a compute layout combining cube_array_lut + index_chain + rt_arena + ro_pack (+ direct) +
    // st_spill + dyn_heap (2 extra arenas) — representative of pass 728 / pass 812 RT compute shaders.
    dyn_index::JoinedChain chain{};
    chain.program.insns = {{dyn_index::Op::Const, 64}};
    const uint32_t chain_id = dyn_index::intern_joined_chain(chain);
    CHECK(chain_id != 0);

    auto make_layout = [&]() {
        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc g0{};
        {
            bridge::LayoutBinding b{};
            b.entry.binding = 0;
            b.entry.visibility = GpuShaderStageBits::Compute;
            b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
            b.entry.view_dimension = cube_array_heap::kCubeArrayLutViewDimTag;
            b.join.binding = 0;
            b.join.register_class = d3d::DescriptorRangeType::Srv;
            b.join.shader_register = d3d::kNoIndex;
            b.join.register_space = d3d::kNoIndex;
            g0.bindings.push_back(b);
        }
        {
            bridge::LayoutBinding b{};
            b.entry.binding = 1;
            b.entry.visibility = GpuShaderStageBits::Compute;
            b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Texture);
            b.entry.binding_type = static_cast<uint8_t>(GpuTextureSampleType::Float);
            b.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::CubeArray);
            b.entry.storage_format = cube_array_heap::kCubeArrayHeapStorageFormatTag;
            b.join.binding = 1;
            b.join.register_class = d3d::DescriptorRangeType::Srv;
            b.join.heap = d3d::HeapAccess::Resource;
            b.join.index_chain = chain_id;
            g0.bindings.push_back(b);
        }
        layout.groups.push_back(std::move(g0));
        layout.rt_arena = true;
        rt_residency::AddressSource addr{};
        addr.kind = rt_residency::SourceKind::RootConstants;
        addr.index = 0;
        addr.dword = 0;
        addr.extent = 4096;
        layout.rt_address_sources = {addr};
        layout.ro_pack = true;
        layout.ro_pack_visibility = GpuShaderStageBits::Compute;
        layout.ro_pack_direct = 2;
        {
            bridge::LayoutBinding rb{};
            rb.entry.binding = 0;
            rb.entry.visibility = GpuShaderStageBits::Compute;
            rb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
            rb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
            rb.join.binding = 0;
            rb.join.register_class = d3d::DescriptorRangeType::Srv;
            rb.join.shader_register = 0;
            rb.join.allow_any_readonly_buffer = true;
            layout.ro_pack_entries.push_back(rb);
        }
        layout.st_spill = true;
        layout.st_spill_visibility = GpuShaderStageBits::Compute;
        {
            bridge::LayoutBinding sb{};
            sb.entry.binding = 0;
            sb.entry.visibility = GpuShaderStageBits::Compute;
            sb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::StorageTexture);
            sb.entry.binding_type = static_cast<uint8_t>(GpuStorageTextureAccess::WriteOnly);
            sb.entry.view_dimension = static_cast<uint8_t>(GpuTextureViewDimension::Dim2D);
            sb.entry.storage_format = 18;
            sb.join.binding = 0;
            sb.join.register_class = d3d::DescriptorRangeType::Uav;
            sb.join.shader_register = 0;
            layout.st_spill_entries.push_back(sb);
        }
        layout.dyn_heap = true;
        layout.dyn_heap_extra_arenas = 2;
        layout.dyn_heap_arena1 = true;
        return layout;
    };

    auto make_rs = []() {
        d3d::RootSignatureDesc rsd{};
        d3d::RootParameterDesc p0{};
        p0.parameter_type = d3d::RootParameterType::Constants32Bit;
        p0.shader_register = 0;
        p0.num_32bit_values = 4;
        p0.shader_visibility = d3d::ShaderVisibility::All;
        d3d::RootParameterDesc p1{};
        p1.parameter_type = d3d::RootParameterType::Srv;
        p1.shader_register = 0;
        p1.shader_visibility = d3d::ShaderVisibility::All;
        d3d::RootParameterDesc p2{};
        p2.parameter_type = d3d::RootParameterType::Uav;
        p2.shader_register = 0;
        p2.shader_visibility = d3d::ShaderVisibility::All;
        rsd.parameters = {p0, p1, p2};
        d3d::RootSignature rs;
        CHECK(d3d::RootSignature::build(rsd, &rs).ok());
        return rs;
    };

    auto count_opcode = [](const CommandEncoder& enc, GpuOpcode want) {
        size_t n = 0;
        const uint8_t* p = enc.data();
        const uint8_t* end = p + enc.size();
        while (p + sizeof(GpuPacketHeader) <= end) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, p, sizeof(hdr));
            if (hdr.opcode == static_cast<uint16_t>(want)) ++n;
            const size_t pkt_bytes = sizeof(GpuPacketHeader) + static_cast<size_t>(hdr.payload_bytes);
            if (p + pkt_bytes > end) break;
            p += pkt_bytes;
        }
        return n;
    };

    auto count_compute_for_module = [](const CommandEncoder& enc, uint32_t module_id) {
        size_t n = 0;
        const uint8_t* p = enc.data();
        const uint8_t* end = p + enc.size();
        while (p + sizeof(GpuPacketHeader) <= end) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, p, sizeof(hdr));
            const size_t pkt_bytes = sizeof(GpuPacketHeader) + static_cast<size_t>(hdr.payload_bytes);
            if (p + pkt_bytes > end) break;
            if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::CreateComputePipeline2) &&
                hdr.payload_bytes >= sizeof(GpuCreateComputePipeline2Payload)) {
                GpuCreateComputePipeline2Payload cp{};
                std::memcpy(&cp, p + sizeof(GpuPacketHeader), sizeof(cp));
                if (cp.cs_module_id == module_id) ++n;
            }
            p += pkt_bytes;
        }
        return n;
    };

    auto collect_layout_ids = [](const CommandEncoder& enc, GpuOpcode want) {
        std::vector<uint32_t> ids;
        const uint8_t* p = enc.data();
        const uint8_t* end = p + enc.size();
        while (p + sizeof(GpuPacketHeader) <= end) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, p, sizeof(hdr));
            const size_t pkt_bytes = sizeof(GpuPacketHeader) + static_cast<size_t>(hdr.payload_bytes);
            if (p + pkt_bytes > end) break;
            if (hdr.opcode == static_cast<uint16_t>(want) && hdr.payload_bytes >= sizeof(uint32_t)) {
                uint32_t id = 0;
                std::memcpy(&id, p + sizeof(GpuPacketHeader), sizeof(id));
                ids.push_back(id);
            }
            p += pkt_bytes;
        }
        return ids;
    };

    auto collect_group3_bindings = [](const CommandEncoder& enc) {
        std::vector<uint32_t> bindings;
        const uint8_t* p = enc.data();
        const uint8_t* end = p + enc.size();
        uint32_t group3_bgl_id = 0;
        // First find the 4th bind group layout id from CreatePipelineLayout.
        while (p + sizeof(GpuPacketHeader) <= end) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, p, sizeof(hdr));
            const size_t pkt_bytes = sizeof(GpuPacketHeader) + static_cast<size_t>(hdr.payload_bytes);
            if (p + pkt_bytes > end) break;
            if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::CreatePipelineLayout) &&
                hdr.payload_bytes >= sizeof(GpuCreatePipelineLayoutPayload) + 4 * sizeof(uint32_t)) {
                GpuCreatePipelineLayoutPayload pl{};
                std::memcpy(&pl, p + sizeof(GpuPacketHeader), sizeof(pl));
                if (pl.bind_group_layout_count == 4) {
                    std::memcpy(&group3_bgl_id,
                                p + sizeof(GpuPacketHeader) + sizeof(pl) + 3 * sizeof(uint32_t), sizeof(uint32_t));
                }
            }
            p += pkt_bytes;
        }
        if (group3_bgl_id == 0) return bindings;
        p = enc.data();
        while (p + sizeof(GpuPacketHeader) <= end) {
            GpuPacketHeader hdr{};
            std::memcpy(&hdr, p, sizeof(hdr));
            const size_t pkt_bytes = sizeof(GpuPacketHeader) + static_cast<size_t>(hdr.payload_bytes);
            if (p + pkt_bytes > end) break;
            if (hdr.opcode == static_cast<uint16_t>(GpuOpcode::CreateBindGroupLayout) &&
                hdr.payload_bytes >= sizeof(GpuCreateBindGroupLayoutPayload)) {
                GpuCreateBindGroupLayoutPayload bgl{};
                std::memcpy(&bgl, p + sizeof(GpuPacketHeader), sizeof(bgl));
                if (bgl.id == group3_bgl_id) {
                    for (uint32_t i = 0; i < bgl.entry_count; ++i) {
                        GpuBindGroupLayoutEntry e{};
                        std::memcpy(&e, p + sizeof(GpuPacketHeader) + sizeof(bgl) + i * sizeof(e), sizeof(e));
                        bindings.push_back(e.binding);
                    }
                }
            }
            p += pkt_bytes;
        }
        return bindings;
    };

    const auto resolver = [](uint32_t m) { return m == kCsModule ? kPackKey : 0ull; };
    const d3d::RootSignature rs = make_rs();

    // Run 1: Title records the compute pipeline with full RT + ro_pack + st_spill + dyn_heap + cube_array_lut.
    pipeline_prewarm().reset();
    {
        d3d::DescriptorHeapRegistry heaps;
        bridge::BridgeOptions opts{};
        opts.rt_enabled = true;
        bridge::StateBridgeDevice dev(heaps, opts);
        dev.set_module_pack_key_resolver(resolver);
        dev.set_prewarm_sync(false);
        dev.register_shader_module(kCsId, kCsModule);
        dev.register_pipeline_layout(kCsId, 0, make_layout());
        pso::D3D12ComputePsoDesc cdesc{};
        cdesc.cs = kCsId;
        auto pso = dev.create_compute_pipeline_state(cdesc, &rs);
        CHECK(pso != nullptr);
        CommandEncoder enc;
        bridge::CommandListBridge list(dev, enc);
        CHECK(list.SetComputeRootSignature(&rs) == d3d::Status::Ok);
        list.SetComputePipelineState(pso.get());
        list.RtRequireRange(0x1000, 1);
        list.Dispatch(1, 1, 1);
        CHECK(count_compute_for_module(enc, kCsModule) == 1);
    }
    CHECK(pipeline_prewarm().diagnostics().unrecorded_layout == 0);
    const std::vector<uint8_t> warm = pipeline_prewarm().save_warm_list();

    // Run 2: Replay warm list on a fresh StateBridgeDevice; title hits the prewarmed pipeline with 0 rebuilds!
    pipeline_prewarm().reset();
    CHECK(pipeline_prewarm().load_warm_list(warm.data(), warm.size(), nullptr));
    PrewarmTask tasks[2] = {};
    CHECK(pipeline_prewarm().take(tasks, 2) == 1);
    const PrewarmDetail detail = pipeline_prewarm().detail_of(tasks[0].id);
    PrewarmPipelineDesc desc;
    CHECK(detail != nullptr && decode_prewarm_pipeline_desc(detail->data(), detail->size(), &desc));
    if (detail == nullptr) return;
    CHECK(desc.kind == kPrewarmKindCompute && desc.has_layout);
    CHECK(desc.layout.rt_arena && desc.layout.ro_pack && desc.layout.ro_pack_direct == 2 && desc.layout.st_spill &&
          desc.layout.dyn_heap && desc.layout.dyn_heap_extra_arenas == 2);

    d3d::DescriptorHeapRegistry heaps2;
    bridge::BridgeOptions opts2{};
    opts2.rt_enabled = true;
    bridge::StateBridgeDevice dev2(heaps2, opts2);
    dev2.set_module_pack_key_resolver(resolver);
    dev2.set_prewarm_sync(true);
    dev2.register_shader_module(kCsId, kCsModule);
    dev2.register_pipeline_layout(kCsId, 0, make_layout());

    CommandEncoder prewarm_enc;
    CHECK(dev2.prewarm_pipeline(desc, kCsModule, 0, tasks[0].id,
                                [&](CommandEncoder& enc) {
                                    prewarm_enc.append_raw(enc.data(), enc.size());
                                }) == bridge::PrewarmPipelineResult::Built);
    CHECK(count_opcode(prewarm_enc, GpuOpcode::CreatePipelineLayout) == 1);
    CHECK(count_compute_for_module(prewarm_enc, kCsModule) == 1);
    // Group 3 must carry ro_pack (5), ro_pack_direct (40, 41), st_spill (6), dyn_heap (24..28), rt_arena (16..21).
    const std::vector<uint32_t> g3_bindings = collect_group3_bindings(prewarm_enc);
    const std::vector<uint32_t> want_g3 = {5, 40, 41, 6, 24, 25, 26, 27, 28, 16, 17, 18, 19, 20, 21};
    CHECK(g3_bindings == want_g3);
    const std::vector<uint32_t> prewarm_pls = collect_layout_ids(prewarm_enc, GpuOpcode::CreatePipelineLayout);
    const std::vector<uint32_t> prewarm_bgls = collect_layout_ids(prewarm_enc, GpuOpcode::CreateBindGroupLayout);
    CHECK(pipeline_prewarm().complete(tasks[0].id, true, 1));

    pso::D3D12ComputePsoDesc cdesc{};
    cdesc.cs = kCsId;
    auto pso2 = dev2.create_compute_pipeline_state(cdesc, &rs);
    CHECK(pso2 != nullptr);
    CommandEncoder title_enc;
    bridge::CommandListBridge list2(dev2, title_enc);
    CHECK(list2.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    list2.SetComputePipelineState(pso2.get());
    list2.RtRequireRange(0x1000, 1);
    list2.Dispatch(1, 1, 1);
    // Title dispatch must NOT re-emit the title's compute pipeline or any prewarmed layout/BGL!
    CHECK(count_compute_for_module(title_enc, kCsModule) == 0);
    for (uint32_t id : collect_layout_ids(title_enc, GpuOpcode::CreatePipelineLayout)) {
        CHECK(std::find(prewarm_pls.begin(), prewarm_pls.end(), id) == prewarm_pls.end());
    }
    for (uint32_t id : collect_layout_ids(title_enc, GpuOpcode::CreateBindGroupLayout)) {
        CHECK(std::find(prewarm_bgls.begin(), prewarm_bgls.end(), id) == prewarm_bgls.end());
    }
    CHECK(pipeline_prewarm().diagnostics().layout_rebuilds == 0);
    CHECK(pipeline_prewarm().use_stats().pipelines_hit == 1);
    pipeline_prewarm().reset();
}

void test_state_bridge_prewarm_graphics_and_mesh_with_group3() {
    namespace d3d = d3d12_state;
    constexpr uint64_t kVsId = 0x728C0001ull;
    constexpr uint64_t kFsId = 0x728C0002ull;
    constexpr uint32_t kVsModule = 21;
    constexpr uint32_t kFsModule = 22;
    constexpr uint64_t kVsPackKey = 0x728D0001ull;
    constexpr uint64_t kFsPackKey = 0x728D0002ull;

    auto make_gfx_layout = []() {
        bridge::PipelineLayoutDesc layout{};
        bridge::GroupLayoutDesc g0{};
        bridge::LayoutBinding b{};
        b.entry.binding = 0;
        b.entry.visibility = GpuShaderStageBits::Vertex | GpuShaderStageBits::Fragment;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        b.join.binding = 0;
        b.join.register_class = d3d::DescriptorRangeType::Cbv;
        b.join.root_constants = true;
        g0.bindings.push_back(b);
        layout.groups.push_back(std::move(g0));
        layout.ro_pack = true;
        layout.ro_pack_visibility = GpuShaderStageBits::Fragment;
        layout.ro_pack_direct = 1;
        bridge::LayoutBinding rb{};
        rb.entry.binding = 0;
        rb.entry.visibility = GpuShaderStageBits::Fragment;
        rb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        rb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        rb.join.binding = 0;
        rb.join.register_class = d3d::DescriptorRangeType::Srv;
        rb.join.shader_register = 0;
        layout.ro_pack_entries.push_back(rb);
        return layout;
    };

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc p0{};
    p0.parameter_type = d3d::RootParameterType::Constants32Bit;
    p0.shader_register = 0;
    p0.num_32bit_values = 4;
    p0.shader_visibility = d3d::ShaderVisibility::All;
    d3d::RootParameterDesc p1{};
    p1.parameter_type = d3d::RootParameterType::Srv;
    p1.shader_register = 0;
    p1.shader_visibility = d3d::ShaderVisibility::All;
    rsd.parameters = {p0, p1};
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    const auto resolver = [](uint32_t m) -> uint64_t {
        if (m == kVsModule) return kVsPackKey;
        if (m == kFsModule) return kFsPackKey;
        return 0ull;
    };

    auto make_rtv = [](d3d::DescriptorHeapRegistry& heaps, bridge::StateBridgeDevice& dev) {
        d3d::DescriptorHeapDesc hd{};
        hd.type = d3d::DescriptorHeapType::Rtv;
        hd.num_descriptors = 1;
        d3d::DescriptorHeap* rtv_heap = nullptr;
        CHECK(heaps.create_heap(hd, &rtv_heap) == d3d::Status::Ok);
        bridge::TextureInfo ti{};
        ti.width = 4;
        ti.height = 4;
        ti.format = pso::DxgiFormat::R8G8B8A8_UNORM;
        dev.register_texture(100, ti);
        CHECK(heaps.create_render_target_view(100, nullptr, rtv_heap->cpu_start()) == d3d::Status::Ok);
        return rtv_heap->cpu_start();
    };

    // Graphics pipeline with ro_pack + ro_pack_direct.
    pipeline_prewarm().reset();
    {
        d3d::DescriptorHeapRegistry heaps;
        bridge::StateBridgeDevice dev(heaps);
        dev.set_module_pack_key_resolver(resolver);
        dev.set_prewarm_sync(false);
        dev.register_shader_module(kVsId, kVsModule);
        dev.register_shader_module(kFsId, kFsModule);
        dev.register_pipeline_layout(kVsId, kFsId, make_gfx_layout());
        const d3d::CpuDescriptorHandle rtv = make_rtv(heaps, dev);
        pso::D3D12GraphicsPsoDesc gd{};
        gd.vs = kVsId;
        gd.ps = kFsId;
        gd.NumRenderTargets = 1;
        gd.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
        gd.PrimitiveTopologyType = pso::D3D12PrimitiveTopologyType::Triangle;
        gd.SampleDesc.Count = 1;
        gd.SampleMask = 0xFFFFFFFFu;
        auto pso = dev.create_graphics_pipeline_state(gd, &rs);
        CHECK(pso != nullptr);
        CommandEncoder enc;
        bridge::CommandListBridge list(dev, enc);
        CHECK(list.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
        const uint32_t rc[4] = {1, 2, 3, 4};
        CHECK(list.SetGraphicsRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
        list.OMSetRenderTargets(1, &rtv, false, nullptr);
        list.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
        list.SetPipelineState(pso.get());
        list.DrawInstanced(3, 1, 0, 0);
    }
    CHECK(pipeline_prewarm().diagnostics().unrecorded_layout == 0);
    const std::vector<uint8_t> warm = pipeline_prewarm().save_warm_list();

    pipeline_prewarm().reset();
    CHECK(pipeline_prewarm().load_warm_list(warm.data(), warm.size(), nullptr));
    PrewarmTask tasks[2] = {};
    CHECK(pipeline_prewarm().take(tasks, 2) == 1);
    const PrewarmDetail detail = pipeline_prewarm().detail_of(tasks[0].id);
    PrewarmPipelineDesc desc;
    CHECK(detail != nullptr && decode_prewarm_pipeline_desc(detail->data(), detail->size(), &desc));
    if (detail == nullptr) return;
    CHECK(desc.kind == kPrewarmKindGraphics && desc.has_layout && desc.layout.ro_pack && desc.layout.ro_pack_direct == 1);

    d3d::DescriptorHeapRegistry heaps2;
    bridge::StateBridgeDevice dev2(heaps2);
    dev2.set_module_pack_key_resolver(resolver);
    dev2.set_prewarm_sync(true);
    dev2.register_shader_module(kVsId, kVsModule);
    dev2.register_shader_module(kFsId, kFsModule);
    dev2.register_pipeline_layout(kVsId, kFsId, make_gfx_layout());
    const d3d::CpuDescriptorHandle rtv2 = make_rtv(heaps2, dev2);
    CHECK(dev2.prewarm_pipeline(desc, kVsModule, kFsModule, tasks[0].id, [](CommandEncoder&) {}) ==
          bridge::PrewarmPipelineResult::Built);
    CHECK(pipeline_prewarm().complete(tasks[0].id, true, 1));

    pso::D3D12GraphicsPsoDesc gd{};
    gd.vs = kVsId;
    gd.ps = kFsId;
    gd.NumRenderTargets = 1;
    gd.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    gd.PrimitiveTopologyType = pso::D3D12PrimitiveTopologyType::Triangle;
    gd.SampleDesc.Count = 1;
    gd.SampleMask = 0xFFFFFFFFu;
    auto pso2 = dev2.create_graphics_pipeline_state(gd, &rs);
    CHECK(pso2 != nullptr);
    CommandEncoder enc2;
    bridge::CommandListBridge list2(dev2, enc2);
    CHECK(list2.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    const uint32_t rc[4] = {1, 2, 3, 4};
    CHECK(list2.SetGraphicsRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
    list2.OMSetRenderTargets(1, &rtv2, false, nullptr);
    list2.IASetPrimitiveTopology(pso::D3DPrimitiveTopology::TriangleList);
    list2.SetPipelineState(pso2.get());
    list2.DrawInstanced(3, 1, 0, 0);
    CHECK(pipeline_prewarm().diagnostics().layout_rebuilds == 0);
    CHECK(pipeline_prewarm().use_stats().pipelines_hit == 1);
    pipeline_prewarm().reset();
}

// Regression test: prewarm runs BEFORE the title calls register_pipeline_layout() on a group-3
// layout (so prewarm interns empty padding groups before empty_group_layout_ exists), AND a
// CubeArrayLut binding must not count as an unresolved/null fallback.
void test_prewarm_before_title_layout_and_cube_lut_telemetry() {
    pipeline_prewarm().reset();
    namespace d3d = playgta6::gpu::d3d12_state;
    constexpr uint64_t kCsId = 0x9911223344556677ull;
    constexpr uint64_t kCsKey = 0x7766554433221199ull;
    constexpr uint32_t kCsModule = 0x40000101u;

    d3d::RootSignatureDesc rs_desc{};
    d3d::RootParameterDesc rc_param{};
    rc_param.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc_param.shader_register = 0;
    rc_param.num_32bit_values = 4;
    rc_param.shader_visibility = d3d::ShaderVisibility::All;
    rs_desc.parameters.push_back(rc_param);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rs_desc, &rs).ok());

    auto make_layout = []() {
        bridge::PipelineLayoutDesc pl;
        pl.content_id = 0x33445566778899aaull;
        pl.ro_pack = true;
        pl.ro_pack_visibility = GpuShaderStageBits::Compute;
        pl.dyn_heap = true;
        pl.dyn_heap_extra_arenas = 1;
        bridge::GroupLayoutDesc g0;
        g0.content_id = 0x1122334455667788ull;
        bridge::LayoutBinding rc_b{};
        rc_b.entry.binding = 0;
        rc_b.entry.visibility = GpuShaderStageBits::Compute;
        rc_b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        rc_b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        rc_b.join.binding = 0;
        rc_b.join.register_class = d3d::DescriptorRangeType::Cbv;
        rc_b.join.root_constants = true;
        g0.bindings.push_back(rc_b);
        bridge::LayoutBinding lut_b{};
        lut_b.entry.binding = 1;
        lut_b.entry.visibility = GpuShaderStageBits::Compute;
        lut_b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        lut_b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        lut_b.entry.view_dimension = 5u;  // kCubeArrayLutViewDimTag
        lut_b.join.binding = 1;
        lut_b.join.register_class = d3d::DescriptorRangeType::Srv;
        lut_b.join.shader_register = d3d::kNoIndex;
        lut_b.join.register_space = d3d::kNoIndex;
        lut_b.join.cube_array_lut = true;
        g0.bindings.push_back(lut_b);
        pl.groups.push_back(std::move(g0));
        return pl;
    };

    // Run 1: title dispatches and records the v4 descriptor + verifies CubeArrayLut is not unresolved.
    d3d::DescriptorHeapRegistry heaps1;
    bridge::StateBridgeDevice dev1(heaps1);
    dev1.set_module_pack_key_resolver([&](uint32_t m) -> uint64_t { return m == kCsModule ? kCsKey : 0; });
    dev1.register_shader_module(kCsId, kCsModule);
    dev1.register_pipeline_layout(kCsId, 0, make_layout());
    pso::D3D12ComputePsoDesc cd{};
    cd.cs = kCsId;
    auto pso1 = dev1.create_compute_pipeline_state(cd, &rs);
    CHECK(pso1 != nullptr);
    CommandEncoder enc1;
    bridge::CommandListBridge list1(dev1, enc1);
    CHECK(list1.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    const uint32_t rc[4] = {1, 2, 3, 4};
    CHECK(list1.SetComputeRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
    list1.SetComputePipelineState(pso1.get());
    list1.Dispatch(1, 1, 1);
    CHECK(list1.stats().null_bound_unresolved == 0);
    CHECK(list1.stats().null_bound_empty == 0);

    const std::vector<uint8_t> warm = pipeline_prewarm().save_warm_list();
    pipeline_prewarm().reset();
    uint32_t queued = 0;
    std::string err;
    CHECK(pipeline_prewarm().load_warm_list(warm.data(), warm.size(), &err, &queued) && queued == 1);
    PrewarmTask t[2];
    CHECK(pipeline_prewarm().take(t, 2) == 1);
    const PrewarmDetail det = pipeline_prewarm().detail_of(t[0].id);
    CHECK(det != nullptr);
    PrewarmPipelineDesc desc;
    CHECK(decode_prewarm_pipeline_desc(det->data(), det->size(), &desc));
    CHECK(desc.layout.groups.size() == 3);  // g0 + 2 empty padding groups
    CHECK(desc.layout.groups[0].bindings[1].join.cube_array_lut);

    // Run 2: prewarm runs FIRST (before register_pipeline_layout!), then title registers & dispatches.
    d3d::DescriptorHeapRegistry heaps2;
    bridge::StateBridgeDevice dev2(heaps2);
    dev2.set_prewarm_sync(true);
    CHECK(dev2.prewarm_pipeline(desc, kCsModule, 0, t[0].id, [](CommandEncoder&) {}) ==
          bridge::PrewarmPipelineResult::Built);
    CHECK(pipeline_prewarm().complete(t[0].id, true, 1));

    dev2.register_shader_module(kCsId, kCsModule);
    dev2.register_pipeline_layout(kCsId, 0, make_layout());
    auto pso2 = dev2.create_compute_pipeline_state(cd, &rs);
    CHECK(pso2 != nullptr);
    CommandEncoder enc2;
    bridge::CommandListBridge list2(dev2, enc2);
    CHECK(list2.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    CHECK(list2.SetComputeRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
    list2.SetComputePipelineState(pso2.get());
    list2.Dispatch(1, 1, 1);
    CHECK(pipeline_prewarm().diagnostics().layout_rebuilds == 0);
    CHECK(pipeline_prewarm().use_stats().pipelines_hit == 1);
    CHECK(list2.stats().null_bound_unresolved == 0);
    pipeline_prewarm().reset();
}

// Version 5 mesh-draw graphics pipeline descriptor round-trip + prewarm-before-title hit.
void test_mesh_draw_v5_prewarm_roundtrip_and_zero_rebuilds() {
    pipeline_prewarm().reset();
    namespace d3d = playgta6::gpu::d3d12_state;
    constexpr uint64_t kMsId = 0xaa00112233445566ull;
    constexpr uint64_t kFsId = 0xbb00112233445566ull;
    constexpr uint64_t kFsPackKey = 0xcc00112233445566ull;
    constexpr uint32_t kMsModule = 0x40000201u;
    constexpr uint32_t kVsModule = 0x00000202u;  // runtime-generated mesh draw VS (not a pack key)
    constexpr uint32_t kFsModule = 0x40000203u;

    bridge::MeshOutputLayout mesh_out{64u, 126u, 12u};  // position + 2 attributes
    bridge::MeshInterstageRemap remap{};
    remap.count = 2;
    remap.slot.fill(bridge::MeshInterstageRemap::kMissing);
    remap.slot[0] = 1;
    remap.slot[1] = 0;
    const uint64_t draw_vs = bridge::mesh_draw_vertex_identity(mesh_out, &remap);

    d3d::RootSignatureDesc rs_desc{};
    d3d::RootParameterDesc rc_param{};
    rc_param.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc_param.shader_register = 0;
    rc_param.num_32bit_values = 4;
    rc_param.shader_visibility = d3d::ShaderVisibility::All;
    rs_desc.parameters.push_back(rc_param);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rs_desc, &rs).ok());

    auto make_draw_layout = []() {
        bridge::PipelineLayoutDesc pl;
        bridge::GroupLayoutDesc g0;
        bridge::LayoutBinding b{};
        b.entry.binding = 0;
        b.entry.visibility = GpuShaderStageBits::Fragment;
        b.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        b.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        b.join.binding = 0;
        b.join.register_class = d3d::DescriptorRangeType::Cbv;
        b.join.root_constants = true;
        g0.bindings.push_back(b);
        pl.groups.push_back(std::move(g0));
        return pl;
    };
    auto make_rtv = [](d3d::DescriptorHeapRegistry& heaps, bridge::StateBridgeDevice& dev) {
        d3d::DescriptorHeapDesc hd{};
        hd.type = d3d::DescriptorHeapType::Rtv;
        hd.num_descriptors = 1;
        d3d::DescriptorHeap* heap = nullptr;
        CHECK(heaps.create_heap(hd, &heap) == d3d::Status::Ok);
        bridge::TextureInfo ti{};
        ti.width = 64;
        ti.height = 64;
        ti.format = pso::DxgiFormat::R8G8B8A8_UNORM;
        dev.register_texture(200, ti);
        CHECK(heaps.create_render_target_view(200, nullptr, heap->cpu_start()) == d3d::Status::Ok);
        return heap->cpu_start();
    };

    // Run 1: mesh dispatch records BOTH the compute mesh stage and the v5 mesh-draw graphics pipeline.
    d3d::DescriptorHeapRegistry heaps1;
    bridge::StateBridgeDevice dev1(heaps1);
    dev1.set_module_pack_key_resolver([&](uint32_t m) -> uint64_t {
        if (m == kMsModule) return kMsId;
        if (m == kFsModule) return kFsPackKey;
        return 0;  // kVsModule has no pack key
    });
    dev1.register_shader_module(kMsId, kMsModule);
    dev1.register_shader_module(draw_vs, kVsModule);
    dev1.register_mesh_draw_vertex(draw_vs, mesh_out, &remap);
    dev1.register_shader_module(kFsId, kFsModule);
    dev1.register_pipeline_layout(kMsId, 0, bridge::PipelineLayoutDesc{});
    dev1.register_pipeline_layout(draw_vs, kFsId, make_draw_layout());
    const d3d::CpuDescriptorHandle rtv1 = make_rtv(heaps1, dev1);

    pso::D3D12GraphicsPsoDesc gd{};
    gd.vs = draw_vs;
    gd.ps = kFsId;
    gd.NumRenderTargets = 1;
    gd.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
    gd.PrimitiveTopologyType = pso::D3D12PrimitiveTopologyType::Triangle;
    gd.SampleDesc.Count = 1;
    gd.SampleMask = 0xFFFFFFFFu;
    auto mpso1 = dev1.create_mesh_pipeline_state(gd, kMsId, mesh_out, &rs);
    CHECK(mpso1 != nullptr);
    CommandEncoder enc1;
    bridge::CommandListBridge list1(dev1, enc1);
    CHECK(list1.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    const uint32_t rc[4] = {1, 2, 3, 4};
    CHECK(list1.SetGraphicsRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
    list1.OMSetRenderTargets(1, &rtv1, false, nullptr);
    list1.SetMeshPipelineState(mpso1.get());
    list1.DispatchMesh(1, 1, 1);
    CHECK(pipeline_prewarm().diagnostics().unrecorded_no_key == 0);

    const std::vector<uint8_t> warm = pipeline_prewarm().save_warm_list();
    pipeline_prewarm().reset();
    auto pack = std::make_shared<ShaderPackIndex>();
    pack->emplace(kMsId, PackStage::Compute);
    pack->emplace(kFsPackKey, PackStage::Fragment);
    pipeline_prewarm().set_pack_index(pack);
    uint32_t queued = 0;
    std::string err;
    CHECK(pipeline_prewarm().load_warm_list(warm.data(), warm.size(), &err, &queued) && queued == 2);
    PrewarmTask tasks[4];
    CHECK(pipeline_prewarm().take(tasks, 4) == 2);
    PrewarmPipelineDesc mesh_draw_desc;
    uint32_t mesh_draw_task = 0;
    for (int i = 0; i < 2; ++i) {
        const PrewarmDetail det = pipeline_prewarm().detail_of(tasks[i].id);
        CHECK(det != nullptr);
        PrewarmPipelineDesc d;
        CHECK(decode_prewarm_pipeline_desc(det->data(), det->size(), &d));
        if (d.has_mesh_vs) {
            mesh_draw_desc = d;
            mesh_draw_task = tasks[i].id;
        }
    }
    CHECK(mesh_draw_task != 0);
    CHECK(mesh_draw_desc.kind == kPrewarmKindGraphics);
    CHECK(mesh_draw_desc.pack_key0 == kFsPackKey && mesh_draw_desc.pack_key1 == 0);
    CHECK(mesh_draw_desc.mesh_vs_output.max_vertices == 64u && mesh_draw_desc.mesh_vs_output.max_primitives == 126u &&
          mesh_draw_desc.mesh_vs_output.vertex_words == 12u);
    CHECK(mesh_draw_desc.mesh_vs_has_remap && mesh_draw_desc.mesh_vs_remap.count == 2 &&
          mesh_draw_desc.mesh_vs_remap.slot[0] == 1 && mesh_draw_desc.mesh_vs_remap.slot[1] == 0);

    // Run 2: prewarm the v5 mesh-draw graphics pipeline BEFORE title registers its layout.
    d3d::DescriptorHeapRegistry heaps2;
    bridge::StateBridgeDevice dev2(heaps2);
    dev2.set_prewarm_sync(true);
    CHECK(dev2.prewarm_pipeline(mesh_draw_desc, kVsModule, kFsModule, mesh_draw_task, [](CommandEncoder&) {}) ==
          bridge::PrewarmPipelineResult::Built);
    CHECK(pipeline_prewarm().complete(mesh_draw_task, true, 1));
    dev2.register_shader_module(kMsId, kMsModule);
    dev2.register_shader_module(draw_vs, kVsModule);
    dev2.register_mesh_draw_vertex(draw_vs, mesh_out, &remap);
    dev2.register_shader_module(kFsId, kFsModule);
    dev2.register_pipeline_layout(kMsId, 0, bridge::PipelineLayoutDesc{});
    dev2.register_pipeline_layout(draw_vs, kFsId, make_draw_layout());
    const d3d::CpuDescriptorHandle rtv2 = make_rtv(heaps2, dev2);
    auto mpso2 = dev2.create_mesh_pipeline_state(gd, kMsId, mesh_out, &rs);
    CHECK(mpso2 != nullptr);
    CommandEncoder enc2;
    bridge::CommandListBridge list2(dev2, enc2);
    CHECK(list2.SetGraphicsRootSignature(&rs) == d3d::Status::Ok);
    CHECK(list2.SetGraphicsRoot32BitConstants(0, 4, rc, 0) == d3d::Status::Ok);
    list2.OMSetRenderTargets(1, &rtv2, false, nullptr);
    list2.SetMeshPipelineState(mpso2.get());
    list2.DispatchMesh(1, 1, 1);
    CHECK(pipeline_prewarm().diagnostics().layout_rebuilds == 0);
    CHECK(pipeline_prewarm().use_stats().pipelines_hit == 1);
    pipeline_prewarm().set_pack_index(nullptr);
    pipeline_prewarm().reset();
}

// With pack sizes set, load_warm_list() prioritizes heavy (>=128 KiB) full pipelines largest-first,
// then smaller full pipelines in first-use order, then module-only entries last.
void test_pack_sizes_priority_ordering() {
    PipelinePrewarm src;
    src.note_title_pipeline(kPrewarmKindCompute, 100, 0);                 // mod_only (even if huge, goes last)
    src.note_title_pipeline_full(kPrewarmKindGraphics, 101, 102, blob(1));  // small full (20 KiB)
    src.note_title_pipeline_full(kPrewarmKindCompute, 103, 0, blob(2));   // heavy compute (512 KiB)
    src.note_title_pipeline_full(kPrewarmKindGraphics, 104, 105, blob(3));  // heavy graphics (200 KiB)
    src.note_title_pipeline_full(kPrewarmKindCompute, 106, 0, blob(4));   // giant compute (750 KiB)
    src.note_title_pipeline_full(kPrewarmKindCompute, 107, 0, blob(5));   // small full (32 KiB)
    const std::vector<uint8_t> bytes = src.save_warm_list();

    auto sizes = std::make_shared<ShaderPackSizes>();
    (*sizes)[100] = 800u * 1024u;
    (*sizes)[101] = 10u * 1024u;
    (*sizes)[102] = 10u * 1024u;
    (*sizes)[103] = 512u * 1024u;
    (*sizes)[104] = 80u * 1024u;
    (*sizes)[105] = 120u * 1024u;
    (*sizes)[106] = 750u * 1024u;
    (*sizes)[107] = 32u * 1024u;

    PipelinePrewarm q;
    q.set_max_in_flight(16);
    q.set_pack_sizes(sizes);
    uint32_t added = 0;
    std::string err;
    CHECK(q.load_warm_list(bytes.data(), bytes.size(), &err, &added) && added == 6);
    PrewarmTask t[8];
    CHECK(q.take(t, 8) == 6);
    CHECK(t[0].key0 == 106);  // 750 KiB compute first
    CHECK(t[1].key0 == 103);  // 512 KiB compute second
    CHECK(t[2].key0 == 104);  // 200 KiB graphics third
    CHECK(t[3].key0 == 101);  // small full in original order
    CHECK(t[4].key0 == 107);  // small full in original order
    CHECK(t[5].key0 == 100);  // module-only last
}

// Rebuilding a prewarmed pipeline with a newer layout must retire the superseded slot, drop the
// stale duplicate on save_warm_list(), and deduplicate any existing stale duplicates on load_warm_list().
void test_stale_layout_dedup_on_load_save_and_rebuild_retire() {
    auto make_compute_desc = [](uint64_t shader_hash, bool cube_lut) {
        PrewarmPipelineDesc d;
        d.kind = kPrewarmKindCompute;
        d.pack_key0 = shader_hash;
        d.compute.cs_shader = shader_hash;
        d.compute.root_signature_id = 7;
        d.has_layout = true;
        bridge::GroupLayoutDesc g0;
        bridge::LayoutBinding lb{};
        lb.entry.binding = 0;
        lb.entry.visibility = GpuShaderStageBits::Compute;
        lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        lb.join.binding = 0;
        lb.join.cube_array_lut = cube_lut;
        g0.bindings.push_back(lb);
        d.layout.groups.push_back(std::move(g0));
        return encode_prewarm_pipeline_desc(d);
    };

    constexpr uint64_t kHash = 0x778899aabbccddeeuLL;
    const std::vector<uint8_t> old_detail = make_compute_desc(kHash, false);
    const std::vector<uint8_t> new_detail = make_compute_desc(kHash, true);
    CHECK(old_detail != new_detail);

    // 1) Old warm list has stale layout; run prewarms it, title hits layout_rebuild(task.id) and
    // records new_detail -> save_warm_list() must retain ONLY new_detail (no duplicate stale entry).
    PipelinePrewarm seed;
    seed.note_title_pipeline_full(kPrewarmKindCompute, kHash, 0, old_detail);
    const std::vector<uint8_t> old_warm = seed.save_warm_list();

    PipelinePrewarm run1;
    uint32_t added = 0;
    CHECK(run1.load_warm_list(old_warm.data(), old_warm.size(), nullptr, &added) && added == 1);
    PrewarmTask t[2];
    CHECK(run1.take(t, 2) == 1);
    CHECK(run1.complete(t[0].id, true, 100));
    run1.note_layout_rebuild(t[0].id);
    CHECK(run1.diagnostics().layout_rebuilds == 1);
    CHECK(run1.note_title_pipeline_full(kPrewarmKindCompute, kHash, 0, new_detail));

    const std::vector<uint8_t> clean_warm = run1.save_warm_list();
    PipelinePrewarm run2;
    added = 0;
    CHECK(run2.load_warm_list(clean_warm.data(), clean_warm.size(), nullptr, &added) && added == 1);
    CHECK(run2.take(t, 2) == 1);
    const PrewarmDetail loaded_det = run2.detail_of(t[0].id);
    CHECK(loaded_det != nullptr && *loaded_det == new_detail);

    // 2) Even if a warm list on disk already contains BOTH new_detail (observed first) and
    // old_detail (stale unreached tail) for the exact same ComputePipelineKey, load_warm_list()
    // keeps ONLY the first (newer) entry and drops the stale duplicate.
    PipelinePrewarm dup_src;
    dup_src.note_title_pipeline_full(kPrewarmKindCompute, kHash, 0, new_detail);
    dup_src.note_title_pipeline_full(kPrewarmKindCompute, kHash, 0, old_detail);
    const std::vector<uint8_t> dup_warm = dup_src.save_warm_list();

    PipelinePrewarm run3;
    added = 0;
    CHECK(run3.load_warm_list(dup_warm.data(), dup_warm.size(), nullptr, &added) && added == 1);
    CHECK(run3.take(t, 2) == 1);
    const PrewarmDetail dedup_det = run3.detail_of(t[0].id);
    CHECK(dedup_det != nullptr && *dedup_det == new_detail);
}

int main() {
    test_roundtrip_and_order();
    test_in_flight_cap_and_progress();
    test_title_beats_queue();
    test_pack_filter();
    test_malformed();
    test_module_ids_order_independent();
    test_module_concurrent_single_build();
    test_file_roundtrip_and_ordering();
    test_full_list_roundtrip_and_v1_compat();
    test_full_pipeline_counters();
    test_desc_codec();
    test_host_builds_pipelines();
    test_priority_lane_and_promotion();
    test_diagnostics_histogram_and_counters();
    test_duplicate_note_title_pipeline_full();
    test_host_stop_mid_queue_leaves_queued();
    test_host_may_build_gate();
    test_lookahead_priority_ordering();
    test_desc_codec_runtime_groups();
    test_desc_codec_v4_group3_and_extended_bindings();
    test_state_bridge_prewarm_rt_ro_pack_st_spill_dyn_heap_cube_lut();
    test_state_bridge_prewarm_graphics_and_mesh_with_group3();
    test_prewarm_before_title_layout_and_cube_lut_telemetry();
    test_mesh_draw_v5_prewarm_roundtrip_and_zero_rebuilds();
    test_pack_sizes_priority_ordering();
    test_stale_layout_dedup_on_load_save_and_rebuild_retire();
    test_host_busy_build_rate_limit();
    test_v2_save_load_stress_256();
    test_shader_pack_v3_inspection();
    test_shader_pack_index_v1_v2_and_pack_module_table_stress();
    test_save_keeps_unreached_entries();
    test_provenance_of();
    test_pending_table();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_pipeline_prewarm: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_pipeline_prewarm: ok");
    return 0;
}
