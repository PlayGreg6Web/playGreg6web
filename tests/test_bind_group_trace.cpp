// Opt-in bind-group id lifecycle trace, runtime side (#2419): gpu/bind_group_trace.h.
#include <cstdio>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/bind_group_trace.h"
#include "gpu/cmd_encoder.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_bind_group_trace.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace trace = playgta6::gpu::bind_group_trace;

void set_group(gpu::CommandEncoder& enc, uint32_t id) {
    const GpuSetBindGroup2Payload set{0u, id, 0u, 0u};
    enc.emit_packet(GpuOpcode::SetBindGroup2, &set, sizeof(set));
}

void create_group(gpu::CommandEncoder& enc, uint32_t id) {
    GpuCreateBindGroup2Payload header{};
    header.id = id;
    enc.emit_packet(GpuOpcode::CreateBindGroup2, &header, sizeof(header));
}

std::span<const uint8_t> bytes(const gpu::CommandEncoder& enc) { return {enc.data(), enc.size()}; }

void test_off_records_nothing() {
    trace::disable();
    trace::note_retire(7);
    gpu::CommandEncoder list;
    set_group(list, 7);
    trace::check_execute({}, bytes(list), 1);
    CHECK(trace::stats().retired == 0);
    CHECK(trace::stats().executes == 0);
}

void test_retired_sets_by_reason_and_reexecution() {
    std::vector<std::string> lines;
    trace::enable([&](const std::string& l) { lines.push_back(l); }, 0);
    {
        const trace::ReasonScope scope(trace::Reason::BudgetPass);
        trace::note_retire(10);
        {
            const trace::ReasonScope inner(trace::Reason::EpochEvict);
            trace::note_retire(11);
        }
        trace::note_retire(12);
    }
    trace::note_retire(13);  // no scope: other
    {
        const trace::ReasonScope scope(trace::Reason::Present);
        trace::note_retire(10);  // the first reason sticks
    }
    gpu::CommandEncoder list;
    set_group(list, 10);
    set_group(list, 11);
    set_group(list, 20);  // live
    trace::check_execute({}, bytes(list), 1);
    trace::Stats s = trace::stats();
    CHECK(s.retired == 4);
    CHECK(s.executes == 1);
    CHECK(s.reexecutes == 0);
    CHECK(s.sets_checked == 3);
    CHECK(s.retired_sets == 2);
    CHECK(s.retired_sets_by_reason[static_cast<size_t>(trace::Reason::BudgetPass)] == 1);
    CHECK(s.retired_sets_by_reason[static_cast<size_t>(trace::Reason::EpochEvict)] == 1);
    CHECK(s.retired_sets_reexec == 0);
    CHECK(s.emitted_sets == 0);  // retired, but no DestroyResource written yet: still alive
    CHECK(lines.empty());        // only sets of destroyed ids are logged

    trace::note_destroy_emitted(10);
    trace::note_destroy_emitted(99);  // never retired: ignored
    trace::check_execute({}, bytes(list), 1);
    s = trace::stats();
    CHECK(s.emitted_sets == 1);
    CHECK(s.emitted_sets_by_reason[static_cast<size_t>(trace::Reason::BudgetPass)] == 1);
    CHECK(lines.size() == 1);
    CHECK(lines[0].find("\"retired_set\":10,\"reason\":\"budget_pass\"") != std::string::npos);

    // The same closed list executed again: counted as a re-execution.
    trace::check_execute({}, bytes(list), 2);
    s = trace::stats();
    CHECK(s.reexecutes == 1);
    CHECK(s.executes == 3);
    CHECK(s.retired_sets_reexec == 2);
    CHECK(s.retired_sets_reexec_by_reason[static_cast<size_t>(trace::Reason::BudgetPass)] == 1);
    CHECK(trace::summary_json().find("\"reexec_by_reason\":{\"budget_pass\":1,\"epoch_evict\":1}") !=
          std::string::npos);
    CHECK(trace::summary_json().find("\"emitted_by_reason\":{\"budget_pass\":2}") != std::string::npos);
    trace::disable();
}

void test_create_clears_retired() {
    trace::enable(nullptr, 0);
    trace::note_retire(30);
    trace::note_retire(31);
    gpu::CommandEncoder prelude;
    create_group(prelude, 30);  // execute-time refresh creates it again under the same id
    gpu::CommandEncoder list;
    create_group(list, 31);
    set_group(list, 30);
    set_group(list, 31);
    trace::check_execute(bytes(prelude), bytes(list), 1);
    const trace::Stats s = trace::stats();
    CHECK(s.retired_sets == 0);
    CHECK(s.tracked_ids == 0);
    trace::disable();
}

void test_oldest_retirements_trimmed_first() {
    trace::enable(nullptr, 0);
    constexpr uint32_t kMany = (1u << 18) + 16u;
    for (uint32_t id = 1; id <= kMany; ++id) {
        trace::note_retire(id);
    }
    gpu::CommandEncoder list;
    set_group(list, 1);      // trimmed
    set_group(list, kMany);  // newest: still classified
    trace::check_execute({}, bytes(list), 1);
    const trace::Stats s = trace::stats();
    CHECK(s.retired_sets == 1);
    CHECK(s.tracked_ids <= (1u << 18));
    trace::disable();
}

void create_group_layout(gpu::CommandEncoder& enc, uint32_t id) {
    GpuCreateBindGroupLayoutPayload header{};
    header.id = id;
    enc.emit_packet(GpuOpcode::CreateBindGroupLayout, &header, sizeof(header));
}

void test_sink_flags_layout_references_never_written() {
    std::vector<std::string> lines;
    trace::enable([&](const std::string& l) { lines.push_back(l); }, 0);
    gpu::CommandEncoder first;
    create_group_layout(first, 40);
    create_group_layout(first, 41);
    const uint32_t groups[] = {40, 41};
    GpuCreatePipelineLayoutPayload pl{};
    pl.id = 50;
    pl.bind_group_layout_count = 2;
    first.emit_packet(GpuOpcode::CreatePipelineLayout, &pl, sizeof(pl), groups, sizeof(groups));
    GpuCreateBindGroup2Payload bg{};
    bg.id = 60;
    bg.layout_id = 40;
    first.emit_packet(GpuOpcode::CreateBindGroup2, &bg, sizeof(bg));
    const uint32_t destroy = 41;
    first.emit_packet(GpuOpcode::DestroyResource, &destroy, sizeof(destroy));
    trace::note_sink(bytes(first), nullptr);
    trace::Stats s = trace::stats();
    CHECK(s.layouts_sent == 3);
    CHECK(s.layout_refs_checked == 3);
    CHECK(s.unsent_layout_refs == 0);

    gpu::CommandEncoder second;
    bg.id = 61;
    bg.layout_id = 41;  // destroyed
    second.emit_packet(GpuOpcode::CreateBindGroup2, &bg, sizeof(bg));
    bg.id = 62;
    bg.layout_id = 42;  // still parked
    second.emit_packet(GpuOpcode::CreateBindGroup2, &bg, sizeof(bg));
    GpuCreateRenderPipeline2Payload rp{};
    rp.id = 70;
    rp.pipeline_layout_id = 51;  // never written
    second.emit_packet(GpuOpcode::CreateRenderPipeline2, &rp, sizeof(rp));
    rp.id = 71;
    rp.pipeline_layout_id = 50;
    second.emit_packet(GpuOpcode::CreateRenderPipeline2, &rp, sizeof(rp));
    trace::note_sink(bytes(second), [](uint32_t id) { return id == 42; });
    s = trace::stats();
    CHECK(s.layout_refs_checked == 7);
    CHECK(s.unsent_layout_refs == 3);
    CHECK(s.unsent_layout_refs_destroyed == 1);
    CHECK(s.unsent_layout_refs_held == 1);
    CHECK(lines.size() == 1);
    CHECK(lines[0].find("{\"unsent_layout\":41,\"kind\":\"bgl\",\"cause\":\"destroyed\",\"ref\":\"bind_group:61\"}") !=
          std::string::npos);
    CHECK(lines[0].find("\"unsent_layout\":51,\"kind\":\"pl\",\"cause\":\"never_sent\"") != std::string::npos);
    CHECK(trace::summary_json().find("\"unsent_layout_refs\":3") != std::string::npos);
    trace::disable();
}

void destroy(gpu::CommandEncoder& enc, uint32_t id) { enc.emit_packet(GpuOpcode::DestroyResource, &id, sizeof(id)); }

void test_sink_flags_sets_of_destroyed_groups() {
    std::vector<std::string> lines;
    trace::enable([&](const std::string& l) { lines.push_back(l); }, 0);
    {
        const trace::ReasonScope scope(trace::Reason::Invalidate);
        trace::note_retire(80);
    }
    gpu::CommandEncoder first;
    create_group(first, 80);
    create_group(first, 81);
    create_group(first, 82);
    set_group(first, 80);
    destroy(first, 80);  // retired through note_retire
    destroy(first, 81);  // destroyed without note_retire
    set_group(first, 80);
    set_group(first, 81);
    set_group(first, 82);
    trace::note_sink(bytes(first), nullptr);

    gpu::CommandEncoder second;  // a later write: the destroys are remembered across sink writes
    set_group(second, 81);
    create_group(second, 80);  // created again: binds fine afterwards
    set_group(second, 80);
    trace::note_sink(bytes(second), nullptr);

    const trace::Stats s = trace::stats();
    CHECK(s.sink_sets_checked == 6);
    CHECK(s.sink_stale_sets == 3);
    CHECK(s.sink_stale_sets_untraced == 2);
    CHECK(s.sink_stale_sets_by_reason[static_cast<size_t>(trace::Reason::Invalidate)] == 1);
    CHECK(lines.size() == 2);
    CHECK(lines[0].find("{\"stale_set\":80,\"destroy\":\"invalidate\"}") != std::string::npos);
    CHECK(lines[0].find("{\"stale_set\":81,\"destroy\":\"untraced\"}") != std::string::npos);
    CHECK(trace::summary_json().find("\"sink_stale_sets\":3,\"sink_stale_sets_untraced\":2,"
                                     "\"sink_stale_by_reason\":{\"invalidate\":1}") != std::string::npos);
    trace::disable();
    CHECK(trace::stats().sink_stale_sets == 0);
}

}  // namespace

int main() {
    test_off_records_nothing();
    test_retired_sets_by_reason_and_reexecution();
    test_create_clears_retired();
    test_oldest_retirements_trimmed_first();
    test_sink_flags_layout_references_never_written();
    test_sink_flags_sets_of_destroyed_groups();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_bind_group_trace: ok");
    return 0;
}
