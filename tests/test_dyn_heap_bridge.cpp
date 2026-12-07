// Unit tests for the bridge side of the dynamic descriptor heap view (gpu/dyn_heap_bridge.h,
// docs/DYNAMIC_DESCRIPTOR_ABI.md R2-R4): the `dyn_heap` reflection sources and their layout join,
// the empty view when the boot option is off, and the device state's heap scan, residency, copies
// on content changes (GPU writes, a new command list), resource teardown and a worker device recovery.
// Synthetic descriptors.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/device_generation.h"
#include "gpu/dyn_heap_bridge.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_dyn_heap_bridge.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu;
namespace dh = playgta6::gpu::dyn_heap;
namespace d3d = playgta6::gpu::d3d12_state;

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

void test_reflection_and_join() {
    const char* doc = R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
      "0xd1": {"stage": "compute", "dyn_heap": {"version": 1, "bases": [{"user_sgpr": 7}], "words": true, "buffers": true},
        "bindings": [
        {"group": 0, "binding": 0, "kind": "uniform", "source": {"user_sgpr": 4, "root_constants": true}},
        {"group": 3, "binding": 24, "kind": "read_only_storage", "source": {"dyn_heap": "meta"}},
        {"group": 3, "binding": 25, "kind": "read_only_storage", "source": {"dyn_heap": "arena"}},
        {"group": 3, "binding": 26, "kind": "uniform", "min_binding_size_bytes": 32, "source": {"dyn_heap": "ctx"}}]},
      "0xd2": {"stage": "compute", "bindings": []}}})";
    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(doc, &index, &error));
    CHECK(index.at(0xd1).has_dyn_heap && !index.at(0xd2).has_dyn_heap);
    CHECK(index.at(0xd1).bindings.size() == 1);  // the view's bindings are runtime-owned

    const char* bad = R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
      "0xd3": {"stage": "compute", "bindings": [
        {"group": 3, "binding": 25, "kind": "read_only_storage", "source": {"dyn_heap": "meta"}}]}}})";
    StageReflectionIndex bad_index;
    CHECK(!parse_stage_reflection_json(bad, &bad_index, &error));
    CHECK(contains(error, "dyn_heap"));

    d3d::RootSignatureDesc rs;
    d3d::RootParameterDesc rc;
    rc.parameter_type = d3d::RootParameterType::Constants32Bit;
    rc.num_32bit_values = 4;
    rs.parameters.push_back(rc);
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &index.at(0xd1)}}, &layout, &report));
    CHECK(layout.dyn_heap && layout.groups.size() == 1);  // the runtime appends group 3 itself
    bridge::PipelineLayoutDesc plain;
    CHECK(join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &index.at(0xd2)}}, &plain, &report));
    CHECK(!plain.dyn_heap);
    // Graphics stages cannot carry the view (the prototype lowers compute loads only).
    bridge::PipelineLayoutDesc gfx;
    report.clear();
    CHECK(!join_pipeline_layout(rs, false, {{GpuShaderStageBits::Vertex, &index.at(0xd1)}}, &gfx, &report));
}

class HeapWords final : public d3d::DescriptorSlotSource {
public:
    HeapWords(const d3d::DescriptorHeap* heap, std::vector<uint32_t> words) : heap_(heap), words_(std::move(words)) {}
    bool reads(const d3d::DescriptorHeap& heap) const override { return &heap == heap_; }
    bool snapshot(const d3d::DescriptorHeap& heap, uint32_t first, uint32_t count,
                  std::vector<uint8_t>* out) const override {
        if (&heap != heap_ || size_t{first + count} * dh::kSlotDwords > words_.size()) {
            out->clear();
            return false;
        }
        out->resize(size_t{count} * dh::kSlotBytes);
        std::memcpy(out->data(), words_.data() + size_t{first} * dh::kSlotDwords, out->size());
        ++snapshots;
        return true;
    }
    d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t, d3d::DescriptorRangeType) const override {
        return {};
    }
    bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
    mutable int snapshots = 0;

private:
    const d3d::DescriptorHeap* heap_;
    std::vector<uint32_t> words_;
};

void put_buffer(std::vector<uint32_t>& words, uint32_t slot, uint64_t base, uint32_t num_records) {
    gfx10::BufferResource b;
    b.base = base;
    b.num_records = num_records;
    b.format = 4;
    b.oob_select = 3;
    gfx10::encode(b, &words[size_t{slot} * dh::kSlotDwords]);
}

struct FakeDevice {
    uint32_t next_id = 1000;
    std::vector<uint32_t> created, destroyed;
    dh::DeviceHooks hooks() {
        dh::DeviceHooks h;
        h.allocate_id = [this] { return next_id++; };
        h.emit_device_object = [this](uint32_t id, CommandEncoder& enc,
                                      const std::function<void(CommandEncoder&)>& emit) {
            created.push_back(id);
            emit(enc);
        };
        h.destroy = [this](uint32_t id) { destroyed.push_back(id); };
        h.lookup = [](uint64_t va, dh::Resource* out) {
            if (va >= 0x40000 && va < 0x40000 + 512) {
                *out = dh::Resource{7, 0x40000, 512, 0};
                return true;
            }
            if (va >= 0x90000 && va < 0x90000 + 1024) {
                *out = dh::Resource{8, 0x90000, 1024, 0};
                return true;
            }
            return false;
        };
        return h;
    }
};

void test_off_is_an_empty_view() {
    dh::configure(dh::Options{false, 1u << 20});
    FakeDevice dev;
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const dh::Bindings b = state.prepare(nullptr, nullptr, state.next_serial(), false, enc, &copies);
    CHECK(b.valid() && copies.empty() && dev.created.size() == 3);
    CHECK(b.meta_bytes >= dh::kHeaderDwords * 4u && b.arena_bytes == dh::kArenaAlign);
    CHECK(enc.size() != 0);  // header (magic, 0 slots, 0 ranges) written once
    const size_t after_first = enc.size();
    state.prepare(nullptr, nullptr, 1, false, enc, &copies);
    CHECK(enc.size() == after_first);
    const std::string r = state.report_json();
    CHECK(contains(r, "\"enabled\": false") && contains(r, "\"dispatches_off\": 2"));
}

void test_scan_residency_and_versions() {
    dh::configure(dh::Options{true, 1u << 20});
    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeapDesc desc;
    desc.type = d3d::DescriptorHeapType::CbvSrvUav;
    desc.num_descriptors = 8;
    desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok && heap != nullptr);
    std::vector<uint32_t> words(8 * dh::kSlotDwords, 0u);
    put_buffer(words, 1, 0x40000, 512);
    put_buffer(words, 3, 0x90000 + 256, 128);  // a view into resource 8
    put_buffer(words, 5, 0x40000 + 64, 64);    // resource 7 again
    put_buffer(words, 6, 0x7000000, 64);       // nothing mapped
    HeapWords source(heap, words);

    FakeDevice dev;
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const uint64_t list1 = state.next_serial();
    dh::Bindings b = state.prepare(heap, &source, list1, false, enc, &copies);
    CHECK(b.valid() && b.arena_bytes == (1u << 20) && source.snapshots == 1);
    CHECK(copies.size() == 2 && copies[0].resource_id == 7 && copies[0].bytes == 512);
    CHECK(copies[1].resource_id == 8 && copies[1].arena_offset == 512 && copies[1].bytes == 1024);
    std::string r = state.report_json();
    CHECK(contains(r, "\"heap_scans\": 1") && contains(r, "\"candidates\": 2") && contains(r, "\"heap_unmapped\": 1"));
    CHECK(contains(r, "\"resident_resources\": 2"));

    // Same list, nothing written: no copy, no rescan.
    state.prepare(heap, &source, list1, false, enc, &copies);
    CHECK(copies.empty() && source.snapshots == 1);
    // A compute dispatch wrote resource 8: only it is copied again.
    state.note_gpu_write(8);
    state.prepare(heap, &source, list1, false, enc, &copies);
    CHECK(copies.size() == 1 && copies[0].resource_id == 8);
    // A new command list (CPU uploads land before it runs) refreshes every resident resource once.
    const uint64_t list2 = state.next_serial();
    state.prepare(heap, &source, list2, false, enc, &copies);
    CHECK(copies.size() == 2);
    state.prepare(heap, &source, list2, false, enc, &copies);
    CHECK(copies.empty());
    // Teardown drops the resource from the arena and the candidates.
    const uint32_t gone[] = {7};
    state.forget(gone);
    state.prepare(heap, &source, list2, false, enc, &copies);
    CHECK(copies.empty());
    r = state.report_json();
    CHECK(contains(r, "\"resident_resources\": 1") && contains(r, "\"gpu_writes_noted\": 1"));
    CHECK(contains(dh::report_json(), "\"enabled\": true"));
    dh::configure(dh::Options{});
}

// A worker device recovery (gpu/device_generation.h) zeroed the arena and the meta: the next prepare rescans
// the heap, copies every resident resource again and rewrites the header, into the same buffers.
void test_device_recovery_refills_buffers() {
    namespace gen = playgta6::gpu::device_generation;
    dh::configure(dh::Options{true, 1u << 20});
    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeapDesc desc;
    desc.type = d3d::DescriptorHeapType::CbvSrvUav;
    desc.num_descriptors = 8;
    desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok && heap != nullptr);
    std::vector<uint32_t> words(8 * dh::kSlotDwords, 0u);
    put_buffer(words, 1, 0x40000, 512);
    put_buffer(words, 3, 0x90000, 1024);
    HeapWords source(heap, words);

    FakeDevice dev;
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const uint64_t list = state.next_serial();
    const dh::Bindings b = state.prepare(heap, &source, list, false, enc, &copies);
    CHECK(copies.size() == 2 && source.snapshots == 1);
    state.prepare(heap, &source, list, false, enc, &copies);
    CHECK(copies.empty());
    const size_t before = enc.size();
    state.prepare(heap, &source, list, false, enc, &copies);
    CHECK(copies.empty() && enc.size() == before);  // steady state: nothing written
    const size_t created = dev.created.size(), destroyed = dev.destroyed.size();

    CHECK(gen::note(gen::current() + 1u));
    const dh::Bindings after = state.prepare(heap, &source, list, false, enc, &copies);
    CHECK(source.snapshots == 2);  // rescanned
    CHECK(copies.size() == 2 && copies[0].resource_id == 7 && copies[1].resource_id == 8);
    CHECK(enc.size() > before);  // heap words, header and ranges rewritten
    CHECK(after.meta == b.meta && after.arena == b.arena && after.ctx == b.ctx);
    CHECK(dev.created.size() == created && dev.destroyed.size() == destroyed);  // replay recreated them: no new ones
    CHECK(contains(state.report_json(), "\"device_recoveries\": 1"));
    // Told once per generation.
    const size_t settled = enc.size();
    state.prepare(heap, &source, list, false, enc, &copies);
    CHECK(copies.empty() && enc.size() == settled && source.snapshots == 2);
    dh::configure(dh::Options{});
}

}  // namespace

int main() {
    test_reflection_and_join();
    test_off_is_an_empty_view();
    test_scan_residency_and_versions();
    test_device_recovery_refills_buffers();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_dyn_heap_bridge: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dyn_heap_bridge: ok\n");
    return 0;
}
