// Unit tests for the bridge side of the dynamic descriptor heap view (gpu/dyn_heap_bridge.h,
// docs/DYNAMIC_DESCRIPTOR_ABI.md R2-R4): the `dyn_heap` reflection sources and their layout join,
// the empty view when the boot option is off, and the device state's heap scan, selection of the
// written buffers, arena sizing, bounded warm-up placements, copies only on content changes (GPU
// writes; CPU uploads mirrored), resource teardown, worker device recovery, and the destroy of
// retired runtime-owned ids only once no unexecuted command list records them. Synthetic descriptors.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/device_generation.h"
#include "gpu/dyn_heap_bridge.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"
#include "gpu/texture_budget.h"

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
    std::vector<uint32_t> created, retired;
    std::vector<dh::Resource> resources;  // lookup: the resource whose [va, va + bytes) holds an address
    dh::DeviceHooks hooks() {
        dh::DeviceHooks h;
        h.allocate_id = [this] { return next_id++; };
        h.emit_device_object = [this](uint32_t id, CommandEncoder& enc,
                                      const std::function<void(CommandEncoder&)>& emit) {
            created.push_back(id);
            emit(enc);
        };
        h.retire = [this](uint32_t id) { retired.push_back(id); };
        h.lookup = [this](uint64_t va, dh::Resource* out) {
            for (const dh::Resource& r : resources) {
                if (va >= r.va && va < r.va + r.bytes) {
                    *out = r;
                    return true;
                }
            }
            return false;
        };
        return h;
    }
};

struct Packet {
    GpuOpcode opcode = GpuOpcode::Nop;
    std::vector<uint8_t> payload;
};

std::vector<Packet> decode(const CommandEncoder& enc, size_t from = 0) {
    std::vector<Packet> out;
    size_t off = from;
    while (off + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, enc.data() + off, sizeof(hdr));
        off += sizeof(hdr);
        if (off + hdr.payload_bytes > enc.size()) {
            break;
        }
        Packet pk;
        pk.opcode = static_cast<GpuOpcode>(hdr.opcode);
        pk.payload.assign(enc.data() + off, enc.data() + off + hdr.payload_bytes);
        out.push_back(std::move(pk));
        off += hdr.payload_bytes;
    }
    return out;
}

template <typename T>
T pod(const Packet& pk) {
    T v{};
    if (pk.payload.size() >= sizeof(T)) {
        std::memcpy(&v, pk.payload.data(), sizeof(T));
    }
    return v;
}

// Buffer writes into `id` in packets [from, end): {dst_offset, data_len} each.
std::vector<std::pair<uint32_t, uint32_t>> writes_into(const CommandEncoder& enc, uint32_t id, size_t from = 0) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    for (const Packet& pk : decode(enc, from)) {
        if (pk.opcode == GpuOpcode::WriteBuffer) {
            const auto w = pod<GpuWriteBufferPayload>(pk);
            if (w.id == id) {
                out.emplace_back(w.dst_offset, w.data_len);
            }
        }
    }
    return out;
}

struct Heap {
    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeap* heap = nullptr;
    explicit Heap(uint32_t slots) {
        d3d::DescriptorHeapDesc desc;
        desc.type = d3d::DescriptorHeapType::CbvSrvUav;
        desc.num_descriptors = slots;
        desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
        CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok && heap != nullptr);
    }
};

void test_off_is_an_empty_view() {
    dh::configure(dh::Options{false, 1u << 20});
    FakeDevice dev;
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const dh::Bindings b = state.prepare(nullptr, nullptr, state.next_serial(), false, enc, &copies);
    CHECK(b.valid() && copies.empty() && dev.created.size() == 6);
    dh::Bindings v1_compat = b;
    v1_compat.arena1 = 0;
    v1_compat.arena2 = 0;
    v1_compat.arena3 = 0;
    CHECK(v1_compat.valid());  // v1 packs omit @binding(27..29) arena1..3
    CHECK(b.meta_bytes >= dh::kHeaderDwords * 4u && b.arena_bytes == dh::kArenaAlign &&
          b.arena1_bytes == dh::kArenaAlign && b.arena2_bytes == dh::kArenaAlign &&
          b.arena3_bytes == dh::kArenaAlign);
    CHECK(enc.size() != 0);  // header (magic, 0 slots, 0 ranges) written once
    const size_t after_first = enc.size();
    state.prepare(nullptr, nullptr, 1, false, enc, &copies);
    CHECK(enc.size() == after_first);
    // Uploads are not mirrored while off (note_cpu_write is not reached: the bridge checks enabled()).
    const std::string r = state.report_json();
    CHECK(contains(r, "\"enabled\": false") && contains(r, "\"dispatches_off\": 2"));
}

// Residency: only the heap's buffers something wrote are selected, newest first.
void test_selection_only_written_buffers() {
    dh::configure(dh::Options{true, 1u << 20});
    Heap h(8);
    std::vector<uint32_t> words(8 * dh::kSlotDwords, 0u);
    put_buffer(words, 1, 0x40000, 512);
    put_buffer(words, 3, 0x90000 + 256, 128);  // a view into resource 8
    put_buffer(words, 5, 0x40000 + 64, 64);    // resource 7 again
    put_buffer(words, 6, 0x7000000, 64);       // nothing mapped
    put_buffer(words, 7, 0xA0000, 256);        // resource 9, never written
    HeapWords source(h.heap, words);

    FakeDevice dev;
    dev.resources = {{7, 0x40000, 512, 0}, {8, 0x90000, 1024, 0}, {9, 0xA0000, 256, 0}};
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.valid() && b.arena_bytes == (1u << 20) && source.snapshots == 1);
    CHECK(copies.empty());  // nothing written yet: nothing worth making resident
    std::string r = state.report_json();
    CHECK(contains(r, "\"candidates\": 3") && contains(r, "\"unwritten\": 3") && contains(r, "\"selected\": 0"));

    // 8 written by a compute dispatch, then 7 uploaded by the CPU: 7 is the newer write.
    state.note_gpu_write(8);
    const uint8_t bytes[16] = {1, 2, 3, 4};
    state.note_cpu_write(7, 0, bytes, sizeof(bytes), enc);
    const size_t mark = enc.size();
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == 2 && copies[0].resource_id == 7 && copies[0].arena_offset == 0 && copies[0].bytes == 512);
    CHECK(copies[1].resource_id == 8 && copies[1].arena_offset == 512 && copies[1].bytes == 1024);
    r = state.report_json();
    CHECK(contains(r, "\"selected\": 2") && contains(r, "\"unwritten\": 1") && contains(r, "\"resident_resources\": 2"));
    CHECK(!writes_into(enc, b.meta, mark).empty());  // header + 2 ranges
    // A rescan that names the same buffers (another heap, same words) keeps the selection.
    CHECK(contains(r, "\"selections\": 2"));
    Heap h2(8);
    HeapWords source2(h2.heap, words);
    state.prepare(h2.heap, &source2, state.next_serial(), false, enc, &copies);
    r = state.report_json();
    CHECK(copies.empty() && contains(r, "\"heap_scans\": 2") && contains(r, "\"selections\": 2"));
    dh::configure(dh::Options{});
}

// A worker device recovery (gpu/device_generation.h) zeroed the arena and the meta: the next prepare rescans
// the heap, copies every resident resource again and rewrites the header, into the same buffers.
void test_device_recovery_refills_buffers() {
    namespace gen = playgta6::gpu::device_generation;
    dh::configure(dh::Options{true, 1u << 20});
    Heap h(8);
    std::vector<uint32_t> words(8 * dh::kSlotDwords, 0u);
    put_buffer(words, 1, 0x40000, 512);
    put_buffer(words, 3, 0x90000, 1024);
    HeapWords source(h.heap, words);

    FakeDevice dev;
    dev.resources = {{7, 0x40000, 512, 0}, {8, 0x90000, 1024, 0}};
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const uint8_t bytes[16] = {1, 2, 3, 4};
    state.note_gpu_write(8);
    state.note_cpu_write(7, 0, bytes, sizeof(bytes), enc);
    const uint64_t list = state.next_serial();
    const dh::Bindings b = state.prepare(h.heap, &source, list, false, enc, &copies);
    CHECK(copies.size() == 2 && copies[0].resource_id == 7 && copies[1].resource_id == 8 && source.snapshots == 1);
    state.prepare(h.heap, &source, list, false, enc, &copies);
    CHECK(copies.empty());
    const size_t before = enc.size();
    state.prepare(h.heap, &source, list, false, enc, &copies);
    CHECK(copies.empty() && enc.size() == before);  // steady state: nothing written
    const size_t created = dev.created.size(), retired = dev.retired.size();

    CHECK(gen::note(gen::current() + 1u));
    const dh::Bindings after = state.prepare(h.heap, &source, list, false, enc, &copies);
    CHECK(source.snapshots == 2);  // rescanned
    CHECK(copies.size() == 2 && copies[0].resource_id == 7 && copies[1].resource_id == 8);
    CHECK(enc.size() > before);  // heap words, header and ranges rewritten
    CHECK(after.meta == b.meta && after.arena == b.arena && after.ctx == b.ctx);
    CHECK(dev.created.size() == created && dev.retired.size() == retired);  // replay recreated them: no new ones
    CHECK(contains(state.report_json(), "\"device_recoveries\": 1"));
    // Told once per generation.
    const size_t settled = enc.size();
    state.prepare(h.heap, &source, list, false, enc, &copies);
    CHECK(copies.empty() && enc.size() == settled && source.snapshots == 2);
    dh::configure(dh::Options{});
}

// Copy volume: no per-list refresh; a compute write re-copies once; a CPU upload is mirrored.
void test_copies_only_on_change() {
    dh::configure(dh::Options{true, 1u << 20});
    Heap h(4);
    std::vector<uint32_t> words(4 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x40000, 512);
    put_buffer(words, 1, 0x90000, 1024);
    HeapWords source(h.heap, words);
    FakeDevice dev;
    dev.resources = {{7, 0x40000, 512, 0}, {8, 0x90000, 1024, 0}};
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const uint8_t bytes[32] = {9};
    state.note_cpu_write(7, 0, bytes, 16, enc);
    state.note_gpu_write(8);
    const uint64_t list1 = state.next_serial();
    const dh::Bindings b = state.prepare(h.heap, &source, list1, false, enc, &copies);
    CHECK(copies.size() == 2);
    // Same list and new lists, nothing written: nothing copied (was: every resident buffer per list).
    state.prepare(h.heap, &source, list1, false, enc, &copies);
    CHECK(copies.empty());
    for (int i = 0; i < 3; ++i) {
        state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
        CHECK(copies.empty());
    }
    // A compute dispatch wrote 8: copied again once.
    state.note_gpu_write(8);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == 1 && copies[0].resource_id == 8 && copies[0].arena_offset == 512);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.empty());
    // A CPU upload into resident 7 at 64: the same bytes go to arena offset 0 + 64, no copy.
    const size_t mark = enc.size();
    state.note_cpu_write(7, 64, bytes, sizeof(bytes), enc);
    const auto mirrored = writes_into(enc, b.arena, mark);
    CHECK(mirrored.size() == 1 && mirrored[0].first == 64 && mirrored[0].second == sizeof(bytes));
    // Clamped to the resource: 500 + 32 > 512 writes 12 bytes.
    state.note_cpu_write(7, 500, bytes, sizeof(bytes), enc);
    const auto clamped = writes_into(enc, b.arena, mark);
    CHECK(clamped.size() == 2 && clamped[1].first == 500 && clamped[1].second == 12);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.empty());
    // Released: no longer resident, an upload is not mirrored, a planned copy of it is dropped.
    state.note_gpu_write(8);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == 1);
    const uint32_t gone[] = {7, 8};
    state.forget(gone);
    state.confirm_copies(&copies);
    CHECK(copies.empty());
    const size_t mark2 = enc.size();
    state.note_cpu_write(7, 0, bytes, sizeof(bytes), enc);
    CHECK(writes_into(enc, b.arena, mark2).empty());
    const std::string r = state.report_json();
    CHECK(contains(r, "\"mirror_writes\": 2") && contains(r, "\"mirror_bytes\": 44") &&
          contains(r, "\"copies_dropped\": 1") && contains(r, "\"resident_resources\": 0"));
    dh::configure(dh::Options{});
}

// Warm-up copies are spread over dispatches; the arena grows to the selection and retires the old buffer.
void test_bounded_placements_and_growth() {
    dh::configure(dh::Options{true, 64ull << 20});
    constexpr uint32_t kCount = 100;
    Heap h(kCount);
    std::vector<uint32_t> words(size_t{kCount} * dh::kSlotDwords, 0u);
    FakeDevice dev;
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint64_t va = 0x1000000ull + uint64_t{i} * 0x100000;
        put_buffer(words, i, va, 64u << 10);
        dev.resources.push_back({100 + i, va, 64u << 10, 0});
    }
    HeapWords source(h.heap, words);
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const dh::Bindings first = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(first.arena_bytes == dh::kMinArenaBytes);
    const uint8_t byte = 1;
    for (uint32_t i = 0; i < kCount; ++i) {
        state.note_cpu_write(100 + i, 0, &byte, 1, enc);
    }
    // 100 x 64 KiB = 6.25 MiB (+ slack) -> 8 MiB arena; the 4 MiB one is retired.
    const dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.arena_bytes == (8u << 20) && b.arena != first.arena);
    // Retired: the empty view's meta (outgrown by the first scan), then the 4 MiB arena.
    CHECK(dev.retired.size() == 2 && dev.retired[0] != first.meta && dev.retired[1] == first.arena);
    CHECK(copies.size() == dh::kMaxPlacementsPerDispatch);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == kCount - dh::kMaxPlacementsPerDispatch);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.empty());
    std::string r = state.report_json();
    CHECK(contains(r, "\"resident_resources\": 100") && contains(r, "\"arena_grows\": 1") &&
          contains(r, "\"deferred\": 36"));
    dh::configure(dh::Options{});
}

// Bind-group lifetime: an id retired while a list that has not executed records it is destroyed only
// after that list is submitted, also by flush_deferred_destroys (which ignores the ordinary pins).
void test_destroy_waits_for_unexecuted_lists() {
    d3d::DescriptorHeapRegistry heaps;
    d3d::ResourceStateRegistry states;
    bridge::BridgeOptions opts{};
    auto next_id = std::make_shared<std::atomic<uint32_t>>(5000u);
    opts.id_allocator = [next_id]() { return next_id->fetch_add(1u); };
    bridge::StateBridgeDevice dev(heaps, opts, &states);
    CommandEncoder list_enc;
    bridge::CommandListBridge cl(dev, list_enc);
    constexpr uint32_t kBound = 777, kFree = 778;
    dev.note_encoder_resource_used(list_enc, kBound);
    CHECK(dev.is_resource_recorded(kBound));
    dev.defer_destroy_unrecorded(kBound);
    dev.defer_destroy_unrecorded(kFree);
    const auto destroyed = [](const CommandEncoder& enc, uint32_t id) {
        for (const Packet& pk : decode(enc)) {
            if (pk.opcode == GpuOpcode::DestroyResource && pod<GpuDestroyResourcePayload>(pk).id == id) {
                return true;
            }
        }
        return false;
    };
    // First flush: both queued since the previous flush wait one more (a recorder may pin them now).
    CommandEncoder f1;
    dev.flush_deferred_destroys(f1);
    CHECK(!destroyed(f1, kBound) && !destroyed(f1, kFree));
    CommandEncoder f2;
    dev.flush_deferred_destroys(f2);
    CHECK(!destroyed(f2, kBound) && destroyed(f2, kFree));
    CommandEncoder f3;
    dev.flush_deferred_destroys(f3);
    CHECK(!destroyed(f3, kBound) && !destroyed(f3, kFree));
    cl.Close();
    cl.mark_submitted();
    CommandEncoder f4;
    dev.flush_deferred_destroys(f4);
    CHECK(destroyed(f4, kBound) && !destroyed(f4, kFree));
    CommandEncoder f5;
    dev.flush_deferred_destroys(f5);
    CHECK(!destroyed(f5, kBound));  // one DestroyResource per id
}

// A large scene/scratch buffer (> budget/4, <= budget/2) is accepted into the arena rather than
// skipped as oversized, while one > budget/2 is still rejected.
void test_large_resource_up_to_half_budget_selected() {
    dh::configure(dh::Options{true, 32ull << 20});
    Heap h(4);
    std::vector<uint32_t> words(4 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x10000000ull, 12u << 20);  // 37.5% of 32 MiB budget -> fits (<= budget/2)
    put_buffer(words, 1, 0x20000000ull, 20u << 20);  // 62.5% of 32 MiB budget -> oversized (> budget/2)
    HeapWords source(h.heap, words);
    FakeDevice dev;
    dev.resources = {{10, 0x10000000ull, 12u << 20, 0}, {11, 0x20000000ull, 20u << 20, 0}};
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    state.note_gpu_write(10);
    state.note_gpu_write(11);
    const dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.valid() && copies.size() == 1 && copies[0].resource_id == 10 && copies[0].bytes == (12u << 20));
    const std::string r = state.report_json();
    CHECK(contains(r, "\"selected\": 1") && contains(r, "\"oversized\": 1") && contains(r, "\"resident_resources\": 1"));
    dh::configure(dh::Options{});
}

// On >= 64 MiB arenas, small/medium buffers (<= 4 MiB) are protected up to half of select_cap so
// newer large buffers cannot starve them out, and selected buffers are placed largest-first.
void test_small_buffers_protected_and_largest_placed_first() {
    dh::configure(dh::Options{true, 64ull << 20});  // select_cap = 56 MiB, small_cap = 28 MiB
    Heap h(8);
    std::vector<uint32_t> words(8 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x10000000ull, 1u << 20);   // small (older write)
    put_buffer(words, 1, 0x20000000ull, 2u << 20);   // small (older write)
    put_buffer(words, 2, 0x30000000ull, 30u << 20);  // large (newer write)
    put_buffer(words, 3, 0x40000000ull, 30u << 20);  // large (newest write -> over_budget if small protected)
    HeapWords source(h.heap, words);
    FakeDevice dev;
    dev.resources = {
        {10, 0x10000000ull, 1u << 20, 0},
        {11, 0x20000000ull, 2u << 20, 0},
        {12, 0x30000000ull, 30u << 20, 0},
        {13, 0x40000000ull, 30u << 20, 0},
    };
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    // Older small writes, followed by two newer 30 MiB writes (60 MiB > 56 MiB select_cap).
    state.note_gpu_write(10);
    state.note_gpu_write(11);
    state.note_gpu_write(12);
    state.note_gpu_write(13);
    const dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.valid());
    // Largest selected buffer (id 13, 30 MiB) is placed first at offset 0.
    CHECK(!copies.empty() && copies[0].resource_id == 13 && copies[0].arena_offset == 0);
    // Drive a second prepare so deferred small buffers finish placing too.
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    const std::string r = state.report_json();
    CHECK(contains(r, "\"selected\": 3") && contains(r, "\"over_budget\": 1") &&
          contains(r, "\"over_budget_small\": 0") && contains(r, "\"resident_resources\": 3"));
    dh::configure(dh::Options{});
}

void test_raw_va_and_unwritten_guest_recovery() {
    dh::configure(dh::Options{true, 16ull << 20});
    Heap h(8);
    std::vector<uint32_t> words(8 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x10000000ull, 4096u);   // registered, unwritten, non-zero in guest RAM
    put_buffer(words, 1, 0x20000000ull, 4096u);   // registered, unwritten, all-zero in guest RAM
    put_buffer(words, 2, 0x30000000ull, 12288u);  // unmapped raw-VA, only first 8192 B mapped
    put_buffer(words, 3, 0x40000000ull, 4096u);   // unmapped raw-VA, completely unreadable
    HeapWords source(h.heap, words);
    FakeDevice dev;
    dev.resources = {
        {10, 0x10000000ull, 4096u, 0},
        {11, 0x20000000ull, 4096u, 0},
    };
    std::vector<uint8_t> mem10(4096u, 0u);
    mem10[64] = 0x5Au;
    std::vector<uint8_t> mem11(4096u, 0u);
    std::vector<uint8_t> mem_raw(8192u, 0x3Cu);
    dh::DeviceHooks hooks = dev.hooks();
    hooks.read_guest = [&](uint64_t va, void* dst, size_t bytes) -> bool {
        if (va >= 0x10000000ull && va + bytes <= 0x10000000ull + mem10.size()) {
            std::memcpy(dst, mem10.data() + (va - 0x10000000ull), bytes);
            return true;
        }
        if (va >= 0x20000000ull && va + bytes <= 0x20000000ull + mem11.size()) {
            std::memcpy(dst, mem11.data() + (va - 0x20000000ull), bytes);
            return true;
        }
        if (va >= 0x30000000ull && va + bytes <= 0x30000000ull + mem_raw.size()) {
            std::memcpy(dst, mem_raw.data() + (va - 0x30000000ull), bytes);
            return true;
        }
        return false;
    };
    dh::DeviceState state(std::move(hooks));
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.valid());
    // Both recovered unwritten ID3D12Resource (10) and raw-VA (0x30000000, trimmed to 8192 B) are
    // uploaded directly via write_buffer, so no GPU CopyOp should be returned.
    CHECK(copies.empty());
    const std::string r = state.report_json();
    CHECK(contains(r, "\"raw_va_candidates\": 1"));
    CHECK(contains(r, "\"raw_va_bytes\": 8192"));
    CHECK(contains(r, "\"raw_va_unreadable\": 1"));
    CHECK(contains(r, "\"raw_va_selected\": 1"));
    CHECK(contains(r, "\"raw_va_uploads\": 2"));
    CHECK(contains(r, "\"unwritten_nonzero_guest\": 1"));
    CHECK(contains(r, "\"unwritten\": 1"));
    CHECK(contains(r, "\"resident_resources\": 2"));
    dh::configure(dh::Options{});
}

void test_subrange_gpu_write_copies_and_confirm() {
    dh::configure(dh::Options{true, 16ull << 20});
    Heap h(4);
    std::vector<uint32_t> words(4 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x10000000ull, 1u << 20);  // 1 MiB scene buffer
    HeapWords source(h.heap, words);
    FakeDevice dev;
    dev.resources = {{42, 0x10000000ull, 1u << 20, 0}};
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    state.note_gpu_write(42);
    const dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.valid() && copies.size() == 1 && copies[0].src_offset == 0 && copies[0].bytes == (1u << 20));

    // Two small writes at opposite ends of the 1 MiB buffer -> only 768 B copied, not 1 MiB!
    state.note_gpu_write_range(42, 4096, 256);
    state.note_gpu_write_range(42, 524288, 512);
    const size_t mark = enc.size();
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(enc.size() == mark);  // ranges unchanged: zero meta writes on dirty-only refresh
    CHECK(copies.size() == 2);
    if (copies.size() == 2) {
        CHECK(copies[0].resource_id == 42 && copies[0].src_offset == 4096 && copies[0].arena_offset == 4096 &&
              copies[0].bytes == 256);
        CHECK(copies[1].resource_id == 42 && copies[1].src_offset == 524288 && copies[1].arena_offset == 524288 &&
              copies[1].bytes == 512);
    }
    state.confirm_copies(&copies);
    CHECK(copies.size() == 2);
    // Steady state: nothing more to copy.
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.empty());
    // Forget drops pending subrange copies cleanly.
    state.note_gpu_write_range(42, 8192, 64);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == 1 && copies[0].bytes == 64);
    const uint32_t gone[] = {42};
    state.forget(gone);
    state.confirm_copies(&copies);
    CHECK(copies.empty());
    const std::string r = state.report_json();
    CHECK(contains(r, "\"subrange_copies\": 3") && contains(r, "\"copies_dropped\": 1"));
    dh::configure(dh::Options{});
}

void test_residency_stickiness_prevents_overbudget_thrash() {
    // 8 MiB budget -> select_cap = 8 MiB. Three 3 MiB buffers cannot all fit (max 2 fit = 6 MiB).
    dh::configure(dh::Options{true, 8ull << 20});
    Heap h(4);
    std::vector<uint32_t> words(4 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x10000000ull, 3u << 20);
    put_buffer(words, 1, 0x20000000ull, 3u << 20);
    put_buffer(words, 2, 0x30000000ull, 3u << 20);
    HeapWords source(h.heap, words);
    FakeDevice dev;
    dev.resources = {
        {10, 0x10000000ull, 3u << 20, 0},
        {11, 0x20000000ull, 3u << 20, 0},
        {12, 0x30000000ull, 3u << 20, 0},
    };
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const uint8_t b1[4] = {1, 2, 3, 4};
    state.note_cpu_write(10, 0, b1, 4, enc);
    state.note_cpu_write(11, 0, b1, 4, enc);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == 2);

    // A cold CPU write to over-budget buffer 12 must NOT thrash/evict already-resident 10 & 11.
    state.note_cpu_write(12, 0, b1, 4, enc);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.empty());
    std::string r = state.report_json();
    CHECK(contains(r, "\"evictions\": 0") && contains(r, "\"over_budget\": 1"));

    // Conversely, an active GPU write to 12 CAN promote 12 into the arena (dynamic GPU data is never starved).
    state.note_gpu_write(12);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == 1 && copies[0].resource_id == 12);
    dh::configure(dh::Options{});
}

// Small raw-VA spans (cull lists, meshlet descriptors, skinning/instance transforms) must be
// protected from starvation by giant registered buffers on constrained arenas.
void test_raw_va_protected_from_giant_registered_buffers() {
    dh::configure(dh::Options{true, 64ull << 20});  // select_cap = 56 MiB, raw_small_cap = 18.67 MiB
    Heap h(16);
    std::vector<uint32_t> words(16 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x10000000ull, 30u << 20);  // giant registered buffer A
    put_buffer(words, 1, 0x20000000ull, 30u << 20);  // giant registered buffer B
    constexpr uint32_t kRawCount = 8u;
    constexpr uint32_t kRawSize = 1u << 20;  // 1 MiB each = 8 MiB total
    for (uint32_t i = 0; i < kRawCount; ++i) {
        put_buffer(words, 2u + i, 0x50000000ull + uint64_t{i} * 0x200000ull, kRawSize);
    }
    HeapWords source(h.heap, words);
    FakeDevice dev;
    dev.resources = {
        {10, 0x10000000ull, 30u << 20, 0},
        {11, 0x20000000ull, 30u << 20, 0},
    };
    dh::DeviceHooks hooks = dev.hooks();
    hooks.read_guest = [](uint64_t va, void* dst, size_t bytes) -> bool {
        if (va >= 0x50000000ull && va < 0x52000000ull) {
            std::memset(dst, 0x5Au, bytes);
            return true;
        }
        return false;
    };
    dh::DeviceState state(std::move(hooks));
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    state.note_gpu_write(10);
    state.note_gpu_write(11);
    const dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.valid());
    const std::string r = state.report_json();
    // All 8 small raw-VA spans (8 MiB) + 1 giant registered buffer (30 MiB) = 38 MiB selected;
    // the second 30 MiB registered buffer is over_budget, with zero small buffers starved!
    CHECK(contains(r, "\"raw_va_candidates\": 8"));
    CHECK(contains(r, "\"raw_va_selected\": 8"));
    CHECK(contains(r, "\"selected\": 9"));
    CHECK(contains(r, "\"over_budget\": 1"));
    CHECK(contains(r, "\"over_budget_small\": 0"));
    dh::configure(dh::Options{});
}

// Guest CPU in-place overwrites of resident raw-VA spans must be detected and re-uploaded on
// subsequent command lists (fixing permanent stale raw-VA data).
void test_raw_va_in_place_guest_memory_coherency() {
    dh::configure(dh::Options{true, 16ull << 20});
    Heap h(4);
    std::vector<uint32_t> words(4 * dh::kSlotDwords, 0u);
    put_buffer(words, 0, 0x60000000ull, 8192u);  // two 4 KiB hash chunks
    HeapWords source(h.heap, words);
    FakeDevice dev;
    std::vector<uint8_t> raw_mem(8192u, 0x11u);
    dh::DeviceHooks hooks = dev.hooks();
    hooks.read_guest = [&](uint64_t va, void* dst, size_t bytes) -> bool {
        if (va >= 0x60000000ull && va + bytes <= 0x60000000ull + raw_mem.size()) {
            std::memcpy(dst, raw_mem.data() + (va - 0x60000000ull), bytes);
            return true;
        }
        return false;
    };
    dh::DeviceState state(std::move(hooks));
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    const dh::Bindings b = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(b.valid() && copies.empty());
    CHECK(contains(state.report_json(), "\"raw_va_uploads\": 1"));
    CHECK(contains(state.report_json(), "\"raw_va_refreshes\": 0"));

    // New command list with unchanged guest memory: zero arena writes emitted.
    const size_t mark1 = enc.size();
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(writes_into(enc, b.arena, mark1).empty());
    CHECK(contains(state.report_json(), "\"raw_va_refreshes\": 0"));

    // Overwrite bytes in the second 4 KiB chunk in place without changing descriptors/VA/length.
    raw_mem[4096u + 128u] = 0xEEu;
    raw_mem[4096u + 129u] = 0xDDu;
    const size_t mark2 = enc.size();
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    const auto refreshed = writes_into(enc, b.arena, mark2);
    CHECK(refreshed.size() == 1u && refreshed[0].first == 4096u && refreshed[0].second == 4096u);
    const std::string r = state.report_json();
    CHECK(contains(r, "\"raw_va_refreshes\": 1") && contains(r, "\"raw_va_refresh_bytes\": 4096"));

    // Subsequent command list with no new mutation: steady state, zero extra writes.
    const size_t mark3 = enc.size();
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(writes_into(enc, b.arena, mark3).empty());
    CHECK(contains(state.report_json(), "\"raw_va_refreshes\": 1"));
    dh::configure(dh::Options{});
}

// Emulated mesh shader 128 MiB ring capacity, indirect clamp telemetry, and @interpolate(flat) parity.
void test_mesh_output_128mib_clamp_stats_and_flat_interpolation() {
    CHECK(bridge::kMeshOutputBytes == (128ull << 20));
    const bridge::MeshOutputLayout typical{128u, 128u, 60u};  // ~31.5 KiB/group (max_verts=128, 14 attrs)
    const uint32_t expected_groups =
        static_cast<uint32_t>((128ull << 20) / (uint64_t{bridge::mesh_group_record_words(typical)} * 4u));
    CHECK(bridge::mesh_max_groups(typical) == expected_groups && expected_groups >= 4100u);

    const std::string clamp_wgsl = bridge::indirect_clamp_wgsl_for_kind(3u);
    CHECK(contains(clamp_wgsl, "const EXPECT_KIND: u32 = 3u;"));
    CHECK(contains(clamp_wgsl, "let total = min(p.group_limit, MAX_GROUPS);"));
    CHECK(!contains(clamp_wgsl, "arrayLength(&stats)"));

    const char* ps_struct_wgsl = R"(
struct FragIn {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec4<f32>,
    @location(1) @interpolate(flat) mat_id: vec4<f32>,
    @interpolate(flat, first) @location(2) prim_meta: vec4<f32>,
    @location(3) packed_u: vec4<u32>,
    // @location(4) @interpolate(flat) commented_out: vec4<f32>,
    @location(4) smooth_norm: vec4<f32>,
}
struct FragOut {
    @location(0) rt0: vec4<u32>,
}
@fragment
fn fs_main(in: FragIn) -> FragOut {
    var o: FragOut;
    return o;
}
)";
    const uint32_t mask = bridge::extract_ps_flat_location_mask(ps_struct_wgsl);
    CHECK(mask == ((1u << 1) | (1u << 2) | (1u << 3)));

    const char* ps_direct_wgsl =
        "@fragment fn fs_main(@location(5) @interpolate(flat) fid: vec4<f32>, @location(6) uv: vec4<f32>) -> @location(0) vec4<f32> { return uv; }";
    CHECK(bridge::extract_ps_flat_location_mask(ps_direct_wgsl) == (1u << 5));

    const bridge::MeshOutputLayout layout{64u, 64u, 20u};  // 4 position + 4 attrs (locations 0..3)
    const uint64_t id_plain = bridge::mesh_draw_vertex_identity(layout);
    const uint64_t id_zero = bridge::mesh_draw_vertex_identity(layout, nullptr, 0u);
    const uint64_t id_flat = bridge::mesh_draw_vertex_identity(layout, nullptr, mask);
    CHECK(id_plain == id_zero && id_flat != id_plain);

    const std::string vs_wgsl = bridge::mesh_draw_vertex_wgsl(layout, nullptr, mask);
    CHECK(contains(vs_wgsl, "@location(0) a0: vec4<f32>,"));
    CHECK(contains(vs_wgsl, "@location(1) @interpolate(flat) a1: vec4<f32>,"));
    CHECK(contains(vs_wgsl, "@location(2) @interpolate(flat) a2: vec4<f32>,"));
    CHECK(contains(vs_wgsl, "@location(3) @interpolate(flat) a3: vec4<f32>,"));
}

void test_texture_budget_native_vs_browser_defaults() {
    CHECK(kDefaultMaxTextureBudgetBytes == (768ull << 20));
    CHECK(kDefaultNativeMaxTextureBudgetBytes == (1536ull << 20));

    const auto browser_def = resolve_texture_budget(0, nullptr, 0);
    CHECK(browser_def.bytes == (768ull << 20) && std::string(browser_def.source) == "default");

    const auto browser_vram = resolve_texture_budget(0, nullptr, 16ull << 30);
    CHECK(browser_vram.bytes == (768ull << 20) && std::string(browser_vram.source) == "vram");

    const auto native_16g = resolve_texture_budget(0, nullptr, 16ull << 30, kDefaultNativeMaxTextureBudgetBytes);
    CHECK(native_16g.bytes == (1536ull << 20) && std::string(native_16g.source) == "vram");

    const auto native_2g = resolve_texture_budget(0, nullptr, 2ull << 30, kDefaultNativeMaxTextureBudgetBytes);
    CHECK(native_2g.bytes == (2ull << 30) / 10u * 6u && std::string(native_2g.source) == "vram");

    const auto native_unknown = resolve_texture_budget(0, nullptr, 0, kDefaultNativeMaxTextureBudgetBytes);
    CHECK(native_unknown.bytes == (1536ull << 20) && std::string(native_unknown.source) == "default");

    const auto native_cli = resolve_texture_budget(4096, "cli", 16ull << 30, kDefaultNativeMaxTextureBudgetBytes);
    CHECK(native_cli.bytes == (4096ull << 20) && std::string(native_cli.source) == "cli");

    // Lossless cold-texture LRU reclaim under 2.5 GiB native ceiling: triggers at 80% (~2048 MiB)
    // toward 68% (~1740 MiB) with ZERO mip capping (current_cap() == 0) while protecting active frames.
    TextureBudget tb;
    tb.set_budget_bytes(kDefaultNativeMaxTextureBudgetBytes);
    tb.register_texture(1, 1200ull << 20, /*frame=*/1, /*pinned=*/true, /*evictable=*/false);
    tb.register_texture(2, 900ull << 20, /*frame=*/1, /*pinned=*/false, /*evictable=*/true);
    tb.register_texture(3, 500ull << 20, /*frame=*/4, /*pinned=*/false, /*evictable=*/true);
    tb.note_created(2600ull << 20);
    CHECK(tb.current_cap() == 0u);  // strictly lossless: zero mip capping!
    CHECK(tb.bytes_to_reclaim() > 0u);
    const auto cands = tb.select_eviction_candidates(/*current_frame=*/5);
    CHECK(cands.size() == 1u && cands[0].resource_id == 2u);  // cold frame-1 texture reclaimed; frame-4 active protected!
}

void test_wave15_dyn_heap_768mib_default_and_tail_defrag() {
    // Default budget is 384 MiB (single <= 512 MiB WebGPU arena 0; arenas 1..3 stay 256 B),
    // while still overridable by explicit Options (dynamic_descriptors_mb) up to 2048 MiB.
    CHECK(dh::kDefaultArenaBytes == (384ull << 20));
    CHECK(dh::Options{}.arena_bytes == dh::kDefaultArenaBytes);
    dh::configure(dh::Options{true, 1024ull << 20});
    CHECK(dh::options().arena_bytes == (1024ull << 20));
    dh::configure(dh::Options{true, dh::kDefaultArenaBytes});
    CHECK(dh::options().arena_bytes == (384ull << 20));

    // Under a tight cap, active GPU writes trigger LRU eviction & tail defrag without dropping live bindings.
    dh::configure(dh::Options{true, 8ull << 20});
    Heap h(16);
    std::vector<uint32_t> words(16 * dh::kSlotDwords, 0u);
    FakeDevice dev;
    // Place 8 x 1 MiB buffers, then drop alternating slots to fragment the 8 MiB arena, then add a 4 MiB buffer.
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint64_t va = 0x10000000ull + uint64_t{i} * 0x01000000ull;
        put_buffer(words, i, va, 1u << 20);
        dev.resources.push_back({100u + i, va, 1u << 20, 0});
    }
    const uint64_t big_va = 0x40000000ull;
    put_buffer(words, 8u, big_va, 4u << 20);
    dev.resources.push_back({200u, big_va, 4u << 20, 0});
    HeapWords source(h.heap, words);
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    for (uint32_t i = 0; i < 8u; ++i) state.note_gpu_write(100u + i);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(copies.size() == 8u);

    // Forget alternating buffers (101, 103, 105, 107) -> 4 MiB free in 4 fragmented 1 MiB holes!
    const uint32_t gone[] = {101u, 103u, 105u, 107u};
    state.forget(gone);
    // Write the 4 MiB buffer 200: contiguous allocation fails -> tail defrag reclaims tail entries cleanly!
    state.note_gpu_write(200u);
    state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    bool placed_big = false;
    for (const auto& c : copies) {
        if (c.resource_id == 200u && c.bytes == (4u << 20)) placed_big = true;
    }
    CHECK(placed_big);
    const std::string r = state.report_json();
    CHECK(contains(r, "\"tail_defrags\": 1"));
    dh::configure(dh::Options{});
}

void test_wave16_dyn_heap_shrink_on_idle() {
    dh::configure(dh::Options{true, 32ull << 20});
    Heap h(16);
    std::vector<uint32_t> words(16 * dh::kSlotDwords, 0u);
    FakeDevice dev;
    for (uint32_t i = 0; i < 10u; ++i) {
        const uint64_t va = 0x20000000ull + uint64_t{i} * 0x01000000ull;
        put_buffer(words, i, va, 1u << 20);
        dev.resources.push_back({300u + i, va, 1u << 20, 0});
    }
    HeapWords source(h.heap, words);
    dh::DeviceState state(dev.hooks());
    CommandEncoder enc;
    std::vector<dh::CopyOp> copies;
    for (uint32_t i = 0; i < 10u; ++i) state.note_gpu_write(300u + i);
    const dh::Bindings grown = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(grown.arena_bytes == (16ull << 20));  // 10 MiB + 25% slack -> 16 MiB

    // Forget 9 of the 10 buffers (leaving 1 MiB -> want = 4 MiB <= 16 / 2).
    const uint32_t gone[9] = {301u, 302u, 303u, 304u, 305u, 306u, 307u, 308u, 309u};
    state.forget(gone);
    // Hysteresis: stays 16 MiB for kArenaShrinkIdleSelections - 1 consecutive lists (zero thrash).
    for (uint32_t s = 0; s + 1u < dh::kArenaShrinkIdleSelections; ++s) {
        const dh::Bindings cur = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
        CHECK(cur.arena_bytes == (16ull << 20));
        CHECK(contains(state.report_json(), "\"arena_shrinks\": 0"));
    }
    // On the kArenaShrinkIdleSelections-th idle list, arena shrinks cleanly to 4 MiB, retires old
    // buffer, and re-copies the surviving buffer 300 into the shrunk arena with zero dropped bindings.
    const size_t retired_before = dev.retired.size();
    const dh::Bindings shrunk = state.prepare(h.heap, &source, state.next_serial(), false, enc, &copies);
    CHECK(shrunk.arena_bytes == dh::kMinArenaBytes);
    CHECK(shrunk.arena != grown.arena);
    CHECK(dev.retired.size() == retired_before + 1u && dev.retired.back() == grown.arena);
    bool recopied_live = false;
    for (const auto& c : copies) {
        if (c.resource_id == 300u && c.bytes == (1u << 20)) recopied_live = true;
    }
    CHECK(recopied_live);
    CHECK(contains(state.report_json(), "\"arena_shrinks\": 1"));
    dh::configure(dh::Options{});
}

}  // namespace

int main() {
    test_reflection_and_join();
    test_off_is_an_empty_view();
    test_selection_only_written_buffers();
    test_device_recovery_refills_buffers();
    test_copies_only_on_change();
    test_bounded_placements_and_growth();
    test_destroy_waits_for_unexecuted_lists();
    test_large_resource_up_to_half_budget_selected();
    test_small_buffers_protected_and_largest_placed_first();
    test_raw_va_and_unwritten_guest_recovery();
    test_subrange_gpu_write_copies_and_confirm();
    test_residency_stickiness_prevents_overbudget_thrash();
    test_raw_va_protected_from_giant_registered_buffers();
    test_raw_va_in_place_guest_memory_coherency();
    test_mesh_output_128mib_clamp_stats_and_flat_interpolation();
    test_texture_budget_native_vs_browser_defaults();
    test_wave15_dyn_heap_768mib_default_and_tail_defrag();
    test_wave16_dyn_heap_shrink_on_idle();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_dyn_heap_bridge: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dyn_heap_bridge: ok\n");
    return 0;
}