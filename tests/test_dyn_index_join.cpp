// Unit tests for per-draw index chain resolution (gpu/dyn_index_join.h, docs/DYNAMIC_DESCRIPTOR_ABI.md
// section 6.3 T2/T3): the `index_chain` source parse, the interning pools, the layout join with the
// switch off (dummy, as before) and on (heap-indexed), and the bind-group compiler binding the heap slot
// the chain names under synthetic root constants and constant-buffer contents, with its counters.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/dyn_index_join.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_dyn_index_join.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu;
namespace di = playgta6::gpu::dyn_index;
namespace d3d = playgta6::gpu::d3d12_state;

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// The dominant pack shape: heap[CBV[sgpr + 16] << 5], the CBV in table slot 0 at s<table>.
std::string dominant_chain(uint32_t table_sgpr, uint32_t index_sgpr) {
    return R"({"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" + std::to_string(table_sgpr) +
           R"(, "table_byte_offset": 0}], "ops": [["sgpr", )" + std::to_string(index_sgpr) +
           R"(], ["const", 16], "add", ["cbv", 0], ["const", 5], "shl"]})";
}

void test_parse() {
    di::ReflectedChain c;
    std::string err;
    CHECK(di::parse_reflected_chain(dominant_chain(4, 6), &c, &err));
    CHECK(!c.sampler_heap && c.cbvs.size() == 1 && c.cbvs[0].shape == di::CbvShape::Table &&
          c.cbvs[0].user_sgpr == 4 && c.cbvs[0].table_offset_given);
    CHECK(c.program.insns.size() == 6 && c.program.cbv_refs == 1 && c.program.insns[0].op == di::Op::Sgpr &&
          c.program.insns[0].arg == 6 && c.program.insns[5].op == di::Op::Shl);

    CHECK(di::parse_reflected_chain(R"({"version": 1, "heap": "sampler", "cbvs": [{"user_sgpr": 2,
        "root_constants": true}], "ops": [["const", 8], ["cbv", 0], ["const", 4], "shl"]})",
                                    &c, &err));
    CHECK(c.sampler_heap && c.cbvs[0].shape == di::CbvShape::RootConstants);
    CHECK(di::parse_reflected_chain(R"({"version":1,"heap":"resource","cbvs":[{"user_sgpr":3,"root_descriptor":true}],
        "ops":[["sgpr",5],["cbv",0]]})",
                                    &c, &err));
    CHECK(c.cbvs[0].shape == di::CbvShape::RootDescriptor && !c.cbvs[0].table_offset_given);

    const char* bad[] = {
        R"({"version": 2, "heap": "resource", "ops": [["const", 1]]})",           // version
        R"({"version": 1, "ops": [["const", 1]]})",                                // no heap
        R"({"version": 1, "heap": "texture", "ops": [["const", 1]]})",            // unknown heap
        R"({"version": 1, "heap": "resource", "ops": [["const", 1], "add"]})",    // stack underflow
        R"({"version": 1, "heap": "resource", "ops": [["const", 1], ["const", 2]]})",  // two results
        R"({"version": 1, "heap": "resource", "ops": [["cbv", 0]]})",             // no CBV ref 0
        R"({"version": 1, "heap": "resource", "ops": ["const"]})",                // operand missing
        R"({"version": 1, "heap": "resource", "ops": [["add", 1]]})",             // operand on a binary op
        R"({"version": 1, "heap": "resource", "ops": [["const", 1]], "extra": 0})",  // unknown member
        R"({"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": 1}], "ops": [["const", 1]]})",  // shape
        R"({"version": 1, "heap": "resource", "ops": [["const", 1]]} trailing)",
    };
    for (const char* b : bad) {
        err.clear();
        CHECK(!di::parse_reflected_chain(b, &c, &err));
        CHECK(!err.empty());
    }
}

void test_pools() {
    di::ReflectedChain a, b;
    std::string err;
    CHECK(di::parse_reflected_chain(dominant_chain(4, 6), &a, &err));
    CHECK(di::parse_reflected_chain(dominant_chain(4, 7), &b, &err));
    const uint32_t ia = di::intern_reflected_chain(a);
    CHECK(ia != 0 && di::intern_reflected_chain(a) == ia && di::intern_reflected_chain(b) != ia);
    CHECK(di::reflected_chain(ia) != nullptr && di::reflected_chain(ia)->program.insns[0].arg == 6);
    CHECK(di::reflected_chain(0) == nullptr && di::reflected_chain(0xffffu) == nullptr);

    // The join maps each distinct SGPR once, in program order, and every CBV ref.
    di::ReflectedChain twice;
    CHECK(di::parse_reflected_chain(R"({"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": 4,
        "table_byte_offset": 32}], "ops": [["sgpr", 9], ["sgpr", 8], "add", ["sgpr", 9], "add", ["cbv", 0]]})",
                                    &twice, &err));
    di::JoinedChain j;
    std::string why;
    const auto sgpr = [](uint32_t s, di::SgprRef* out, std::string*) {
        *out = di::SgprRef{1, s - 8};
        return s >= 8;
    };
    const auto cbv = [](const di::ReflectedCbvRef& r, di::CbvRef* out, std::string*) {
        *out = di::CbvRef{d3d::HeapIndexSource::CbTable, 0, r.table_byte_offset / 32, 0};
        return true;
    };
    CHECK(di::join_chain(twice, sgpr, cbv, &j, &why));
    CHECK(j.sgprs.size() == 2 && j.sgprs[0].dword == 1 && j.sgprs[1].dword == 0);
    CHECK(j.program.insns[0].arg == 0 && j.program.insns[1].arg == 1 && j.program.insns[3].arg == 0);
    CHECK(j.cbvs.size() == 1 && j.cbvs[0].table_slot == 1);
    const uint32_t ij = di::intern_joined_chain(j);
    CHECK(ij != 0 && di::intern_joined_chain(j) == ij && di::joined_chain(ij)->sgprs.size() == 2);
    const auto no_sgpr = [](uint32_t, di::SgprRef*, std::string*) { return false; };
    CHECK(!di::join_chain(twice, no_sgpr, cbv, &j, &why));
}

// Compute root signature: p0 table {CBV b0}, p1 four root constants.
d3d::RootSignatureDesc chain_signature() {
    d3d::RootSignatureDesc d;
    d3d::RootParameterDesc t;
    t.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc r;
    r.range_type = d3d::DescriptorRangeType::Cbv;
    r.num_descriptors = 1;
    t.ranges.push_back(r);
    d.parameters.push_back(t);
    d3d::RootParameterDesc c;
    c.parameter_type = d3d::RootParameterType::Constants32Bit;
    c.shader_register = 1;
    c.num_32bit_values = 4;
    d.parameters.push_back(c);
    return d;
}

// The user SGPRs of the table pointer and of root constant dword 2.
void chain_sgprs(const d3d::RootSignatureDesc& rs, uint32_t* table_sgpr, uint32_t* constant_sgpr) {
    for (uint32_t s = 0; s < 64; ++s) {
        uint32_t dword = 0;
        if (root_parameter_for_user_sgpr(rs, true, s, 0) == 0) {
            *table_sgpr = s;
        }
        if (root_parameter_containing_user_sgpr(rs, true, s, &dword, 0) == 1 && dword == 2) {
            *constant_sgpr = s;
        }
    }
}

std::string sidecar(const std::string& chain) {
    return R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {
      "0xe1": {"stage": "compute", "bindings": [
        {"group": 0, "binding": 3, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": )" +
           chain + "}}]}}}";
}

// Joins the one-binding stage; returns its join.
d3d::ShaderBinding join_stage(const d3d::RootSignatureDesc& rs, const StageReflection& stage, bool* ok) {
    bridge::PipelineLayoutDesc layout;
    std::string report;
    *ok = join_pipeline_layout(rs, true, {{GpuShaderStageBits::Compute, &stage}}, &layout, &report);
    return *ok && !layout.groups.empty() && !layout.groups[0].bindings.empty() ? layout.groups[0].bindings[0].join
                                                                               : d3d::ShaderBinding{};
}

class CbMemory final : public d3d::DescriptorSlotSource {
public:
    std::map<uint64_t, uint32_t> dwords;
    bool reads(const d3d::DescriptorHeap&) const override { return false; }
    bool snapshot(const d3d::DescriptorHeap&, uint32_t, uint32_t, std::vector<uint8_t>* out) const override {
        out->clear();
        return false;
    }
    d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t, d3d::DescriptorRangeType) const override {
        return {};
    }
    bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
    bool read_gpu_memory(uint64_t va, void* out, size_t bytes) const override {
        auto it = dwords.find(va);
        if (bytes != 4 || it == dwords.end()) {
            return false;
        }
        std::memcpy(out, &it->second, 4);
        return true;
    }
};

bool no_va(void*, uint64_t, d3d::GpuVaResolution*) { return false; }

d3d::CpuDescriptorHandle cpu_at(const d3d::DescriptorHeap* heap, uint32_t index) {
    return d3d::CpuDescriptorHandle{heap->cpu_start().ptr + uint64_t{index} * heap->increment()};
}

void test_join_and_bind() {
    const d3d::RootSignatureDesc desc = chain_signature();
    uint32_t table_sgpr = 0, constant_sgpr = 0;
    chain_sgprs(desc, &table_sgpr, &constant_sgpr);
    CHECK(table_sgpr != 0 && constant_sgpr != 0);

    StageReflectionIndex index;
    std::string error;
    CHECK(parse_stage_reflection_json(sidecar(dominant_chain(table_sgpr, constant_sgpr)), &index, &error));
    const StageReflection& stage = index.at(0xe1);
    CHECK(stage.bindings.size() == 1 && stage.bindings[0].source == ReflectedSource::Unresolved);
    CHECK(stage.bindings[0].unresolved_reason_kind == UnresolvedReasonKind::DynamicOffsetUnbounded);
    CHECK(stage.bindings[0].index_chain() != 0);
    // A malformed chain keeps the binding (the dummy); an index_chain next to another member does not parse.
    StageReflectionIndex lax;
    CHECK(parse_stage_reflection_json(sidecar(R"({"version": 1, "heap": "resource", "ops": []})"), &lax, &error));
    CHECK(lax.at(0xe1).bindings[0].index_chain() == 0);
    StageReflectionIndex mixed;
    CHECK(!parse_stage_reflection_json(sidecar(dominant_chain(4, 6) + R"(, "unresolved": true)"), &mixed, &error));

    di::reset_counters();
    bool ok = false;
    di::configure(di::Options{false});
    d3d::ShaderBinding off = join_stage(desc, stage, &ok);
    CHECK(ok && off.index_chain == 0 && off.heap == d3d::HeapAccess::None);  // the dummy, as before
    di::configure(di::Options{true});
    d3d::ShaderBinding on = join_stage(desc, stage, &ok);
    CHECK(ok && on.index_chain != 0 && on.heap == d3d::HeapAccess::Resource);
    const di::JoinedChain* joined = di::joined_chain(on.index_chain);
    CHECK(joined != nullptr && joined->sgprs.size() == 1 && joined->sgprs[0].parameter == 1 &&
          joined->sgprs[0].dword == 2);
    CHECK(joined != nullptr && joined->cbvs.size() == 1 &&
          joined->cbvs[0].source == d3d::HeapIndexSource::CbTable && joined->cbvs[0].parameter == 0 &&
          joined->cbvs[0].table_slot == 0);
    // An SGPR outside the root signature: the dummy, counted.
    StageReflectionIndex stray;
    CHECK(parse_stage_reflection_json(sidecar(dominant_chain(table_sgpr, 60)), &stray, &error));
    const d3d::ShaderBinding stray_join = join_stage(desc, stray.at(0xe1), &ok);
    CHECK(ok && stray_join.index_chain == 0);
    CHECK(di::counters().joined == 1 && di::counters().join_failed == 1);

    // Draws: table slot 40 holds a CBV at 0x5000; constant dword 2 is the CB byte offset before + 16.
    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeapDesc hd;
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 64;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(hd, &heap) == d3d::Status::Ok && heap != nullptr);
    d3d::ViewDesc srv;
    srv.format = 28;
    srv.dimension = d3d::ViewDimension::Texture2D;
    srv.mip_levels = 1;
    CHECK(reg.create_shader_resource_view(700, &srv, cpu_at(heap, 7)) == d3d::Status::Ok);
    CHECK(reg.create_shader_resource_view(900, &srv, cpu_at(heap, 9)) == d3d::Status::Ok);
    d3d::ConstantBufferViewDesc cbv{0x5000, 256};
    CHECK(reg.create_constant_buffer_view(&cbv, cpu_at(heap, 40)) == d3d::Status::Ok);
    CbMemory mem;
    mem.dwords[0x5000 + 8 + 16] = 7;
    mem.dwords[0x5000 + 12 + 16] = 9;
    mem.dwords[0x5000 + 4 + 16] = 1000;  // past the heap

    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(desc, &rs).ok());
    const d3d::ShaderBinding bindings[] = {on};
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, bindings, d3d::WebGpuStage::Compute);
    CHECK(plan.unresolved_count() == 0 && plan.entries().size() == 1 &&
          plan.entries()[0].source == d3d::PlanSource::HeapIndexed && plan.parameter_mask() == 0);
    d3d::ShaderBinding other = on;
    other.index_chain = di::intern_joined_chain(di::JoinedChain{});
    const d3d::ShaderBinding others[] = {other};
    CHECK(plan.hash() != d3d::BindGroupPlan::build(rs, others, d3d::WebGpuStage::Compute).hash());
    CHECK(!d3d::same_join(on, other));

    d3d::RootArgumentState st;
    d3d::BindGroupCache cache;
    cache.set_slot_source(&mem);
    const d3d::BindPoint C = d3d::BindPoint::Compute;
    d3d::DescriptorHeap* heaps[1] = {heap};
    CHECK(st.set_descriptor_heaps(1, heaps) == d3d::Status::Ok);
    CHECK(st.set_root_signature(C, &rs) == d3d::Status::Ok);
    CHECK(st.set_descriptor_table(C, 0, d3d::GpuDescriptorHandle{heap->gpu_start().ptr + 40ull * heap->increment()}) ==
          d3d::Status::Ok);
    uint32_t k[4] = {0, 0, 8, 0};
    CHECK(st.set_root_constants(C, 1, 4, k, 0) == d3d::Status::Ok);

    d3d::BindGroupLookup g = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(g.status == d3d::Status::Ok && g.bind_group != nullptr);
    CHECK(g.bind_group->entries[0].kind == d3d::BindResourceKind::TextureView &&
          g.bind_group->entries[0].resource_id == 700);
    g.bind_group->gpu_id = 50;
    CHECK(!cache.get_or_build(st, C, plan, 1, no_va, nullptr).rebuilt);  // same offset: same group
    // Another root constant selects another CB dword and so another slot: a new group.
    k[2] = 12;
    CHECK(st.set_root_constants(C, 1, 4, k, 0) == d3d::Status::Ok);
    d3d::BindGroupLookup g2 = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(g2.rebuilt && g2.bind_group->entries[0].resource_id == 900);
    // An offset past the heap and an unreadable CB dword bind null, counted.
    k[2] = 4;
    CHECK(st.set_root_constants(C, 1, 4, k, 0) == d3d::Status::Ok);
    d3d::BindGroupLookup past = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(past.bind_group->entries[0].kind == d3d::BindResourceKind::Null);
    k[2] = 100;
    CHECK(st.set_root_constants(C, 1, 4, k, 0) == d3d::Status::Ok);
    d3d::BindGroupLookup unread = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(unread.bind_group->entries[0].kind == d3d::BindResourceKind::Null);

    di::Counters c = di::counters();
    CHECK(c.resolved == 3 && c.unresolved == 2);
    CHECK(c.fallback[static_cast<size_t>(di::Fallback::OutOfRange)] == 1);
    CHECK(c.fallback[static_cast<size_t>(di::Fallback::CbvUnavailable)] == 1);
    di::note_frame();
    c = di::counters();
    CHECK(c.frames == 1 && c.last_frame_resolved == 3 && c.last_frame_unresolved == 2 && c.max_frame_resolved == 3);
    di::note_frame();
    CHECK(di::counters().last_frame_resolved == 0 && di::counters().max_frame_resolved == 3);
    const std::string r = di::report_json();
    CHECK(contains(r, "\"enabled\": true") && contains(r, "\"resolved\": 3") && contains(r, "\"out_of_range\": 1") &&
          contains(r, "\"last_frame\": {\"resolved\": 0"));
    di::configure(di::Options{false});
    reg.destroy_heap(heap);
}

}  // namespace

int main() {
    test_parse();
    test_pools();
    test_join_and_bind();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_dyn_index_join: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dyn_index_join: all passed\n");
    return 0;
}
