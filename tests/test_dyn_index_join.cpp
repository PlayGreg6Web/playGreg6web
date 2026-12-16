// Unit tests for per-draw index chain resolution (gpu/dyn_index_join.h, docs/DYNAMIC_DESCRIPTOR_ABI.md
// section 6.3 T2/T3): the `index_chain` source parse, the interning pools, the layout join with the
// switch off (dummy, as before) and on (heap-indexed), and the bind-group compiler binding the heap slot
// the chain names under synthetic root constants and constant-buffer contents, with its counters.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "gpu/cbv_slot_read.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/descriptor_heap.h"
#include "gpu/dyn_index_join.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"
#include "guest/com_bridge.h"
#include "os/vmem.h"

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
    mutable uint32_t read_mem_calls = 0;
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
        ++read_mem_calls;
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

// Placed-heap DescriptorSlotSource whose GPU-binding `view(..., Cbv)` clamps size to 64 KiB
// (like uniform relocation) while `buffer_va_and_size` exposes the true unclamped buffer size.
class ClampingPlacedSource final : public d3d::DescriptorSlotSource {
public:
    struct SlotBuf {
        uint64_t va = 0;
        uint64_t size = 0;
    };
    std::map<uint32_t, SlotBuf> buffers;
    std::map<uint32_t, d3d::ViewDescriptor> textures;
    std::map<uint64_t, uint32_t> dwords;
    mutable uint32_t view_cbv_calls = 0;
    mutable uint32_t raw_buf_calls = 0;
    mutable uint32_t read_mem_calls = 0;

    bool reads(const d3d::DescriptorHeap&) const override { return true; }
    bool snapshot(const d3d::DescriptorHeap& heap, uint32_t first, uint32_t count,
                  std::vector<uint8_t>* out) const override {
        out->assign(size_t{count} * heap.increment(), 0);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t tag = first + i;
            std::memcpy(out->data() + size_t{i} * heap.increment(), &tag, sizeof(tag));
        }
        return true;
    }
    d3d::ViewDescriptor view(const d3d::DescriptorHeap&, uint32_t index,
                             d3d::DescriptorRangeType range) const override {
        if (range == d3d::DescriptorRangeType::Cbv) {
            ++view_cbv_calls;
            auto it = buffers.find(index);
            if (it == buffers.end()) return {};
            d3d::ViewDescriptor v{};
            v.kind = d3d::DescriptorKind::Cbv;
            v.first_element_or_address = it->second.va;
            // Deliberately clamp to WebGPU's 64 KiB uniform binding size.
            v.num_elements_or_size = static_cast<uint32_t>(std::min<uint64_t>(it->second.size, 65536u));
            return v;
        }
        auto it = textures.find(index);
        return it != textures.end() ? it->second : d3d::ViewDescriptor{};
    }
    bool buffer_va_and_size(const d3d::DescriptorHeap&, uint32_t index, uint64_t* gpu_va,
                            uint64_t* byte_size) const override {
        ++raw_buf_calls;
        auto it = buffers.find(index);
        if (it == buffers.end() || it->second.va == 0) return false;
        *gpu_va = it->second.va;
        *byte_size = it->second.size;
        return true;
    }
    bool sampler(const d3d::DescriptorHeap&, uint32_t, d3d::SamplerDesc*) const override { return false; }
    bool read_gpu_memory(uint64_t va, void* out, size_t bytes) const override {
        ++read_mem_calls;
        auto it = dwords.find(va);
        if (bytes != 4 || it == dwords.end()) return false;
        std::memcpy(out, &it->second, 4);
        return true;
    }
};

void test_large_material_table_and_five_cbv_chains() {
    // Root signature with 2 descriptor tables (like user_sgpr 8 = global SRV/material table,
    // user_sgpr 9 = per-draw CBV table).
    d3d::RootSignatureDesc desc;
    for (uint32_t p = 0; p < 2; ++p) {
        d3d::RootParameterDesc t;
        t.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r;
        r.range_type = d3d::DescriptorRangeType::Cbv;
        r.base_shader_register = p * 32;
        r.num_descriptors = 32;
        t.ranges.push_back(r);
        desc.parameters.push_back(t);
    }
    uint32_t s_global = UINT32_MAX, s_draw = UINT32_MAX;
    for (uint32_t s = 0; s < 32; ++s) {
        const int pi = root_parameter_for_user_sgpr(desc, true, s, 0);
        if (pi == 0) s_global = s;
        if (pi == 1) s_draw = s;
    }
    CHECK(s_global != UINT32_MAX && s_draw != UINT32_MAX && s_global != s_draw);

    // 4 PBR material textures chaining s_draw+224 (slot 7) -> s_global+640 (slot 20, 2 MiB SRV buffer),
    // plus a 5th binding chaining 5 distinct CBVs (verifying kMaxCbvRefs = 8 and 8-way CbvReadMemo).
    const std::string sg = std::to_string(s_global);
    const std::string sd = std::to_string(s_draw);
    const std::string json =
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0xf1": {"stage": "compute", "bindings": [)"
        R"({"group": 0, "binding": 158, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" + sd + R"(, "table_byte_offset": 224}, {"user_sgpr": )" + sg + R"(, "table_byte_offset": 640}], "ops": [["const", 28], ["cbv", 0], ["cbv", 1], ["const", 5], "shl"]}}},)"
        R"({"group": 0, "binding": 159, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" + sd + R"(, "table_byte_offset": 224}, {"user_sgpr": )" + sg + R"(, "table_byte_offset": 640}], "ops": [["const", 28], ["cbv", 0], ["const", 4], "add", ["cbv", 1], ["const", 5], "shl"]}}},)"
        R"({"group": 0, "binding": 160, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" + sd + R"(, "table_byte_offset": 224}, {"user_sgpr": )" + sg + R"(, "table_byte_offset": 640}], "ops": [["const", 28], ["cbv", 0], ["const", 8], "add", ["cbv", 1], ["const", 5], "shl"]}}},)"
        R"({"group": 0, "binding": 161, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" + sd + R"(, "table_byte_offset": 224}, {"user_sgpr": )" + sg + R"(, "table_byte_offset": 640}], "ops": [["const", 28], ["cbv", 0], ["const", 12], "add", ["cbv", 1], ["const", 5], "shl"]}}},)"
        R"({"group": 0, "binding": 156, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" + sd + R"(, "table_byte_offset": 32}, {"user_sgpr": )" + sg + R"(, "table_byte_offset": 64}, {"user_sgpr": )" + sd + R"(, "table_byte_offset": 0}, {"user_sgpr": )" + sg + R"(, "table_byte_offset": 96}, {"user_sgpr": )" + sg + R"(, "table_byte_offset": 128}], "ops": [["const", 0], ["cbv", 0], ["cbv", 1], ["cbv", 2], ["cbv", 3], ["cbv", 4], ["const", 5], "shl"]}}})"
        R"(]}}})";

    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(json, &idx, &err));
    di::reset_counters();
    di::configure(di::Options{true});
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(desc, true, {{GpuShaderStageBits::Compute, &idx.at(0xf1)}}, &layout, &report));
    CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 5);
    std::vector<d3d::ShaderBinding> joins;
    for (const auto& lb : layout.groups[0].bindings) {
        CHECK(lb.join.index_chain != 0 && lb.join.heap == d3d::HeapAccess::Resource);
        joins.push_back(lb.join);
    }

    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeapDesc hd;
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 128;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(hd, &heap) == d3d::Status::Ok && heap != nullptr);

    ClampingPlacedSource src;
    // Table 0 base = 0, Table 1 base = 32.
    constexpr uint64_t kDrawCbvVa = 0x100000ull;
    constexpr uint64_t kMatTableVa = 0x2000000ull;
    constexpr uint64_t kMatTableBytes = 2ull << 20;  // 2 MiB (> 64 KiB uniform limit!)
    src.buffers[32 + 7] = {kDrawCbvVa, 4096};
    src.buffers[0 + 20] = {kMatTableVa, kMatTableBytes};
    // 5-CBV chain tables: slots (32+1, 0+2, 32+0, 0+3, 0+4), with intermediate large SRV buffers.
    src.buffers[32 + 1] = {0x300000ull, 4096};
    src.buffers[0 + 2] = {0x4000000ull, 1ull << 20};
    src.buffers[32 + 0] = {0x310000ull, 4096};
    src.buffers[0 + 3] = {0x5000000ull, 1ull << 20};
    src.buffers[0 + 4] = {0x6000000ull, 1ull << 20};

    auto make_tex = [](uint32_t res_id) {
        d3d::ViewDescriptor v{};
        v.kind = d3d::DescriptorKind::Srv;
        v.dimension = static_cast<uint8_t>(d3d::ViewDimension::Texture2D);
        v.resource_id = res_id;
        return v;
    };
    src.textures[60] = make_tex(1001);
    src.textures[61] = make_tex(1002);
    src.textures[62] = make_tex(1003);
    src.textures[63] = make_tex(1004);
    src.textures[64] = make_tex(1005);

    // Material offset = 0x20000 (128 KiB > 64 KiB!) in the 2 MiB material table.
    src.dwords[kDrawCbvVa + 28] = 0x20000u;
    src.dwords[kMatTableVa + 0x20000u + 0] = 60u;
    src.dwords[kMatTableVa + 0x20000u + 4] = 61u;
    src.dwords[kMatTableVa + 0x20000u + 8] = 62u;
    src.dwords[kMatTableVa + 0x20000u + 12] = 63u;
    // 5-CBV chain crossing > 64 KiB offsets on large SRV buffers -> slot 64.
    src.dwords[0x300000ull + 0] = 0x30000u;
    src.dwords[0x4000000ull + 0x30000u] = 16u;
    src.dwords[0x310000ull + 16] = 0x40000u;
    src.dwords[0x5000000ull + 0x40000u] = 0x50000u;
    src.dwords[0x6000000ull + 0x50000u] = 64u;

    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(desc, &rs).ok());
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, joins, d3d::WebGpuStage::Compute);
    CHECK(plan.unresolved_count() == 0 && plan.entries().size() == 5);

    d3d::RootArgumentState st;
    d3d::BindGroupCache cache;
    cache.set_slot_source(&src);
    const d3d::BindPoint C = d3d::BindPoint::Compute;
    d3d::DescriptorHeap* heaps[1] = {heap};
    CHECK(st.set_descriptor_heaps(1, heaps) == d3d::Status::Ok);
    CHECK(st.set_root_signature(C, &rs) == d3d::Status::Ok);
    CHECK(st.set_descriptor_table(C, 0, heap->gpu_start()) == d3d::Status::Ok);
    CHECK(st.set_descriptor_table(C, 1, d3d::GpuDescriptorHandle{heap->gpu_start().ptr + 32ull * heap->increment()}) ==
          d3d::Status::Ok);

    d3d::BindGroupLookup g = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(g.status == d3d::Status::Ok && g.bind_group != nullptr);
    // Entries are sorted by binding: 156, 158, 159, 160, 161.
    CHECK(g.bind_group->entries[0].binding == 156 && g.bind_group->entries[0].resource_id == 1005);
    CHECK(g.bind_group->entries[1].binding == 158 && g.bind_group->entries[1].resource_id == 1001);
    CHECK(g.bind_group->entries[2].binding == 159 && g.bind_group->entries[2].resource_id == 1002);
    CHECK(g.bind_group->entries[3].binding == 160 && g.bind_group->entries[3].resource_id == 1003);
    CHECK(g.bind_group->entries[4].binding == 161 && g.bind_group->entries[4].resource_id == 1004);
    CHECK(src.view_cbv_calls == 0);   // never routed through 64 KiB-clamping view(..., Cbv)
    CHECK(src.raw_buf_calls == 7);    // 7 distinct CbTable slots decoded once each (8-way memo!)
    CHECK(di::counters().resolved == 5 && di::counters().unresolved == 0);

    // Offset past the true 2 MiB buffer end still fails cleanly as CbvUnavailable.
    src.dwords[kDrawCbvVa + 28] = static_cast<uint32_t>(kMatTableBytes);
    d3d::BindGroupLookup oob = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(oob.status == d3d::Status::Ok && oob.bind_group != nullptr);
    CHECK(oob.bind_group->entries[0].resource_id == 1005);  // 5-CBV chain unaffected
    CHECK(oob.bind_group->entries[1].kind == d3d::BindResourceKind::Null);
    CHECK(oob.bind_group->entries[4].kind == d3d::BindResourceKind::Null);
    CHECK(di::counters().fallback[static_cast<size_t>(di::Fallback::CbvUnavailable)] == 4);

    reg.destroy_heap(heap);
}

void test_memory_slot_source_buffer_va_and_size() {
    namespace com = playgta6::guest::com;
    namespace dg = playgta6::gpu::d3d12_guest;
    os::VirtualMemoryArena arena(os::kDefaultArenaBase, uint64_t{64} << 20, os::ArenaPlacement::Anywhere);
    com::set_guest_memory(&arena);
    const uint64_t heap_va =
        arena.virtual_alloc(0, 0x10000ull, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
    const uint64_t buf_va =
        arena.virtual_alloc(0, 0x200000ull, os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
    CHECK(heap_va != 0 && buf_va != 0);

    {
        dg::Device dev;
        const d3d::DescriptorSlotSource* src = dev.state_bridge().options().slot_source;
        CHECK(src != nullptr);

        d3d::DescriptorHeapDesc hd;
        hd.type = d3d::DescriptorHeapType::CbvSrvUav;
        hd.num_descriptors = 16;
        hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
        hd.cpu_address = heap_va;
        d3d::DescriptorHeap* heap = nullptr;
        CHECK(dev.heaps().create_heap(hd, &heap) == d3d::Status::Ok && heap != nullptr);
        CHECK(src->reads(*heap));

        auto write_vsharp = [&](uint32_t slot, const gfx10::BufferResource& b) {
            uint32_t w[8] = {};
            gfx10::encode(b, w);
            CHECK(arena.write(heap_va + uint64_t{slot} * heap->increment(), w, sizeof(w)));
        };

        // Slot 1: 2 MiB raw buffer V# (not registered as an ID3D12Resource).
        gfx10::BufferResource raw{};
        raw.base = buf_va;
        raw.num_records = 2u << 20;
        raw.format = gfx10::Fmt::F32;
        raw.oob_select = gfx10::Oob::Complete;
        write_vsharp(1, raw);

        // Slot 2: Structured buffer V# (stride 16, 16384 records = 256 KiB > 64 KiB).
        gfx10::BufferResource structured{};
        structured.base = buf_va + 0x10000ull;
        structured.stride = 16;
        structured.num_records = 16384;
        structured.format = gfx10::Fmt::F32;
        structured.oob_select = gfx10::Oob::IndexAndOffset;
        write_vsharp(2, structured);

        // Slot 3: Oob::NumRecords0 with num_records != 0 -> unbounded (byte_size == 0).
        gfx10::BufferResource unb{};
        unb.base = buf_va + 0x20000ull;
        unb.num_records = 1;
        unb.format = gfx10::Fmt::F32;
        unb.oob_select = gfx10::Oob::NumRecords0;
        write_vsharp(3, unb);

        // Slot 4: Oob::NumRecords0 with num_records == 0 -> empty/invalid (returns false).
        gfx10::BufferResource empty_oob = unb;
        empty_oob.num_records = 0;
        write_vsharp(4, empty_oob);

        // Slot 5: Raw SMEM V# with format == 0 and zeroed dst_sel (w3 == 0) — classify_slot
        // rejects it as Unknown, but RDNA2 SMEM s_buffer_load ignores format/dst_sel.
        const uint32_t raw_smem_w[8] = {
            static_cast<uint32_t>(buf_va + 0x30000ull),
            static_cast<uint32_t>(((buf_va + 0x30000ull) >> 32) & 0xFFFFu) | (16u << 16),
            8192u,
            0x00000000u,
            0, 0, 0, 0,
        };
        CHECK(gfx10::classify_slot(raw_smem_w) == gfx10::SlotContent::Unknown);
        CHECK(arena.write(heap_va + 5ull * heap->increment(), raw_smem_w, sizeof(raw_smem_w)));

        // Slot 6: Oob::Complete with non-zero stride (16 * 16384 = 262144 bytes, NOT 16384) and format == 0.
        const uint32_t complete_strided_w[8] = {
            static_cast<uint32_t>(buf_va + 0x40000ull),
            static_cast<uint32_t>(((buf_va + 0x40000ull) >> 32) & 0xFFFFu) | (16u << 16),
            16384u,
            0x30000000u,  // oob_select = Complete (3), type = 0, format = 0
            0, 0, 0, 0,
        };
        CHECK(arena.write(heap_va + 6ull * heap->increment(), complete_strided_w, sizeof(complete_strided_w)));

        // Slot 7: Image T# (type = Tex2D = 9 -> bit 31 set) must be rejected.
        gfx10::ImageResource img{};
        img.base = buf_va + 0x50000ull;
        img.width = 64;
        img.height = 64;
        img.format = gfx10::Fmt::F32;
        img.type = gfx10::ImageType::Tex2D;
        uint32_t img_w[8] = {};
        gfx10::encode(img, img_w);
        CHECK(arena.write(heap_va + 7ull * heap->increment(), img_w, sizeof(img_w)));

        // Slot 8: RT BVH descriptor (type = 8 -> w3[31:28] == 8) must be rejected.
        const uint32_t bvh_w[8] = {
            static_cast<uint32_t>(buf_va + 0x60000ull),
            static_cast<uint32_t>(((buf_va + 0x60000ull) >> 32) & 0xFFFFu),
            1024u,
            0x80000000u,
            0, 0, 0, 0,
        };
        CHECK(arena.write(heap_va + 8ull * heap->increment(), bvh_w, sizeof(bvh_w)));

        // Slot 9: Raw SMEM V# with Oob::NumRecords0 (w3 = 0x20000000) and format == 0 -> unbounded.
        const uint32_t raw_unb_w[8] = {
            static_cast<uint32_t>(buf_va + 0x70000ull),
            static_cast<uint32_t>(((buf_va + 0x70000ull) >> 32) & 0xFFFFu),
            1u,
            0x20000000u,
            0, 0, 0, 0,
        };
        CHECK(arena.write(heap_va + 9ull * heap->increment(), raw_unb_w, sizeof(raw_unb_w)));

        const uint64_t unres_before = dg::work_total(dg::Work::CbvSlotsUnresolved);
        const uint64_t reloc_before = dg::work_total(dg::Work::CbvSlotsRelocated);

        uint64_t va = 0, sz = 0;
        CHECK(src->buffer_va_and_size(*heap, 1, &va, &sz) && va == buf_va && sz == (2ull << 20));
        CHECK(src->buffer_va_and_size(*heap, 2, &va, &sz) && va == buf_va + 0x10000ull && sz == 262144ull);
        CHECK(src->buffer_va_and_size(*heap, 3, &va, &sz) && va == buf_va + 0x20000ull && sz == 0ull);
        CHECK(!src->buffer_va_and_size(*heap, 4, &va, &sz));
        CHECK(src->buffer_va_and_size(*heap, 5, &va, &sz) && va == buf_va + 0x30000ull && sz == 131072ull);
        CHECK(src->buffer_va_and_size(*heap, 6, &va, &sz) && va == buf_va + 0x40000ull && sz == 262144ull);
        CHECK(!src->buffer_va_and_size(*heap, 7, &va, &sz));  // image T# rejected
        CHECK(!src->buffer_va_and_size(*heap, 8, &va, &sz));  // BVH descriptor rejected
        CHECK(src->buffer_va_and_size(*heap, 9, &va, &sz) && va == buf_va + 0x70000ull && sz == 0ull);
        CHECK(!src->buffer_va_and_size(*heap, 0, &va, &sz));   // zero words
        CHECK(!src->buffer_va_and_size(*heap, 99, &va, &sz));  // out of range
        // Direct helper checks for null arguments and zero base.
        const uint32_t zero_base_w[4] = {0u, 16u << 16, 64u, 0x00000000u};
        CHECK(!cbv_slot_read::decode_smem_buffer_va_and_size(zero_base_w, &va, &sz));
        CHECK(!cbv_slot_read::decode_smem_buffer_va_and_size(nullptr, &va, &sz));
        // No GPU uniform relocation or CbvSlotsUnresolved work was triggered!
        CHECK(dg::work_total(dg::Work::CbvSlotsUnresolved) == unres_before);
        CHECK(dg::work_total(dg::Work::CbvSlotsRelocated) == reloc_before);

        // Verify reading a dword past 64 KiB from buf_va succeeds via read_gpu_memory, and
        // fallback to direct gpu_address succeeds when an alias points to an unmapped CPU VA.
        const uint32_t expected = 0x12345678u;
        CHECK(arena.write(buf_va + 0x120000ull, &expected, sizeof(expected)));
        uint32_t got = 0;
        CHECK(src->read_gpu_memory(buf_va + 0x120000ull, &got, sizeof(got)) && got == expected);
        dev.register_gpu_alias(buf_va + 0x120000ull, 0x00007F0000000000ull, 0x10000ull);
        got = 0;
        CHECK(src->read_gpu_memory(buf_va + 0x120000ull, &got, sizeof(got)) && got == expected);

        dev.heaps().destroy_heap(heap);
    }
    com::set_guest_memory(nullptr);
}

void test_root_srv_and_uav_index_chain() {
    // Root signature with Root SRV (p0) and Root UAV (p1): titles pass material/index buffers via
    // SetGraphicsRootShaderResourceView / SetComputeRootShaderResourceView (64-bit GPU VA in 2 SGPRs).
    d3d::RootSignatureDesc desc;
    d3d::RootParameterDesc srv_p;
    srv_p.parameter_type = d3d::RootParameterType::Srv;
    srv_p.shader_register = 0;
    desc.parameters.push_back(srv_p);
    d3d::RootParameterDesc uav_p;
    uav_p.parameter_type = d3d::RootParameterType::Uav;
    uav_p.shader_register = 0;
    desc.parameters.push_back(uav_p);

    uint32_t s_srv = UINT32_MAX, s_uav = UINT32_MAX;
    for (uint32_t s = 0; s < 32; ++s) {
        const int pi = root_parameter_for_user_sgpr(desc, true, s, 0);
        if (pi == 0) s_srv = s;
        if (pi == 1) s_uav = s;
    }
    CHECK(s_srv != UINT32_MAX && s_uav != UINT32_MAX && s_srv != s_uav);

    const std::string json =
        R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0xf2": {"stage": "compute", "bindings": [)"
        R"({"group": 0, "binding": 10, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" +
        std::to_string(s_srv) + R"(, "root_descriptor": true}], "ops": [["const", 16], ["cbv", 0], ["const", 5], "shl"]}}},)"
        R"({"group": 0, "binding": 11, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" +
        std::to_string(s_uav) + R"(, "root_descriptor": true}], "ops": [["const", 24], ["cbv", 0], ["const", 5], "shl"]}}})"
        R"(]}}})";

    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(json, &idx, &err));
    di::reset_counters();
    di::configure(di::Options{true});
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(desc, true, {{GpuShaderStageBits::Compute, &idx.at(0xf2)}}, &layout, &report));
    CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 2);
    std::vector<d3d::ShaderBinding> joins;
    for (const auto& lb : layout.groups[0].bindings) {
        CHECK(lb.join.index_chain != 0 && lb.join.heap == d3d::HeapAccess::Resource);
        joins.push_back(lb.join);
    }

    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeapDesc hd;
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 32;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(hd, &heap) == d3d::Status::Ok && heap != nullptr);
    d3d::ViewDesc tv;
    tv.format = 28;
    tv.dimension = d3d::ViewDimension::Texture2D;
    tv.mip_levels = 1;
    CHECK(reg.create_shader_resource_view(2001, &tv, cpu_at(heap, 5)) == d3d::Status::Ok);
    CHECK(reg.create_shader_resource_view(2002, &tv, cpu_at(heap, 11)) == d3d::Status::Ok);

    CbMemory mem;
    mem.dwords[0x90000ull + 16u] = 5u;
    mem.dwords[0xA0000ull + 24u] = 11u;

    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(desc, &rs).ok());
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, joins, d3d::WebGpuStage::Compute);
    CHECK(plan.unresolved_count() == 0 && plan.entries().size() == 2);

    d3d::RootArgumentState st;
    d3d::BindGroupCache cache;
    cache.set_slot_source(&mem);
    const d3d::BindPoint C = d3d::BindPoint::Compute;
    d3d::DescriptorHeap* heaps[1] = {heap};
    CHECK(st.set_descriptor_heaps(1, heaps) == d3d::Status::Ok);
    CHECK(st.set_root_signature(C, &rs) == d3d::Status::Ok);
    CHECK(st.set_root_view(C, 0, d3d::RootParameterType::Srv, 0x90000ull) == d3d::Status::Ok);
    CHECK(st.set_root_view(C, 1, d3d::RootParameterType::Uav, 0xA0000ull) == d3d::Status::Ok);

    d3d::BindGroupLookup g = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(g.status == d3d::Status::Ok && g.bind_group != nullptr);
    CHECK(g.bind_group->entries[0].binding == 10 && g.bind_group->entries[0].resource_id == 2001);
    CHECK(g.bind_group->entries[1].binding == 11 && g.bind_group->entries[1].resource_id == 2002);
    CHECK(di::counters().resolved == 2 && di::counters().unresolved == 0);

    reg.destroy_heap(heap);
}

void test_widened_cbv_memo_option_a_expansion() {
    // 16 bounded lane_indexed-style expanded index_chain bindings reusing 12 distinct CbTable
    // slots and 24 distinct CBV dword addresses: verifies the widened CbvReadMemo (16 tables /
    // 32 dwords) resolves all 16 without thrashing (12 raw_buf_calls, 24 read_mem_calls).
    d3d::RootSignatureDesc desc;
    for (uint32_t p = 0; p < 2; ++p) {
        d3d::RootParameterDesc t;
        t.parameter_type = d3d::RootParameterType::DescriptorTable;
        d3d::DescriptorRangeDesc r;
        r.range_type = d3d::DescriptorRangeType::Cbv;
        r.base_shader_register = p * 16;
        r.num_descriptors = 16;
        t.ranges.push_back(r);
        desc.parameters.push_back(t);
    }
    uint32_t s0 = UINT32_MAX, s1 = UINT32_MAX;
    for (uint32_t s = 0; s < 32; ++s) {
        const int pi = root_parameter_for_user_sgpr(desc, true, s, 0);
        if (pi == 0) s0 = s;
        if (pi == 1) s1 = s;
    }
    CHECK(s0 != UINT32_MAX && s1 != UINT32_MAX);

    std::string json = R"({"schema": "playgta6-stage-reflection", "version": 3, "stages": {"0xf3": {"stage": "compute", "bindings": [)";
    // 16 bindings: binding i reads table 0 slot (i % 6) at offset (i % 12) * 4 -> table 1 slot (i % 6)
    // at returned offset -> heap slot (40 + i). First 12 bindings populate 12 distinct tables + 24
    // distinct dwords; bindings 12..15 re-read earlier tables + dwords and must hit the widened memo!
    for (uint32_t i = 0; i < 16; ++i) {
        if (i != 0) json += ",";
        const uint32_t slot_off = (i % 6u) * 32u;
        const uint32_t cb0_off = (i % 12u) * 4u;
        json += R"({"group": 0, "binding": )" + std::to_string(100u + i) +
                R"(, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 1, "heap": "resource", "cbvs": [{"user_sgpr": )" +
                std::to_string(s0) + R"(, "table_byte_offset": )" + std::to_string(slot_off) + R"(}, {"user_sgpr": )" +
                std::to_string(s1) + R"(, "table_byte_offset": )" + std::to_string(slot_off) +
                R"(}], "ops": [["const", )" + std::to_string(cb0_off) +
                R"(], ["cbv", 0], ["cbv", 1], ["const", 5], "shl"]}}})";
    }
    json += R"(]}}})";

    StageReflectionIndex idx;
    std::string err;
    CHECK(parse_stage_reflection_json(json, &idx, &err));
    di::reset_counters();
    di::configure(di::Options{true});
    bridge::PipelineLayoutDesc layout;
    std::string report;
    CHECK(join_pipeline_layout(desc, true, {{GpuShaderStageBits::Compute, &idx.at(0xf3)}}, &layout, &report));
    CHECK(layout.groups.size() == 1 && layout.groups[0].bindings.size() == 16);
    std::vector<d3d::ShaderBinding> joins;
    for (const auto& lb : layout.groups[0].bindings) {
        joins.push_back(lb.join);
    }

    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeapDesc hd;
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 128;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(hd, &heap) == d3d::Status::Ok && heap != nullptr);

    ClampingPlacedSource src;
    for (uint32_t k = 0; k < 6; ++k) {
        src.buffers[k] = {0x1000000ull + uint64_t{k} * 0x10000ull, 4096};
        src.buffers[16 + k] = {0x2000000ull + uint64_t{k} * 0x10000ull, 4096};
    }
    for (uint32_t i = 0; i < 12; ++i) {
        const uint32_t k = i % 6u;
        const uint32_t inner_off = i * 8u;
        src.dwords[0x1000000ull + uint64_t{k} * 0x10000ull + i * 4u] = inner_off;
        src.dwords[0x2000000ull + uint64_t{k} * 0x10000ull + inner_off] = 40u + i;
        d3d::ViewDescriptor v{};
        v.kind = d3d::DescriptorKind::Srv;
        v.dimension = static_cast<uint8_t>(d3d::ViewDimension::Texture2D);
        v.resource_id = 3000u + i;
        src.textures[40u + i] = v;
    }

    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(desc, &rs).ok());
    const d3d::BindGroupPlan plan = d3d::BindGroupPlan::build(rs, joins, d3d::WebGpuStage::Compute);
    d3d::RootArgumentState st;
    d3d::BindGroupCache cache;
    cache.set_slot_source(&src);
    const d3d::BindPoint C = d3d::BindPoint::Compute;
    d3d::DescriptorHeap* heaps[1] = {heap};
    CHECK(st.set_descriptor_heaps(1, heaps) == d3d::Status::Ok);
    CHECK(st.set_root_signature(C, &rs) == d3d::Status::Ok);
    CHECK(st.set_descriptor_table(C, 0, heap->gpu_start()) == d3d::Status::Ok);
    CHECK(st.set_descriptor_table(C, 1, d3d::GpuDescriptorHandle{heap->gpu_start().ptr + 16ull * heap->increment()}) ==
          d3d::Status::Ok);

    d3d::BindGroupLookup g = cache.get_or_build(st, C, plan, 1, no_va, nullptr);
    CHECK(g.status == d3d::Status::Ok && g.bind_group != nullptr && g.bind_group->entries.size() == 16);
    for (uint32_t i = 0; i < 16; ++i) {
        CHECK(g.bind_group->entries[i].binding == 100u + i);
        CHECK(g.bind_group->entries[i].resource_id == 3000u + (i % 12u));
    }
    CHECK(src.raw_buf_calls == 12);    // 12 distinct CbTable slots decoded once each (16-entry table memo)
    CHECK(src.read_mem_calls == 24);   // 24 distinct CBV dwords read once each (32-entry dword memo)
    CHECK(di::counters().resolved == 16 && di::counters().unresolved == 0);

    reg.destroy_heap(heap);
}

}  // namespace

int main() {
    test_parse();
    test_pools();
    test_join_and_bind();
    test_large_material_table_and_five_cbv_chains();
    test_memory_slot_source_buffer_va_and_size();
    test_root_srv_and_uav_index_chain();
    test_widened_cbv_memo_option_a_expansion();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_dyn_index_join: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dyn_index_join: all passed\n");
    return 0;
}
