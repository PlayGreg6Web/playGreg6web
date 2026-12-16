// Unit tests for runtime V#.STRIDE extraction (`hw_vsharp_stride`), `stage_reflection`
// `sbuf_stride_table` / `sbuf_strides` parsing & joining, `prewarm_pipeline_desc` round-trip,
// and `CommandListBridge` `pg6_sbuf_strides` uniform pool upload & binding.

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/descriptor_heap.h"
#include "gpu/descriptor_words.h"
#include "gpu/gfx10_descriptors.h"
#include "gpu/prewarm_pipeline_desc.h"
#include "gpu/pso_cache.h"
#include "gpu/sbuf_stride_table.h"
#include "gpu/stage_reflection.h"
#include "gpu/state_bridge.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_sbuf_stride_table.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
namespace bridge = playgta6::gpu::bridge;
namespace d3d = playgta6::gpu::d3d12_state;
namespace hw = playgta6::gpu::gfx10;
namespace pso = playgta6::gpu::pso;
namespace sr = playgta6::gpu;
namespace ss = playgta6::gpu::sbuf_stride;

bridge::BridgeOptions make_options(uint32_t first_id = 1000u) {
    bridge::BridgeOptions o{};
    auto next = std::make_shared<std::atomic<uint32_t>>(first_id);
    o.id_allocator = [next] { return next->fetch_add(1u); };
    o.share_bind_groups = true;
    return o;
}

void test_decode_view_words_preserves_hw_vsharp_stride() {
    d3d::DescriptorHeapRegistry heaps;
    bridge::StateBridgeDevice dev(heaps, make_options());
    dev.register_buffer(101u, 0x10000000ull, 65536ull);

    auto decode_stride = [&](uint32_t hw_stride, uint32_t num_records) -> uint32_t {
        hw::BufferResource b{};
        b.base = 0x10000000ull;
        b.stride = hw_stride;
        b.num_records = num_records;
        b.format = hw::Fmt::F32;
        uint32_t words[8] = {};
        hw::encode(b, words);
        d3d::ViewDescriptor v{};
        const bridge::DecodeStatus st = bridge::decode_view_words(dev, words, d3d::DescriptorRangeType::Srv, &v);
        CHECK(st == bridge::DecodeStatus::Ok);
        CHECK(v.structure_byte_stride == 1u);
        d3d::BindGroupEntry be{};
        be.kind = d3d::BindResourceKind::Buffer;
        be.view = v;
        return ss::entry_stride(be);
    };

    CHECK(decode_stride(48u, 72u) == 48u);
    CHECK(decode_stride(60u, 128u) == 60u);
    CHECK(decode_stride(64u, 72u) == 64u);
    // Raw byte-address buffer has hardware V#.STRIDE == 0; MUST NOT report byte-window `1`!
    CHECK(decode_stride(0u, 4096u) == 0u);

    // API-created structured & typed buffers without hw_vsharp_stride bit still resolve cleanly.
    {
        d3d::BindGroupEntry be{};
        be.kind = d3d::BindResourceKind::Buffer;
        be.view.dimension = static_cast<uint8_t>(d3d::ViewDimension::Buffer);
        be.view.structure_byte_stride = 64u;
        CHECK(ss::entry_stride(be) == 64u);
    }
    {
        d3d::BindGroupEntry be{};
        be.kind = d3d::BindResourceKind::Buffer;
        be.view.dimension = static_cast<uint8_t>(d3d::ViewDimension::Buffer);
        be.view.format = 2u;  // DXGI_FORMAT_R32G32B32A32_FLOAT -> 16B
        CHECK(ss::entry_stride(be) == 16u);
    }
    {
        d3d::BindGroupEntry be{};
        be.kind = d3d::BindResourceKind::Buffer;
        be.view.dimension = static_cast<uint8_t>(d3d::ViewDimension::Buffer);
        be.view.flags = d3d::BufferViewFlags::Raw;
        CHECK(ss::entry_stride(be) == 0u);
    }
}

void test_stage_reflection_parse_join_shift_and_prewarm_roundtrip() {
    const char* json = R"({
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000001234": {
          "stage": "fragment",
          "bindings": [
            {"group": 0, "binding": 2, "kind": "read_only_storage",
             "source": {"user_sgpr": 8, "table_byte_offset": 0}},
            {"group": 0, "binding": 3, "kind": "read_only_storage",
             "source": {"user_sgpr": 8, "table_byte_offset": 32}},
            {"group": 0, "binding": 4, "kind": "uniform", "min_binding_size_bytes": 16,
             "source": {"sbuf_stride_table": true}}
          ],
          "sbuf_strides": {
            "group": 0,
            "binding": 4,
            "entries": [
              {"slot": 0, "binding": 2},
              {"slot": 1, "binding": 3},
              {"slot": 2, "ro_pack_slot": 5}
            ]
          }
        }
      }
    })";

    sr::StageReflectionIndex index;
    std::string err;
    CHECK(sr::parse_stage_reflection_json(json, &index, &err));
    auto it = index.find(0x1234ull);
    const sr::StageReflection* st = it != index.end() ? &it->second : nullptr;
    CHECK(st != nullptr);
    if (st == nullptr) return;
    CHECK(st->bindings.size() == 3u);
    CHECK(st->bindings[2].source == sr::ReflectedSource::SbufStrideTable);
    const auto* tbl = st->sbuf_strides();
    CHECK(tbl != nullptr);
    if (tbl != nullptr) {
        CHECK(tbl->binding == 4u);
        CHECK(tbl->byte_size == 16u);
        CHECK(tbl->entries.size() == 3u);
        CHECK(tbl->entries[0].slot == 0u && !tbl->entries[0].is_ro_pack && tbl->entries[0].target == 2u);
        CHECK(tbl->entries[1].slot == 1u && !tbl->entries[1].is_ro_pack && tbl->entries[1].target == 3u);
        CHECK(tbl->entries[2].slot == 2u && tbl->entries[2].is_ro_pack && tbl->entries[2].target == 5u);
    }

    // Legacy fragment binding shift must shift @group(0) targets and table binding, but NOT ro_pack_slot.
    CHECK(sr::shift_legacy_fragment_bindings(&index, 128u, nullptr) == 1u);
    it = index.find(0x1234ull);
    st = it != index.end() ? &it->second : nullptr;
    const auto* shifted = st->sbuf_strides();
    CHECK(shifted != nullptr);
    if (shifted != nullptr) {
        CHECK(shifted->binding == 132u);
        CHECK(shifted->entries[0].target == 130u);
        CHECK(shifted->entries[1].target == 131u);
        CHECK(shifted->entries[2].is_ro_pack && shifted->entries[2].target == 5u);
    }

    // Join against a root signature with 1 SRV descriptor table at s8.
    d3d::RootSignatureDesc rs{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 8u;
    range.base_shader_register = 0u;
    rp.ranges.push_back(range);
    rs.parameters.push_back(rp);

    bridge::PipelineLayoutDesc layout{};
    std::string report;
    std::vector<sr::ReflectedStageRef> refs;
    sr::ReflectedStageRef ref{};
    ref.reflection = st;
    ref.visibility = GpuShaderStageBits::Fragment;
    refs.push_back(ref);
    CHECK(sr::join_pipeline_layout(rs, false, refs, &layout, &report));
    CHECK(layout.groups.size() == 1u);
    CHECK(layout.groups[0].bindings.size() == 3u);
    CHECK(layout.groups[0].bindings[2].join.sbuf_stride_table);
    CHECK(layout.groups[0].sbuf_stride_tables.size() == 1u);
    CHECK(layout.groups[0].sbuf_stride_tables[0].binding == 132u);

    // Prewarm descriptor serialization must preserve ShaderBinding::sbuf_stride_table.
    gpu::PrewarmPipelineDesc desc{};
    desc.kind = gpu::kPrewarmKindCompute;
    desc.has_layout = true;
    desc.layout = layout;
    const std::vector<uint8_t> blob = gpu::encode_prewarm_pipeline_desc(desc);
    CHECK(!blob.empty());
    gpu::PrewarmPipelineDesc back{};
    CHECK(gpu::decode_prewarm_pipeline_desc(blob.data(), blob.size(), &back));
    CHECK(back.layout.groups.size() == 1u);
    CHECK(back.layout.groups[0].bindings.size() == 3u);
    CHECK(back.layout.groups[0].bindings[2].join.sbuf_stride_table);
}

void test_bridge_emits_sbuf_stride_pool_and_deduplicates_writes() {
    d3d::DescriptorHeapRegistry heaps;
    bridge::StateBridgeDevice dev(heaps, make_options());
    dev.register_buffer(10u, 0x20000000ull, 16384ull);
    dev.register_buffer(11u, 0x20010000ull, 16384ull);

    d3d::DescriptorHeapDesc hd{};
    hd.type = d3d::DescriptorHeapType::CbvSrvUav;
    hd.num_descriptors = 8u;
    hd.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(heaps.create_heap(hd, &heap) == d3d::Status::Ok);

    d3d::ViewDesc vd0{};
    vd0.dimension = d3d::ViewDimension::Buffer;
    vd0.num_elements = 72u;
    vd0.structure_byte_stride = 48u;
    CHECK(heaps.create_shader_resource_view(10u, &vd0, heap->cpu_handle(0u)) == d3d::Status::Ok);

    d3d::ViewDesc vd1{};
    vd1.dimension = d3d::ViewDimension::Buffer;
    vd1.num_elements = 128u;
    vd1.structure_byte_stride = 60u;
    CHECK(heaps.create_shader_resource_view(11u, &vd1, heap->cpu_handle(1u)) == d3d::Status::Ok);

    d3d::RootSignatureDesc rsd{};
    d3d::RootParameterDesc rp{};
    rp.parameter_type = d3d::RootParameterType::DescriptorTable;
    d3d::DescriptorRangeDesc range{};
    range.range_type = d3d::DescriptorRangeType::Srv;
    range.num_descriptors = 4u;
    range.base_shader_register = 0u;
    rp.ranges.push_back(range);
    rsd.parameters.push_back(rp);
    d3d::RootSignature rs;
    CHECK(d3d::RootSignature::build(rsd, &rs).ok());

    bridge::PipelineLayoutDesc pld{};
    bridge::GroupLayoutDesc g0{};
    auto add_sbuf = [&](uint32_t bnd, uint32_t reg) {
        bridge::LayoutBinding lb{};
        lb.entry.binding = bnd;
        lb.entry.visibility = GpuShaderStageBits::Compute;
        lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage);
        lb.join.binding = bnd;
        lb.join.register_class = d3d::DescriptorRangeType::Srv;
        lb.join.shader_register = reg;
        g0.bindings.push_back(lb);
    };
    add_sbuf(0u, 0u);
    add_sbuf(1u, 1u);
    {
        bridge::LayoutBinding lb{};
        lb.entry.binding = 2u;
        lb.entry.visibility = GpuShaderStageBits::Compute;
        lb.entry.type = static_cast<uint8_t>(GpuBindingLayoutType::Buffer);
        lb.entry.binding_type = static_cast<uint8_t>(GpuBufferBindingType::Uniform);
        lb.entry.min_binding_size = 16u;
        lb.join.binding = 2u;
        lb.join.register_class = d3d::DescriptorRangeType::Cbv;
        lb.join.shader_register = d3d::kNoIndex;
        lb.join.register_space = d3d::kNoIndex;
        lb.join.sbuf_stride_table = true;
        g0.bindings.push_back(lb);
    }
    ss::Table st{};
    st.binding = 2u;
    st.byte_size = 16u;
    st.entries.push_back(ss::Entry{0u, false, 0u});
    st.entries.push_back(ss::Entry{1u, false, 1u});
    g0.sbuf_stride_tables.push_back(st);
    pld.groups.push_back(g0);

    constexpr uint64_t kCs = 0xCAFE0001ull;
    dev.register_shader_module(kCs, 3u);
    dev.register_pipeline_layout(kCs, 0u, pld);
    pso::D3D12ComputePsoDesc cpd{};
    cpd.cs = kCs;
    auto pso_ptr = dev.create_compute_pipeline_state(cpd, &rs);
    CHECK(pso_ptr != nullptr);

    gpu::CommandEncoder enc;
    bridge::CommandListBridge cl(dev, enc);
    d3d::DescriptorHeap* visible[] = {heap};
    CHECK(cl.SetDescriptorHeaps(1u, visible) == d3d::Status::Ok);
    CHECK(cl.SetComputeRootSignature(&rs) == d3d::Status::Ok);
    cl.SetComputePipelineState(pso_ptr.get());
    CHECK(cl.SetComputeRootDescriptorTable(0u, heap->gpu_handle(0u)) == d3d::Status::Ok);
    cl.Dispatch(1u, 1u, 1u);
    cl.Dispatch(1u, 1u, 1u);
    cl.Close();

    CHECK((cl.diagnostics() & bridge::BridgeDiag::NullBinding) == 0ull);

    // Inspect recorded GPU packets: verify 128 KiB stride pool created, [48, 60] written ONCE,
    // and binding 2 bound to (pool_id, offset=0, size=256).
    uint32_t pool_id = 0u;
    uint32_t write_count = 0u;
    uint32_t written_words[4] = {};
    uint32_t stride_bg_res = 0u;
    uint64_t stride_bg_off = 999u;
    uint64_t stride_bg_sz = 0u;

    size_t pos = 0;
    while (pos + sizeof(GpuPacketHeader) <= enc.size()) {
        GpuPacketHeader hdr{};
        std::memcpy(&hdr, enc.data() + pos, sizeof(hdr));
        pos += sizeof(hdr);
        CHECK(pos + hdr.payload_bytes <= enc.size());
        const uint8_t* pay = enc.data() + pos;
        const size_t plen = hdr.payload_bytes;
        const auto op = static_cast<GpuOpcode>(hdr.opcode);
        if (op == GpuOpcode::CreateBuffer && plen >= sizeof(GpuCreateBufferPayload)) {
            GpuCreateBufferPayload p{};
            std::memcpy(&p, pay, sizeof(p));
            if (p.byte_size == ss::kPoolTotalBytes &&
                p.usage_flags == (GpuBufferUsage::Uniform | GpuBufferUsage::CopyDst)) {
                pool_id = p.id;
            }
        } else if (op == GpuOpcode::WriteBuffer && plen >= sizeof(GpuWriteBufferPayload) + 16u) {
            GpuWriteBufferPayload p{};
            std::memcpy(&p, pay, sizeof(p));
            if (pool_id != 0u && p.id == pool_id && p.dst_offset == 0u && p.data_len == ss::kPoolSlotBytes) {
                ++write_count;
                std::memcpy(written_words, pay + sizeof(p), sizeof(written_words));
            }
        } else if (op == GpuOpcode::CreateBindGroup2 && plen >= sizeof(GpuCreateBindGroup2Payload)) {
            GpuCreateBindGroup2Payload p{};
            std::memcpy(&p, pay, sizeof(p));
            for (uint32_t i = 0; i < p.entry_count; ++i) {
                GpuBindGroupEntry2 e{};
                std::memcpy(&e, pay + sizeof(p) + i * sizeof(e), sizeof(e));
                if (e.binding == 2u) {
                    stride_bg_res = e.resource_id;
                    stride_bg_off = e.offset;
                    stride_bg_sz = e.size;
                }
            }
        }
        pos += hdr.payload_bytes;
    }

    CHECK(pool_id != 0u);
    CHECK(write_count == 1u);
    CHECK(written_words[0] == 48u);
    CHECK(written_words[1] == 60u);
    CHECK(written_words[2] == 0u);
    CHECK(stride_bg_res == pool_id);
    CHECK(stride_bg_off == 0u);
    CHECK(stride_bg_sz == ss::kPoolSlotBytes);
}

}  // namespace

int main() {
    test_decode_view_words_preserves_hw_vsharp_stride();
    test_stage_reflection_parse_join_shift_and_prewarm_roundtrip();
    test_bridge_emits_sbuf_stride_pool_and_deduplicates_writes();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_sbuf_stride_table: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_sbuf_stride_table: ok\n");
    return 0;
}
